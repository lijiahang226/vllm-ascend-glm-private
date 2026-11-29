# SPDX-License-Identifier: Apache-2.0
"""Measure QSFA or QLI on an Ascend 950DT in the installed vllm-ascend and TileLang environment.

Run from the repository root with a fresh output directory, for example:

    python benchmarks/benchmark_tilelang_sparse_decode.py qsfa 10000 mixed 131072 run_qsfa --shared-pages 2048
    python benchmarks/benchmark_tilelang_sparse_decode.py qli 10000 15 16384 run_qli
    python benchmarks/benchmark_tilelang_sparse_decode.py qli 257 mixed 512 run_short --phase prefill

`mixed` cycles 1 through 15 query tokens in request order. Each request normally
owns its pages. --shared-pages fixes the physical pool size while maintaining a
one-to-one logical-to-physical page mapping within each request. Compare results
using the same pool configuration. Effective MBU uses logical bytes per request.
P50 is the median sum of device kernel durations per call, excluding gaps and setup.
Use the same seed, page pool and arguments for each backend. Use BF16 weights
for QLI V1 comparisons. MBU estimates logical traffic, not hardware HBM counters.
"""

import argparse
import csv
import json
from pathlib import Path
from statistics import median

import numpy as np

from vllm_ascend.attention.short_qli_prefill_geometry import grouped_short_prefill_capacity


def make_page_table(rng, batch, logical_pages, pool):
    if pool is None:
        return rng.permutation(batch * logical_pages).astype(np.int32).reshape(batch, logical_pages)
    order = rng.permutation(pool).astype(np.int32)
    starts = rng.integers(pool, size=batch)
    offsets = np.arange(logical_pages)
    table = np.empty((batch, logical_pages), dtype=np.int32)
    for start in range(0, batch, 128):
        indices = starts[start : start + 128, None] + offsets
        table[start : start + 128] = order[indices % pool]
    return table


def qsfa_inputs(rng, counts, length, pages, table, query_lengths, backend, topk, *, prefill=False):
    import torch

    rows = sum(counts)
    query = torch.randn(rows, 64, 576, device="npu", dtype=torch.bfloat16)
    cache = torch.empty((pages, 128, 1, 656), device="npu", dtype=torch.uint8)
    for block in cache.split(128):
        shape = block.shape[:3]
        block[..., :512].copy_(torch.randn((*shape, 512)).to(torch.float8_e4m3fn).view(torch.uint8))
        block[..., 512:640].copy_(torch.randn((*shape, 64)).bfloat16().view(torch.uint8))
        block[..., 640:].copy_((torch.rand((*shape, 4)) + 0.5).view(torch.uint8))

    indices = torch.empty((rows, 1, topk), device="npu", dtype=torch.int32)
    selected = pairs = row = 0
    # Stage each group of requests together, with fresh unique causal keys per query.
    for start in range(0, len(counts), 64):
        group = counts[start : start + 64]
        buffer = np.empty((sum(group), topk), dtype=np.int32)
        offset = 0
        for tokens in group:
            for pos in range(tokens):
                visible = length - tokens + pos + 1
                live = min(visible, topk)
                buffer[offset + pos, :live] = rng.choice(visible, live, replace=False)
                buffer[offset + pos, live:] = -1
                pairs += live
            unique = np.unique(buffer[offset : offset + tokens])
            selected += np.count_nonzero(unique >= 0)
            offset += tokens
        indices[row : row + offset, 0].copy_(torch.from_numpy(buffer))
        row += offset
    lengths = torch.full((len(counts),), length, device="npu", dtype=torch.int32)
    packed = cache.view(torch.float8_e4m3fn)
    if backend == "tilelang":
        from vllm_ascend.ops.tilelang.qsfa import QSFA

        op = QSFA(query, indices, query_lengths=query_lengths, prefill=prefill)

        def run():
            return op(query, packed, indices, table, lengths)
    else:
        import torch_npu

        ends = torch.tensor(np.cumsum(counts), dtype=torch.int32, device="npu")

        def run():
            out = torch_npu.npu_kv_quant_sparse_flash_attention(
                query=query,
                key=packed,
                value=packed,
                sparse_indices=indices,
                block_table=table,
                actual_seq_lengths_query=ends,
                actual_seq_lengths_kv=lengths,
                layout_query="TND",
                layout_kv="PA_BSND",
                scale_value=0.0625,
                sparse_block_size=1,
                sparse_mode=3,
                attention_mode=2,
                quant_scale_repo_mode=1,
                tile_size=128,
                key_quant_mode=2,
                value_quant_mode=2,
                rope_head_dim=64,
            )
            return out[0] if isinstance(out, (list, tuple)) else out

    useful_flops = pairs * 2 * 64 * (576 + 512)
    logical_bytes = selected * 656 + rows * (64 * 2 * (576 + 512) + topk * 4)
    return run, useful_flops, logical_bytes


def qli_inputs(counts, length, pages, table, query_lengths, backend, weight_dtype, *, prefill=False):
    import torch

    rows = sum(counts)
    query = torch.randn(rows, 32, 128, device="npu").to(torch.float8_e4m3fn)
    keys = torch.empty((pages, 128, 1, 128), dtype=query.dtype, device="npu")
    for block in keys.split(1024):
        block.copy_(torch.randn(block.shape, device="npu").to(keys.dtype))
    query_scales = torch.rand(query.shape[:2], device="npu") + 0.01
    weights = torch.rand_like(query_scales).to(getattr(torch, weight_dtype))
    key_scales = torch.rand(keys.shape[:3], device="npu") + 0.01
    pairs = sum(n * (2 * length - n + 1) // 2 for n in counts)
    logical_bytes = len(counts) * length * 132 + rows * (32 * (128 + 4 + weights.element_size()) + 2048 * 4)

    if prefill and backend == "tilelang":
        from vllm_ascend.ops.tilelang.qli.short_prefill import short_prefill_indices

        lengths = torch.full((len(counts),), length, device=query.device, dtype=torch.int32)
        offsets = (
            torch.tensor(np.cumsum((0, *counts)), device=query.device, dtype=torch.int32) if len(counts) > 1 else None
        )

        def run():
            return short_prefill_indices(lengths, rows, offsets)
    elif backend == "tilelang":
        from vllm_ascend.ops.tilelang.qli import Indexer

        op = Indexer(len(counts), length, query_tokens=counts[0])

        def run():
            return op(query, keys, query_scales, weights, key_scales, table, query_lengths=query_lengths)
    else:
        offsets = torch.tensor(np.cumsum((0, *counts)), dtype=torch.int32, device="npu")
        lengths = torch.full((len(counts),), length, dtype=torch.int32, device="npu")
        if backend == "ascend-c-v1":
            import torch_npu

            def run():
                out = torch_npu.npu_quant_lightning_indexer(
                    query,
                    keys,
                    weights,
                    query_scales,
                    key_scales,
                    0,
                    0,
                    actual_seq_lengths_query=offsets[1:],
                    actual_seq_lengths_key=lengths,
                    block_table=table,
                    layout_query="TND",
                    layout_key="PA_BSND",
                    sparse_count=2048,
                    sparse_mode=3,
                )
                return out[0] if isinstance(out, (list, tuple)) else out
        else:
            from cann_ops_transformer import ops

            metadata = ops.quant_lightning_indexer_metadata(
                num_heads_q=32,
                num_heads_k=1,
                head_dim=128,
                topk=2048,
                quant_mode=1,
                cu_seqlens_q=offsets,
                seqused_k=lengths,
                batch_size=len(counts),
                max_seqlen_q=-1,
                max_seqlen_k=-1,
                layout_q="TND",
                layout_k="PA_BBND",
                mask_mode=3,
                cmp_ratio=1,
            )
            native_weights = weights.float()

            def run():
                return ops.quant_lightning_indexer(
                    query=query,
                    key=keys,
                    weights=native_weights,
                    query_dequant_scale=query_scales,
                    key_dequant_scale=key_scales,
                    topk=2048,
                    quant_mode=1,
                    cu_seqlens_q=offsets,
                    seqused_k=lengths,
                    block_table=table,
                    metadata=metadata,
                    max_seqlen_q=-1,
                    layout_q="TND",
                    layout_k="PA_BBND",
                    mask_mode=3,
                    cmp_ratio=1,
                    return_value=0,
                )[0]

    if prefill:
        # Every causal key fits. The logical work is to materialize the INT32
        # result. Use the same output-only byte count for all three backends.
        return run, 0, rows * 2048 * 4
    return run, pairs * 2 * 32 * 128, logical_bytes


def device_samples(path, repetitions):
    with path.open(encoding="utf-8-sig", newline="") as source:
        kernels = sorted(csv.DictReader(source), key=lambda r: float(r["Start Time(us)"]))
    per_call, remainder = divmod(len(kernels), repetitions)
    if not per_call or remainder:
        raise ValueError("Profiler trace does not contain equal complete calls")
    names = [row["Name"] for row in kernels[:per_call]]
    samples = []
    for start in range(0, len(kernels), per_call):
        group = kernels[start : start + per_call]
        if [row["Name"] for row in group] != names:
            raise ValueError("Device kernel sequence changed between samples")
        samples.append(sum(float(row["Duration(us)"]) for row in group))
    return samples, names


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("op", choices=("qsfa", "qli"))
    parser.add_argument("batch", type=int)
    parser.add_argument("tokens", help="Query tokens per request, or 'mixed' to cycle through 1–15.")
    parser.add_argument("kv", type=int, help="Total KV length per request, including the new query tokens.")
    parser.add_argument("out", type=Path)
    parser.add_argument("--shared-pages", type=int)
    parser.add_argument("--samples", type=int, default=25)
    parser.add_argument("--phase", choices=("decode", "prefill"), default="decode")
    parser.add_argument("--seed", type=int, default=147)
    parser.add_argument("--backend", choices=("tilelang", "ascend-c-v1", "ascend-c-v2"), default="tilelang")
    parser.add_argument("--topk", type=int, default=2048)
    parser.add_argument("--weight-dtype", choices=("bfloat16", "float32"), default="float32", help="QLI head weights")
    args = parser.parse_args(argv)
    if not 1 <= args.batch <= 10000 or args.samples < 1 or args.seed < 0:
        parser.error("Expected batch 1..10000, positive sample count and nonnegative seed")
    prefill = args.phase == "prefill"
    if args.tokens == "mixed":
        if prefill and args.op == "qsfa":
            parser.error("QSFA prefill requires a uniform query length")
    elif (
        not args.tokens.isascii()
        or not args.tokens.isdecimal()
        or not 1 <= int(args.tokens) <= (4096 if prefill else 15)
    ):
        parser.error("Use 1..15 query tokens for decode or 1..4096 for prefill")
    if args.tokens == "mixed":
        args.query_counts = tuple(1 + i % 15 for i in range(args.batch))
    else:
        args.query_counts = (int(args.tokens),) * args.batch
    max_tokens = max(args.query_counts)
    if args.op == "qsfa":
        if not 1 <= args.kv <= 131072:
            parser.error("QSFA supports up to 131072 KV tokens")
        if args.kv < max_tokens:
            parser.error("The KV length must cover every query in the request")
    elif prefill:
        if not max_tokens <= args.kv < 2048:
            parser.error("Short QLI prefill requires query_tokens <= KV length < 2048")
        if (
            args.backend == "tilelang"
            and args.batch > 8
            and max_tokens > 1
            and grouped_short_prefill_capacity(sum(args.query_counts)) is None
        ):
            parser.error("Grouped TileLang prefill requires at most 32 rows below a power of two of at least 1024")
    elif args.kv not in (16384, 921600):
        parser.error("QLI supports 16384 or 921600 KV tokens")
    if not 1 <= args.topk <= 2048 or (args.op == "qli" and args.topk != 2048):
        parser.error("QSFA supports 1..2048 sparse indices, QLI selects 2048")
    if args.op == "qsfa" and args.backend == "ascend-c-v2":
        parser.error("Use ascend-c-v1 for the native QSFA operator")
    if args.op == "qli" and args.backend == "ascend-c-v1" and args.weight_dtype != "bfloat16":
        parser.error("The native QLI V1 comparison needs --weight-dtype bfloat16")
    logical_pages = (args.kv + 127) // 128
    if args.shared_pages is not None and not logical_pages <= args.shared_pages <= 2**31 - 1:
        parser.error(f"Expected an INT32 physical pool with at least {logical_pages} pages")
    if args.out.exists():
        parser.error("Use a fresh output directory")
    return args


def main():
    args = parse_args()

    import torch
    from torch_npu import profiler

    prefill = args.phase == "prefill"
    logical_pages = (args.kv + 127) // 128
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    counts = args.query_counts
    query_lengths = counts if args.tokens == "mixed" else counts[0]
    pages = args.shared_pages or args.batch * logical_pages
    table = torch.from_numpy(make_page_table(rng, args.batch, logical_pages, args.shared_pages)).npu()
    inputs = (counts, args.kv, pages, table, query_lengths)
    if args.op == "qsfa":
        run, flops, nbytes = qsfa_inputs(rng, *inputs, args.backend, args.topk, prefill=prefill)
        peak_flops_per_us = 432e6
    else:
        run, flops, nbytes = qli_inputs(*inputs, args.backend, args.weight_dtype, prefill=prefill)
        peak_flops_per_us = 865e6
    for _ in range(3):
        result = run()
    if args.op == "qli" and prefill:
        ids = torch.arange(2048)
        limits = torch.cat([torch.arange(args.kv - n + 1, args.kv + 1) for n in counts])
        reference = torch.where(ids < limits[:, None], ids, -1).int()
        torch.testing.assert_close(result.cpu(), reference[:, None, :], rtol=0, atol=0)
    elif args.op == "qli":
        first = result[0, 0].cpu()
        assert first.unique().numel() == 2048 and first.min() >= 0 and first.max() < args.kv - counts[0] + 1
    else:
        assert torch.isfinite(result[0]).all()
    torch.npu.synchronize()
    args.out.mkdir(parents=True, exist_ok=False)
    with profiler.profile(
        activities=[profiler.ProfilerActivity.CPU, profiler.ProfilerActivity.NPU],
        experimental_config=profiler._ExperimentalConfig(profiler_level=profiler.ProfilerLevel.Level0),
        on_trace_ready=profiler.tensorboard_trace_handler(str(args.out)),
    ):
        for _ in range(args.samples):
            run()
        torch.npu.synchronize()
    (trace,) = args.out.rglob("kernel_details.csv")
    samples, names = device_samples(trace, args.samples)
    us = median(samples)
    compute_us, bandwidth_us = flops / peak_flops_per_us, nbytes / 4e6
    budget = max(compute_us, bandwidth_us) / 0.75
    record = {
        "op": args.op,
        "phase": args.phase,
        "backend": args.backend,
        "topk": args.topk,
        "weight_dtype": args.weight_dtype if args.op == "qli" else None,
        "batch": args.batch,
        "tokens": "mixed_1_to_15" if args.tokens == "mixed" else counts[0],
        "kv": args.kv,
        "seed": args.seed,
        "kv_pool": "shared" if args.shared_pages else "disjoint",
        "physical_pages": pages,
        "p50_us": us,
        "mfu": 100 * compute_us / us,
        "mbu": 100 * bandwidth_us / us,
        "useful_flops": flops,
        "logical_bytes": nbytes,
        "budget75_us": budget,
        "ideal_compute_us": compute_us,
        "ideal_bandwidth_us": bandwidth_us,
        "roofline100_us": max(compute_us, bandwidth_us),
        "samples": len(samples),
        "kernels": len(names),
        "meets75": us <= budget,
    }
    result_path = args.out / "measurement.json"
    result_path.write_text(json.dumps(dict(record, samples_us=samples, names=names)), encoding="utf-8")
    print(json.dumps(record))


if __name__ == "__main__":
    main()
