# SPDX-License-Identifier: Apache-2.0
"""Measure QSFA or QLI on an Ascend 950DT in the installed vllm-ascend and TileLang environment.

Run from the repository root with a fresh output directory, for example:

    python benchmarks/benchmark_tilelang_sparse_decode.py qsfa 10000 mixed 131072 run_qsfa --shared-pages 2048
    python benchmarks/benchmark_tilelang_sparse_decode.py qli 10000 15 16384 run_qli

`mixed` cycles 1 through 15 query tokens in request order. Each request normally
owns its pages. --shared-pages fixes the physical pool size while maintaining a
one-to-one logical-to-physical page mapping within each request. Compare results
using the same pool configuration. Effective MBU uses logical bytes per request.
P50 is the median sum of device kernel durations per call, excluding gaps and setup.
"""

import argparse
import csv
import json
from pathlib import Path
from statistics import median

import numpy as np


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


def qsfa_inputs(rng, counts, length, pages, table, query_lengths):
    import torch

    from vllm_ascend.ops.tilelang.qsfa import QSFA

    rows = sum(counts)
    query = torch.randn(rows, 64, 576, device="npu", dtype=torch.bfloat16)
    cache = torch.empty((pages, 128, 1, 656), device="npu", dtype=torch.uint8)
    for block in cache.split(128):
        shape = block.shape[:3]
        block[..., :512].copy_(torch.randn((*shape, 512)).to(torch.float8_e4m3fn).view(torch.uint8))
        block[..., 512:640].copy_(torch.randn((*shape, 64)).bfloat16().view(torch.uint8))
        block[..., 640:].copy_((torch.rand((*shape, 4)) + 0.5).view(torch.uint8))

    indices = torch.empty((rows, 1, 2048), device="npu", dtype=torch.int32)
    selected = row = 0
    # Stage each group of requests together, with fresh unique causal keys per query.
    for start in range(0, len(counts), 64):
        group = counts[start : start + 64]
        buffer = np.empty((sum(group), 2048), dtype=np.int32)
        offset = 0
        for tokens in group:
            for pos in range(tokens):
                buffer[offset + pos] = rng.choice(length - tokens + pos + 1, 2048, replace=False)
            selected += np.unique(buffer[offset : offset + tokens]).size
            offset += tokens
        indices[row : row + offset, 0].copy_(torch.from_numpy(buffer))
        row += offset
    lengths = torch.full((len(counts),), length, device="npu", dtype=torch.int32)
    packed = cache.view(torch.float8_e4m3fn)
    op = QSFA(query, indices, query_lengths=query_lengths)
    useful_flops = rows * 2 * 2048 * 64 * (576 + 512)
    logical_bytes = selected * 656 + rows * (64 * 2 * (576 + 512) + 2048 * 4)
    return lambda: op(query, packed, indices, table, lengths), useful_flops, logical_bytes


def qli_inputs(counts, length, pages, table, query_lengths):
    import torch

    from vllm_ascend.ops.tilelang.qli import Indexer

    rows = sum(counts)
    query = torch.randn(rows, 32, 128, device="npu").to(torch.float8_e4m3fn)
    keys = torch.empty((pages, 128, 1, 128), dtype=query.dtype, device="npu")
    for block in keys.split(1024):
        block.copy_(torch.randn(block.shape, device="npu").to(keys.dtype))
    query_scales = torch.rand(query.shape[:2], device="npu") + 0.01
    weights = torch.rand_like(query_scales)
    key_scales = torch.rand(keys.shape[:3], device="npu") + 0.01
    op = Indexer(len(counts), length, query_tokens=counts[0])
    pairs = sum(n * (2 * length - n + 1) // 2 for n in counts)
    logical_bytes = len(counts) * length * 132 + rows * (32 * (128 + 4 + 4) + 2048 * 4)

    def run():
        return op(query, keys, query_scales, weights, key_scales, table, query_lengths=query_lengths)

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


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("op", choices=("qsfa", "qli"))
    parser.add_argument("batch", type=int)
    parser.add_argument("tokens", choices=[str(i) for i in range(1, 16)] + ["mixed"])
    parser.add_argument("kv", type=int, help="QSFA: 131072. QLI: 16384 or 921600.")
    parser.add_argument("out", type=Path)
    parser.add_argument("--shared-pages", type=int)
    parser.add_argument("--samples", type=int, default=25)
    parser.add_argument("--seed", type=int, default=147)
    args = parser.parse_args()
    if not 1 <= args.batch <= 10000 or args.samples < 1 or args.seed < 0:
        parser.error("Expected batch 1..10000, positive sample count and nonnegative seed")
    lengths = (131072,) if args.op == "qsfa" else (16384, 921600)
    if args.kv not in lengths:
        parser.error(f"Supported KV lengths for {args.op}: {lengths}")
    logical_pages = args.kv // 128
    if args.shared_pages is not None and not logical_pages <= args.shared_pages <= 2**31 - 1:
        parser.error(f"Expected an INT32 physical pool with at least {logical_pages} pages")
    if args.out.exists():
        parser.error("Use a fresh output directory")

    import torch
    from torch_npu import profiler

    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    if args.tokens == "mixed":
        counts = tuple(1 + i % 15 for i in range(args.batch))
    else:
        counts = (int(args.tokens),) * args.batch
    query_lengths = counts if args.tokens == "mixed" else counts[0]
    pages = args.shared_pages or args.batch * logical_pages
    table = torch.from_numpy(make_page_table(rng, args.batch, logical_pages, args.shared_pages)).npu()
    inputs = (counts, args.kv, pages, table, query_lengths)
    if args.op == "qsfa":
        run, flops, nbytes = qsfa_inputs(rng, *inputs)
        peak_flops_per_us = 432e6
    else:
        run, flops, nbytes = qli_inputs(*inputs)
        peak_flops_per_us = 865e6
    for _ in range(3):
        result = run()
    if args.op == "qli":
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
        "samples": len(samples),
        "kernels": len(names),
        "meets75": us <= budget,
    }
    result_path = args.out / "measurement.json"
    result_path.write_text(json.dumps(dict(record, samples_us=samples, names=names)), encoding="utf-8")
    print(json.dumps(record))


if __name__ == "__main__":
    main()
