# SPDX-License-Identifier: Apache-2.0
"""Prepare CATLASS decode on KV consumers before graph capture."""

from time import perf_counter

from vllm.logger import logger


def _prepare_decode(key, scale, query_len, max_batch, capacity):
    import torch

    from vllm_ascend.ops.cutlass.quant_lightning_indexer_v2.kernels.pa128.operator import (
        DIM,
        HEADS,
        PAGE,
        decode_warmup_lengths,
    )
    from vllm_ascend.ops.cutlass.quant_lightning_indexer_v2.quant_lightning_indexer_v2_single import (
        _valid_pa128_inputs,
        prepare_quant_lightning_indexer_v2_decode,
    )

    device = key.device
    strided = not (key.is_contiguous() and scale.is_contiguous())
    prepared = 0
    for lengths in decode_warmup_lengths(query_len, max_batch, capacity, strided=strided):
        rows = len(lengths) * query_len
        pages = (max(lengths) + PAGE - 1) // PAGE
        query = torch.empty((rows, HEADS, DIM), dtype=torch.float8_e4m3fn, device=device)
        weights = torch.empty((rows, HEADS), dtype=torch.float32, device=device)
        scales = torch.empty((rows, HEADS, 2, 2), dtype=torch.float8_e8m0fnu, device=device)
        table = torch.empty((len(lengths), pages), dtype=torch.int32, device=device)
        if not _valid_pa128_inputs(query, key, weights, scales, scale, table, allow_strided_keys=True):
            return 0
        # Keep only the shared dynamic artifacts. Discard the bound launch and
        # its temporary score buffer without reading the synthetic page table.
        prepare_quant_lightning_indexer_v2_decode(query, key, weights, scales, scale, table, lengths)
        prepared += 1
    return prepared


def _gather_rows(cores: int, max_rows: int) -> tuple[int, ...]:
    # run_full_miss_fused specializes on single-row bypass, one wave,
    # two streamed waves, and streamed bypass from the third wave on.
    return tuple(r for r in (1, 2, cores + 1, 2 * cores + 1) if r <= max_rows)


def _prepare_gather(runtime, hot, scale, max_rows):
    import torch

    from vllm_ascend.ops.cutlass.qsfa_gather_kernel import _cube_cores, run_full_miss_fused, try_gather_qsfa_decode

    device = hot.device
    host = runtime.host_cache
    address = runtime.cache_ops.host_mapping.address_of(host)
    cases = _gather_rows(_cube_cores(device), max_rows)
    for rows in cases:
        run_full_miss_fused(
            torch.empty((rows, 64, 576), dtype=torch.bfloat16, device=device),
            address,
            host.shape[0],
            hot,
            torch.empty((rows, 2048), dtype=torch.int32, device=device),
            torch.empty((rows, 2048), dtype=torch.int32, device=device),
            miss_counts=torch.empty(rows, dtype=torch.int32, device=device),
            softmax_scale=scale,
            sparse_mode=0,
            decode_batch=True,
            compile_only=True,
        )
    if max_rows > 1:
        # Full-TopK graph decode binds split Q and a live row count. Its one
        # dynamic artifact covers all multi-row shapes within one Cube wave.
        rows = 2
        try_gather_qsfa_decode(
            torch.empty((rows, 64, 512), dtype=torch.bfloat16, device=device),
            torch.empty((rows, 64, 64), dtype=torch.bfloat16, device=device),
            address,
            host.shape[0],
            hot,
            torch.empty((rows, 2048), dtype=torch.int32, device=device),
            torch.empty((rows, 2048), dtype=torch.int32, device=device),
            torch.empty(rows, dtype=torch.int32, device=device),
            torch.empty(1, dtype=torch.int32, device=device),
            scale,
            compile_only=True,
        )
    return cases


def _prepare_csa(history, scale):
    import torch

    from vllm_ascend.models.glm54.qsmla_csa import _launch_pipelined, _launch_prebuilt

    # The physical-row path consumes a resolved descriptor. The cached
    # attention kernel has dynamic row, tile and bank extents, no resolver.
    device = history.device
    window = torch.empty((1, 128, 656), dtype=history.dtype, device=device)
    _launch_pipelined(
        torch.empty((1, 64, 512), dtype=torch.bfloat16, device=device),
        torch.empty((1, 64, 64), dtype=torch.bfloat16, device=device),
        window,
        history,
        torch.empty((1, 128), dtype=torch.int32, device=device),
        torch.empty((1, 2048), dtype=torch.int32, device=device),
        torch.empty((1,), dtype=torch.bool, device=device),
        scale,
        compile_only=True,
    )
    return (
        _launch_prebuilt(
            torch.empty((1, 64, 576), dtype=torch.bfloat16, device=device),
            window,
            history,
            torch.empty((1, 128 + 2048), dtype=torch.int32, device=device),
            scale,
            compile_only=True,
        )
        is not None
    )


def _warmup_hisparse(impl, fusion, max_rows, seen):
    import torch

    from vllm_ascend.hisparse.c8 import c8_storage_view, prolog_cache_view
    from vllm_ascend.model_executor.warmup.catlass_prefill import _warmup_mla_prolog

    handle = impl.hisparse_cache
    runtime = handle.runtime
    ops = runtime.cache_ops
    if handle.view is not None:
        cache = prolog_cache_view(handle)
        key = ("prolog", cache.device, cache.numel())
        if cache.dtype == torch.float8_e4m3fn and cache.is_contiguous() and key not in seen:
            if _warmup_mla_prolog(impl, cache.unsqueeze(2), max_rows, prepare_owner=False):
                seen.add(key)

    gather = fusion.fusion_ops_catlass_qsfa and ops.attention_indices_are_physical and ops.supports_fused_refill
    csa = fusion.fusion_ops_catlass_qsmla_csa and impl.has_kv_reuse_cache
    if not (gather or csa):
        return
    hot = runtime.hot.attention_cache
    if hot.dtype != torch.float8_e4m3fn:
        return
    history, block, _, _ = c8_storage_view(hot)
    if block != 128 or history.shape[0] % block:
        return
    device = history.device
    # The mapped physical rows are int32-bounded by c8_storage_view, so
    # the Gather descriptor-mask constexpr is identical across layers.
    if gather and ("gather", device) not in seen:
        rows = _prepare_gather(runtime, history.view(torch.uint8).view(-1, block, 1, 656), impl.scale, max_rows)
        seen.add(("gather", device))
        logger.info("CATLASS HiSparse Gather + QSFA decode prepared rows=%s", rows)
    if csa and ("csa", device) not in seen and _prepare_csa(history, impl.scale):
        seen.add(("csa", device))
        logger.info("CATLASS HiSparse CSA decode prepared with physical rows")


def warmup_catlass_decode(worker) -> None:
    runner = worker.model_runner
    fusion = getattr(getattr(runner, "ascend_config", None), "ascend_fusion_config", None)
    qli = getattr(fusion, "fusion_ops_catlass_qli", False) is True
    attention = getattr(fusion, "fusion_ops_catlass_qsfa", False) or getattr(
        fusion, "fusion_ops_catlass_qsmla_csa", False
    )
    if not (qli or attention):
        return

    config = worker.vllm_config
    transfer = config.kv_transfer_config
    if transfer is None or transfer.kv_role != "kv_consumer":
        return
    attention = attention and config.cache_config.cache_dtype == "fp8"
    spec = config.speculative_config
    # Only the host-length QLI path needs exact speculative decode rows.
    qli = (
        qli
        and spec is not None
        and bool(spec.num_speculative_tokens)
        and not getattr(runner, "_finegrained_tp_requires_graph", False)
    )
    if not (qli or attention):
        return

    from vllm_ascend.attention.glm54_sparse_decode import TOPK, supports_glm54_sparse_decode

    if not supports_glm54_sparse_decode(config):
        return

    from vllm_ascend.attention.sfa_v1 import AscendSFAImpl

    query_len = 1 + (spec.num_speculative_tokens if qli else 0)
    max_batch = min(config.scheduler_config.max_num_seqs, runner.max_num_tokens // query_len)
    layers = config.compilation_config.static_forward_context
    attention_seen = set()
    seen = set()
    start = perf_counter()
    total = 0
    for groups in runner.attn_groups:
        for group in groups:
            for name in group.layer_names:
                impl = getattr(layers[name], "impl", None)
                if not isinstance(impl, AscendSFAImpl):
                    continue
                if attention and getattr(impl, "hisparse_cache", None) is not None and impl.enable_sparse_sfa_c8:
                    try:
                        _warmup_hisparse(impl, fusion, runner.max_num_tokens, attention_seen)
                    except ImportError as exc:
                        logger.warning_once("CATLASS HiSparse decode warmup unavailable (%s).", str(exc))
                if not qli or not impl.runtime_has_indexer:
                    continue
                indexer = impl.indexer
                if indexer.topk_tokens != TOPK or not indexer.k_cache.cache_spec.cache_sparse_li_mxfp8:
                    continue
                if len(indexer.k_cache.kv_cache) != 2:
                    continue
                key, scale = indexer.k_cache.kv_cache
                layout = (key.device, key.shape, key.stride(), key.dtype, scale.shape, scale.stride(), scale.dtype)
                if layout in seen:
                    continue
                try:
                    count = _prepare_decode(key, scale, query_len, max_batch, worker.model_config.max_model_len)
                except ImportError as exc:
                    logger.warning_once("CATLASS QLI decode warmup unavailable (%s).", str(exc))
                    qli = False
                    continue
                if count:
                    seen.add(layout)
                    total += count
    if total or attention_seen:
        import torch

        torch.npu.synchronize()
    if total:
        logger.info(
            "CATLASS QLI host decode prepared %d cases for %d layouts (query_len=%d) in %.3fs",
            total,
            len(seen),
            query_len,
            perf_counter() - start,
        )
