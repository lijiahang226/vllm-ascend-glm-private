# SPDX-License-Identifier: Apache-2.0
"""Prepare enabled eager PCP CATLASS paths before worker readiness."""

from time import perf_counter

from vllm.logger import logger

_FUSION_PATHS = ("fusion_ops_catlass_qli", "fusion_ops_catlass_qsfa", "fusion_ops_catlass_qsmla_csa")


def _qsfa_prefill_rows(cores: int, max_rows: int) -> tuple[int, ...]:
    # qsfa_group_wide chooses constexprs at one/two/three waves, at the
    # 2/3 and 3/4 two-wave occupancy boundaries, and at a 1024-row span.
    # qsfa_page_group also selects its grouped resolver at 256 aligned rows.
    # Extents are dynamic within each resulting executable specialization.
    grouped_resolver_rows = 256
    streaming_span_rows = 1024
    boundaries = (
        cores,
        2 * (2 * cores // 3),
        2 * (3 * cores // 4),
        2 * cores,
        grouped_resolver_rows,
        streaming_span_rows,
    )
    rows = {1}
    for boundary in boundaries:
        rows.update((boundary - 1, boundary, boundary + 1))
    return tuple(sorted(row for row in rows if 0 < row <= max_rows))


def _warmup_qli(cache, width: int, max_model_len: int) -> bool:
    import torch

    from vllm_ascend.ops.cutlass.quant_lightning_indexer_v2.kernels.pa128 import (
        CONTEXT_BUCKETS,
        FP32_PREFILL_TILE_ROWS,
        MIN_PREFILL_QUERY_LEN,
        SPLIT_M_MIN_KEYS,
    )
    from vllm_ascend.ops.cutlass.quant_lightning_indexer_v2.quant_lightning_indexer_v2_single import (
        prepare_qli_v2_pcp_prefill,
    )

    key, key_scale = cache
    page_size = key.shape[1]
    capacity = min(width * page_size, max_model_len, CONTEXT_BUCKETS[-1])
    rows = FP32_PREFILL_TILE_ROWS
    if capacity < rows:
        return False
    device = key.device
    table = torch.empty((1, width), dtype=torch.int32, device=device)
    starts = torch.empty((2,), dtype=torch.int32, device=device)
    lengths = torch.empty((1,), dtype=torch.int32, device=device)
    # Warm up both layouts. Two groups of 256 rows exceed three
    # 4-row waves even at the existing maximum of 32 blocks.
    wide_rows = 2 * MIN_PREFILL_QUERY_LEN
    short_context = CONTEXT_BUCKETS[0]
    cases = [(rows, min(capacity, short_context))]
    if capacity >= SPLIT_M_MIN_KEYS:
        cases.append((wide_rows, min(capacity, short_context)))
    if capacity > short_context:
        cases.extend(((rows, short_context + 1), (wide_rows, short_context + 1)))
    for rows, bound in cases:
        query = torch.empty((rows, 32, 128), dtype=torch.float8_e4m3fn, device=device)
        weights = torch.empty((rows, 32), dtype=torch.float32, device=device)
        query_scale = torch.empty((rows, 32, 2, 2), dtype=torch.float8_e8m0fnu, device=device)
        prepared = prepare_qli_v2_pcp_prefill(
            query, key, weights, query_scale, key_scale, table, starts, lengths, ((0, rows), bound)
        )
        if prepared is None:
            # Runtime keeps unsupported cache layouts on its existing fallback.
            return False
    return True


def _warmup_attention(cache, width: int, scale: float, max_rows: int, fusion) -> bool:
    import torch

    device = cache.device
    table = torch.empty((1, width), dtype=torch.int32, device=device)
    starts = torch.empty((2,), dtype=torch.int32, device=device)
    lengths = torch.empty((1,), dtype=torch.int32, device=device)
    if fusion.fusion_ops_catlass_qsfa:
        from vllm_ascend.ops.cutlass.qsfa.updated.qsfa_group_wide import _run_quant_mode2
        from vllm_ascend.ops.cutlass.qsfa.updated.qsfa_phys64 import _cube_cores

        cores = _cube_cores(device)
        for rows in _qsfa_prefill_rows(cores, max_rows):
            query = torch.empty((rows, 64, 576), dtype=torch.bfloat16, device=device)
            indices = torch.empty((rows, 2048), dtype=torch.int32, device=device)
            cache_policies = (False, True) if rows > 2 * cores else (False,)
            for cache_prefill_kv in cache_policies:
                _run_quant_mode2(
                    query,
                    cache,
                    indices,
                    table,
                    starts,
                    None,
                    lengths,
                    None,
                    None,
                    scale,
                    3,
                    False,
                    False,
                    query_offsets_cpu=(0, rows),
                    compile_only=True,
                    cache_prefill_kv=cache_prefill_kv,
                )
    if fusion.fusion_ops_catlass_qsmla_csa:
        from vllm_ascend.attention.glm54_qsmla_csa import _has_catlass_csa

        if not _has_catlass_csa():
            return fusion.fusion_ops_catlass_qsfa
        from vllm_ascend.ops.cutlass.qsmla_csa_updated.glm_attention import attention

        # TP=DCP=1 PCP uses causal, no-LSE CSA. Its resolver and attention
        # executables have dynamic extents; one row prepares their options.
        attention(
            torch.empty((1, 64, 576), dtype=torch.bfloat16, device=device),
            cache,
            cache,
            table,
            table,
            torch.empty((1, 2048), dtype=torch.int32, device=device),
            lengths,
            lengths,
            (0, 1),
            scale=scale,
            prefill=True,
            compile_only=True,
        )
    return fusion.fusion_ops_catlass_qsfa or fusion.fusion_ops_catlass_qsmla_csa


def _mla_prefill_rows(max_rows: int) -> tuple[int, ...]:
    # Rows 1 and 9 cover the two Cq reductions on 32 Cubes. Larger
    # representatives cover decode, generic prefill and both M256 schedules.
    return tuple(t for t in (1, 9, 17, 33, 65, 129, 512, 769) if t <= max_rows)


def _warmup_mla_prolog(impl, cache, max_rows: int, *, prepare_owner: bool = True) -> bool:
    weight_uk = getattr(impl, "W_UK_T", None)
    if weight_uk is None or tuple(weight_uk.shape) != (64, 192, 512):
        return False

    import torch

    from vllm_ascend.attention.glm54_mla_prolog import _load_kernel

    if (
        getattr(impl.vllm_config.model_config.hf_text_config, "model_type", None) != "glm_loop_text"
        or not impl.use_rope
        or impl.sfa_qsfa_tile_size != 128
        or impl.sfa_qsfa_k_nope_clip_alpha is not None
        or not hasattr(impl, "weight_dq_scale")
        or impl.weight_dq.dtype != torch.float8_e4m3fn
        or tuple(impl.weight_dq.shape) != (6144, 2048)
        or not cache.is_contiguous()
    ):
        return False
    run = _load_kernel()
    if run is None:
        return False
    device = cache.device
    # Reuse the live NZ weights and actual cache capacity. No launch, no
    # cache updates and no dummy forward or host/device synchronization.
    schedules = [(rows, torch.int32) for rows in _mla_prefill_rows(max_rows)]
    # Physical int64 slots need a separate launch for each short Cq reduction.
    if schedules:
        cores = torch.npu.get_device_properties(device).cube_core_num
        if cores in (28, 32):
            schedules.append((1, torch.int64))
        if cores == 32 and max_rows >= 9:
            schedules.append((9, torch.int64))
    for rows, index_dtype in schedules:
        trig = torch.empty((rows, 64), dtype=torch.bfloat16, device=device)
        run(
            torch.empty((rows, 6144), dtype=torch.float8_e4m3fn, device=device),
            impl.weight_dq,
            impl.weight_uq_qr,
            weight_uk,
            impl.weight_dkv_kr,
            impl.q_a_layernorm.weight.data,
            impl.kv_a_layernorm.weight.data,
            trig,
            trig,
            cache,
            torch.empty(rows, dtype=index_dtype, device=device),
            torch.empty((rows, 192), dtype=torch.float8_e8m0fnu, device=device),
            impl.weight_dq_scale.view(torch.float8_e8m0fnu),
            impl.weight_uq_qr_scale.view(torch.float8_e8m0fnu),
            impl.weight_dkv_kr_scale.view(torch.float8_e8m0fnu),
            impl.q_a_layernorm.variance_epsilon,
            impl.kv_a_layernorm.variance_epsilon,
            owner=impl if prepare_owner and not impl.rl_weight_update_enabled else None,
            compile_only=True,
        )
    logger.info(
        "CATLASS MLA Prolog prepared for local rows %s, cache=%s", _mla_prefill_rows(max_rows), tuple(cache.shape)
    )
    return True


def warmup_catlass_prefill(worker) -> None:
    runner = worker.model_runner
    config = getattr(runner, "ascend_config", None)
    fusion = getattr(config, "ascend_fusion_config", None)
    if not any(getattr(fusion, name, False) is True for name in _FUSION_PATHS):
        return

    # vLLM can disable registry warmup in eager mode. Keep CATLASS startup
    # preparation independent so eager PCP ranks warm the paths they use.
    from vllm_ascend.attention.glm54_sparse_decode import supports_glm54_sparse_decode

    parallel = worker.vllm_config.parallel_config
    transfer = worker.vllm_config.kv_transfer_config
    if not (
        supports_glm54_sparse_decode(worker.vllm_config, allow_pcp=True)
        and parallel.prefill_context_parallel_size > 1
        and transfer is not None
        and transfer.kv_role == "kv_producer"
        and worker.model_config.enforce_eager
    ):
        return

    import torch

    from vllm_ascend.attention.sfa_v1 import AscendSFAImpl

    layers = worker.vllm_config.compilation_config.static_forward_context
    seen = set()
    prolog_caches = set()
    warmed = 0
    start = perf_counter()
    for groups in runner.attn_groups:
        for group in groups:
            manager_table = runner.block_tables.input_block_tables[group.kv_cache_group_id]
            width = manager_table.shape[1]
            if group.kernel_block_table is not None:
                width = group.kernel_block_table.shape[-1]
            for name in group.layer_names:
                impl = getattr(layers[name], "impl", None)
                if not isinstance(impl, AscendSFAImpl) or not impl.uses_packed_sfa_main_cache:
                    continue
                cache = layers[name].kv_cache[0]
                if tuple(cache.shape[1:]) != (128, 1, 656) or cache.dtype != torch.float8_e4m3fn:
                    continue
                layout = (cache.device, tuple(cache.shape))
                if layout not in prolog_caches and _warmup_mla_prolog(impl, cache, runner.max_num_tokens):
                    prolog_caches.add(layout)
                indexer_cache = impl.indexer.k_cache.kv_cache if impl.runtime_has_indexer else None
                if (
                    not (fusion.fusion_ops_catlass_qsfa or fusion.fusion_ops_catlass_qsmla_csa)
                    and indexer_cache is None
                ):
                    continue
                signature = (
                    cache.device,
                    tuple(cache.shape),
                    width,
                    None if indexer_cache is None else tuple(indexer_cache[0].shape),
                )
                if signature in seen:
                    continue
                prepared = False
                if fusion.fusion_ops_catlass_qli and indexer_cache is not None:
                    try:
                        prepared = _warmup_qli(indexer_cache, width, worker.model_config.max_model_len)
                    except ImportError as exc:
                        logger.warning_once("CATLASS QLI warmup is unavailable (%s).", str(exc))
                if fusion.fusion_ops_catlass_qsfa or fusion.fusion_ops_catlass_qsmla_csa:
                    try:
                        attention_ready = _warmup_attention(cache, width, impl.scale, runner.max_num_tokens, fusion)
                        prepared = attention_ready or prepared
                    except ImportError as exc:
                        logger.warning_once("CATLASS attention warmup is unavailable (%s).", str(exc))
                if not prepared:
                    continue
                seen.add(signature)
                warmed += 1
                logger.info(
                    "CATLASS prefill prepared: layer=%s table_width=%d cache=%s", name, width, tuple(cache.shape)
                )
    if not warmed:
        return

    # EP spans DP workers. Reuse execute_dummy_batch's runner API on every
    # rank so idle peers prepare their small decode path, including MTP,
    # before requests arrive. The runner disables KV transfer for dummy runs.
    from vllm.config import set_current_vllm_config

    logger.info("CATLASS idle dummy warmup starting: tokens=%d", runner.decode_query_len)
    with set_current_vllm_config(worker.vllm_config):
        runner._dummy_run(runner.decode_query_len, uniform_decode=True, skip_gdn_state_update=True)
    torch.npu.synchronize()
    logger.info("CATLASS prefill warmup completed: %d cache layouts in %.3fs", warmed, perf_counter() - start)
