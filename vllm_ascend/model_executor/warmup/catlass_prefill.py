# SPDX-License-Identifier: Apache-2.0
"""Prepare live-prefill CATLASS executables and the idle DP path before readiness."""

from itertools import accumulate
from time import perf_counter

from vllm.logger import init_logger

logger = init_logger(__name__)


def warmup_catlass_prefill(worker) -> None:
    runner = worker.model_runner
    config = runner.ascend_config
    shapes = config.ascend_warmup_config.catlass_prefill_warmup_shapes
    fusion = config.ascend_fusion_config
    if not shapes and not (
        fusion.fusion_ops_catlass_qli or fusion.fusion_ops_catlass_qsfa or fusion.fusion_ops_catlass_qsmla_csa
    ):
        return

    parallel = worker.vllm_config.parallel_config
    transfer = worker.vllm_config.kv_transfer_config
    # These planners implement the GLM PCP producer path. Other attention
    # layouts must supply their own warmup registration rather than borrowing
    # a specialization with different numerical/metadata semantics.
    from vllm_ascend.attention.glm54_sparse_decode import supports_glm54_sparse_decode

    if not (
        parallel.prefill_context_parallel_size > 1
        and transfer is not None
        and transfer.kv_role == "kv_producer"
        and worker.model_config.enforce_eager
        and supports_glm54_sparse_decode(worker.vllm_config, allow_pcp=True)
    ):
        if shapes:
            raise ValueError("CATLASS prefill warmup currently supports eager GLM PCP producers with TP=DCP=1")
        return

    import torch
    from vllm_ascend.attention.sfa_v1 import AscendSFAImpl
    from vllm_ascend.ops.cutlass.qsfa.updated.qsfa_group_wide import _run_quant_mode2, precompile_glm54_qsfa
    from vllm_ascend.ops.cutlass.qsmla_csa_updated.glm_attention import attention
    from vllm_ascend.ops.cutlass.quant_lightning_indexer_v2.quant_lightning_indexer_v2_single import (
        precompile_qli_v2_pcp_prefill,
        prepare_quant_lightning_indexer_v2_single,
    )

    layers = worker.vllm_config.compilation_config.static_forward_context
    max_rows = runner.max_num_tokens
    pcp_manager = getattr(runner, "pcp_manager", None)
    max_spans = pcp_manager.max_num_local_reqs if pcp_manager is not None else 2 * runner.max_num_reqs
    seen = set()
    warmed = 0
    start = perf_counter()
    for groups in runner.attn_groups:
        for group in groups:
            manager_table = runner.block_tables.input_block_tables[group.kv_cache_group_id]
            width = manager_table.shape[1]
            if group.kernel_block_table is not None:
                width = group.kernel_block_table.shape[-1]
            for name in group.layer_names:
                layer = layers[name]
                impl = getattr(layer, "impl", None)
                if not isinstance(impl, AscendSFAImpl) or not impl.uses_packed_sfa_main_cache:
                    continue
                cache = layer.kv_cache[0]
                if tuple(cache.shape[1:]) != (128, 1, 656) or cache.dtype != torch.float8_e4m3fn:
                    raise ValueError(f"Unsupported CATLASS warmup cache at {name}: {cache.shape}, {cache.dtype}")
                indexer_cache = impl.indexer.k_cache.kv_cache if impl.runtime_has_indexer else None
                signature = (
                    tuple(cache.shape),
                    width,
                    None if indexer_cache is None else tuple(indexer_cache[0].shape),
                )
                if signature in seen:
                    continue
                seen.add(signature)
                if fusion.fusion_ops_catlass_qli and indexer_cache is not None:
                    key, key_scale = indexer_cache
                    capacity = min(width * key.shape[1], worker.model_config.max_model_len)
                    count = precompile_qli_v2_pcp_prefill(key, key_scale, capacity)
                    logger.info("CATLASS qli_v2_prefill_main prepared: %d new specializations", count)
                if fusion.fusion_ops_catlass_qsfa:
                    count = precompile_glm54_qsfa(cache, width, max_rows, max_spans, impl.scale)
                    logger.info("CATLASS QSFA prefill prepared: %d launch variants", count)
                if fusion.fusion_ops_catlass_qsmla_csa:
                    # DCP=1 PCP uses causal CSA without LSE or explicit positions.
                    # The single-row descriptors instantiate its dynamic resolver and attention.
                    device = cache.device
                    query = torch.empty((1, 64, 576), dtype=torch.bfloat16, device=device)
                    table = torch.empty((1, width), dtype=torch.int32, device=device)
                    indices = torch.empty((1, 2048), dtype=torch.int32, device=device)
                    lengths = torch.empty((1,), dtype=torch.int32, device=device)
                    attention(
                        query,
                        cache,
                        cache,
                        table,
                        table,
                        indices,
                        lengths,
                        lengths,
                        (0, 1),
                        scale=impl.scale,
                        compile_only=True,
                    )
                warmed += 1
                # Preserve optional prewarming of shape-specialized legacy paths.
                for lengths in shapes:
                    rows = sum(lengths)
                    if rows > runner.max_num_tokens:
                        raise ValueError("CATLASS warmup shape exceeds the runner token buffer")
                    offsets = (0, *accumulate(lengths))
                    device = cache.device
                    query = torch.empty((rows, 64, 576), dtype=torch.bfloat16, device=device)
                    indices = torch.empty((rows, 2048), dtype=torch.int32, device=device)
                    table = torch.empty((len(lengths), width), dtype=torch.int32, device=device)
                    starts = torch.empty((len(lengths) + 1,), dtype=torch.int32, device=device)
                    kv_lengths = torch.empty((len(lengths),), dtype=torch.int32, device=device)
                    if fusion.fusion_ops_catlass_qli and indexer_cache is not None:
                        key, key_scale = indexer_cache
                        prepare_quant_lightning_indexer_v2_single(
                            torch.empty((rows, 32, 128), dtype=torch.float8_e4m3fn, device=device),
                            key,
                            torch.empty((rows, 32), dtype=torch.float32, device=device),
                            torch.empty((rows, 32, 2, 2), dtype=torch.float8_e8m0fnu, device=device),
                            key_scale,
                            cu_seqlens_q=starts,
                            seqused_k=kv_lengths,
                            block_table=table,
                            topk=2048,
                            quant_mode=3,
                            mask_mode=3,
                            fp32_qk=True,
                        )
                    if fusion.fusion_ops_catlass_qsfa:
                        _run_quant_mode2(
                            query,
                            cache,
                            indices,
                            table,
                            starts,
                            None,
                            kv_lengths,
                            None,
                            None,
                            impl.scale,
                            3,
                            False,
                            False,
                            query_offsets_cpu=offsets,
                            compile_only=True,
                        )
                    if fusion.fusion_ops_catlass_qsmla_csa:
                        attention(
                            query,
                            cache,
                            cache,
                            table,
                            table,
                            indices,
                            kv_lengths,
                            kv_lengths,
                            offsets,
                            scale=impl.scale,
                            compile_only=True,
                        )
                    logger.info(
                        "CATLASS prefill prepared: layer=%s query_lengths=%s table_width=%d cache=%s",
                        name,
                        lengths,
                        width,
                        tuple(cache.shape),
                    )
    if not warmed:
        if shapes:
            raise ValueError("CATLASS prefill warmup found no compatible bound attention cache")
        return

    # EP spans the DP workers. A DP rank without a request executes this small
    # decode-shaped path while its peers prefill. Its CATLASS specializations
    # (including MLA Prolog) differ from the prefill shapes above; compiling
    # them on demand makes peers wait inside their first MoE collective.
    # Reuse the same runner API as execute_dummy_batch: it disables the KV
    # connector and builds dummy attention metadata, including MTP execution.
    from vllm.config import set_current_vllm_config

    logger.info("CATLASS idle dummy warmup starting: tokens=%d", runner.decode_query_len)
    with set_current_vllm_config(worker.vllm_config):
        runner._dummy_run(runner.decode_query_len, uniform_decode=True, skip_gdn_state_update=True)
    torch.npu.synchronize()
    logger.info("CATLASS prefill warmup completed: %d cache configurations in %.3fs", warmed, perf_counter() - start)
