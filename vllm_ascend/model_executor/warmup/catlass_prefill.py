# SPDX-License-Identifier: Apache-2.0
"""Prepare live-prefill CATLASS executables before a worker becomes ready.

This opt-in path uses the bound cache shapes and the runtime launch planners
for compile-only prefill preparation, then executes the runner's existing
idle dummy path on every rank before the service becomes ready.
"""

from itertools import accumulate
from time import perf_counter

from vllm.logger import init_logger

logger = init_logger(__name__)


def warmup_catlass_prefill(worker) -> None:
    runner = worker.model_runner
    config = runner.ascend_config
    shapes = config.ascend_warmup_config.catlass_prefill_warmup_shapes
    if not shapes:
        return

    # These planners implement the GLM PCP producer path. Other attention
    # layouts must supply their own warmup registration rather than borrowing
    # a specialization with different numerical/metadata semantics.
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
        raise ValueError("CATLASS prefill warmup currently supports eager GLM PCP producers with TP=DCP=1")

    import torch
    from vllm_ascend.attention.sfa_v1 import AscendSFAImpl
    from vllm_ascend.ops.cutlass.qsfa.updated.qsfa_group_wide import _run_quant_mode2
    from vllm_ascend.ops.cutlass.qsmla_csa_updated.glm_attention import attention
    from vllm_ascend.ops.cutlass.quant_lightning_indexer_v2.quant_lightning_indexer_v2_single import (
        prepare_qli_v2_pcp_prefill,
        prepare_quant_lightning_indexer_v2_single,
    )

    fusion = config.ascend_fusion_config
    layers = worker.vllm_config.compilation_config.static_forward_context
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
                        q = torch.empty((rows, 32, 128), dtype=torch.float8_e4m3fn, device=device)
                        w = torch.empty((rows, 32), dtype=torch.float32, device=device)
                        sq = torch.empty((rows, 32, 2, 2), dtype=torch.float8_e8m0fnu, device=device)
                        prepare_quant_lightning_indexer_v2_single(
                            q,
                            key,
                            w,
                            sq,
                            key_scale,
                            cu_seqlens_q=starts,
                            seqused_k=kv_lengths,
                            block_table=table,
                            topk=2048,
                            quant_mode=3,
                            mask_mode=3,
                            fp32_qk=True,
                        )
                        # Compile the short-cache and long-cache specializations.
                        for bound in dict.fromkeys((max(lengths), width * 128)):
                            prepare_qli_v2_pcp_prefill(
                                q, key, w, sq, key_scale, table, starts, kv_lengths, (offsets, bound)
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
                    warmed += 1
                    logger.info(
                        "CATLASS prefill prepared: layer=%s query_lengths=%s table_width=%d cache=%s",
                        name,
                        lengths,
                        width,
                        tuple(cache.shape),
                    )
    if not warmed:
        raise ValueError("CATLASS prefill warmup found no compatible bound attention cache")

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
    logger.info(
        "CATLASS prefill warmup completed: %d shape/cache combinations in %.3fs", warmed, perf_counter() - start
    )
