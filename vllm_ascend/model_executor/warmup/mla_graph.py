# SPDX-License-Identifier: Apache-2.0
"""Prepare MLA independently of the indexer and sparse attention feature flags."""

from collections import Counter

import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.logger import logger

from vllm_ascend.attention.glm54_mla_graph import (
    PREFILL_ROWS,
    MlaBinding,
    MlaSession,
    PrefillSegment,
    PrefillWorkspace,
    binding_key,
    retire_mla_session,
)
from vllm_ascend.attention.glm54_mla_prolog import _load_kernel, checked_mla_call
from vllm_ascend.attention.glm54_sparse_decode import _is_npu
from vllm_ascend.device.device_config import is_950

_KERNEL_ID = "catlass_dsl/attention/mla_prolog_opt/Ascend950"


def _probe(rank):
    try:
        import flashinfer
        from flashinfer.npu import GraphCapability, graph_requirements

        run = _load_kernel()
        capability, updates = graph_requirements(_KERNEL_ID)
        logger.info(
            "FlashInfer MLA rank=%s package=%s kernel=%s capability=%s updates=%s",
            rank,
            flashinfer.__file__,
            _KERNEL_ID,
            capability,
            updates,
        )
        if capability == GraphCapability.CAPTURE_SAFE and not updates:
            return run
    except (ImportError, AttributeError, KeyError, RuntimeError, ValueError) as error:
        logger.warning("FlashInfer MLA graph unavailable on rank %s: %s", rank, error)
    return None


def _buckets(config, runner):
    parallel = config.parallel_config
    role = getattr(config.kv_transfer_config, "kv_role", None)
    model = config.model_config
    if (
        model.hf_text_config.model_type != "glm_loop_text"
        or parallel.tensor_parallel_size != 1
        or parallel.decode_context_parallel_size != 1
        or runner.max_num_tokens <= 0
        or getattr(model, "enable_sleep_mode", False)
        or not is_950()
    ):
        return frozenset()
    if role == "kv_producer" and parallel.prefill_context_parallel_size == 8 and model.enforce_eager:
        if runner.max_num_tokens >= PREFILL_ROWS:
            return frozenset((PREFILL_ROWS,))
    if (
        role == "kv_consumer"
        and parallel.prefill_context_parallel_size == 1
        and not model.enforce_eager
        and config.compilation_config.cudagraph_mode in (CUDAGraphMode.FULL_DECODE_ONLY, CUDAGraphMode.FULL)
    ):
        # V2 rounds buckets to match the speculative span.
        manager = getattr(runner, "cudagraph_manager", None)
        sizes = getattr(manager, "capture_sizes", None) or config.compilation_config.cudagraph_capture_sizes
        return frozenset(n for n in sizes or () if 0 < n <= runner.max_num_tokens)
    return frozenset()


def _main_cache(layer, impl, prefill):
    if getattr(impl, "hisparse_cache", None) is not None:
        from vllm_ascend.hisparse.c8 import prolog_cache_view

        handle = impl.hisparse_cache
        if prefill or handle.view is None or getattr(handle, "prolog_slots", None) is None:
            return None
        return prolog_cache_view(handle).unsqueeze(2)
    caches = layer.kv_cache
    return caches[0] if isinstance(caches, (tuple, list)) and caches else None


def _prepare_layer(impl, cache, run, session, compiled, workspace):
    """Compile a nonempty example once per executable, bind each real layer separately."""
    if (
        cache is None
        or not _is_npu(cache)
        or cache.shape[1:] != (128, 1, 656)
        or not cache.numel()
        or not cache.is_contiguous()
        or tuple(impl.W_UK_T.shape) != (64, 192, 512)
        or impl.weight_dq.shape != (6144, 2048)
    ):
        return None
    device = cache.device
    common = dict(
        weight_dq=impl.weight_dq,
        weight_uq_qr=impl.weight_uq_qr,
        weight_uk=impl.W_UK_T,
        weight_dkv_kr=impl.weight_dkv_kr,
        rmsnorm_gamma_cq=impl.q_a_layernorm.weight.data,
        rmsnorm_gamma_ckv=impl.kv_a_layernorm.weight.data,
        rmsnorm_epsilon_cq=impl.q_a_layernorm.variance_epsilon,
        rmsnorm_epsilon_ckv=impl.kv_a_layernorm.variance_epsilon,
    )
    scales = dict(
        dequant_scale_x=torch.empty((1, 192), device=device, dtype=torch.float8_e8m0fnu),
        dequant_scale_w_dq=impl.weight_dq_scale.view(torch.float8_e8m0fnu),
        dequant_scale_w_uq_qr=impl.weight_uq_qr_scale.view(torch.float8_e8m0fnu),
        dequant_scale_w_dkv_kr=impl.weight_dkv_kr_scale.view(torch.float8_e8m0fnu),
    )
    token = torch.empty((1, 6144), device=device, dtype=torch.float8_e4m3fn)
    trig = torch.empty((1, 64), device=device, dtype=torch.bfloat16)
    slots = torch.empty(1, device=device, dtype=torch.int32)
    call = checked_mla_call(impl.vllm_config, token, trig, trig, slots, cache, common, scales, owner=impl)
    if call is None:
        return None
    args, layout = call
    # All eligible layers have identical D192 geometry, NZ weights, and BF16
    # UK, gamma, sin and cos. Device fixes the Cube count for this warmup.
    jit_key = (device, layout)
    if jit_key not in compiled:
        run(*args, weight_layout=1, query_layout=layout, backend="catlass_dsl", compile_only=True)
        compiled.add(jit_key)
    binding = MlaBinding(session, binding_key(cache, common, scales, layout), layout, run)
    if workspace is not None:
        binding.segment = PrefillSegment(workspace, run, args, layout)
    return binding


@torch.inference_mode()
def warmup_mla_graph(worker):
    retire_mla_session(worker)
    runner = worker.model_runner
    fusion = getattr(getattr(runner, "ascend_config", None), "ascend_fusion_config", None)
    if getattr(fusion, "fusion_ops_catlass_mla_graph", False) is not True:
        return None
    config = worker.vllm_config
    buckets = _buckets(config, runner)
    rank = worker.rank
    if not buckets or torch.npu.is_current_stream_capturing():
        logger.info("FlashInfer MLA rank=%s skipped unsupported graph configuration", rank)
        return None
    run = _probe(rank)
    if run is None:
        logger.warning("FlashInfer MLA rank=%s needs CAPTURE_SAFE with no updates, keeping native graphs", rank)
        return None

    from vllm_ascend.attention.sfa_v1 import AscendSFAImpl, AscendW8A8MXFP8DynamicLinearMethod, PreprocessType

    prefill = config.kv_transfer_config.kv_role == "kv_producer"
    session = MlaSession(rank, buckets)
    compiled = set()
    skipped = Counter()
    layouts = Counter()
    workspace = None
    before = torch.npu.memory_allocated()
    for name, layer in config.compilation_config.static_forward_context.items():
        impl = getattr(layer, "impl", None)
        if not isinstance(impl, AscendSFAImpl):
            continue
        if (
            impl.vllm_config.model_config.hf_text_config.model_type != "glm_loop_text"
            or getattr(impl, "_is_mtp_layer", False)
            or getattr(impl, "kv_sharing_target_layer_name", None) is not None
            or impl.preprocess_type != PreprocessType.PROLOG_V3
            or impl._quant_type is not AscendW8A8MXFP8DynamicLinearMethod
            or not impl.enable_sparse_sfa_c8
            or not impl.use_rope
            or impl.sfa_qsfa_tile_size != 128
            or impl.sfa_qsfa_k_nope_clip_alpha is not None
            or impl.rl_weight_update_enabled
            or impl.layerwise_kv_cache_hook is not None
            or (type(impl) is not AscendSFAImpl and getattr(impl, "hisparse_cache", None) is None)
        ):
            skipped["unsupported preprocessing or offload"] += 1
            continue
        cache = _main_cache(layer, impl, prefill)
        if cache is None:
            skipped["no matching KV storage"] += 1
            continue
        if prefill and workspace is None and _is_npu(cache):
            workspace = PrefillWorkspace(cache.device)
        binding = _prepare_layer(impl, cache, run, session, compiled, workspace)
        if binding is None:
            skipped["unsupported tensor layout"] += 1
            continue
        impl._flashinfer_mla_graph = binding
        session.layers.append(impl)
        layouts[binding.layout] += 1
        logger.debug("FlashInfer MLA prepared rank=%s layer=%s layout=%s", rank, name, binding.layout)
    logger.info(
        "FlashInfer MLA rank=%s role=%s ready=%d layouts=%s skipped=%s buckets=%s allocated_delta=%d",
        rank,
        config.kv_transfer_config.kv_role,
        len(session.layers),
        dict(layouts),
        dict(skipped),
        sorted(buckets),
        torch.npu.memory_allocated() - before,
    )
    if session.layers:
        worker._flashinfer_mla_session = session
    return None if prefill else session
