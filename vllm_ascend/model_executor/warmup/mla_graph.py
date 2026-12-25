# SPDX-License-Identifier: Apache-2.0
"""Prepare Main, Window and MTP MLA for the existing GLM decode graphs."""

from collections import Counter

import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.logger import logger

from vllm_ascend.attention.glm54_mla_graph import (
    MlaBinding,
    MlaSession,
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
    if getattr(config.kv_transfer_config, "kv_role", None) != "kv_consumer":
        return frozenset()
    parallel = config.parallel_config
    model = config.model_config
    if (
        model.enforce_eager
        or getattr(model.hf_text_config, "model_type", None) != "glm_loop_text"
        or parallel.tensor_parallel_size != 1
        or parallel.prefill_context_parallel_size != 1
        or parallel.decode_context_parallel_size != 1
        or getattr(model, "enable_sleep_mode", False)
        or config.compilation_config.cudagraph_mode not in (CUDAGraphMode.FULL_DECODE_ONLY, CUDAGraphMode.FULL)
        or runner.max_num_tokens <= 0
        or not is_950()
    ):
        return frozenset()
    # V2 rounds buckets to match the speculative span.
    manager = getattr(runner, "cudagraph_manager", None)
    sizes = getattr(manager, "capture_sizes", None) or config.compilation_config.cudagraph_capture_sizes
    return frozenset(n for n in sizes or () if 0 < n <= runner.max_num_tokens)


def _draft_buckets(runner):
    # The first draft consumes a verifier span. The remaining steps consume
    # one row per request and have their own rounded capture sizes.
    speculator = getattr(runner, "speculator", None)
    return frozenset(
        rows
        for name in ("prefill_cudagraph_manager", "decode_cudagraph_manager")
        for rows in getattr(getattr(speculator, name, None), "capture_sizes", ()) or ()
        if 0 < rows <= runner.max_num_tokens
    )


def _layer_cache(layer, impl, *, draft=False):
    if getattr(impl, "hisparse_cache", None) is not None:
        from vllm_ascend.hisparse.c8 import prolog_cache_view

        handle = impl.hisparse_cache
        if draft:
            # bind_hisparse_prolog_slots deliberately skips draft handles.
            # Core's write_target returns this logical view and per-step slots.
            if handle.view is None or not handle.draft_layer:
                return None
            return handle.view.cache.unsqueeze(2)
        if handle.view is None or getattr(handle, "prolog_slots", None) is None:
            return None
        return prolog_cache_view(handle).unsqueeze(2)
    caches = layer.kv_cache
    return caches[0] if isinstance(caches, (tuple, list)) and caches else None


def _prepare_layer(impl, cache, run, session, compiled, role="main"):
    """Compile a nonempty example once per executable, bind each real layer separately."""
    weight_uk = impl.kv_reuse_prolog_weight_uk if role == "window" else impl.W_UK_T
    if (
        cache is None
        or not _is_npu(cache)
        or cache.shape[1:] != (128, 1, 656)
        or not cache.numel()
        # checked_mla_call validates the draft slab and translates its slots.
        or (role != "mtp" and not cache.is_contiguous())
        or weight_uk is None
        or tuple(weight_uk.shape) != (64, 192, 512)
        or impl.weight_dq.shape != (6144, 2048)
    ):
        return None
    device = cache.device
    common = dict(
        weight_dq=impl.weight_dq,
        weight_uq_qr=impl.weight_uq_qr,
        weight_uk=weight_uk,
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
    slots = torch.full((1,), -1, device=device, dtype=torch.int32)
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
    # Keep the original logical cache key, including the interleaved draft stride.
    return MlaBinding(session, binding_key(cache, common, scales, layout), layout, run, role)


@torch.inference_mode()
def warmup_mla_graph(worker):
    retire_mla_session(worker)
    runner = worker.model_runner
    config = worker.vllm_config
    buckets = _buckets(config, runner)
    if not buckets or torch.npu.is_current_stream_capturing():
        return None
    rank = worker.rank
    # Enforce complete capture for GLM-5.4 MXFP8 HiSparse decode. Other
    # execution modes and cache formats retain their optional graph route.
    required = (
        getattr(config.model_config, "quantization", None) == "mxfp8"
        and getattr(getattr(config, "attention_config", None), "hisparse_config", None) is not None
        and getattr(getattr(config, "cache_config", None), "cache_dtype", None) == "fp8"
        and not any(
            getattr(getattr(layer, "impl", None), "rl_weight_update_enabled", False)
            for layer in config.compilation_config.static_forward_context.values()
        )
    )
    run = _probe(rank)
    if run is None:
        if required:
            raise RuntimeError("GLM-5.4 MXFP8 HiSparse decode requires capture-safe FlashInfer CATLASS MLA Prolog")
        logger.warning("FlashInfer MLA rank=%s needs CAPTURE_SAFE with no updates, keeping native graphs", rank)
        return None

    from vllm_ascend.attention.sfa_v1 import AscendSFAImpl, AscendW8A8MXFP8DynamicLinearMethod, PreprocessType
    from vllm_ascend.models.glm54.loop import LoopAttentionImpl, packed_window_cache

    session = MlaSession(rank, buckets, draft_buckets=_draft_buckets(runner), require_catlass=required)
    compiled = set()
    skipped = Counter()
    layouts = Counter()
    roles = Counter()
    before = torch.npu.memory_allocated()
    for name, layer in config.compilation_config.static_forward_context.items():
        impl = getattr(layer, "impl", None)
        if not isinstance(impl, (AscendSFAImpl, LoopAttentionImpl)):
            continue
        model_type = impl.vllm_config.model_config.hf_text_config.model_type
        if isinstance(impl, LoopAttentionImpl):
            if model_type != "glm_loop_text" or getattr(impl, "hisparse_cache", None) is None:
                continue
            role = "window"
        elif model_type == "glm_loop_mtp" and session.draft_buckets:
            role = "mtp"
        elif model_type == "glm_loop_text" and not getattr(impl, "_is_mtp_layer", False):
            role = "main"
        else:
            continue
        if (
            getattr(impl, "kv_sharing_target_layer_name", None) is not None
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
        if role == "window":
            cache = packed_window_cache(layer.kv_cache).unsqueeze(2)
        else:
            cache = _layer_cache(layer, impl, draft=role == "mtp")
        if cache is None:
            skipped["no matching KV storage"] += 1
            continue
        binding = _prepare_layer(impl, cache, run, session, compiled, role)
        if binding is None:
            skipped["unsupported tensor layout"] += 1
            continue
        impl._flashinfer_mla_graph = binding
        session.layers.append(impl)
        roles[role] += 1
        layouts[binding.layout] += 1
        logger.debug("FlashInfer MLA prepared rank=%s layer=%s layout=%s", rank, name, binding.layout)
    logger.info(
        "FlashInfer MLA rank=%s prepared roles=%s draft_buckets=%s required=%s",
        rank,
        dict(roles),
        sorted(session.draft_buckets),
        required,
    )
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
    if not session.layers:
        if required:
            raise RuntimeError(f"No GLM-5.4 decode MLA graph bindings prepared on rank {rank}: {dict(skipped)}")
        return None
    worker._flashinfer_mla_session = session
    return session
