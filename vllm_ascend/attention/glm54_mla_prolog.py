# SPDX-License-Identifier: Apache-2.0
"""Route supported GLM-5.3 / GLM-5.4 SFA MXFP8 batches to the CATLASS MLA Prolog."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import torch
import torch_npu
from vllm.logger import logger

from vllm_ascend.attention.glm54_sparse_decode import _is_eager_npu, _is_npu
from vllm_ascend.device.device_config import is_950
from vllm_ascend.utils import ACL_FORMAT_FRACTAL_NZ

_KV_DIM = 512
_ROPE_DIM = 64
_PACKED_BYTES = 656
_MX_GROUP = 32
_SUPPORTED_MODEL_TYPES = ("glm_loop_text", "glm_moe_dsa")


@lru_cache(maxsize=1)
def _load_kernel():
    try:
        from vllm_ascend.ops.cutlass.mla_prolog import run
    except (ImportError, AttributeError):
        return None
    return run


@lru_cache(maxsize=1)
def _load_preparer():
    try:
        from vllm_ascend.ops.cutlass.mla_prolog import PreparedMlaPrologWeights
    except (ImportError, AttributeError):
        return None
    return PreparedMlaPrologWeights


def try_glm54_mla_prolog(
    config: Any,
    token_x: torch.Tensor,
    sin: torch.Tensor | None,
    cos: torch.Tensor | None,
    cache_index: torch.Tensor,
    cache: torch.Tensor,
    common: dict[str, Any],
    scales: dict[str, Any],
    *,
    enabled: bool | None = None,
    owner: Any = None,
):
    """Return Query and QueryNorm for eligible MXFP8 MLA calls, otherwise use CANN.

    Supports GLM-5.4 (``glm_loop_text``, H=7168, R=1536, D=128, N in {12, 96})
    and GLM-5.3 / DeepSeek-DSA (``glm_moe_dsa``, H=6144, R=2048, D=192, N in {8, 64})
    with packed 656-byte FP8 KV cache pages. When ``owner`` is provided and
    immutable weight bindings have been initialized during eager warmup, captured
    decode graphs are also supported.
    """
    model_type = getattr(config.model_config.hf_text_config, "model_type", None)
    if enabled is False:
        return None
    if enabled is None and model_type != "glm_loop_text":
        return None
    if enabled is True and model_type not in _SUPPORTED_MODEL_TYPES:
        return None
    if getattr(owner, "rl_weight_update_enabled", False):
        # Captured graphs retain converted weight scales; online RL updates use CANN.
        return None

    prepared = getattr(owner, "_catlass_mla_prolog_prepared", None) if owner is not None else None
    graph_ready = prepared is not None and _is_npu(token_x)
    if (
        not (_is_eager_npu(token_x) or graph_ready)
        or not is_950()
        or token_x.ndim != 2
        or token_x.dtype != torch.float8_e4m3fn
        or cache.ndim != 4
        or cache.shape[2:] != (1, _PACKED_BYTES)
        or cache.dtype != torch.float8_e4m3fn
        or not cache.is_contiguous()
        or cache.numel() // _PACKED_BYTES >= 2**31
    ):
        return None
    rows, hidden = token_x.shape
    gamma_q, gamma_kv = common["rmsnorm_gamma_cq"], common["rmsnorm_gamma_ckv"]
    weight_uk = common["weight_uk"]
    if weight_uk.ndim != 3 or weight_uk.dtype != torch.bfloat16 or not weight_uk.is_contiguous():
        return None
    heads, head_dim, kv_dim = weight_uk.shape
    rank = gamma_q.numel()
    valid_geometry = (
        (hidden, rank, head_dim) == (7168, 1536, 128)
        and heads in (12, 96)
        or ((hidden, rank, head_dim) == (6144, 2048, 192) and heads in (8, 64))
    )
    if kv_dim != _KV_DIM or rows < 1 or not valid_geometry:
        return None
    # H=6144 / D=192 / N=64 supports long_d192 prefill when fusion_ops_catlass_mla_prolog is enabled.
    long_d192_supported = enabled is True and (hidden, rank, head_dim, heads) == (6144, 2048, 192, 64)
    if not long_d192_supported and rows > 512:
        return None
    if (
        sin is None
        or cos is None
        or sin.shape != (rows, _ROPE_DIM)
        or cos.shape != sin.shape
        or sin.dtype != torch.bfloat16
        or cos.dtype != sin.dtype
        or gamma_q.shape != (rank,)
        or gamma_kv.shape != (_KV_DIM,)
        or gamma_q.dtype != torch.bfloat16
        or gamma_kv.dtype != gamma_q.dtype
        or cache_index.shape != (rows,)
        or cache_index.dtype not in (torch.int32, torch.int64)
    ):
        return None
    weight_shapes = ((hidden, rank), (hidden, _KV_DIM + _ROPE_DIM), (rank, heads * (head_dim + _ROPE_DIM)))
    weights = (common["weight_dq"], common["weight_dkv_kr"], common["weight_uq_qr"])
    weight_scales = (scales["dequant_scale_w_dq"], scales["dequant_scale_w_dkv_kr"], scales["dequant_scale_w_uq_qr"])
    scale_x = scales["dequant_scale_x"]
    if (
        scale_x is None
        or scale_x.shape != (rows, hidden // _MX_GROUP)
        or scale_x.dtype != torch.float8_e8m0fnu
        or any(
            weight.shape != (inputs, outputs)
            or weight.dtype != token_x.dtype
            or torch_npu.get_npu_format(weight) != ACL_FORMAT_FRACTAL_NZ
            or scale is None
            or scale.shape != (outputs, inputs // _MX_GROUP)
            or scale.dtype != scale_x.dtype
            for weight, scale, (inputs, outputs) in zip(weights, weight_scales, weight_shapes)
        )
        or any(
            tensor.device != token_x.device
            for tensor in (
                sin,
                cos,
                cache_index,
                cache,
                gamma_q,
                gamma_kv,
                weight_uk,
                scale_x,
                *weights,
                *weight_scales,
            )
        )
    ):
        return None
    run = _load_kernel()
    if run is None:
        return None
    eps_cq = common["rmsnorm_epsilon_cq"]
    eps_ckv = common["rmsnorm_epsilon_ckv"]
    qc_qr_scale = common.get("qc_qr_scale", 1.0)
    kc_scale = common.get("kc_scale", 1.0)
    extra_kwargs: dict[str, Any] = {}
    if owner is not None:
        prepare = _load_preparer()
        if prepare is not None and (
            prepared is None or not prepared.matches(eps_cq, eps_ckv, qc_qr_scale, kc_scale, 1)
        ):
            prepared = prepare(
                weights[0],
                weights[2],
                weight_uk,
                weights[1],
                gamma_q,
                gamma_kv,
                weight_scales[0],
                weight_scales[2],
                weight_scales[1],
                eps_cq,
                eps_ckv,
                qc_qr_scale=qc_qr_scale,
                kc_scale=kc_scale,
                weight_layout=1,
            )
            owner._catlass_mla_prolog_prepared = prepared
        if prepared is not None:
            extra_kwargs["prepared"] = prepared
    if qc_qr_scale != 1.0 or kc_scale != 1.0:
        extra_kwargs["qc_qr_scale"] = qc_qr_scale
        extra_kwargs["kc_scale"] = kc_scale

    q_nope, q_rope, q_norm, q_scale = run(
        token_x,
        weights[0],
        weights[2],
        weight_uk,
        weights[1],
        gamma_q,
        gamma_kv,
        sin,
        cos,
        cache,
        cache_index,
        scale_x,
        weight_scales[0],
        weight_scales[2],
        weight_scales[1],
        eps_cq,
        eps_ckv,
        **extra_kwargs,
    )
    logger.info_once(
        "CATLASS MLA Prolog (PR #41) executed (model_type=%s, tokens=%d, heads=%d, head_dim=%d)",
        model_type,
        rows,
        heads,
        head_dim,
    )
    query_norm_flag = common.get("query_norm_flag", True)
    return (
        q_nope,
        q_rope,
        q_norm if query_norm_flag else None,
        q_scale if query_norm_flag else None,
    )
