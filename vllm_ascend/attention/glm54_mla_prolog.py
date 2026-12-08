# SPDX-License-Identifier: Apache-2.0
"""Route supported GLM-5.4 SFA batches to the CATLASS MLA Prolog."""

from functools import lru_cache

import torch
import torch_npu
from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import get_forward_context
from vllm.logger import logger

from vllm_ascend.device.device_config import is_950
from vllm_ascend.utils import ACL_FORMAT_FRACTAL_NZ

_KV_DIM = 512
_ROPE_DIM = 64
_PACKED_BYTES = 656
_MX_GROUP = 32


def _is_npu(tensor):
    return tensor.device.type == "npu"


def _is_eager_npu(tensor):
    return (
        _is_npu(tensor)
        and get_forward_context().cudagraph_runtime_mode == CUDAGraphMode.NONE
        and not torch.npu.is_current_stream_capturing()
    )


@lru_cache(maxsize=1)
def _load_kernel():
    try:
        from vllm_ascend.ops.cutlass.mla_prolog import PreparedMlaPrologWeights, run
    except (ImportError, AttributeError):
        return None
    return run, PreparedMlaPrologWeights


def try_glm54_mla_prolog(config, token_x, sin, cos, cache_index, cache, common, scales, *, enabled=False, owner=None):
    """Return Query and QueryNorm for supported GLM MLA calls.

    The explicit fusion option also enables GLM-5.3, larger PCP prefill
    batches and graph capture after eager initialization of fixed weights.
    """
    model_type = getattr(config.model_config.hf_text_config, "model_type", None)
    if getattr(owner, "rl_weight_update_enabled", False):
        # Captured graphs retain the converted scales; online updates need CANN.
        return None
    prepared = getattr(owner, "_catlass_mla_prolog_prepared", None)
    graph_ready = enabled and prepared is not None and _is_npu(token_x)
    if (
        not (_is_eager_npu(token_x) or graph_ready)
        or not (model_type == "glm_loop_text" or enabled and model_type == "glm_moe_dsa")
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
    if kv_dim != _KV_DIM or not 1 <= rows <= (2048 if enabled else 512) or not valid_geometry:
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
        scale_x.shape != (rows, hidden // _MX_GROUP)
        or scale_x.dtype != torch.float8_e8m0fnu
        or any(
            weight.shape != (inputs, outputs)
            or weight.dtype != token_x.dtype
            or torch_npu.get_npu_format(weight) != ACL_FORMAT_FRACTAL_NZ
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
    backend = _load_kernel()
    if backend is None:
        return None
    run, prepare = backend
    if owner is not None and prepared is None:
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
            common["rmsnorm_epsilon_cq"],
            common["rmsnorm_epsilon_ckv"],
        )
        owner._catlass_mla_prolog_prepared = prepared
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
        common["rmsnorm_epsilon_cq"],
        common["rmsnorm_epsilon_ckv"],
        prepared=prepared,
    )
    logger.info_once("CATLASS MLA Prolog executed for GLM (tokens=%d, heads=%d)", rows, heads)
    return q_nope, q_rope, q_norm, q_scale
