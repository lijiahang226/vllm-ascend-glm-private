# SPDX-License-Identifier: Apache-2.0
"""Route supported GLM-5.4 SFA batches to the CATLASS MLA Prolog."""

from functools import lru_cache

import torch
import torch_npu
from vllm.logger import logger

from vllm_ascend.attention.glm54_mla_graph import full_graph_requested, matches_graph
from vllm_ascend.attention.glm54_sparse_decode import _is_eager_npu, _is_npu
from vllm_ascend.device.device_config import is_950
from vllm_ascend.hisparse.c8 import c8_storage_view
from vllm_ascend.utils import ACL_FORMAT_FRACTAL_NZ

_KV_DIM = 512
_ROPE_DIM = 64
_PACKED_BYTES = 656
_MX_GROUP = 32


def glm54_query_layout(owner, heads: int) -> int:
    """HiSparse gather requires two contiguous tensors. TP8 also needs head padding."""
    return 1 if heads == 64 and getattr(owner, "hisparse_cache", None) is None else 0


@lru_cache(maxsize=1)
def _load_kernel():
    try:
        from flashinfer.attention.mla_prolog_opt import mla_prolog_opt
    except (ImportError, AttributeError):
        return None
    return mla_prolog_opt


def try_glm54_mla_prolog(
    config, token_x, sin, cos, cache_index, cache, common, scales, *, owner=None, allow_graph=True
):
    """Admit Eager calls independently of the opt-in, precompiled FULL route."""
    full = full_graph_requested(owner)
    if full:
        if not allow_graph or not _is_npu(token_x) or not matches_graph(owner, config, token_x, cache, common, scales):
            return None
    elif not _is_eager_npu(token_x):
        return None
    call = checked_mla_call(config, token_x, sin, cos, cache_index, cache, common, scales, owner=owner)
    if call is None:
        return None
    run = _load_kernel()
    if run is None:
        return None
    args, layout = call
    result = launch_mla(run, args, layout)
    if full:
        owner._flashinfer_mla_graph.record(owner, token_x.shape[0], torch.npu.is_current_stream_capturing())
    else:
        logger.info_once(
            "FlashInfer CATLASS public mla_prolog_opt executed for GLM-5.4 (tokens=%d, heads=%d, query_layout=%d)",
            token_x.shape[0],
            common["weight_uk"].shape[0],
            layout,
        )
    return result


def checked_mla_call(config, token_x, sin, cos, cache_index, cache, common, scales, *, owner):
    """Validate the same public arguments for precompilation and forward."""
    model_type = getattr(config.model_config.hf_text_config, "model_type", None)
    is_mtp = model_type == "glm_loop_mtp"
    decode_mtp = False
    if is_mtp:
        transfer = config.kv_transfer_config
        parallel = config.parallel_config
        if transfer is None or parallel.tensor_parallel_size != 1 or parallel.decode_context_parallel_size != 1:
            return None
        pcp = parallel.prefill_context_parallel_size
        decode_mtp = transfer.kv_role == "kv_consumer" and pcp == 1
        if not decode_mtp and not (transfer.kv_role == "kv_producer" and pcp > 1):
            return None
    elif model_type != "glm_loop_text":
        return None

    if (
        not is_950()
        or token_x.ndim != 2
        or token_x.dtype != torch.float8_e4m3fn
        or cache.ndim != 4
        or cache.shape[2:] != (1, _PACKED_BYTES)
        or cache.dtype != torch.float8_e4m3fn
        or (not decode_mtp and not cache.is_contiguous())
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
    # The full D192 geometry also covers local PCP rows in large prefill chunks.
    full_d192 = (hidden, rank, head_dim, heads) == (6144, 2048, 192, 64)
    if not full_d192 and (is_mtp or rows > 512):
        return None
    if kv_dim != _KV_DIM or rows < 1 or not valid_geometry:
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
    if decode_mtp and not cache.is_contiguous():
        try:
            cache, block, stride, capacity = c8_storage_view(cache.squeeze(2))
        except ValueError:
            return None
        # Translate the interleaved slab into an ordinary PA view before
        # invoking the public API. Invalid slots must never wrap to a live row.
        valid = (cache_index >= 0) & (cache_index < capacity)
        physical = cache_index.div(block, rounding_mode="floor") * stride + cache_index.remainder(block)
        cache_index = torch.where(valid, physical, -1)
        cache = cache.view(-1, 1, 1, _PACKED_BYTES)
    query_layout = glm54_query_layout(owner, heads)
    args = (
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
        sin.new_empty((0,)),
        cache_index,
        scale_x,
        weight_scales[0],
        weight_scales[2],
        weight_scales[1],
        common["rmsnorm_epsilon_cq"],
        common["rmsnorm_epsilon_ckv"],
    )
    return args, query_layout


def launch_mla(run, args, query_layout):
    query, q_rope, _, _, _, q_norm, q_scale = run(
        *args,
        backend="catlass_dsl",
        weight_layout=1,
        query_layout=query_layout,
    )
    # SFA and its fallback paths keep their split input contract. Both views
    # stay on the packed allocation, including when live rows are sliced.
    if query_layout == 1:
        query, q_rope = query.split((_KV_DIM, _ROPE_DIM), dim=-1)
    return query, q_rope, q_norm, q_scale
