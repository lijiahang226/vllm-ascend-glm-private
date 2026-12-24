# SPDX-License-Identifier: Apache-2.0
"""Serve FlashInfer MLA Prolog Opt with the GLM NZ weights and live slot mapping."""

from __future__ import annotations

from functools import lru_cache
from threading import Lock

import catlass.tla as tla
import torch
import torch_npu
from catlass.tla.runtime import from_dlpack

from vllm_ascend.ops.cutlass.compiler import compile_with_cache_lock
from vllm_ascend.ops.cutlass.mla_prolog_opt.kernels import (
    _CACHE,
    _D192,
    _DCP,
    _GENERIC,
    _KR,
    _KV,
    _LTP,
    mla_prolog_kernel,
)

_COMPILED = {}
_COMPILE_LOCK = Lock()


def _static(buf, element_type=None, layout_tag=tla.arch.RowMajor, origin_shape=None):
    """Bind a dense tensor before selecting any dynamic dimensions."""
    kwargs = {"layout_tag": layout_tag}
    if element_type is not None:
        kwargs["element_type"] = element_type
    if origin_shape is not None:
        kwargs["origin_shape"] = origin_shape
    return from_dlpack(buf if buf.is_contiguous() else buf.contiguous(), **kwargs)


def _static_fp8(buf):
    buf = buf.contiguous()
    return _static(buf.view(torch.uint8), tla.Float8E4M3FN, origin_shape=tuple(buf.shape))


def _weight_binding(weight, k, n):
    raw = weight.view(torch.uint8)
    if weight.ndim == 2:
        if torch_npu.get_npu_format(weight) != 29 or tuple(weight.shape) != (k, n):
            raise ValueError("NZ weight must be format 29 with logical shape (K, N)")
        raw = torch.utils.dlpack.from_dlpack(torch.utils.dlpack.to_dlpack(raw))
        if raw.data_ptr() != weight.data_ptr():
            raise RuntimeError("NZ weight requires a zero-copy DLPack view")
    elif tuple(weight.shape) != (n // 32, k // 16, 16, 32) or not weight.is_contiguous():
        raise ValueError("packed NZ weight must be contiguous with shape (N/32, K/16, 16, 32)")
    # Pass dense NZ storage and reconstruct its zN layout inside the kernel.
    packed = raw.as_strided((n // 32, k * 32), (k * 32, 1))
    return from_dlpack(packed, layout_tag=tla.arch.RowMajor, element_type=tla.Float8E4M3FN)


def _prepare_scale_a(scale):
    # Even-group padding stays on the device. A CPU round trip dominated run().
    bits = scale.detach().view(torch.uint8)
    if bits.shape[1] % 2:
        bits = torch.nn.functional.pad(bits, (0, 1), value=127)
    return bits.contiguous()


def _prepare_scale_b(scale_nk):
    bits = scale_nk.detach().view(torch.uint8).transpose(0, 1).contiguous()
    if bits.shape[0] % 2:
        bits = torch.nn.functional.pad(bits, (0, 0, 0, 1), value=127)
    groups, cols = int(bits.shape[0]), int(bits.shape[1])
    return bits.view(groups // 2, 2, cols).permute(0, 2, 1).contiguous().reshape(groups, cols)


def _bind_scale_inplace(scale):
    """Bind an E8M0 tensor in place. Scale A is not pair-interleaved."""
    bits = scale.view(torch.uint8)
    return _static(bits, tla.Float8E8M0, origin_shape=tuple(int(v) for v in scale.shape))


@lru_cache(maxsize=32)
def _scalars(device, stream, eps_cq, eps_ckv, low_rank):
    # A stream only reuses parameters that it initialized itself.
    return torch.tensor([eps_cq, eps_ckv, 1.0, 1.0, 1.0 / low_rank, 1.0 / _KV], dtype=torch.float32, device=device)


class _PreparedInputs:
    """Per-layer scale conversion and scalars, initialized during eager execution.

    Weight reloads invalidate this object. The caller can switch W_UK for KV
    reuse, so that weight and all mutable workspaces are bound on every call.
    """

    def __init__(self, device, eps_cq, eps_ckv, low_rank, scales):
        stream = torch.npu.current_stream(device)
        self.scalars = _scalars(device, stream, eps_cq, eps_ckv, low_rank)
        self.scales = tuple(_prepare_scale_b(scale) for scale in scales)
        self.ready = torch.npu.Event()
        self.ready.record(stream)
        self.stream = stream

    def wait_ready(self, device):
        stream = torch.npu.current_stream(device)
        if stream != self.stream and not self.ready.query():
            self.ready.wait(stream)


def run(
    token_x,
    weight_dq,
    weight_uq_qr,
    weight_uk,
    weight_dkv_kr,
    gamma_cq,
    gamma_ckv,
    rope_sin,
    rope_cos,
    kv_cache,
    cache_index,
    scale_x,
    scale_w_dq,
    scale_w_uq_qr,
    scale_w_dkv_kr,
    eps_cq,
    eps_ckv,
    *,
    owner=None,
    compile_only=False,
    draft_layout: tuple[int, int, int] | None = None,
    query_layout: int = 0,
):
    """Write KV in place. Layout 1 returns [NoPE | RoPE] and an empty RoPE tensor."""
    if query_layout not in (0, 1):
        raise ValueError("query_layout must be 0 (split) or 1 (merged)")
    device = token_x.device
    tokens, hidden = token_x.shape
    low_rank = gamma_cq.numel()
    heads, head_dim, kv_dim = weight_uk.shape
    block_num = int(torch.npu.get_device_properties(device).cube_core_num)
    family = _GENERIC
    if block_num == 32 and (hidden, low_rank, head_dim, kv_dim) == (7168, 1536, 128, 512):
        family = {12: _DCP, 96: _LTP}.get(heads, _GENERIC)
    if block_num == 32 and (hidden, low_rank, heads, head_dim, kv_dim) == (6144, 2048, 64, 192, 512):
        family = _D192
    split_cq = family in (_DCP, _LTP) and tokens <= 256
    split_short_cq = family == _D192 and tokens <= 8
    # Per-call workspaces follow the PyTorch allocator on the current stream.
    # The asynchronous launch never shares a writable workspace across streams.
    split_query = split_cq or split_short_cq
    cq_width = low_rank * (2 if split_query else 1)
    mm1 = torch.empty((tokens, cq_width), dtype=torch.float32, device=device)
    mm2 = torch.empty((tokens, (_KV + _KR) * (2 if split_cq else 1)), dtype=torch.float32, device=device)
    # MM3 owns a BF16 projection followed by a separate FP32 rotary tail for GLM.
    # The upstream kernel ABI and the logical projection width remain unchanged.
    projection_width = heads * (head_dim + _KR)
    tail = 2 * heads * _KR if low_rank == 2048 and head_dim == 192 else 0
    mm3 = torch.empty((tokens, projection_width + tail), dtype=torch.bfloat16, device=device)
    query_norm = torch.empty((tokens, low_rank), dtype=torch.float8_e4m3fn, device=device)
    norm_scale = torch.empty((tokens, low_rank // 32), dtype=torch.float8_e8m0fnu, device=device)
    # Cube and Vector write disjoint columns of the same row in layout 1.
    query_width = kv_dim + _KR if query_layout == 1 else kv_dim
    query = torch.empty((tokens, heads, query_width), dtype=torch.bfloat16, device=device)
    query_rope = query.new_empty((0,)) if query_layout == 1 else query.new_empty((tokens, heads, _KR))
    query_out = _static(query.view(tokens, -1)[:1])
    rope_out = query_out if query_layout == 1 else _static(query_rope.view(tokens, -1)[:1])
    weight_flat = weight_uk.reshape(heads * head_dim, kv_dim)
    prepared = getattr(owner, "_catlass_mla_prolog_prepared", None)
    if prepared is None:
        scales = (scale_w_dq, scale_w_dkv_kr, scale_w_uq_qr)
        prepared = _PreparedInputs(device, eps_cq, eps_ckv, low_rank, scales)
        if owner is not None:
            owner._catlass_mla_prolog_prepared = prepared
    else:
        prepared.wait_ready(device)
    # The upstream ABI reads dynamic extents from the last two 32-bit words.
    # Fill on the capture stream. Do not copy host scalars or synchronize the device.
    cache_bytes = kv_cache.view(torch.uint8).view(-1, _CACHE)
    scalars = prepared.scalars.new_empty(8)
    scalars[:6].copy_(prepared.scalars)
    extents = scalars.view(torch.int32)
    extents[6:7].fill_(tokens)
    extents[7:].fill_(cache_bytes.shape[0])
    if draft_layout is not None:
        block, stride, capacity = draft_layout
        valid = (cache_index >= 0) & (cache_index < capacity)
        if stride != block:
            cache_index = cache_index.div(block, rounding_mode="floor") * stride + cache_index.remainder(block)
        cache_index = torch.where(valid, cache_index, -1)
    index = cache_index.to(torch.int32).contiguous()
    # The device reconstructs all dynamic row views from their first row.
    bound = (
        _static_fp8(token_x.contiguous()[:1]),
        _weight_binding(weight_dq, hidden, low_rank),
        _weight_binding(weight_dkv_kr, hidden, _KV + _KR),
        _weight_binding(weight_uq_qr, low_rank, heads * (head_dim + _KR)),
        _static(weight_flat),
        _bind_scale_inplace(_prepare_scale_a(scale_x)[:1]),
        *map(_bind_scale_inplace, prepared.scales),
        _static(gamma_cq),
        _static(gamma_ckv),
        _static(rope_sin.contiguous()[:1]),
        _static(rope_cos.contiguous()[:1]),
        _static(index[:1]),
        _static(scalars),
        _static(mm1.flatten()[:1]),
        _static(mm2.flatten()[:1]),
        _static(mm3[:1]),
        query_out,
        rope_out,
        _static_fp8(query_norm[:1]),
        _bind_scale_inplace(norm_scale[:1]),
        _static(cache_bytes[:1]),
    )
    rope_width = heads * (query_width if query_layout == 1 else _KR)
    tiling = (family, low_rank, projection_width, rope_width, True)
    launch_key = (device, block_num, hidden, heads, head_dim, kv_dim, tiling)
    with _COMPILE_LOCK:
        artifact = _COMPILED.get(launch_key)
        if artifact is None:
            if torch.npu.is_current_stream_capturing():
                raise RuntimeError("Warm up FlashInfer MLA Prolog before capture")
            artifact = compile_with_cache_lock(mla_prolog_kernel, *bound, *tiling, options="--npu-arch 3510")
            _COMPILED[launch_key] = artifact
    if compile_only:
        return
    artifact(*bound, block_num=block_num)
    return query, query_rope, query_norm, norm_scale
