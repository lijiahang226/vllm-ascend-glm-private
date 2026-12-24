"""Native page-pitch bindings and GM-to-UB reads for sparse attention."""

# The DSL lowers these scalar conditionals, not Python min/max.
# ruff: noqa: FURB136

import torch
import torch_npu
from catlass import tla
from catlass.tla.runtime import from_dlpack

from ._kv_layout import has_contiguous_pages


def base_kv(pool):
    # A 4-D slice of [pages, layers, 128, 1, D] retains its parent's NCDHW
    # format (30). Like NCHW (0) and ND (2), it is byte-addressable as-is.
    if torch_npu.get_npu_format(pool) in (0, 2, 30):
        return pool
    if not pool.is_contiguous():
        raise ValueError("strided KV caches require base-format storage")
    return torch_npu.npu_format_cast(pool, 2)


def bind_tensor(t):
    if t.is_contiguous():
        return from_dlpack(t, layout_tag=tla.arch.RowMajor, origin_shape=(t.numel(),)).mark_layout_dynamic()
    if t.dtype != torch.uint8 or t.ndim != 4 or t.shape[1:3] != (128, 1) or not has_contiguous_pages(t):
        raise ValueError("only packed KV pages may have an outer stride")
    # data_ptr already includes storage_offset. The launch owns the Torch view;
    # flattening via DLPack would lose the gap between consecutive pages.
    ptr = tla.make_ptr(tla.UInt8, t.data_ptr())
    layout = tla.make_layout((t.shape[0], 128 * t.shape[3]), (t.stride(0), 1))
    return tla.make_tensor(ptr, layout).mark_layout_dynamic(leading_dim=1)


@tla.jit
def with_page_stride(kv, pitch):
    # CATLASS 2.3 narrows dynamic tensor metadata to i32 on kernel entry.
    # Preserve the full byte pitch (including >= 2 GiB) via an i64 scalar.
    if tla.const_expr(len(kv.stride) == 2):
        shape = tla.make_shape(kv.shape[0], kv.shape[1])
        kv = tla.make_tensor(kv.ptr, tla.make_layout(shape, tla.make_stride(pitch, 1)))
    return kv


@tla.jit
def _copy_bytes(dst, src, rows, width: tla.Constexpr[int], pitch, policy):
    # Both dequantizers consume 672-byte UB slots. Byte DMAs also support
    # storage offsets and page pitches that are not a multiple of four.
    shape = tla.make_shape(rows, width)
    ub = tla.make_layout(shape, tla.make_stride(672, 1))
    gm = tla.make_layout(shape, tla.make_stride(pitch, 1))
    tla.copy(tla.make_tensor(dst, ub), tla.make_tensor(src, gm), cache_policy=policy)


@tla.jit
def _page_offset(kv, row):
    return (row // tla.Int64(128)) * kv.stride[0].to(tla.Int64)


@tla.jit
def copy_page_rows(dst, kv, first, rows, policy, planar: tla.Constexpr[bool], second=None):
    # A contiguous run stays in one page. A sparse pair may span two pages.
    page = _page_offset(kv, first)
    lane = first % tla.Int64(128)
    width = 640 if planar else 656
    if tla.const_expr(second is not None):
        page_delta = _page_offset(kv, second) - page
        lane_delta = second % tla.Int64(128) - lane
        data_pitch = page_delta + lane_delta * tla.Int64(width)
        scale_pitch = page_delta + lane_delta * tla.Int64(8)
    else:
        data_pitch = width
        scale_pitch = 8
    if tla.const_expr(planar):
        # QSMLA stores all 128 E8M0 scale groups after the payload plane.
        scales = kv.ptr + page + tla.Int64(128 * 640) + lane * tla.Int64(8)
        _copy_bytes(dst + 640, scales, rows, 8, scale_pitch, tla.params.CachePolicy.NORMAL)
    data = kv.ptr + page + lane * tla.Int64(width)
    _copy_bytes(dst, data, rows, width, data_pitch, policy)


@tla.jit
def gather_pages(dst, kv, resolved, rows, policy, planar: tla.Constexpr[bool]):
    # The resolver emits unsigned physical token IDs with 0xffffffff invalid.
    layout = tla.make_layout(tla.make_shape(rows), tla.make_stride(1))
    ids = tla.make_tensor(tla.recast_ptr(resolved, dtype=tla.Int32), layout)
    max_gap = tla.Int64((1 << 31) - 128 * 656)
    for row in tla.range(0, rows, 2):
        a = ids[row]
        b = ids[row + 1]
        first = a.to(tla.Int64) & tla.Int64(0xFFFFFFFF)
        second = b.to(tla.Int64) & tla.Int64(0xFFFFFFFF)
        low = first if first < second else second
        high = second if first < second else first
        output = dst + row * 672
        # Keep paired DMA in the same order as the compact gather. Bound the
        # signed DMA pitch for both planes, including the largest in-page gap.
        gap = _page_offset(kv, high) - _page_offset(kv, low)
        if a != -1 and b != -1 and high > low and gap < max_gap:
            copy_page_rows(output, kv, low, 2, policy, planar, second=high)
        else:
            if a != -1:
                copy_page_rows(output, kv, first, 1, policy, planar)
            if b != -1:
                copy_page_rows(output + 672, kv, second, 1, policy, planar)
