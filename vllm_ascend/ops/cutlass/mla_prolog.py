# SPDX-License-Identifier: Apache-2.0
"""MLA Prolog as one MIX launch.

The two input projections share a Cube task sequence. The AIV KV epilogue
overlaps with the query up-projection. Fixpipe writes the final query-nope
layout and AIV writes RoPE to its final region.

Kernel from FlashInfer Ascend PR #41 (13610e8df7dd1faf906d98a075dce7e845f7a12c).
"""

from __future__ import annotations

from functools import lru_cache
from threading import Lock

import catlass.tla as tla
import torch
import torch_npu
from catlass.tla.runtime import from_dlpack
from vllm.logger import logger

from vllm_ascend.ops.cutlass.compiler import compile_with_cache_lock

_TM = 128
_TN = 128
_TK = 128
_THREADS = 128
_KV = 512
_KR = 64
_HALF = 32
_CACHE = 656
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


@tla.jit
def _mx_stage_load(
    gm_a,
    gm_b,
    gm_sa,
    gm_sb,
    l1a,
    l1b,
    l1sa,
    l1sb,
    block_row,
    block_col,
    kk,
    sk,
    ab_ready,
    l1_free,
    resident_a,
    tile_k,
    tile_n,
    tile_m,
    cache_first_panels,
    first_head,
):
    """GM to one L1 buffer. The matching math stage waits ``ab_ready``."""
    dtype_a = gm_a.ptr.dtype
    dtype_b = gm_b.ptr.dtype
    gm_a_t = tla.tile_view(gm_a, tla.make_shape(tile_m, tile_k), tla.make_coord(block_row, kk))
    gm_b_t = tla.tile_view(gm_b, tla.make_shape(tile_k, tile_n), tla.make_coord(kk, block_col))
    gm_sa_t = tla.tile_view(gm_sa, tla.make_shape(tile_m, sk), tla.make_coord(block_row, kk))
    gm_sb_t = tla.tile_view(gm_sb, tla.make_shape(sk, tile_n), tla.make_coord(kk, block_col))
    m_valid = gm_a_t.origin_shape[0]
    n_valid = gm_b_t.origin_shape[1]
    k_valid = gm_a_t.origin_shape[1]
    k_l0 = (k_valid + 63) // 64 * 64
    a_tag = tla.arch.zN if gm_a_t.layout_tag in ("RowMajor", "zN") else tla.arch.nZ
    b_tag = tla.arch.nZ if gm_b_t.layout_tag in ("ColumnMajor", "nZ") else tla.arch.zN
    # A K256 panel occupies only the first half of the wide L1 slot.
    if tla.const_expr(cache_first_panels):
        if kk < cache_first_panels:
            if tla.const_expr(cache_first_panels == 6):
                if kk >= 4:
                    # Wuk takes only the first 64 KiB of each B slot.
                    l1a = tla.recast_ptr(l1b, dtype=dtype_a) + 64 * 1024
                    l1sa = l1sb + 8 * tile_n
                else:
                    slot = kk // 2 + 1
                    l1a = l1a + slot * tile_m * tile_k
                    l1sa = l1sa + slot * tile_m * sk
            else:
                slot = kk // 2 + 1
                l1a = l1a + slot * tile_m * tile_k
                l1sa = l1sa + slot * tile_m * sk
    t_l1a = tla.make_tensor(l1a, tla.make_layout_with_tag((m_valid, k_l0), dtype_a, a_tag))
    t_l1b = tla.make_tensor(l1b, tla.make_layout_with_tag((k_l0, n_valid), dtype_b, b_tag))
    t_l1sa = tla.make_tensor_like(l1sa, gm_sa_t, tla.arch.zZMxScale)
    t_l1sb = tla.make_tensor_like(l1sb, gm_sb_t, tla.arch.nNMxScale)
    tla.wait_flag(l1_free)
    if tla.const_expr(not resident_a):
        if first_head or kk >= cache_first_panels or not cache_first_panels:
            tla.copy(tla.tile_view(t_l1a, tla.make_shape(m_valid, k_valid), tla.make_coord(0, 0)), gm_a_t)
            tla.copy(t_l1sa, gm_sa_t)
    tla.copy(tla.tile_view(t_l1b, tla.make_shape(k_valid, n_valid), tla.make_coord(0, 0)), gm_b_t)
    tla.copy(t_l1sb, gm_sb_t)
    if k_l0 > k_valid:
        tla.get_tile(t_l1a, tla.make_coord(0, k_valid), tla.make_shape(m_valid, k_l0 - k_valid)).fill(0)
        tla.get_tile(t_l1b, tla.make_coord(k_valid, 0), tla.make_shape(k_l0 - k_valid, n_valid)).fill(0)
    tla.set_flag(ab_ready)


@tla.jit
def _mx_stage_math(
    gm_a,
    gm_b,
    gm_sa,
    gm_sb,
    l1a,
    l1b,
    l1sa,
    l1sb,
    l0a,
    l0b,
    acc,
    block_row,
    block_col,
    kk,
    k_tiles,
    sk,
    ab_ready,
    l1_free,
    l0_ready,
    l0_free,
    resident_a,
    full_a,
    full_sa,
    tile_k,
    tile_n,
    unit_sync,
    first_k,
    tile_m,
    inner_k,
    cache_first_panels,
    pair_ready,
    pair_free=None,
    *,
    pinned_a=False,
    first_a=True,
    bulk_q=None,
):
    """L1 to L0 and one MX mmad. Releasing ``l1_free`` lets the other buffer load."""
    dtype_a = gm_a.ptr.dtype
    dtype_b = gm_b.ptr.dtype
    gm_a_t = tla.tile_view(gm_a, tla.make_shape(tile_m, tile_k), tla.make_coord(block_row, kk))
    gm_b_t = tla.tile_view(gm_b, tla.make_shape(tile_k, tile_n), tla.make_coord(kk, block_col))
    gm_sa_t = tla.tile_view(gm_sa, tla.make_shape(tile_m, sk), tla.make_coord(block_row, kk))
    gm_sb_t = tla.tile_view(gm_sb, tla.make_shape(sk, tile_n), tla.make_coord(kk, block_col))
    m_valid = gm_a_t.origin_shape[0]
    n_valid = gm_b_t.origin_shape[1]
    k_valid = gm_a_t.origin_shape[1]
    k_l0 = (k_valid + 63) // 64 * 64
    a_tag = tla.arch.zN if gm_a_t.layout_tag in ("RowMajor", "zN") else tla.arch.nZ
    b_tag = tla.arch.nZ if gm_b_t.layout_tag in ("ColumnMajor", "nZ") else tla.arch.zN
    if tla.const_expr(cache_first_panels):
        if kk < cache_first_panels:
            if tla.const_expr(cache_first_panels == 6):
                if kk >= 4:
                    # Wuk takes only the first 64 KiB of each B slot.
                    l1a = tla.recast_ptr(l1b, dtype=dtype_a) + 64 * 1024
                    l1sa = l1sb + 8 * tile_n
                else:
                    slot = kk // 2 + 1
                    l1a = l1a + slot * tile_m * tile_k
                    l1sa = l1sa + slot * tile_m * sk
            else:
                slot = kk // 2 + 1
                l1a = l1a + slot * tile_m * tile_k
                l1sa = l1sa + slot * tile_m * sk
    if tla.const_expr(bulk_q is None):
        t_l1a = tla.make_tensor(l1a, tla.make_layout_with_tag((m_valid, k_l0), dtype_a, a_tag))
    t_l1b = tla.make_tensor(l1b, tla.make_layout_with_tag((k_l0, n_valid), dtype_b, b_tag))
    if tla.const_expr(bulk_q is not None):
        full_q_ptr, full_scale_ptr = bulk_q[0], bulk_q[1]
        if kk >= 3:
            full_q_ptr, full_scale_ptr = bulk_q[2], bulk_q[3]
        full_q = tla.make_tensor(full_q_ptr, tla.make_layout_with_tag((m_valid, 768), dtype_a, a_tag))
        full_scale = tla.make_tensor(
            full_scale_ptr,
            tla.make_layout_with_tag((m_valid, 24), gm_sa.ptr.dtype, tla.arch.zZMxScale),
        )
        t_l1a = tla.get_tile(full_q, tla.make_coord(0, kk % 3 * 256), tla.make_shape(m_valid, 256))
        t_l1sa = tla.get_tile(full_scale, tla.make_coord(0, kk % 3 * 8), tla.make_shape(m_valid, 8))
    else:
        t_l1sa = tla.make_tensor_like(l1sa, gm_sa_t, tla.arch.zZMxScale)
    t_l1sb = tla.make_tensor_like(l1sb, gm_sb_t, tla.arch.nNMxScale)
    tla.wait_flag(ab_ready)
    if tla.const_expr(pair_ready is not None):
        # Two L0 transfers share one L1 panel.
        pair_k = tile_k // 2
        pair_groups = pair_k // 32
        a_shape = tla.make_shape(m_valid, pair_k)
        b_shape = tla.make_shape(pair_k, n_valid)
        sa_shape = tla.make_shape(m_valid, pair_groups)
        sb_shape = tla.make_shape(pair_groups, n_valid)
        a_layout = tla.make_layout_with_tag((m_valid, pair_k), dtype_a, tla.arch.zN)
        b_layout = tla.make_layout_with_tag((pair_k, n_valid), dtype_b, tla.arch.nZ)
        a0 = tla.make_tensor(l0a, a_layout)
        a1 = tla.make_tensor(l0a + 256 * 128, a_layout)
        b0 = tla.make_tensor(l0b, b_layout)
        b1 = tla.make_tensor(l0b + pair_k * tile_n, b_layout)
        tla.wait_flag(l0_free)
        tla.copy(
            a0,
            tla.get_tile(t_l1a, tla.make_coord(0, 0), a_shape),
            scale=tla.get_tile(t_l1sa, tla.make_coord(0, 0), sa_shape),
        )
        tla.copy(
            b0,
            tla.get_tile(t_l1b, tla.make_coord(0, 0), b_shape),
            scale=tla.get_tile(t_l1sb, tla.make_coord(0, 0), sb_shape),
        )
        tla.set_flag(l0_ready)
        if tla.const_expr(pair_free is not None):
            tla.wait_flag(pair_free)
        tla.copy(
            a1,
            tla.get_tile(t_l1a, tla.make_coord(0, pair_k), a_shape),
            scale=tla.get_tile(t_l1sa, tla.make_coord(0, pair_groups), sa_shape),
        )
        tla.copy(
            b1,
            tla.get_tile(t_l1b, tla.make_coord(pair_k, 0), b_shape),
            scale=tla.get_tile(t_l1sb, tla.make_coord(pair_groups, 0), sb_shape),
        )
        tla.set_flag(pair_ready)
        tla.set_flag(l1_free)
        tla.wait_flag(l0_ready)
        if tla.const_expr(unit_sync):
            tla.mmad_mx(acc, a0, b0, init_c=(kk == first_k), unit_flag=0b10)
        else:
            tla.mmad_mx(acc, a0, b0, init_c=(kk == first_k))
        if tla.const_expr(pair_free is not None):
            # The next K panel can fill the first slot during the second MMA.
            tla.set_flag(l0_free)
        tla.wait_flag(pair_ready)
        if tla.const_expr(unit_sync):
            tla.mmad_mx(acc, a1, b1, init_c=False, unit_flag=0b11 if kk == first_k + k_tiles - 1 else 0b10)
        else:
            tla.mmad_mx(acc, a1, b1, init_c=False)
        if tla.const_expr(pair_free is not None):
            tla.set_flag(pair_free)
        else:
            tla.set_flag(l0_free)
    elif tla.const_expr(inner_k):
        t_l0a = tla.make_tensor(l0a, tla.make_layout_with_tag((m_valid, inner_k), dtype_a, tla.arch.zN))
        t_l0b = tla.make_tensor(l0b, tla.make_layout_with_tag((inner_k, n_valid), dtype_b, tla.arch.nZ))
        groups = inner_k // 32
        for within in tla.range(tile_k // inner_k):
            a = tla.get_tile(t_l1a, tla.make_coord(0, within * inner_k), tla.make_shape(m_valid, inner_k))
            b = tla.get_tile(t_l1b, tla.make_coord(within * inner_k, 0), tla.make_shape(inner_k, n_valid))
            sa = tla.get_tile(t_l1sa, tla.make_coord(0, within * groups), tla.make_shape(m_valid, groups))
            sb = tla.get_tile(t_l1sb, tla.make_coord(within * groups, 0), tla.make_shape(groups, n_valid))
            tla.wait_flag(l0_free)
            tla.copy(t_l0a, a, scale=sa)
            tla.copy(t_l0b, b, scale=sb)
            tla.set_flag(l0_ready)
            tla.wait_flag(l0_ready)
            tla.mmad_mx(
                acc,
                t_l0a,
                t_l0b,
                init_c=(kk == first_k and within == 0),
                unit_flag=0b11 if kk == first_k + k_tiles - 1 and within == tile_k // inner_k - 1 else 0b10,
            )
            tla.set_flag(l0_free)
        tla.set_flag(l1_free)
    else:
        if tla.const_expr(pinned_a):
            l0a = l0a + kk * 32 * tile_k
        t_l0a = tla.make_tensor_like(l0a, t_l1a, tla.arch.zN)
        t_l0b = tla.make_tensor_like(l0b, t_l1b, tla.arch.nZ)
        tla.wait_flag(l0_free)
        if tla.const_expr(resident_a):
            chunk_a = tla.get_tile(full_a, tla.make_coord(0, kk * tile_k), tla.make_shape(m_valid, tile_k))
            chunk_sa = tla.get_tile(full_sa, tla.make_coord(0, kk * sk), tla.make_shape(m_valid, sk))
            if first_a:
                tla.copy(t_l0a, chunk_a, scale=chunk_sa)
        else:
            tla.copy(t_l0a, t_l1a, scale=t_l1sa)
        tla.copy(t_l0b, t_l1b, scale=t_l1sb)
        tla.set_flag(l1_free)
        tla.set_flag(l0_ready)
        tla.wait_flag(l0_ready)
        tla.mmad_mx(
            acc,
            t_l0a,
            t_l0b,
            init_c=(kk == first_k),
            unit_flag=(0b11 if kk == first_k + k_tiles - 1 else 0b10) if tla.const_expr(unit_sync) else 0,
        )
        tla.set_flag(l0_free)


@tla.jit
def _head_ready(event, c1v1):
    if tla.const_expr(c1v1):
        tla.cross_core_set_flag(event, tla.pipes.FIX, aiv_id=0)
    else:
        tla.cross_core_set_flag(event, tla.pipes.FIX)


@tla.jit
def _head_ready_vector(event):
    tla.cross_core_set_flag(event, tla.pipes.MTE3)


@tla.jit
def _wait_head(event, c1v1):
    if tla.const_expr(c1v1):
        tla.cross_core_wait_flag(event, tla.pipes.SCALAR, aiv_id=0)
    else:
        tla.cross_core_wait_flag(event, tla.pipes.SCALAR)


@tla.jit
def _prefetch_absorb_weight(weight, l1, head, l1_free, b_ready, wide_m, head_dim=128, offset=0):
    # Each panel can reuse its L1 slot as soon as MTE1 finishes reading it.
    k = 128 if wide_m else 64
    n = 256 if wide_m else 512
    shape = tla.make_shape(k, n)
    src = tla.make_tensor(
        weight.ptr + (head * head_dim + offset) * 512,
        tla.make_layout(shape, tla.make_stride(512, 1), layoutTag=tla.arch.RowMajor),
    )
    dst = tla.make_tensor(l1, tla.make_layout_with_tag((k, n), tla.BFloat16, tla.arch.zN))
    tla.wait_flag(l1_free)
    tla.copy(dst, src)
    tla.set_flag(b_ready)


@tla.jit
def _mx_ltp_m32_heads(
    gm_a,
    gm_b,
    gm_sa,
    gm_sb,
    gm_c,
    l1a,
    l1b,
    l1sa,
    l1sb,
    l1a2,
    l1b2,
    l1sa2,
    l1sb2,
    l0a,
    l0b,
    l0c,
    flags,
    first,
    cores,
    full_a,
    full_sa,
    chain,
):
    """Reuse six loaded MX Q panels while one Cube computes three heads."""
    ab0, ab1, l0_ready, l1_0, l1_1, l0_avail = flags
    weight, query, qc_l1, w0, w1, absorb_a, absorb_b, bf, ready, mad_done, fix_done, b_next_ready, retire = chain
    row = first - first
    for wave in (0, 1, 2):
        if tla.const_expr(wave != 0):
            tla.wait_flag(retire[0])
            tla.wait_flag(retire[1])
            tla.wait_flag(retire[2])
        head = first + wave * cores
        # Keep the load conditional in the lowered MX stage so scale stays attached.
        load_q = head < cores
        output = tla.tile_view(gm_c, tla.make_shape(32, 192), tla.make_coord(row, head))
        acc = tla.make_tensor_like(l0c, output)
        tla.set_flag(l1_0)
        tla.set_flag(l1_1)
        tla.set_flag(l0_avail)
        _mx_stage_load(
            gm_a, gm_b, gm_sa, gm_sb, l1a, l1b, l1sa, l1sb, row, head, row, 8, ab0, l1_0, True, 256, 192, 32, 0, True
        )
        for k in (0, 1, 2, 3, 4, 5):
            if tla.const_expr(k % 2 == 0):
                _mx_stage_load(
                    gm_a,
                    gm_b,
                    gm_sa,
                    gm_sb,
                    l1a2,
                    l1b2,
                    l1sa2,
                    l1sb2,
                    row,
                    head,
                    row + k + 1,
                    8,
                    ab1,
                    l1_1,
                    True,
                    256,
                    192,
                    32,
                    0,
                    True,
                )
                _mx_stage_math(
                    gm_a,
                    gm_b,
                    gm_sa,
                    gm_sb,
                    l1a,
                    l1b,
                    l1sa,
                    l1sb,
                    l0a,
                    l0b,
                    acc,
                    row,
                    head,
                    k,
                    6,
                    8,
                    ab0,
                    l1_0,
                    l0_ready,
                    l0_avail,
                    True,
                    full_a,
                    full_sa,
                    256,
                    192,
                    False,
                    0,
                    32,
                    0,
                    0,
                    None,
                    pinned_a=True,
                    first_a=load_q,
                )
            else:
                if tla.const_expr(k != 5):
                    _mx_stage_load(
                        gm_a,
                        gm_b,
                        gm_sa,
                        gm_sb,
                        l1a,
                        l1b,
                        l1sa,
                        l1sb,
                        row,
                        head,
                        row + k + 1,
                        8,
                        ab0,
                        l1_0,
                        True,
                        256,
                        192,
                        32,
                        0,
                        True,
                    )
                else:
                    _prefetch_absorb_weight(weight, w0, head, l1_0, bf[0], False)
                _mx_stage_math(
                    gm_a,
                    gm_b,
                    gm_sa,
                    gm_sb,
                    l1a2,
                    l1b2,
                    l1sa2,
                    l1sb2,
                    l0a,
                    l0b,
                    acc,
                    row,
                    head,
                    k,
                    6,
                    8,
                    ab1,
                    l1_1,
                    l0_ready,
                    l0_avail,
                    True,
                    full_a,
                    full_sa,
                    256,
                    192,
                    False,
                    0,
                    32,
                    0,
                    0,
                    None,
                    pinned_a=True,
                    first_a=load_q,
                )
        tla.wait_flag(l1_1)
        tla.wait_flag(l0_avail)
        qc = tla.make_tensor(qc_l1, tla.make_layout_with_tag((32, 128), tla.BFloat16, tla.arch.zN))
        qc_acc = tla.get_tile(acc, tla.make_coord(0, 0), tla.make_shape(32, 128))
        qr_acc = tla.get_tile(acc, tla.make_coord(0, 128), tla.make_shape(32, 64))
        qr_gm = tla.get_tile(output, tla.make_coord(0, 128), tla.make_shape(32, 64))
        tla.set_flag(mad_done)
        tla.wait_flag(mad_done)
        tla.copy(qr_gm, qr_acc)
        tla.copy(qc, qc_acc)
        tla.set_flag(fix_done)
        _head_ready(ready[wave], True)
        _absorb_qc(
            qc,
            weight,
            query,
            w0,
            w1,
            absorb_a,
            absorb_b,
            l0c,
            bf,
            head,
            fix_done,
            b_next_ready,
            96,
            row,
            retire,
            wave != 2,
            True,
            128,
            None,
        )
    tla.pipe_barrier(tla.pipes.ALL)


@tla.jit
def _load_q_region(gm_a, gm_sa, q_ptr, scale_ptr, start, width):
    """Place a Qnorm sub-panel in the 768-wide L1 layout."""
    rows = gm_a.origin_shape[0]
    q = tla.make_tensor(q_ptr, tla.make_layout_with_tag((rows, 768), gm_a.ptr.dtype, tla.arch.zN))
    scale = tla.make_tensor(scale_ptr, tla.make_layout_with_tag((rows, 24), gm_sa.ptr.dtype, tla.arch.zZMxScale))
    part = 1 if tla.const_expr(start >= 768) else 0
    col = start - part * 768
    q_dst = tla.get_tile(q, tla.make_coord(0, col), tla.make_shape(rows, width))
    s_dst = tla.get_tile(scale, tla.make_coord(0, col // 32), tla.make_shape(rows, width // 32))
    q_src = tla.get_tile(gm_a, tla.make_coord(0, start), tla.make_shape(rows, width))
    s_src = tla.get_tile(gm_sa, tla.make_coord(0, start // 32), tla.make_shape(rows, width // 32))
    tla.copy(q_dst, q_src)
    tla.copy(s_dst, s_src)


@tla.jit
def _mx_weight_scale(gm_sb):
    sb_groups = gm_sb.origin_shape[0]
    sb_cols = gm_sb.origin_shape[1]
    zero = tla.arch.block_idx() - tla.arch.block_idx()
    return tla.make_tensor(
        gm_sb.ptr,
        tla.make_layout(
            tla.make_shape((2, sb_groups // 2), (1, sb_cols)),
            tla.make_stride((1, 2 * sb_cols), (zero, 2)),
            origin_shape=tla.make_shape(sb_groups, sb_cols),
            layoutTag=tla.arch.RowMajorMxScaleB,
        ),
    )


@tla.jit
def _mx_tiles(
    gm_a,
    gm_b,
    gm_sa,
    gm_sb,
    gm_c,
    l1a,
    l1b,
    l1sa,
    l1sb,
    l1a2,
    l1b2,
    l1sa2,
    l1sb2,
    l0a,
    l0b,
    l0c,
    flags,
    tile_offset,
    resident_a,
    full_a_ptr,
    full_sa_ptr,
    tile_k,
    tile_n=_TN,
    chain=None,
    split_k=False,
    tile_m=_TM,
    c1v1=False,
    released=None,
    absorb_events=None,
    inner_k=0,
    cache_first_panels=False,
    pair_ready=None,
    next_head_weight=None,
    absorb_slot=0,
    pair_free=None,
    pinned_a=False,
    bulk_q=None,
    decode_absorb_slot=0,
    preload_first=False,
    spare=None,
    rotary=None,
):
    """One MXFP8 GEMM. Two L1 buffers let the next K tile load during L1 to L0."""
    ab0, ab1, l0_ready, l1_0, l1_1, l0_avail = flags
    unit_sync = chain is None and rotary is None
    sa_rows = gm_sa.origin_shape[0]
    sa_groups = gm_sa.origin_shape[1]
    zero = tla.arch.block_idx() - tla.arch.block_idx()
    gm_sa = tla.make_tensor(
        gm_sa.ptr,
        tla.make_layout(
            tla.make_shape((1, sa_rows), (2, sa_groups // 2)),
            tla.make_stride((zero, sa_groups), (1, 2)),
            origin_shape=tla.make_shape(sa_rows, sa_groups),
            layoutTag=tla.arch.RowMajorMxScaleA,
        ),
    )
    gm_sb = _mx_weight_scale(gm_sb)
    rows = gm_a.origin_shape[0]
    cols = gm_b.origin_shape[1]
    grid_m = (rows + tile_m - 1) // tile_m
    grid_n = (cols + tile_n - 1) // tile_n
    grid_size = grid_m * grid_n
    blocks = grid_size * 2 if split_k else grid_size
    k_tiles = (gm_a.origin_shape[1] + tile_k - 1) // tile_k
    if tla.const_expr(split_k):
        k_tiles = k_tiles // 2
    sk = (tile_k // 32 + 1) // 2 * 2
    cores = tla.arch.block_num()
    first = (tla.arch.block_idx() + cores - tile_offset % cores) % cores
    full_a = tla.make_tensor_like(full_a_ptr, gm_a, tla.arch.zN)
    full_sa = tla.make_tensor_like(full_sa_ptr, gm_sa, tla.arch.zZMxScale)
    if tla.const_expr(resident_a):
        if first < blocks:
            tla.copy(full_a, gm_a)
            tla.copy(full_sa, gm_sa)
    if tla.const_expr(preload_first):
        # The ready events must also cover the normalized query copied after the barrier.
        tla.set_flag(ab0)
        tla.set_flag(ab1)
    stage_resident_a = resident_a or bulk_q is not None
    preload_two = (len(next_head_weight) == 4) if tla.const_expr(next_head_weight is not None) else False
    if tla.const_expr(pinned_a):
        _mx_ltp_m32_heads(
            gm_a,
            gm_b,
            gm_sa,
            gm_sb,
            gm_c,
            l1a,
            l1b,
            l1sa,
            l1sb,
            l1a2,
            l1b2,
            l1sa2,
            l1sb2,
            l0a,
            l0b,
            l0c,
            flags,
            first,
            cores,
            full_a,
            full_sa,
            chain,
        )
    else:
        early_absorb = (
            (k_tiles == (8 if tile_n == 256 else 6))
            if tla.const_expr(chain is not None and (c1v1 or tile_m >= 128))
            else False
        )
        for block in tla.range(first, blocks, cores):
            if tla.const_expr(chain is not None):
                retire = chain[-1]
                if block != first:
                    tla.wait_flag(retire[0])
                    tla.wait_flag(retire[1])
                    if tla.const_expr(not absorb_slot and not decode_absorb_slot):
                        tla.wait_flag(retire[2])
            if tla.const_expr(released is not None):
                generation = block // cores
                if generation >= 3:
                    slot = generation % 3
                    if slot == 0:
                        _wait_head(released[0], False)
                    elif slot == 1:
                        _wait_head(released[1], False)
                    else:
                        _wait_head(released[2], False)
            block_col = block % grid_n
            first_in_row = (block_col < cores) if tla.const_expr(cache_first_panels) else True
            if tla.const_expr(split_k):
                block_row = (block % grid_size) // grid_n
                part = block // grid_size
                first_k = part * k_tiles
                out_col = block_col + part * grid_n
            else:
                block_row = block // grid_n
                first_k = zero
                out_col = block_col
            gm_c_t = tla.tile_view(gm_c, tla.make_shape(tile_m, tile_n), tla.make_coord(block_row, out_col))
            acc = tla.make_tensor_like(l0c, gm_c_t)
            if tla.const_expr(preload_first):
                # Cq and KV have retired. Their L1 storage and MTE flags are free.
                # The first head starts with K0-K2 in flight, later heads with K0-K1.
                # Refill slots 0 and 1 with K6 and K7 in the same reduction order.
                slots = (
                    (next_head_weight[0], next_head_weight[1], ab0, l1_0),
                    (next_head_weight[2], next_head_weight[3], ab1, l1_1),
                    (l1b + 65536, l1sb + 2048, spare[0][0], spare[0][3]),
                    (l1a2, l1sa2, spare[0][1], spare[0][4]),
                    (l1b, l1sb, spare[1][0], spare[1][3]),
                    (l1b2, l1sb2, spare[1][1], spare[1][4]),
                )
                # K2-K4 each release 64 KiB, exactly one 64x512 BF16 W_UK panel.
                # Reuse the consumed K2 ready event to signal the last panel.
                panels = (
                    tla.recast_ptr(slots[2][0], dtype=tla.BFloat16),
                    tla.recast_ptr(slots[3][0], dtype=tla.BFloat16),
                    tla.recast_ptr(slots[4][0], dtype=tla.BFloat16),
                    slots[2][2],
                )
                tla.set_flag(l0_avail)
                if block == first:
                    tla.set_flag(slots[2][2])
                else:
                    _load_next_head_weight(gm_b, gm_sb, block_col, slots[2], slots[2][2], 256, 2)
                _load_next_head_weight(gm_b, gm_sb, block_col, slots[3], slots[3][2], 256, 3)
                _load_next_head_weight(gm_b, gm_sb, block_col, slots[4], slots[4][2], 256, 4)
                _load_next_head_weight(gm_b, gm_sb, block_col, slots[5], slots[5][2], 256, 5)
                for k in (0, 1, 2, 3, 4, 5, 6, 7):
                    bp, sp, ready_k, free_k = slots[k % 6]
                    _mx_stage_math(
                        gm_a,
                        gm_b,
                        gm_sa,
                        gm_sb,
                        l1a,
                        bp,
                        l1sa,
                        sp,
                        l0a,
                        l0b,
                        acc,
                        block_row,
                        block_col,
                        zero + k,
                        k_tiles,
                        sk,
                        ready_k,
                        free_k,
                        l0_ready,
                        l0_avail,
                        resident_a,
                        full_a,
                        full_sa,
                        tile_k,
                        tile_n,
                        False,
                        first_k,
                        tile_m,
                        inner_k,
                        cache_first_panels,
                        pair_ready,
                        pair_free,
                    )
                    if tla.const_expr(k < 2):
                        tla.wait_flag(free_k)
                        _load_next_head_weight(gm_b, gm_sb, block_col, slots[k % 6], ready_k, 256, k + 6)
                    if tla.const_expr(k == 2):
                        _prefetch_absorb_weight(chain[0], panels[0], block_col, free_k, chain[7][0], False, 192)
                    if tla.const_expr(k == 3):
                        _prefetch_absorb_weight(chain[0], panels[1], block_col, free_k, chain[11], False, 192, 64)
                    if tla.const_expr(k == 4):
                        _prefetch_absorb_weight(chain[0], panels[2], block_col, free_k, panels[3], False, 192, 128)
                tla.wait_flag(slots[5][3])
                tla.wait_flag(slots[0][3])
                tla.wait_flag(slots[1][3])
                tla.wait_flag(l0_avail)
            else:
                panels = None
                preloaded = (block != first) if tla.const_expr(next_head_weight is not None) else False
                if not preloaded:
                    tla.set_flag(l1_0)
                if tla.const_expr(preload_two):
                    if not preloaded:
                        tla.set_flag(l1_1)
                else:
                    tla.set_flag(l1_1)
                tla.set_flag(l0_avail)
                if tla.const_expr(pair_free is not None):
                    tla.set_flag(pair_free)
                if not preloaded:
                    if tla.const_expr(bulk_q is not None):
                        if block == first:
                            _load_q_region(gm_a, gm_sa, bulk_q[0], bulk_q[1], 0, 256)
                    _mx_stage_load(
                        gm_a,
                        gm_b,
                        gm_sa,
                        gm_sb,
                        l1a,
                        l1b,
                        l1sa,
                        l1sb,
                        block_row,
                        block_col,
                        first_k,
                        sk,
                        ab0,
                        l1_0,
                        stage_resident_a,
                        tile_k,
                        tile_n,
                        tile_m,
                        cache_first_panels,
                        first_in_row,
                    )
                for local_k in tla.range(0, k_tiles, 1):
                    kk = first_k + local_k
                    nxt = kk + 1
                    if local_k % 2 == 0:
                        if tla.const_expr(bulk_q is not None):
                            if block == first and local_k == 0:
                                _load_q_region(gm_a, gm_sa, bulk_q[0], bulk_q[1], 256, 512)
                            elif block == first and local_k == 2:
                                _load_q_region(gm_a, gm_sa, bulk_q[2], bulk_q[3], 768, 768)
                        if tla.const_expr(preload_two):
                            load_odd = local_k + 1 < k_tiles and not (preloaded and local_k == 0)
                        else:
                            load_odd = local_k + 1 < k_tiles
                        if load_odd:
                            _mx_stage_load(
                                gm_a,
                                gm_b,
                                gm_sa,
                                gm_sb,
                                l1a2,
                                l1b2,
                                l1sa2,
                                l1sb2,
                                block_row,
                                block_col,
                                nxt,
                                sk,
                                ab1,
                                l1_1,
                                stage_resident_a,
                                tile_k,
                                tile_n,
                                tile_m,
                                cache_first_panels,
                                first_in_row,
                            )
                        if preloaded and local_k == 0:
                            _mx_stage_math(
                                gm_a,
                                gm_b,
                                gm_sa,
                                gm_sb,
                                l1a,
                                next_head_weight[0],
                                l1sa,
                                next_head_weight[1],
                                l0a,
                                l0b,
                                acc,
                                block_row,
                                block_col,
                                kk,
                                k_tiles,
                                sk,
                                ab0,
                                l1_0,
                                l0_ready,
                                l0_avail,
                                resident_a,
                                full_a,
                                full_sa,
                                tile_k,
                                tile_n,
                                unit_sync,
                                first_k,
                                tile_m,
                                inner_k,
                                cache_first_panels,
                                pair_ready,
                                pair_free,
                                bulk_q=bulk_q,
                            )
                        else:
                            _mx_stage_math(
                                gm_a,
                                gm_b,
                                gm_sa,
                                gm_sb,
                                l1a,
                                l1b,
                                l1sa,
                                l1sb,
                                l0a,
                                l0b,
                                acc,
                                block_row,
                                block_col,
                                kk,
                                k_tiles,
                                sk,
                                ab0,
                                l1_0,
                                l0_ready,
                                l0_avail,
                                resident_a,
                                full_a,
                                full_sa,
                                tile_k,
                                tile_n,
                                unit_sync,
                                first_k,
                                tile_m,
                                inner_k,
                                cache_first_panels,
                                pair_ready,
                                pair_free,
                                bulk_q=bulk_q,
                            )
                    else:
                        if local_k + 1 < k_tiles:
                            _mx_stage_load(
                                gm_a,
                                gm_b,
                                gm_sa,
                                gm_sb,
                                l1a,
                                l1b,
                                l1sa,
                                l1sb,
                                block_row,
                                block_col,
                                nxt,
                                sk,
                                ab0,
                                l1_0,
                                stage_resident_a,
                                tile_k,
                                tile_n,
                                tile_m,
                                cache_first_panels,
                                first_in_row,
                            )
                        if tla.const_expr(chain is not None and (c1v1 or tile_m >= 128)):
                            if early_absorb and local_k == k_tiles - 1:
                                _prefetch_absorb_weight(
                                    chain[0],
                                    chain[3],
                                    block_col,
                                    l1_0,
                                    chain[7][0],
                                    tile_m == 256 or absorb_slot != 0,
                                    tile_n - _KR,
                                )
                        if tla.const_expr(preload_two):
                            if preloaded and local_k == 1:
                                _mx_stage_math(
                                    gm_a,
                                    gm_b,
                                    gm_sa,
                                    gm_sb,
                                    l1a2,
                                    next_head_weight[2],
                                    l1sa2,
                                    next_head_weight[3],
                                    l0a,
                                    l0b,
                                    acc,
                                    block_row,
                                    block_col,
                                    kk,
                                    k_tiles,
                                    sk,
                                    ab1,
                                    l1_1,
                                    l0_ready,
                                    l0_avail,
                                    resident_a,
                                    full_a,
                                    full_sa,
                                    tile_k,
                                    tile_n,
                                    unit_sync,
                                    first_k,
                                    tile_m,
                                    inner_k,
                                    cache_first_panels,
                                    pair_ready,
                                    pair_free,
                                    bulk_q=bulk_q,
                                )
                            else:
                                _mx_stage_math(
                                    gm_a,
                                    gm_b,
                                    gm_sa,
                                    gm_sb,
                                    l1a2,
                                    l1b2,
                                    l1sa2,
                                    l1sb2,
                                    l0a,
                                    l0b,
                                    acc,
                                    block_row,
                                    block_col,
                                    kk,
                                    k_tiles,
                                    sk,
                                    ab1,
                                    l1_1,
                                    l0_ready,
                                    l0_avail,
                                    resident_a,
                                    full_a,
                                    full_sa,
                                    tile_k,
                                    tile_n,
                                    unit_sync,
                                    first_k,
                                    tile_m,
                                    inner_k,
                                    cache_first_panels,
                                    pair_ready,
                                    pair_free,
                                    bulk_q=bulk_q,
                                )
                        else:
                            _mx_stage_math(
                                gm_a,
                                gm_b,
                                gm_sa,
                                gm_sb,
                                l1a2,
                                l1b2,
                                l1sa2,
                                l1sb2,
                                l0a,
                                l0b,
                                acc,
                                block_row,
                                block_col,
                                kk,
                                k_tiles,
                                sk,
                                ab1,
                                l1_1,
                                l0_ready,
                                l0_avail,
                                resident_a,
                                full_a,
                                full_sa,
                                tile_k,
                                tile_n,
                                unit_sync,
                                first_k,
                                tile_m,
                                inner_k,
                                cache_first_panels,
                                pair_ready,
                                pair_free,
                                bulk_q=bulk_q,
                            )
                if not early_absorb:
                    tla.wait_flag(l1_0)
                tla.wait_flag(l1_1)
                tla.wait_flag(l0_avail)
                if tla.const_expr(pair_free is not None):
                    tla.wait_flag(pair_free)
            if tla.const_expr(chain is None and rotary is not None):
                # One 256-column head spans one or two tiles. Keep only its
                # rotary tail in FP32 and release L0C after both writes.
                qr, projection_ready, projection_free = rotary
                m = gm_c_t.origin_shape[0]
                head = block_col // (256 // tile_n)
                tla.set_flag(projection_ready)
                tla.wait_flag(projection_ready)
                if tile_n == 256 or block_col % 2 == 1:
                    qc_cols = tile_n - _KR
                    qc_shape = tla.make_shape(m, qc_cols)
                    qc_dst = tla.get_tile(gm_c_t, tla.make_coord(0, 0), qc_shape)
                    qr_dst = tla.tile_view(qr, tla.make_shape(tile_m, _KR), tla.make_coord(block_row, head))
                    tla.copy(qc_dst, tla.get_tile(acc, tla.make_coord(0, 0), qc_shape))
                    tla.copy(qr_dst, tla.get_tile(acc, tla.make_coord(0, qc_cols), tla.make_shape(m, _KR)))
                else:
                    tla.copy(gm_c_t, acc)
                tla.set_flag(projection_free)
                tla.wait_flag(projection_free)
            elif tla.const_expr(chain is None):
                tla.copy(gm_c_t, acc, tla.params.CopyL0C2DstParams(unit_flag=0b11))
            else:
                # Each Cube produces three heads. Distinct events let its AIVs
                # consume each head independently without a grid-wide join.
                (
                    query_weight,
                    query,
                    a1,
                    b1,
                    b1_next,
                    a0,
                    b0,
                    bf_flags,
                    ready,
                    mad_done,
                    fix_done,
                    b_next_ready,
                    retire,
                ) = chain
                m = gm_c_t.origin_shape[0]
                head_dim = tile_n - _KR
                qc = tla.make_tensor(a1, tla.make_layout_with_tag((m, head_dim), tla.BFloat16, tla.arch.zN))
                qc_acc = tla.get_tile(acc, tla.make_coord(0, 0), tla.make_shape(m, head_dim))
                qr_acc = tla.get_tile(acc, tla.make_coord(0, head_dim), tla.make_shape(m, _KR))
                if tla.const_expr(rotary is not None):
                    qr_gm = tla.tile_view(rotary[0], tla.make_shape(tile_m, _KR), tla.make_coord(block_row, block_col))
                else:
                    qr_gm = tla.get_tile(gm_c_t, tla.make_coord(0, head_dim), tla.make_shape(m, _KR))
                tla.set_flag(mad_done)
                tla.wait_flag(mad_done)
                tla.copy(qr_gm, qr_acc)
                tla.copy(qc, qc_acc)
                tla.set_flag(fix_done)
                phase = block // cores
                if tla.const_expr(released is not None):
                    phase = phase % 3
                if phase == 0:
                    _head_ready(ready[0], c1v1)
                elif phase == 1:
                    _head_ready(ready[1], c1v1)
                else:
                    _head_ready(ready[2], c1v1)
                # MTE2 can fetch the absorption weight while FIX writes this head.
                more_heads = block + cores < blocks
                prefetch = (
                    (gm_b, gm_sb, block_col + cores, next_head_weight, ab0, tile_n, ab1)
                    if tla.const_expr(next_head_weight is not None)
                    else None
                )
                if tla.const_expr(tile_m == 256 or absorb_slot != 0):
                    _absorb_qc_m256(
                        qc,
                        query_weight,
                        query,
                        b1,
                        b1_next,
                        a0,
                        b0,
                        l0c + absorb_slot,
                        bf_flags,
                        block_col,
                        fix_done,
                        b_next_ready,
                        grid_n,
                        block_row * tile_m,
                        retire,
                        more_heads,
                        mad_done,
                        early_absorb,
                        absorb_events,
                        absorb_slot // 192 if absorb_slot else tile_m,
                        block != first if absorb_slot else False,
                        prefetch,
                    )
                else:
                    _absorb_qc(
                        qc,
                        query_weight,
                        query,
                        b1,
                        b1_next,
                        a0,
                        b0,
                        l0c + decode_absorb_slot,
                        bf_flags,
                        block_col,
                        fix_done,
                        b_next_ready,
                        grid_n,
                        block_row * tile_m,
                        retire,
                        more_heads,
                        early_absorb,
                        head_dim,
                        prefetch,
                        block != first if tla.const_expr(decode_absorb_slot != 0) else False,
                        panels,
                    )
                if not more_heads:
                    tla.pipe_barrier(tla.pipes.ALL)


@tla.jit
def _load_next_head_weight(weight, scale, head, l1, ready, cols=256, k_slot=0):
    tile = tla.tile_view(weight, tla.make_shape(256, cols), tla.make_coord(k_slot, head))
    scale_tile = tla.tile_view(scale, tla.make_shape(8, cols), tla.make_coord(k_slot, head))
    tag = tla.arch.nZ if tile.layout_tag in ("ColumnMajor", "nZ") else tla.arch.zN
    b = tla.make_tensor_like(l1[0], tile, tag)
    sb = tla.make_tensor_like(l1[1], scale_tile, tla.arch.nNMxScale)
    tla.copy(b, tile)
    tla.copy(sb, scale_tile)
    if tla.const_expr(ready is not None):
        tla.set_flag(ready)


@tla.jit
def _absorb_qc(
    qc,
    weight,
    query,
    l1b0,
    l1b1,
    l0a,
    l0b,
    l0c,
    flags,
    head,
    qc_ready,
    b_next_ready,
    heads,
    row_start,
    retire,
    more_heads,
    first_preloaded,
    head_dim,
    prefetch,
    wait_writeback=False,
    panels=None,
):
    """Absorb a Qc head, reusing L0B for its 64-wide K panels."""
    b_ready, l0_ready, first_b_free, l0_free = flags
    rows = qc.origin_shape[0]
    gt = tla.make_tensor(
        weight.ptr + head * head_dim * 512,
        tla.make_layout(tla.make_shape(head_dim, 512), tla.make_stride(512, 1), layoutTag=tla.arch.RowMajor),
    )
    out = tla.make_tensor(
        query.ptr + row_start * query.origin_shape[1] + head * (query.origin_shape[1] // heads),
        tla.make_layout(
            tla.make_shape(rows, 512), tla.make_stride(query.origin_shape[1], 1), layoutTag=tla.arch.RowMajor
        ),
    )
    b_layout = tla.make_layout_with_tag((64, 512), tla.BFloat16, tla.arch.zN)
    acc = tla.make_tensor_like(l0c, out)
    if tla.const_expr(panels is not None):
        first_b = tla.make_tensor(panels[0], b_layout)
        second_b = tla.make_tensor(panels[1], b_layout)
        last_b = tla.make_tensor(panels[2], b_layout)
    else:
        first_b = tla.make_tensor(l1b0, b_layout)
        second_b = tla.make_tensor(l1b1, b_layout)
        if not first_preloaded:
            tla.copy(first_b, tla.get_tile(gt, tla.make_coord(0, 0), tla.make_shape(64, 512)))
            tla.set_flag(b_ready)
        tla.copy(second_b, tla.get_tile(gt, tla.make_coord(64, 0), tla.make_shape(64, 512)))
        tla.set_flag(b_next_ready)
    tla.wait_flag(qc_ready)
    l0_q = tla.make_tensor(l0a, tla.make_layout_with_tag((rows, 64), tla.BFloat16, tla.arch.zN))
    l0_w = tla.make_tensor(l0b, tla.make_layout_with_tag((64, 512), tla.BFloat16, tla.arch.nZ))
    tla.copy(l0_q, tla.get_tile(qc, tla.make_coord(0, 0), tla.make_shape(rows, 64)))
    tla.wait_flag(b_ready)
    tla.copy(l0_w, first_b)
    if tla.const_expr(head_dim == 192 and panels is None):
        tla.set_flag(first_b_free)
        tla.wait_flag(first_b_free)
        tla.copy(first_b, tla.get_tile(gt, tla.make_coord(128, 0), tla.make_shape(64, 512)))
        tla.set_flag(b_ready)
    if tla.const_expr(prefetch is not None):
        if more_heads:
            _load_next_head_weight(prefetch[0], prefetch[1], prefetch[2], prefetch[3], prefetch[4], prefetch[5])
            if tla.const_expr(len(prefetch[3]) == 4):
                second = (prefetch[3][2], prefetch[3][3])
                _load_next_head_weight(prefetch[0], prefetch[1], prefetch[2], second, prefetch[6], prefetch[5], 1)
    tla.set_flag(l0_ready)
    tla.wait_flag(l0_ready)
    if wait_writeback:
        # The upper projection owns a different L0C region.
        tla.wait_flag(retire[2])
    tla.mmad(acc, l0_q, l0_w, init_c=True, unit_flag=0b10)
    tla.set_flag(l0_free)
    tla.wait_flag(l0_free)
    tla.copy(l0_q, tla.get_tile(qc, tla.make_coord(0, 64), tla.make_shape(rows, 64)))
    tla.wait_flag(b_next_ready)
    tla.copy(l0_w, second_b)
    if tla.const_expr(head_dim == 192):
        tla.set_flag(l0_ready)
        tla.wait_flag(l0_ready)
        tla.mmad(acc, l0_q, l0_w, init_c=False, unit_flag=0b10)
        tla.set_flag(l0_free)
        tla.wait_flag(l0_free)
        tla.copy(l0_q, tla.get_tile(qc, tla.make_coord(0, 128), tla.make_shape(rows, 64)))
        if tla.const_expr(panels is not None):
            tla.wait_flag(panels[3])
            tla.copy(l0_w, last_b)
        else:
            tla.wait_flag(b_ready)
            tla.copy(l0_w, first_b)
    if more_heads:
        tla.set_flag(retire[0])
    tla.set_flag(l0_ready)
    tla.wait_flag(l0_ready)
    tla.mmad(acc, l0_q, l0_w, init_c=False, unit_flag=0b11)
    if more_heads:
        tla.set_flag(retire[1])
    tla.copy(out, acc, tla.params.CopyL0C2DstParams(unit_flag=0b11))
    if more_heads:
        tla.set_flag(retire[2])


@tla.jit
def _absorb_panel(
    a, l1b, out, l0b, l0c, l0_ready, mad_done, wb_free, wc_free, last, retire, second, more_heads, wait_writeback=False
):
    """Write one N128 panel. The other L0B/L0C slot can overlap its work."""
    b = tla.make_tensor(l0b, tla.make_layout_with_tag((128, 128), tla.BFloat16, tla.arch.nZ))
    acc = tla.make_tensor_like(l0c, out)
    if tla.const_expr(second):
        tla.wait_flag(wb_free)
    tla.copy(b, l1b)
    if tla.const_expr(last):
        if more_heads:
            tla.set_flag(retire[0])
    tla.set_flag(l0_ready)
    tla.wait_flag(l0_ready)
    if tla.const_expr(second):
        tla.wait_flag(wc_free)
    if wait_writeback:
        tla.wait_flag(retire[2])
    tla.mmad(acc, a, b, init_c=True)
    if tla.const_expr(not second):
        tla.set_flag(wb_free)
    if tla.const_expr(last):
        if more_heads:
            tla.set_flag(retire[1])
    tla.set_flag(mad_done)
    tla.wait_flag(mad_done)
    tla.copy(out, acc)
    if tla.const_expr(not second):
        tla.set_flag(wc_free)
    if tla.const_expr(last):
        if more_heads:
            tla.set_flag(retire[2])


@tla.jit
def _absorb_qc_m256(
    qc,
    weight,
    query,
    l1b0,
    l1b1,
    l0a,
    l0b,
    l0c,
    flags,
    head,
    qc_ready,
    b_next_ready,
    heads,
    row_start,
    retire,
    more_heads,
    mad_done,
    first_preloaded,
    events,
    rows_slot,
    wait_writeback,
    prefetch=None,
):
    """Keep Qc in L0A, alternating L0B and L0C for four N128 panels."""
    b_ready, l0_ready, _, _ = flags
    b0_free, b1_free, c0_free, c1_free = events
    rows = qc.origin_shape[0]
    span = query.origin_shape[1]
    gm_weight = tla.make_tensor(
        weight.ptr + head * 128 * 512,
        tla.make_layout(tla.make_shape(128, 512), tla.make_stride(512, 1), layoutTag=tla.arch.RowMajor),
    )
    out = tla.make_tensor(
        query.ptr + row_start * span + head * (span // heads),
        tla.make_layout(tla.make_shape(rows, 512), tla.make_stride(span, 1), layoutTag=tla.arch.RowMajor),
    )
    b_shape = tla.make_shape(128, 256)
    b_layout = tla.make_layout_with_tag((128, 256), tla.BFloat16, tla.arch.zN)
    first_b = tla.make_tensor(l1b0, b_layout)
    second_b = tla.make_tensor(l1b1, b_layout)
    if not first_preloaded:
        tla.copy(first_b, tla.get_tile(gm_weight, tla.make_coord(0, 0), b_shape))
        tla.set_flag(b_ready)
    tla.copy(second_b, tla.get_tile(gm_weight, tla.make_coord(0, 256), b_shape))
    tla.set_flag(b_next_ready)
    if tla.const_expr(prefetch is not None):
        if more_heads:
            _load_next_head_weight(prefetch[0], prefetch[1], prefetch[2], prefetch[3], prefetch[4], prefetch[5])
            if tla.const_expr(len(prefetch[3]) == 4):
                second = (prefetch[3][2], prefetch[3][3])
                _load_next_head_weight(prefetch[0], prefetch[1], prefetch[2], second, prefetch[6], prefetch[5], 1)
    tla.wait_flag(qc_ready)
    a = tla.make_tensor_like(l0a, qc, tla.arch.zN)
    tla.copy(a, qc)
    tla.wait_flag(b_ready)
    panel_shape = tla.make_shape(128, 128)
    out_shape = tla.make_shape(rows, 128)
    b1_ptr = l0b + 128 * 128
    c1_ptr = l0c + rows_slot * 128
    _absorb_panel(
        a,
        tla.get_tile(first_b, tla.make_coord(0, 0), panel_shape),
        tla.get_tile(out, tla.make_coord(0, 0), out_shape),
        l0b,
        l0c,
        l0_ready,
        mad_done,
        b0_free,
        c0_free,
        False,
        retire,
        False,
        more_heads,
        wait_writeback,
    )
    _absorb_panel(
        a,
        tla.get_tile(first_b, tla.make_coord(0, 128), panel_shape),
        tla.get_tile(out, tla.make_coord(0, 128), out_shape),
        b1_ptr,
        c1_ptr,
        l0_ready,
        mad_done,
        b1_free,
        c1_free,
        False,
        retire,
        False,
        more_heads,
    )
    tla.wait_flag(b_next_ready)
    _absorb_panel(
        a,
        tla.get_tile(second_b, tla.make_coord(0, 0), panel_shape),
        tla.get_tile(out, tla.make_coord(0, 256), out_shape),
        l0b,
        l0c,
        l0_ready,
        mad_done,
        b0_free,
        c0_free,
        False,
        retire,
        True,
        more_heads,
    )
    _absorb_panel(
        a,
        tla.get_tile(second_b, tla.make_coord(0, 128), panel_shape),
        tla.get_tile(out, tla.make_coord(0, 384), out_shape),
        b1_ptr,
        c1_ptr,
        l0_ready,
        mad_done,
        b1_free,
        c1_free,
        True,
        retire,
        True,
        more_heads,
    )


@tla.jit
def _bf16_absorb_d192(mm3, weight, query, weight_slots, l1a, l0a, l0b, l0c, flags):
    """Keep one head's Wuk in L1, and reuse each Qc row tile for four output panels."""
    ab_ready, l0_ready, l1_avail, l0_avail = flags
    rows = mm3.origin_shape[0]
    projection_stride = mm3.origin_shape[1]
    query_stride = query.origin_shape[1]
    weight_shape = tla.make_shape(192, 128)
    weight_l1_layout = tla.make_layout_with_tag((192, 128), tla.BFloat16, tla.arch.zN)
    b = tla.make_tensor(l0b, tla.make_layout_with_tag((192, 128), tla.BFloat16, tla.arch.nZ))
    for head in tla.range(tla.arch.block_idx(), 64, tla.arch.block_num()):
        w0, w1, w2, w3 = weight_slots
        if (head // tla.arch.block_num()) % 2 == 1:
            # The upper projection has retired. Its A-slot tails hold a disjoint
            # set of Wuk panels while MTE1 finishes the previous head.
            panel_size = 192 * 128
            w0 = weight_slots[0] + panel_size
            w1 = weight_slots[0] + 2 * panel_size
            w2 = weight_slots[0] + 3 * panel_size
            w3 = weight_slots[2] + panel_size
        head_weights = (w0, w1, w2, w3)
        gm_weight = tla.make_tensor(
            weight.ptr + head * 192 * 512,
            tla.make_layout(tla.make_shape(192, 512), tla.make_stride(512, 1), layoutTag=tla.arch.RowMajor),
        )
        gm_qc = tla.make_tensor(
            mm3.ptr + head * 256,
            tla.make_layout(
                tla.make_shape(rows, 192), tla.make_stride(projection_stride, 1), layoutTag=tla.arch.RowMajor
            ),
        )
        gm_query = tla.make_tensor(
            query.ptr + head * 512,
            tla.make_layout(tla.make_shape(rows, 512), tla.make_stride(query_stride, 1), layoutTag=tla.arch.RowMajor),
        )
        for load_panel in (0, 1, 2, 3):
            load_weight = tla.make_tensor(head_weights[load_panel], weight_l1_layout)
            tla.copy(load_weight, tla.get_tile(gm_weight, tla.make_coord(0, load_panel * 128), weight_shape))

        tla.set_flag(l1_avail)
        tla.set_flag(l0_avail)
        for row in tla.range((rows + 127) // 128):
            src = tla.tile_view(gm_qc, tla.make_shape(128, 192), tla.make_coord(row, 0))
            row_count = src.origin_shape[0]
            a1 = tla.make_tensor(l1a, tla.make_layout_with_tag((row_count, 192), tla.BFloat16, tla.arch.zN))
            a0 = tla.make_tensor_like(l0a, a1, tla.arch.zN)
            tla.wait_flag(l1_avail)
            tla.copy(a1, src)
            tla.set_flag(ab_ready)
            tla.wait_flag(ab_ready)
            tla.wait_flag(l0_avail)
            tla.copy(a0, a1)
            tla.set_flag(l1_avail)
            for panel in (0, 1, 2, 3):
                if tla.const_expr(panel != 0):
                    tla.wait_flag(l0_avail)
                w = tla.make_tensor(head_weights[panel], weight_l1_layout)
                tla.copy(b, w)
                tla.set_flag(l0_ready)
                tla.wait_flag(l0_ready)
                out = tla.tile_view(gm_query, tla.make_shape(128, 128), tla.make_coord(row, panel))
                acc = tla.make_tensor_like(l0c, out)
                tla.mmad(acc, a0, b, init_c=True, unit_flag=0b11)
                tla.set_flag(l0_avail)
                tla.copy(out, acc, tla.params.CopyL0C2DstParams(unit_flag=0b11))
        tla.wait_flag(l1_avail)
        tla.wait_flag(l0_avail)
        # Drain the last panel read before the next head reuses L1 (PR #174).
        tla.pipe_barrier(tla.pipes.ALL)


@tla.jit
def _bf16_tiles(
    mm3, weight, query, l1a, l1b, l0a, l0b, l0c, flags, owned_head=None, tile_m=_TM, tile_n=_TN, tile_k=_TK
):
    """Batched BF16 GEMM. Qc is the leading columns of each head in BF16 MM3."""
    ab_ready, l0_ready, l1_avail, l0_avail = flags
    full_n = mm3.origin_shape[1]
    rows = mm3.origin_shape[0]
    weight_k = weight.origin_shape[0]
    n_dim = weight.origin_shape[1]
    head_dim = (_KR * weight_k) // (full_n - weight_k)
    heads = weight_k // head_dim
    span = head_dim + _KR
    dtype_a = mm3.ptr.dtype
    grid_m = (rows + tile_m - 1) // tile_m
    grid_n = (n_dim + tile_n - 1) // tile_n
    per_head = grid_m * grid_n
    if tla.const_expr(owned_head is None):
        first = tla.arch.block_idx()
        total = heads * per_head
        step = tla.arch.block_num()
    else:
        first = owned_head * per_head
        total = first + per_head
        step = 1
    for block in tla.range(first, total, step):
        head = block // per_head
        inner = block - head * per_head
        block_row = inner // grid_n
        block_col = inner - block_row * grid_n
        gm_a = tla.make_tensor(
            mm3.ptr + head * span,
            tla.make_layout(
                tla.make_shape(rows, head_dim),
                tla.make_stride(full_n, 1),
                origin_shape=tla.make_shape(rows, head_dim),
                layoutTag=tla.arch.RowMajor,
            ),
        )
        gm_b = tla.make_tensor(
            weight.ptr + head * head_dim * n_dim,
            tla.make_layout(
                tla.make_shape(head_dim, n_dim),
                tla.make_stride(n_dim, 1),
                origin_shape=tla.make_shape(head_dim, n_dim),
                layoutTag=tla.arch.RowMajor,
            ),
        )
        gm_c = tla.make_tensor(
            query.ptr + head * (query.origin_shape[1] // heads),
            tla.make_layout(
                tla.make_shape(rows, n_dim),
                tla.make_stride(query.origin_shape[1], 1),
                origin_shape=tla.make_shape(rows, n_dim),
                layoutTag=tla.arch.RowMajor,
            ),
        )
        k_tiles = (head_dim + tile_k - 1) // tile_k
        gm_c_t = tla.tile_view(gm_c, tla.make_shape(tile_m, tile_n), tla.make_coord(block_row, block_col))
        acc = tla.make_tensor_like(l0c, gm_c_t)
        tla.set_flag(l1_avail)
        tla.set_flag(l0_avail)
        for kk in tla.range(0, k_tiles, 1):
            gm_a_t = tla.tile_view(gm_a, tla.make_shape(tile_m, tile_k), tla.make_coord(block_row, kk))
            gm_b_t = tla.tile_view(gm_b, tla.make_shape(tile_k, tile_n), tla.make_coord(kk, block_col))
            m_valid = gm_a_t.origin_shape[0]
            n_valid = gm_b_t.origin_shape[1]
            k_valid = gm_a_t.origin_shape[1]
            k_l0 = (k_valid + 63) // 64 * 64
            t_l1a = tla.make_tensor(l1a, tla.make_layout_with_tag((m_valid, k_l0), dtype_a, tla.arch.zN))
            t_l1b = tla.make_tensor(l1b, tla.make_layout_with_tag((k_l0, n_valid), dtype_a, tla.arch.zN))
            tla.wait_flag(l1_avail)
            tla.copy(tla.tile_view(t_l1a, tla.make_shape(m_valid, k_valid), tla.make_coord(0, 0)), gm_a_t)
            tla.copy(tla.tile_view(t_l1b, tla.make_shape(k_valid, n_valid), tla.make_coord(0, 0)), gm_b_t)
            if k_l0 > k_valid:
                tla.get_tile(t_l1a, tla.make_coord(0, k_valid), tla.make_shape(m_valid, k_l0 - k_valid)).fill(0)
                tla.get_tile(t_l1b, tla.make_coord(k_valid, 0), tla.make_shape(k_l0 - k_valid, n_valid)).fill(0)
            tla.set_flag(ab_ready)
            tla.wait_flag(ab_ready)
            t_l0a = tla.make_tensor_like(l0a, t_l1a, tla.arch.zN)
            t_l0b = tla.make_tensor_like(l0b, t_l1b, tla.arch.nZ)
            tla.wait_flag(l0_avail)
            tla.copy(t_l0a, t_l1a)
            tla.copy(t_l0b, t_l1b)
            tla.set_flag(l1_avail)
            tla.set_flag(l0_ready)
            tla.wait_flag(l0_ready)
            tla.mmad(
                acc,
                t_l0a,
                t_l0b,
                init_c=(kk == 0),
                unit_flag=0b11 if kk == k_tiles - 1 else 0b10,
            )
            tla.set_flag(l0_avail)
        tla.wait_flag(l1_avail)
        tla.wait_flag(l0_avail)
        tla.copy(gm_c_t, acc, tla.params.CopyL0C2DstParams(unit_flag=0b11))


@tla.jit
def _pack_fp8_64(reg, ub_bytes):
    """Cast 64 lanes and pack every fourth byte of the register into UB."""
    cast = tla.params.CastParams(
        reg_slot=tla.params.RegSlot.ZERO,
        sat_mode=tla.params.SatMode.NOSAT,
        round_mode=tla.params.RoundMode.CAST_RINT,
    )
    pack = tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_PACK4_B32)
    ub_bytes.store(reg.to(tla.Float8E4M3FN, cast), pack)


def _lane64(tensor, chunk):
    return tla.tile_view(tensor, tla.make_shape(1, 64), tla.make_coord(0, chunk))


def _fp8_piece(base, chunk):
    """A 64-byte piece with its own (1, 64) view. Pieces of a wide FP8 tile store NaNs."""
    return tla.make_tensor(
        base + chunk * 64,
        tla.make_layout(tla.make_shape(1, 64), tla.make_stride(64, 1)),
    )


@tla.jit
def _prepare_norm_params(gamma_q, gamma_kv, scalars, q_gamma, kv_gamma, q_params, kv_params, width):
    """Load both sets of RMSNorm parameters during the input projections."""
    q_eps, q_alpha, q_inv = q_params
    kv_eps, kv_alpha, kv_inv = kv_params
    with tla.vec.func(mode="simt", thread_block_dim=_THREADS):
        tid, _, _ = tla.arch.thread_idx()
        for col in tla.range(tid, width, _THREADS):
            q_gamma[col] = gamma_q[col].to(tla.Float32)
        for kv_col in tla.range(tid, _KV, _THREADS):
            kv_gamma[kv_col] = gamma_kv[kv_col].to(tla.Float32)
        if tid < 64:
            q_eps[0, tid] = scalars[0]
            kv_eps[0, tid] = scalars[1]
            q_alpha[0, tid] = scalars[2]
            kv_alpha[0, tid] = scalars[3]
            q_inv[0, tid] = scalars[4]
            kv_inv[0, tid] = scalars[5]


def _mx_inv(amax):
    """1/scale for one broadcast amax. Zero groups use inverse 0 and code 0."""
    mask_i = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Int32)
    mask_f = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
    bits = amax.bitcast(tla.Int32)
    exp_field = tla.shift_right(bits, 23, mask=mask_i)
    code = tla.sub(exp_field, tla.full(8, dtype=tla.Int32), mask=mask_i)
    pos = tla.cmp(amax, tla.full(0.0, dtype=tla.Float32), "gt", mask=mask_f)
    code = tla.where(pos, code, tla.full(0, dtype=tla.Int32))
    scale_bits = tla.mul(code, tla.full(8388608, dtype=tla.Int32), mask=mask_i)
    scale = scale_bits.bitcast(tla.Float32)
    inv = tla.div(tla.full(1.0, dtype=tla.Float32), scale, mask=mask_f)
    inv = tla.where(pos, inv, tla.full(0.0, dtype=tla.Float32))
    return code, inv


@tla.jit
def _dense_rows(tensor, rows, width):
    return tla.make_tensor(
        tensor.ptr,
        tla.make_layout(tla.make_shape(rows, width), tla.make_stride(width, 1), layoutTag=tla.arch.RowMajor),
    )


@tla.jit
def _simt_row(tensor, row):
    """SIMT accepts a fixed-width GM row, but not its dynamically sized parent."""
    width = tensor.origin_shape[1]
    return tla.make_tensor(
        tensor.ptr + row * width,
        tla.make_layout(tla.make_shape(1, width), tla.make_stride(width, 1), layoutTag=tla.arch.RowMajor),
    )


@tla.jit
def _simd_query_quant(
    mm1,
    ub_row,
    ub_gamma,
    ub_f8,
    ub_eps,
    ub_alpha,
    ub_inv,
    scratch,
    codes,
    query_fp8,
    scale_u8,
    columns,
    partial,
    vectors,
    combine_groups,
    round_query,
):
    """RMSNorm and MX quant of one query row, held in UB."""
    aiv = tla.arch.block_idx() * vectors + tla.arch.sub_block_idx()
    nav = tla.arch.block_num() * vectors
    rows = mm1.origin_shape[0]
    chunks = columns // 64
    row_f = tla.make_tensor(
        ub_row.ptr,
        tla.make_layout(tla.make_shape(1, columns), tla.make_stride(columns, 1)),
    )
    gamma = tla.make_tensor(
        ub_gamma.ptr,
        tla.make_layout(tla.make_shape(1, columns), tla.make_stride(columns, 1)),
    )
    row_o = tla.make_tensor(
        ub_f8.ptr,
        tla.make_layout(tla.make_shape(1, columns), tla.make_stride(columns, 1)),
    )
    for row_i in tla.range(aiv, rows, nav):
        gm_f = tla.get_tile(mm1, tla.make_coord(row_i, 0), tla.make_shape(1, columns))
        gm_o = tla.get_tile(query_fp8, tla.make_coord(row_i, 0), tla.make_shape(1, columns))
        tla.copy(row_f, gm_f)
        if tla.const_expr(partial is not None):
            gm_partial = tla.get_tile(mm1, tla.make_coord(row_i, columns), tla.make_shape(1, columns))
            tla.copy(tla.get_tile(partial, tla.make_coord(0, 0), tla.make_shape(1, columns)), gm_partial)
        tla.pipe_barrier(tla.pipes.ALL)
        with tla.vec.func(mode="simd"):
            mask = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
            half, _ = tla.update_mask(32, dtype=tla.Float32)
            rotate = tla.arange(32, dtype=tla.Int32)
            eps_v = _lane64(ub_eps, 0).load()
            alpha_v = _lane64(ub_alpha, 0).load()
            inv_n = _lane64(ub_inv, 0).load()
            acc = tla.full(0.0, dtype=tla.Float32)
            for chunk_s in tla.range(chunks):
                value = _lane64(row_f, chunk_s).load()
                if tla.const_expr(partial is not None):
                    value = tla.add(value, _lane64(partial, chunk_s).load(), mask=mask)
                acc = tla.add(acc, tla.mul(value, value, mask=mask), mask=mask)
            total = tla.full(acc.reduce(tla.ReductionOp.ADD, mask=mask), dtype=tla.Float32)
            mean_sq = tla.mul(total, inv_n, mask=mask)
            rstd = tla.div(
                tla.full(1.0, dtype=tla.Float32),
                tla.sqrt(tla.add(mean_sq, eps_v, mask=mask), mask=mask),
                mask=mask,
            )
            for chunk_w in tla.range(chunks):
                raw = _lane64(row_f, chunk_w).load()
                if tla.const_expr(partial is not None):
                    raw = tla.add(raw, _lane64(partial, chunk_w).load(), mask=mask)
                weight = _lane64(gamma, chunk_w).load()
                scaled = tla.mul(tla.mul(tla.mul(raw, rstd, mask=mask), weight, mask=mask), alpha_v, mask=mask)
                if tla.const_expr(round_query):
                    # Prolog V3 rounds QueryNorm to BF16 before deriving both the MX
                    # exponents and the FP8 payload. Keep the round-trip in registers.
                    narrow = tla.params.CastParams(
                        reg_slot=tla.params.RegSlot.ZERO,
                        sat_mode=tla.params.SatMode.NOSAT,
                        round_mode=tla.params.RoundMode.CAST_RINT,
                    )
                    widen = tla.params.CastParams(reg_slot=tla.params.RegSlot.ZERO)
                    scaled = scaled.to(tla.BFloat16, narrow, mask=mask).to(tla.Float32, widen)
                absl = tla.abs(scaled)
                amax0 = tla.full(absl.reduce(tla.ReductionOp.MAX, mask=half), dtype=tla.Float32)
                high = tla.gather(absl, rotate)
                amax1 = tla.full(high.reduce(tla.ReductionOp.MAX, mask=half), dtype=tla.Float32)
                if tla.const_expr(combine_groups):
                    code, inverse = _mx_inv(tla.where(half, amax0, amax1))
                    merged = tla.mul(scaled, inverse, mask=mask)
                else:
                    code0, inv0 = _mx_inv(amax0)
                    code1, inv1 = _mx_inv(amax1)
                    low_q = tla.mul(scaled, inv0, mask=mask)
                    high_q = tla.mul(tla.gather(scaled, rotate), inv1, mask=mask)
                    placed = tla.gather(high_q, rotate)
                    merged = tla.where(half, low_q, placed)
                merged = tla.max(merged, tla.full(-448.0, dtype=tla.Float32), mask=mask)
                merged = tla.min(merged, tla.full(448.0, dtype=tla.Float32), mask=mask)
                _pack_fp8_64(merged, _fp8_piece(ub_f8.ptr, chunk_w))
                if tla.const_expr(combine_groups):
                    tla.make_tensor(
                        codes.ptr + chunk_w * 64,
                        tla.make_layout(tla.make_shape(64), tla.make_stride(1)),
                    ).store(code)
                else:
                    tla.make_tensor(
                        codes.ptr + (chunk_w * 2) * 64,
                        tla.make_layout(tla.make_shape(64), tla.make_stride(1)),
                    ).store(code0)
                    tla.make_tensor(
                        codes.ptr + (chunk_w * 2 + 1) * 64,
                        tla.make_layout(tla.make_shape(64), tla.make_stride(1)),
                    ).store(code1)
        tla.pipe_barrier(tla.pipes.ALL)
        # The DMA reads FP8 bytes while the SIMT store reads the separate codes.
        # The next row's read barrier also protects both buffers before reuse.
        tla.copy(gm_o, row_o)
        scale_row = _simt_row(scale_u8, row_i)
        with tla.vec.func(mode="simt", thread_block_dim=_THREADS):
            tid_s, _, _ = tla.arch.thread_idx()
            groups = columns // 32
            if tid_s < groups:
                scale_row[0, tid_s] = codes[tid_s * (32 if combine_groups else 64)].to(tla.UInt8)


@tla.jit
def _simd_kv_cache(
    mm2,
    sin,
    cos,
    index,
    cache,
    ub_row,
    ub_gamma,
    params,
    scratch,
    codes,
    pack,
    partial,
    vectors,
    page,
    stride,
    capacity,
):
    """RMSNorm, per-128 quant and the 656-byte cache pack from one UB row."""
    aiv = tla.arch.block_idx() * vectors + tla.arch.sub_block_idx()
    nav = tla.arch.block_num() * vectors
    rows = mm2.origin_shape[0]
    ub_eps, ub_alpha, ub_inv = params
    row_f = tla.make_tensor(
        ub_row.ptr,
        tla.make_layout(tla.make_shape(1, _KV + _KR), tla.make_stride(_KV + _KR, 1)),
    )
    gamma = tla.make_tensor(
        ub_gamma.ptr,
        tla.make_layout(tla.make_shape(1, _KV), tla.make_stride(_KV, 1)),
    )
    pack_f8 = tla.recast_ptr(pack.ptr, dtype=tla.Float8E4M3FN)
    for row_i in tla.range(aiv, rows, nav):
        sin_row = _simt_row(sin, row_i)
        cos_row = _simt_row(cos, row_i)
        if tla.const_expr(page > 0):
            # Keep the int64 bounds check ahead of narrowing to reject wrapped or padded slots.
            logical = index[row_i].to(tla.Int64)
            slot = tla.Int32(-1)
            limit = tla.Int64(capacity)
            if logical >= tla.Int64(0) and logical < limit:
                row = logical.to(tla.Int32)
                slot = row // page * stride + row % page
        else:
            slot = index[row_i].to(tla.Int32)
        gm_f = tla.get_tile(mm2, tla.make_coord(row_i, 0), tla.make_shape(1, _KV + _KR))
        tla.copy(row_f, gm_f)
        if tla.const_expr(partial is not None):
            panel = tla.get_tile(partial, tla.make_coord(0, 0), tla.make_shape(1, _KV + _KR))
            gm_partial = tla.get_tile(mm2, tla.make_coord(row_i, _KV + _KR), tla.make_shape(1, _KV + _KR))
            tla.copy(panel, gm_partial)
        tla.pipe_barrier(tla.pipes.ALL)
        with tla.vec.func(mode="simd"):
            mask = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
            eps_v = _lane64(ub_eps, 0).load()
            alpha_v = _lane64(ub_alpha, 0).load()
            inv_n = _lane64(ub_inv, 0).load()
            acc = tla.full(0.0, dtype=tla.Float32)
            for chunk_s in tla.range(8):
                value = _lane64(row_f, chunk_s).load()
                if tla.const_expr(partial is not None):
                    value = tla.add(value, _lane64(partial, chunk_s).load(), mask=mask)
                acc = tla.add(acc, tla.mul(value, value, mask=mask), mask=mask)
            total = tla.full(acc.reduce(tla.ReductionOp.ADD, mask=mask), dtype=tla.Float32)
            rstd = tla.div(
                tla.full(1.0, dtype=tla.Float32),
                tla.sqrt(tla.add(tla.mul(total, inv_n, mask=mask), eps_v, mask=mask), mask=mask),
                mask=mask,
            )
            for tile in tla.range(4):
                raw0 = _lane64(row_f, tile * 2).load()
                raw1 = _lane64(row_f, tile * 2 + 1).load()
                if tla.const_expr(partial is not None):
                    raw0 = tla.add(raw0, _lane64(partial, tile * 2).load(), mask=mask)
                    raw1 = tla.add(raw1, _lane64(partial, tile * 2 + 1).load(), mask=mask)
                g0 = _lane64(gamma, tile * 2).load()
                g1 = _lane64(gamma, tile * 2 + 1).load()
                s0 = tla.mul(tla.mul(tla.mul(raw0, rstd, mask=mask), g0, mask=mask), alpha_v, mask=mask)
                s1 = tla.mul(tla.mul(tla.mul(raw1, rstd, mask=mask), g1, mask=mask), alpha_v, mask=mask)
                m0 = tla.full(tla.abs(s0).reduce(tla.ReductionOp.MAX, mask=mask), dtype=tla.Float32)
                m1 = tla.full(tla.abs(s1).reduce(tla.ReductionOp.MAX, mask=mask), dtype=tla.Float32)
                amax = tla.max(tla.max(m0, m1, mask=mask), tla.full(1.0e-4, dtype=tla.Float32), mask=mask)
                inv = tla.div(tla.full(448.0, dtype=tla.Float32), amax, mask=mask)
                q0 = tla.min(
                    tla.max(tla.mul(s0, inv, mask=mask), tla.full(-448.0, dtype=tla.Float32), mask=mask),
                    tla.full(448.0, dtype=tla.Float32),
                    mask=mask,
                )
                q1 = tla.min(
                    tla.max(tla.mul(s1, inv, mask=mask), tla.full(-448.0, dtype=tla.Float32), mask=mask),
                    tla.full(448.0, dtype=tla.Float32),
                    mask=mask,
                )
                _lane64(row_f, tile * 2).store(q0)
                _lane64(row_f, tile * 2 + 1).store(q1)
                tla.make_tensor(
                    codes.ptr + tile * 64,
                    tla.make_layout(tla.make_shape(64), tla.make_stride(1)),
                ).store(tla.div(amax, tla.full(448.0, dtype=tla.Float32), mask=mask).bitcast(tla.Int32))
        tla.pipe_barrier(tla.pipes.ALL)
        with tla.vec.func(mode="simd"):
            _pack_fp8_64(_lane64(row_f, 0).load(), scratch)
        tla.pipe_barrier(tla.pipes.ALL)
        with tla.vec.func(mode="simd"):
            for chunk_p in tla.range(8):
                _pack_fp8_64(_lane64(row_f, chunk_p).load(), _fp8_piece(pack_f8, chunk_p))
        tla.pipe_barrier(tla.pipes.ALL)
        with tla.vec.func(mode="simt", thread_block_dim=_THREADS):
            tid, _, _ = tla.arch.thread_idx()
            if tid < 4:
                scale_bits = codes[tid * 64].bitcast(tla.UInt32)
                pack[640 + tid * 4] = (scale_bits % tla.UInt32(256)).to(tla.UInt8)
                pack[640 + tid * 4 + 1] = ((scale_bits // tla.UInt32(256)) % tla.UInt32(256)).to(tla.UInt8)
                pack[640 + tid * 4 + 2] = ((scale_bits // tla.UInt32(65536)) % tla.UInt32(256)).to(tla.UInt8)
                pack[640 + tid * 4 + 3] = (scale_bits // tla.UInt32(16777216)).to(tla.UInt8)
            if tid < _HALF:
                even = row_f[0, _KV + tid * 2]
                odd = row_f[0, _KV + tid * 2 + 1]
                if tla.const_expr(partial is not None):
                    even = even + partial[0, _KV + tid * 2]
                    odd = odd + partial[0, _KV + tid * 2 + 1]
                lower = even * cos_row[0, tid].to(tla.Float32) - odd * sin_row[0, tid].to(tla.Float32)
                upper = even * sin_row[0, _HALF + tid].to(tla.Float32) + odd * cos_row[0, _HALF + tid].to(tla.Float32)
                low_bits = lower.to(tla.BFloat16).bitcast(tla.UInt16)
                up_bits = upper.to(tla.BFloat16).bitcast(tla.UInt16)
                pack[_KV + tid * 2] = (low_bits % tla.UInt16(256)).to(tla.UInt8)
                pack[_KV + tid * 2 + 1] = (low_bits // tla.UInt16(256)).to(tla.UInt8)
                pack[_KV + _KR + tid * 2] = (up_bits % tla.UInt16(256)).to(tla.UInt8)
                pack[_KV + _KR + tid * 2 + 1] = (up_bits // tla.UInt16(256)).to(tla.UInt8)
            tla.arch.sync_threads()
            if slot >= 0:
                for byte_s in tla.range(tid, _CACHE, _THREADS):
                    cache[slot, byte_s] = pack[byte_s]
        # The next token reuses this UB pack. Drain the cache store first.
        tla.pipe_barrier(tla.pipes.ALL)


@tla.jit
def _norm_quant_query(
    mm1,
    query_u8,
    scale_u8,
    ub_f32,
    ub_f8,
    scratch,
    ub_gamma,
    ub_eps,
    ub_alpha,
    ub_inv,
    codes,
    partial,
    vectors,
    combine_groups,
    round_query,
):
    rows = mm1.origin_shape[0]
    width = query_u8.origin_shape[1]
    q_fp8 = tla.make_tensor(
        tla.recast_ptr(query_u8.ptr, dtype=tla.Float8E4M3FN),
        tla.make_layout(
            tla.make_shape(rows, width),
            tla.make_stride(width, 1),
            origin_shape=tla.make_shape(rows, width),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    _simd_query_quant(
        mm1,
        ub_f32,
        ub_gamma,
        ub_f8,
        ub_eps,
        ub_alpha,
        ub_inv,
        scratch,
        codes,
        q_fp8,
        scale_u8,
        width,
        partial,
        vectors,
        combine_groups,
        round_query,
    )


@tla.jit
def _store_rope_d192(rotary, sin, cos, query_rope, ub_fp, ub_trig):
    """Rotate packed FP32 columns with one 32-lane group per head."""
    aiv = tla.arch.block_idx() * 2 + tla.arch.sub_block_idx()
    nav = tla.arch.block_num() * 2
    rows, width = rotary.origin_shape
    packed = tla.make_tensor(
        ub_fp.ptr,
        tla.make_layout(tla.make_shape(64, _KR), tla.make_stride(_KR, 1), layoutTag=tla.arch.RowMajor),
    )
    for row in tla.range(aiv, rows, nav):
        rope_row = _simt_row(query_rope, row)
        tla.copy(
            tla.get_tile(ub_fp, tla.make_coord(0, 0), tla.make_shape(1, width)),
            tla.get_tile(rotary, tla.make_coord(row, 0), tla.make_shape(1, width)),
        )
        tla.copy(
            tla.get_tile(ub_trig, tla.make_coord(0, 0), tla.make_shape(1, _KR)),
            tla.get_tile(sin, tla.make_coord(row, 0), tla.make_shape(1, _KR)),
        )
        tla.copy(
            tla.get_tile(ub_trig, tla.make_coord(0, _KR), tla.make_shape(1, _KR)),
            tla.get_tile(cos, tla.make_coord(row, 0), tla.make_shape(1, _KR)),
        )
        tla.pipe_barrier(tla.pipes.ALL)
        with tla.vec.func(mode="simt", thread_block_dim=_THREADS):
            tid, _, _ = tla.arch.thread_idx()
            lane = tid % _HALF
            for first_head in tla.range(0, 64, 4):
                head = first_head + tid // _HALF
                dst = head * _KR + lane
                even = packed[head, lane * 2]
                odd = packed[head, lane * 2 + 1]
                lower = even * ub_trig[0, _KR + lane].to(tla.Float32) - odd * ub_trig[0, lane].to(tla.Float32)
                upper = even * ub_trig[0, lane + _HALF].to(tla.Float32) + odd * ub_trig[0, _KR + _HALF + lane].to(
                    tla.Float32
                )
                rope_row[0, dst] = lower.to(tla.BFloat16)
                rope_row[0, dst + _HALF] = upper.to(tla.BFloat16)
        tla.pipe_barrier(tla.pipes.ALL)


@tla.jit
def _rotate_short_d192(rotary, sin, cos, query_rope, ub_fp, ub_trig, head):
    """Apply the generic D192 SIMT arithmetic as soon as one head is ready."""
    rows, _ = rotary.origin_shape
    # SIMT needs static UB shapes. Only the live rows are copied.
    tile_rows = 16
    layout = tla.make_layout(tla.make_shape(tile_rows, _KR), tla.make_stride(_KR, 1), layoutTag=tla.arch.RowMajor)
    values = tla.make_tensor(ub_fp.ptr, layout)
    sine = tla.make_tensor(ub_trig.ptr, layout)
    cosine = tla.make_tensor(ub_trig.ptr + tile_rows * _KR, layout)
    out = tla.make_tensor(tla.recast_ptr(ub_fp.ptr + tile_rows * _KR, dtype=tla.BFloat16), layout)
    shape = tla.make_shape(rows, _KR)
    origin = tla.make_coord(0, 0)
    col = tla.make_coord(0, head * _KR)
    tla.copy(tla.get_tile(values, origin, shape), tla.get_tile(rotary, col, shape))
    tla.copy(tla.get_tile(sine, origin, shape), tla.get_tile(sin, origin, shape))
    tla.copy(tla.get_tile(cosine, origin, shape), tla.get_tile(cos, origin, shape))
    tla.pipe_barrier(tla.pipes.ALL)
    with tla.vec.func(mode="simt", thread_block_dim=_THREADS):
        tid, _, _ = tla.arch.thread_idx()
        lane = tid % _HALF
        for row in tla.range(tid // _HALF, rows, _THREADS // _HALF):
            even = values[row, lane * 2]
            odd = values[row, lane * 2 + 1]
            lower = even * cosine[row, lane].to(tla.Float32) - odd * sine[row, lane].to(tla.Float32)
            upper = even * sine[row, lane + _HALF].to(tla.Float32) + odd * cosine[row, lane + _HALF].to(tla.Float32)
            out[row, lane] = lower.to(tla.BFloat16)
            out[row, lane + _HALF] = upper.to(tla.BFloat16)
    tla.pipe_barrier(tla.pipes.ALL)
    tla.copy(tla.get_tile(query_rope, col, shape), tla.get_tile(out, origin, shape))
    tla.pipe_barrier(tla.pipes.ALL)


@tla.jit
def _store_rope(mm3, sin, cos, weight_uk, query_rope, ub_fp, ub_trig):
    """Rotate BF16 MM3 columns and store directly in the requested output layout."""
    aiv = tla.arch.block_idx() * 2 + tla.arch.sub_block_idx()
    nav = tla.arch.block_num() * 2
    rows, width = mm3.origin_shape
    weight_k = weight_uk.origin_shape[0]
    heads = (width - weight_k) // _KR
    head_dim = weight_k // heads
    span = head_dim + _KR
    out_dim = query_rope.origin_shape[1] // heads
    rope_offset = out_dim - _KR
    row_bf = tla.make_tensor(
        tla.recast_ptr(ub_fp.ptr, dtype=tla.BFloat16),
        tla.make_layout(tla.make_shape(1, 49152), tla.make_stride(49152, 1)),
    )
    for row in tla.range(aiv, rows, nav):
        rope_row = _simt_row(query_rope, row)
        tla.copy(
            tla.get_tile(row_bf, tla.make_coord(0, 0), tla.make_shape(1, width)),
            tla.get_tile(mm3, tla.make_coord(row, 0), tla.make_shape(1, width)),
        )
        tla.copy(
            tla.get_tile(ub_trig, tla.make_coord(0, 0), tla.make_shape(1, _KR)),
            tla.get_tile(sin, tla.make_coord(row, 0), tla.make_shape(1, _KR)),
        )
        tla.copy(
            tla.get_tile(ub_trig, tla.make_coord(0, _KR), tla.make_shape(1, _KR)),
            tla.get_tile(cos, tla.make_coord(row, 0), tla.make_shape(1, _KR)),
        )
        tla.pipe_barrier(tla.pipes.ALL)
        with tla.vec.func(mode="simt", thread_block_dim=_THREADS):
            tid, _, _ = tla.arch.thread_idx()
            for head in tla.range(0, heads, 1):
                if tid < _HALF:
                    qr = head * span + head_dim
                    dst = head * out_dim + rope_offset + tid
                    even = row_bf[0, qr + tid * 2].to(tla.Float32)
                    odd = row_bf[0, qr + tid * 2 + 1].to(tla.Float32)
                    lower = even * ub_trig[0, _KR + tid].to(tla.Float32) - odd * ub_trig[0, tid].to(tla.Float32)
                    upper = even * ub_trig[0, tid + _HALF].to(tla.Float32) + odd * ub_trig[0, _KR + _HALF + tid].to(
                        tla.Float32
                    )
                    rope_row[0, dst] = lower.to(tla.BFloat16)
                    rope_row[0, dst + _HALF] = upper.to(tla.BFloat16)
        tla.pipe_barrier(tla.pipes.ALL)


@tla.jit
def _rotate_owned_head(
    mm3,
    sin,
    cos,
    query_rope,
    ub_fp,
    ub_trig,
    head,
    vectors,
    heads=96,
    row0=0,
    tile_rows=None,
    trig_rows=32,
    head_dim=128,
):
    """Rotate one produced head, with each AIV owning half the token rows."""
    rows, width = mm3.origin_shape
    if tla.const_expr(tile_rows is not None):
        rows = tile_rows
    out_width = query_rope.origin_shape[1]
    span = out_width // heads
    rows_per_vec = (rows + vectors - 1) // vectors
    local_start = tla.arch.sub_block_idx() * rows_per_vec
    first = row0 + local_start
    local_rows = tla.as_numeric(rows_per_vec)
    if local_start + local_rows > rows:
        local_rows = rows - local_start
    if local_rows > 0:
        shape = tla.make_shape(local_rows, _KR)
        stride = tla.make_stride(_KR, 1)
        ub = tla.make_tensor(tla.recast_ptr(ub_fp.ptr, dtype=tla.BFloat16), tla.make_layout(shape, stride))
        sin_ub = tla.make_tensor(ub_trig.ptr, tla.make_layout(shape, stride))
        cos_ub = tla.make_tensor(ub_trig.ptr + trig_rows * _KR, tla.make_layout(shape, stride))
        if tla.const_expr(head_dim == 192):
            src_ptr = mm3.ptr + first * width + head * _KR
            values_ub = tla.make_tensor(ub_fp.ptr + trig_rows * _KR, tla.make_layout(shape, stride))
        else:
            src_ptr = mm3.ptr + first * width + head * (head_dim + _KR) + head_dim
            values_ub = ub
        src = tla.make_tensor(
            src_ptr,
            tla.make_layout(shape, tla.make_stride(width, 1), layoutTag=tla.arch.RowMajor),
        )
        dst = tla.make_tensor(
            query_rope.ptr + (first * out_width + head * span + span - _KR),
            tla.make_layout(shape, tla.make_stride(out_width, 1), layoutTag=tla.arch.RowMajor),
        )
        tla.copy(values_ub, src)
        tla.copy(sin_ub, tla.get_tile(sin, tla.make_coord(first, 0), shape))
        tla.copy(cos_ub, tla.get_tile(cos, tla.make_coord(first, 0), shape))
        tla.pipe_barrier(tla.pipes.ALL)
        with tla.vec.func(mode="simd"):
            even_slot = tla.params.CastParams(reg_slot=tla.params.RegSlot.ZERO)
            odd_slot = tla.params.CastParams(reg_slot=tla.params.RegSlot.ONE)
            bf16_cast = tla.params.CastParams(
                reg_slot=tla.params.RegSlot.ZERO,
                sat_mode=tla.params.SatMode.NOSAT,
                round_mode=tla.params.RoundMode.CAST_RINT,
            )
            unpack = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_UNPACK_B16)
            pack = tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_PACK_B32)
            active, _ = tla.update_mask(_HALF, dtype=tla.Float32)
            store_mask, _ = tla.update_mask(_KR, dtype=tla.BFloat16)
            upper_lanes = tla.arange(_HALF, dtype=tla.Int32)
            for row in tla.range(local_rows):
                sin_low = (
                    tla.get_tile(sin_ub, tla.make_coord(row, 0), tla.make_shape(1, _KR))
                    .load(unpack)
                    .to(tla.Float32, even_slot)
                )
                cos_low = (
                    tla.get_tile(cos_ub, tla.make_coord(row, 0), tla.make_shape(1, _KR))
                    .load(unpack)
                    .to(tla.Float32, even_slot)
                )
                sin_high = tla.gather(sin_low, upper_lanes)
                cos_high = tla.gather(cos_low, upper_lanes)
                values = tla.get_tile(values_ub, tla.make_coord(row, 0), tla.make_shape(1, _KR)).load()
                if tla.const_expr(head_dim == 192):
                    lanes = tla.arange(dtype=tla.Int32)
                    pairs = tla.add(lanes, lanes)
                    # Register gathers do not accept a mask. The RoPE arithmetic
                    # below uses only the low 32 lanes (pairs 0/1 through 62/63).
                    even = tla.gather(values, pairs)
                    odd = tla.gather(values, tla.add(pairs, tla.full(1, dtype=tla.Int32)))
                else:
                    even = values.to(tla.Float32, even_slot)
                    odd = values.to(tla.Float32, odd_slot)
                low = tla.sub(tla.mul(even, cos_low, mask=active), tla.mul(odd, sin_low, mask=active), mask=active)
                high = tla.add(tla.mul(even, sin_high, mask=active), tla.mul(odd, cos_high, mask=active), mask=active)
                dst_low = tla.get_tile(ub, tla.make_coord(row, 0), tla.make_shape(1, _HALF))
                dst_high = tla.get_tile(ub, tla.make_coord(row, _HALF), tla.make_shape(1, _HALF))
                dst_low.store(low.to(tla.BFloat16, bf16_cast, mask=active), pack, mask=store_mask)
                dst_high.store(high.to(tla.BFloat16, bf16_cast, mask=active), pack, mask=store_mask)
        tla.pipe_barrier(tla.pipes.ALL)
        tla.copy(dst, ub)
        tla.pipe_barrier(tla.pipes.ALL)


@tla.jit
def _nz_from_storage(storage):
    k = storage.origin_shape[1] // 32
    n = storage.origin_shape[0] * 32
    return tla.make_tensor(
        storage.ptr,
        tla.make_layout(
            tla.make_shape((16, k // 16), (32, n // 32)),
            tla.make_stride((32, 512), (1, k * 32)),
            origin_shape=tla.make_shape(k, n),
            layoutTag=tla.arch.zN,
        ),
    )


def _mla_prolog_kernel(
    token_x: tla.Tensor,
    weight_dq: tla.Tensor,
    weight_dkv: tla.Tensor,
    weight_uq: tla.Tensor,
    weight_uk: tla.Tensor,
    scale_x: tla.Tensor,
    scale_dq: tla.Tensor,
    scale_dkv: tla.Tensor,
    scale_uq: tla.Tensor,
    gamma_q: tla.Tensor,
    gamma_kv: tla.Tensor,
    sin: tla.Tensor,
    cos: tla.Tensor,
    index: tla.Tensor,
    scalars: tla.Tensor,
    mm1: tla.Tensor,
    mm2: tla.Tensor,
    mm3: tla.Tensor,
    query: tla.Tensor,
    query_rope: tla.Tensor,
    query_norm: tla.Tensor,
    scale_u8: tla.Tensor,
    scale_mx: tla.Tensor,
    query_u8: tla.Tensor,
    cache: tla.Tensor,
    rotary_workspace: tla.Tensor,
    staged_heads: tla.Constexpr[bool],
    split_cq: tla.Constexpr[bool],
    split_query: tla.Constexpr[bool],
    dcp_m: tla.Constexpr[int],
    input_m: tla.Constexpr[int],
    c1v1: tla.Constexpr[bool],
    ltp_m: tla.Constexpr[int],
    ltp_ring: tla.Constexpr[bool],
    cq_tile_n: tla.Constexpr[int],
    coarse_cq: tla.Constexpr[bool],
    short_d192: tla.Constexpr[bool],
    decode_d192: tla.Constexpr[bool],
    packed_nz: tla.Constexpr[bool],
    dynamic: tla.Constexpr[bool],
    long_d192: tla.Constexpr[bool],
    publish_long_cq: tla.Constexpr[bool],
    page: tla.Constexpr[int],
    stride: tla.Constexpr[int],
    capacity: tla.Constexpr[int],
) -> None:
    if tla.const_expr(packed_nz):
        weight_dq = _nz_from_storage(weight_dq)
        weight_dkv = _nz_from_storage(weight_dkv)
        weight_uq = _nz_from_storage(weight_uq)
    vectors = 1 if c1v1 else 2
    short_physical = short_d192 and page == 0
    # The DSL needs explicit constant inner widths at the SIMT boundary.
    # The views share the input row count and alias existing dense storage.
    if tla.const_expr(dynamic):
        rows = token_x.origin_shape[0]
        projection_ready = tla.flag("projection_ready", tla.pipes.CUBE, tla.pipes.FIX)
        projection_free = tla.flag("projection_free", tla.pipes.FIX, tla.pipes.CUBE)
        rotary = (rotary_workspace, projection_ready, projection_free)
        mm3 = _dense_rows(mm3, rows, 64 * 256)
        query_rope = _dense_rows(query_rope, rows, 64 * _KR)
        scale_u8 = _dense_rows(scale_u8, rows, 2048 // 32)
        sin = _dense_rows(sin, rows, _KR)
        cos = _dense_rows(cos, rows, _KR)
    else:
        rotary = None
    reuse_d192 = long_d192 or decode_d192
    decode_tuned = decode_d192 and ltp_m > 64
    wide_input = (input_m == 256) and ((dcp_m != 0) or (staged_heads and ltp_m == 256 and not ltp_ring))
    l1a = tla.allocate(
        3 * 256 * 256
        if long_d192
        else 4 * 128 * 256
        if (decode_d192 and ltp_m > 64)
        else _TM * 896
        if coarse_cq
        else (input_m if (wide_input or ltp_ring) else _TM) * 512,
        token_x.ptr.dtype,
        tla.AddressSpace.l1,
        512,
    )
    l1b = tla.allocate(
        896 * _TN if coarse_cq else 512 * (256 if short_d192 else (192 if wide_input else _TN)),
        token_x.ptr.dtype,
        tla.AddressSpace.l1,
        512,
    )
    l1sa = tla.allocate(
        3 * 256 * 8
        if long_d192
        else 4 * 128 * 8
        if (decode_d192 and ltp_m > 64)
        else _TM * 28
        if coarse_cq
        else (input_m if (wide_input or ltp_ring) else _TM) * 16,
        tla.Float8E8M0,
        tla.AddressSpace.l1,
        512,
    )
    l1sb = tla.allocate(
        28 * _TN if coarse_cq else 16 * (256 if short_d192 else (192 if wide_input else _TN)),
        tla.Float8E8M0,
        tla.AddressSpace.l1,
        512,
    )
    l1a2 = tla.allocate(
        2 * 256 * 256
        if long_d192
        else 3 * 128 * 256
        if (decode_d192 and ltp_m > 64)
        else _TM * 896
        if coarse_cq
        else (input_m if (wide_input or ltp_ring) else _TM) * 512,
        token_x.ptr.dtype,
        tla.AddressSpace.l1,
        512,
    )
    l1b2 = tla.allocate(
        896 * _TN if coarse_cq else 512 * (256 if short_d192 else (192 if wide_input else _TN)),
        token_x.ptr.dtype,
        tla.AddressSpace.l1,
        512,
    )
    l1sa2 = tla.allocate(
        2 * 256 * 8
        if long_d192
        else 3 * 128 * 8
        if (decode_d192 and ltp_m > 64)
        else _TM * 28
        if coarse_cq
        else (input_m if (wide_input or ltp_ring) else _TM) * 16,
        tla.Float8E8M0,
        tla.AddressSpace.l1,
        512,
    )
    l1sb2 = tla.allocate(
        28 * _TN if coarse_cq else 16 * (256 if short_d192 else (192 if wide_input else _TN)),
        tla.Float8E8M0,
        tla.AddressSpace.l1,
        512,
    )
    if tla.const_expr(coarse_cq and staged_heads and ltp_m <= 32):
        small_q, small_q_scale = l1a + 64 * 1024, l1sa + 2048
    elif tla.const_expr(coarse_cq and staged_heads and ltp_m == 64):
        small_q, small_q_scale = l1a2, l1sa2
    elif tla.const_expr(wide_input or coarse_cq or ltp_ring or long_d192 or decode_tuned):
        small_q, small_q_scale = l1a, l1sa
    elif tla.const_expr(short_d192):
        small_q = tla.allocate(16 * 2048, token_x.ptr.dtype, tla.AddressSpace.l1, 512)
        small_q_scale = tla.allocate(16 * 64, tla.Float8E8M0, tla.AddressSpace.l1, 512)
    else:
        small_q = tla.allocate(64 * 2048, token_x.ptr.dtype, tla.AddressSpace.l1, 512)
        small_q_scale = tla.allocate(64 * 64, tla.Float8E8M0, tla.AddressSpace.l1, 512)
    l0a = tla.allocate(_TM * 512, token_x.ptr.dtype, tla.AddressSpace.l0a, 1024)
    l0b = tla.allocate(512 * _TN, token_x.ptr.dtype, tla.AddressSpace.l0b, 1024)
    l0c_rows = (128 if ltp_m == 256 else ltp_m) if staged_heads else (128 if dcp_m == 256 else dcp_m)
    l0c_size = _TM * 512 if decode_d192 else (256 * 256 if long_d192 else (l0c_rows * 512 if l0c_rows else _TM * _TN))
    l0c = tla.allocate(l0c_size, tla.Float32, tla.AddressSpace.l0c, 1024)
    use_bulk_q = (
        staged_heads
        and coarse_cq
        and ltp_m == 128
        and query_norm.origin_shape[0] == 128
        and query_norm.origin_shape[1] == 1536
    )
    if tla.const_expr(use_bulk_q):
        l1a_f = tla.allocate(128 * 128, tla.BFloat16, tla.AddressSpace.l1, 512)
        l1b_f = tla.recast_ptr(l1b, dtype=tla.BFloat16)
    elif tla.const_expr(wide_input or coarse_cq or ltp_ring or short_d192):
        l1a_f = tla.recast_ptr(l1a, dtype=tla.BFloat16)
        l1b_f = tla.recast_ptr(l1b, dtype=tla.BFloat16)
    else:
        absorb_k = 192 if reuse_d192 else _TK
        l1a_f = tla.allocate(_TM * absorb_k, tla.BFloat16, tla.AddressSpace.l1, 512)
        if tla.const_expr(long_d192):
            l1b_f = tla.recast_ptr(l1b, dtype=tla.BFloat16)
        else:
            l1b_f = tla.allocate(_TN * (2 * _TK - absorb_k), tla.BFloat16, tla.AddressSpace.l1, 512)
    l0a_f = tla.recast_ptr(l0a, dtype=tla.BFloat16)
    l0b_f = tla.recast_ptr(l0b, dtype=tla.BFloat16)
    pack = tla.make_tensor(
        tla.allocate(_CACHE, tla.UInt8, tla.AddressSpace.ub, 256),
        tla.make_layout(tla.make_shape(_CACHE), tla.make_stride(1)),
    )
    cast_f = tla.make_tensor(
        tla.allocate(2048, tla.Float32, tla.AddressSpace.ub, 256),
        tla.make_layout(tla.make_shape(2048), tla.make_stride(1)),
    )
    if tla.const_expr(split_query):
        cq_partial = tla.make_tensor(
            tla.allocate(2048, tla.Float32, tla.AddressSpace.ub, 256),
            tla.make_layout(tla.make_shape(1, 2048), tla.make_stride(2048, 1)),
        )
    else:
        cq_partial = None
    cast_b = tla.make_tensor(
        tla.allocate(2048, tla.Float8E4M3FN, tla.AddressSpace.ub, 256),
        tla.make_layout(tla.make_shape(2048), tla.make_stride(1)),
    )
    cast_scratch = tla.make_tensor(
        tla.allocate(64, tla.Float8E4M3FN, tla.AddressSpace.ub, 256),
        tla.make_layout(tla.make_shape(1, 64), tla.make_stride(64, 1)),
    )
    norm_gamma = tla.make_tensor(
        tla.allocate(2048, tla.Float32, tla.AddressSpace.ub, 256),
        tla.make_layout(tla.make_shape(2048), tla.make_stride(1)),
    )
    norm_eps = tla.make_tensor(
        tla.allocate(64, tla.Float32, tla.AddressSpace.ub, 256),
        tla.make_layout(tla.make_shape(1, 64), tla.make_stride(64, 1)),
    )
    norm_alpha = tla.make_tensor(
        tla.allocate(64, tla.Float32, tla.AddressSpace.ub, 256),
        tla.make_layout(tla.make_shape(1, 64), tla.make_stride(64, 1)),
    )
    norm_inv = tla.make_tensor(
        tla.allocate(64, tla.Float32, tla.AddressSpace.ub, 256),
        tla.make_layout(tla.make_shape(1, 64), tla.make_stride(64, 1)),
    )
    kv_gamma = tla.make_tensor(
        tla.allocate(_KV, tla.Float32, tla.AddressSpace.ub, 256),
        tla.make_layout(tla.make_shape(_KV), tla.make_stride(1)),
    )
    kv_constants = tla.allocate(3 * 64, tla.Float32, tla.AddressSpace.ub, 256)
    lane = tla.make_layout(tla.make_shape(1, 64), tla.make_stride(64, 1))
    kv_params = (
        tla.make_tensor(kv_constants, lane),
        tla.make_tensor(kv_constants + 64, lane),
        tla.make_tensor(kv_constants + 128, lane),
    )
    norm_codes = tla.make_tensor(
        tla.allocate(4096, tla.Int32, tla.AddressSpace.ub, 256),
        tla.make_layout(tla.make_shape(4096), tla.make_stride(1)),
    )
    rope_fp = tla.make_tensor(
        tla.allocate(24576, tla.Float32, tla.AddressSpace.ub, 256),
        tla.make_layout(tla.make_shape(1, 24576), tla.make_stride(24576, 1)),
    )
    rope_trig = tla.make_tensor(
        tla.allocate(
            16384
            if (staged_heads and ltp_m == 256) or dcp_m == 256
            else (
                8192
                if dcp_m == 128 or staged_heads and ltp_m >= 64 or decode_d192
                else (4096 if staged_heads or dcp_m or short_d192 else 128)
            ),
            tla.BFloat16,
            tla.AddressSpace.ub,
            256,
        ),
        tla.make_layout(tla.make_shape(1, 128), tla.make_stride(128, 1)),
    )
    mx1 = (
        tla.flag("mx1_ab0", tla.pipes.MTE2, tla.pipes.MTE1),
        tla.flag("mx1_ab1", tla.pipes.MTE2, tla.pipes.MTE1),
        tla.flag("mx1_l0", tla.pipes.MTE1, tla.pipes.CUBE),
        tla.flag("mx1_l1a", tla.pipes.MTE1, tla.pipes.MTE2),
        tla.flag("mx1_l1b", tla.pipes.MTE1, tla.pipes.MTE2),
        tla.flag("mx1_l0a", tla.pipes.CUBE, tla.pipes.MTE1),
    )
    mx2 = (
        tla.flag("mx2_ab0", tla.pipes.MTE2, tla.pipes.MTE1),
        tla.flag("mx2_ab1", tla.pipes.MTE2, tla.pipes.MTE1),
        tla.flag("mx2_l0", tla.pipes.MTE1, tla.pipes.CUBE),
        tla.flag("mx2_l1a", tla.pipes.MTE1, tla.pipes.MTE2),
        tla.flag("mx2_l1b", tla.pipes.MTE1, tla.pipes.MTE2),
        tla.flag("mx2_l0a", tla.pipes.CUBE, tla.pipes.MTE1),
    )
    mx3 = (
        tla.flag("mx3_ab0", tla.pipes.MTE2, tla.pipes.MTE1),
        tla.flag("mx3_ab1", tla.pipes.MTE2, tla.pipes.MTE1),
        tla.flag("mx3_l0", tla.pipes.MTE1, tla.pipes.CUBE),
        tla.flag("mx3_l1a", tla.pipes.MTE1, tla.pipes.MTE2),
        tla.flag("mx3_l1b", tla.pipes.MTE1, tla.pipes.MTE2),
        tla.flag("mx3_l0a", tla.pipes.CUBE, tla.pipes.MTE1),
    )
    bf = (
        tla.flag("bf_ab", tla.pipes.MTE2, tla.pipes.MTE1),
        tla.flag("bf_l0", tla.pipes.MTE1, tla.pipes.CUBE),
        tla.flag("bf_l1a", tla.pipes.MTE1, tla.pipes.MTE2),
        tla.flag("bf_l0a", tla.pipes.CUBE, tla.pipes.MTE1),
    )
    if tla.const_expr(staged_heads or dcp_m or short_d192 or decode_d192):
        mad_done = tla.flag("up_projection_done", tla.pipes.CUBE, tla.pipes.FIX)
        fix_done = tla.flag("qc_in_l1", tla.pipes.FIX, tla.pipes.MTE1)
        b_next_ready = tla.flag("bf16_second_weight", tla.pipes.MTE2, tla.pipes.MTE1)
        retire = (
            tla.flag("absorb_l1_reusable", tla.pipes.MTE1, tla.pipes.MTE2),
            tla.flag("absorb_l0_reusable", tla.pipes.CUBE, tla.pipes.MTE1),
            tla.flag("absorb_result_written", tla.pipes.FIX, tla.pipes.CUBE),
        )
        ready = (
            tla.cross_flag("first_head_ready", mode=4 if c1v1 else 2),
            tla.cross_flag("second_head_ready", mode=4 if c1v1 else 2),
            tla.cross_flag("third_head_ready", mode=4 if c1v1 else 2),
        )
    absorb_m64 = (
        staged_heads
        and ltp_m == 64
        and token_x.origin_shape[0] == 64
        and token_x.origin_shape[1] == 7168
        and query_norm.origin_shape[1] == 1536
        and query.origin_shape[1] == 96 * 576
    )
    if tla.const_expr((staged_heads and ltp_m >= 128) or dcp_m == 256 or absorb_m64):
        absorb_events = (
            tla.flag("absorb_panel_b0_free", tla.pipes.CUBE, tla.pipes.MTE1),
            tla.flag("absorb_panel_b1_free", tla.pipes.CUBE, tla.pipes.MTE1),
            tla.flag("absorb_panel_c0_free", tla.pipes.FIX, tla.pipes.CUBE),
            tla.flag("absorb_panel_c1_free", tla.pipes.FIX, tla.pipes.CUBE),
        )
    else:
        absorb_events = None
    if tla.const_expr(staged_heads and ltp_m >= 128 or decode_tuned or long_d192):
        up_second = tla.flag("up_second_l0_ready", tla.pipes.MTE1, tla.pipes.CUBE)
    else:
        up_second = None
    if tla.const_expr(staged_heads and ltp_m == 128 or decode_tuned or long_d192):
        up_second_free = tla.flag("up_second_l0_free", tla.pipes.CUBE, tla.pipes.MTE1)
    else:
        up_second_free = None
    if tla.const_expr(ltp_ring):
        released = (
            tla.cross_flag("head_slot0_released", mode=2),
            tla.cross_flag("head_slot1_released", mode=2),
            tla.cross_flag("head_slot2_released", mode=2),
        )
    else:
        released = None
    publish_cq = publish_long_cq or (staged_heads and coarse_cq and split_cq and ltp_m <= 128)
    if tla.const_expr(publish_cq):
        cq_producers = tla.cross_flag("cq_producers_done", mode=0)
        cq_for_norm = tla.cross_flag("cq_for_norm", mode=4 if c1v1 else 2)
    with tla.cube():
        if tla.const_expr(long_d192):
            cq_tiles = ((mm1.origin_shape[0] + 255) // 256) * (mm1.origin_shape[1] // 256)
            _mx_tiles(
                token_x,
                weight_dq,
                scale_x,
                scale_dq,
                mm1,
                l1a,
                l1b,
                l1sa,
                l1sb,
                l1a2,
                l1b2,
                l1sa2,
                l1sb2,
                l0a,
                l0b,
                l0c,
                mx1,
                0,
                False,
                small_q,
                small_q_scale,
                256,
                256,
                tile_m=256,
                pair_ready=up_second,
                pair_free=up_second_free,
            )
        else:
            cq_tiles = ((mm1.origin_shape[0] + input_m - 1) // input_m) * (
                (mm1.origin_shape[1] + cq_tile_n - 1) // cq_tile_n
            )
            cq_k = 896 if coarse_cq else (256 if input_m == 256 and not wide_input else 512)
            cq_inner = 448 if coarse_cq else (256 if wide_input or cq_tile_n == 256 else 0)
            _mx_tiles(
                token_x,
                weight_dq,
                scale_x,
                scale_dq,
                mm1,
                l1a,
                l1b,
                l1sa,
                l1sb,
                l1a2,
                l1b2,
                l1sa2,
                l1sb2,
                l0a,
                l0b,
                l0c,
                mx1,
                0,
                False,
                small_q,
                small_q_scale,
                cq_k,
                cq_tile_n,
                split_k=split_query,
                tile_m=input_m,
                inner_k=cq_inner,
                pair_ready=up_second if decode_tuned else None,
                pair_free=up_second_free if decode_tuned else None,
            )
        if tla.const_expr(publish_cq):
            # Mark inactive Cq Cubes immediately. The wait on FIX leaves their
            # MTE2, MTE1 and Cube pipes available to start Ckv.
            tla.cross_core_set_flag(cq_producers, tla.pipes.FIX)
            tla.cross_core_wait_flag(cq_producers, tla.pipes.FIX)
            _head_ready(cq_for_norm, c1v1)
        if tla.const_expr(long_d192):
            _mx_tiles(
                token_x,
                weight_dkv,
                scale_x,
                scale_dkv,
                mm2,
                l1a,
                l1b,
                l1sa,
                l1sb,
                l1a2,
                l1b2,
                l1sa2,
                l1sb2,
                l0a,
                l0b,
                l0c,
                mx2,
                cq_tiles,
                False,
                small_q,
                small_q_scale,
                256,
                192,
                tile_m=256,
                pair_ready=up_second,
                pair_free=up_second_free,
            )
        elif tla.const_expr(split_cq or input_m == 256):
            _mx_tiles(
                token_x,
                weight_dkv,
                scale_x,
                scale_dkv,
                mm2,
                l1a,
                l1b,
                l1sa,
                l1sb,
                l1a2,
                l1b2,
                l1sa2,
                l1sb2,
                l0a,
                l0b,
                l0c,
                mx2,
                cq_tiles,
                False,
                small_q,
                small_q_scale,
                512 if wide_input else 256,
                192,
                split_k=split_cq,
                tile_m=input_m,
                inner_k=256 if wide_input else 0,
            )
        else:
            _mx_tiles(
                token_x,
                weight_dkv,
                scale_x,
                scale_dkv,
                mm2,
                l1a,
                l1b,
                l1sa,
                l1sb,
                l1a2,
                l1b2,
                l1sa2,
                l1sb2,
                l0a,
                l0b,
                l0c,
                mx2,
                cq_tiles,
                False,
                small_q,
                small_q_scale,
                512,
                # Nine KV tiles fit alongside the 16 Cq column tiles.
                tile_n=64 if short_physical else _TN,
                pair_ready=up_second if decode_tuned else None,
                pair_free=up_second_free if decode_d192 else None,
            )
        if tla.const_expr(not publish_cq):
            tla.sync_all()
        if tla.const_expr(short_d192):
            next_b = tla.allocate(256 * 256, token_x.ptr.dtype, tla.AddressSpace.l1, 512)
            next_sb = tla.allocate(8 * 256, tla.Float8E8M0, tla.AddressSpace.l1, 512)
            # The upper half of B1 can hold panel 1 across the BF16 absorb.
            next_head_weight = (next_b, next_sb, l1b2 + 256 * 256, l1sb2 + 8 * 256)
            # On both 28 and 32 Cubes every core owns a first head.
            # Its weights are independent of Q normalization on Vector.
            if tla.const_expr(short_physical):
                head = tla.arch.block_idx()
                sb = _mx_weight_scale(scale_uq)
                _load_next_head_weight(weight_uq, sb, head, next_head_weight, None)
                second = (next_head_weight[2], next_head_weight[3])
                _load_next_head_weight(weight_uq, sb, head, second, None, 256, 1)
                _load_next_head_weight(weight_uq, sb, head, (l1b + 65536, l1sb + 2048), None, 256, 2)
        tla.sync_all()
        if tla.const_expr(short_d192):
            _mx_tiles(
                query_norm,
                weight_uq,
                scale_mx,
                scale_uq,
                mm3,
                l1a,
                l1b,
                l1sa,
                l1sb,
                l1a2,
                l1b2,
                l1sa2,
                l1sb2,
                l0a,
                l0b,
                l0c,
                mx3,
                0,
                True,
                small_q,
                small_q_scale,
                256,
                256,
                (
                    weight_uk,
                    query,
                    l1a_f,
                    tla.recast_ptr(l1b, dtype=tla.BFloat16),
                    tla.recast_ptr(l1b2, dtype=tla.BFloat16),
                    l0a_f,
                    l0b_f,
                    bf,
                    ready,
                    mad_done,
                    fix_done,
                    b_next_ready,
                    retire,
                ),
                tile_m=16,
                c1v1=True,
                next_head_weight=next_head_weight,
                # Keep the 16x256 projection and 16x512 absorb result disjoint
                # in the existing 128x128 FP32 L0C for every short D192 tile.
                # Wait for the previous FIX write only when reusing the latter.
                decode_absorb_slot=16 * 256,
                preload_first=short_physical,
                spare=(mx1, mx2) if short_physical else None,
                rotary=rotary,
            )
        elif tla.const_expr(staged_heads):
            pin_q = publish_cq and ltp_m == 32 and mm1.origin_shape[0] == 32
            next_weight_scope = coarse_cq and query.origin_shape[1] == 96 * 576
            if tla.const_expr(next_weight_scope and token_x.origin_shape[0] == 128):
                # Bulk Qnorm uses the A buffers, leaving the tail after Wuk free.
                next_weights = (
                    l1b2 + 64 * 1024,
                    l1sb2 + 8 * 192,
                    l1b + 64 * 1024,
                    l1sb + 8 * 192,
                )
            elif tla.const_expr(next_weight_scope and token_x.origin_shape[0] == 64):
                next_weights = (l1b2 + 64 * 1024, l1sb2 + 8 * 192)
            elif tla.const_expr(next_weight_scope and token_x.origin_shape[0] == 96):
                # The B tail holds two Qnorm panels on this path.
                next_weights = (
                    tla.allocate(256 * 192, token_x.ptr.dtype, tla.AddressSpace.l1, 512),
                    tla.allocate(8 * 192, tla.Float8E8M0, tla.AddressSpace.l1, 512),
                )
            else:
                next_weights = None
            # Leave the tail of L0A available for BF16 absorption.
            absorb_a = l0a_f + 6 * 32 * 128 if tla.const_expr(pin_q) else l0a_f
            _mx_tiles(
                query_norm,
                weight_uq,
                scale_mx,
                scale_uq,
                mm3,
                l1a,
                l1b,
                l1sa,
                l1sb,
                l1a2,
                l1b2,
                l1sa2,
                l1sb2,
                l0a,
                l0b,
                l0c,
                mx3,
                0,
                ltp_m <= 64,
                small_q,
                small_q_scale,
                256,
                192,
                (
                    weight_uk,
                    query,
                    tla.recast_ptr(l1a, dtype=tla.BFloat16) if ltp_m == 256 else l1a_f,
                    tla.recast_ptr(l1b, dtype=tla.BFloat16),
                    tla.recast_ptr(l1b2, dtype=tla.BFloat16),
                    absorb_a,
                    l0b_f,
                    bf,
                    ready,
                    mad_done,
                    fix_done,
                    b_next_ready,
                    retire,
                ),
                c1v1=c1v1,
                released=released,
                tile_m=256 if ltp_m == 256 else _TM,
                absorb_events=absorb_events,
                # The fixed three heads share the first two normalized Q panels.
                cache_first_panels=(
                    0
                    if use_bulk_q
                    else (6 if coarse_cq and ltp_m == 128 else (2 if (wide_input and split_cq) or ltp_ring else 0))
                ),
                bulk_q=(l1a, l1sa, l1a2, l1sa2) if use_bulk_q else None,
                pair_ready=up_second,
                absorb_slot=ltp_m * 192 if ltp_m == 128 or absorb_m64 else 0,
                pair_free=up_second_free,
                pinned_a=pin_q,
                next_head_weight=next_weights,
            )
        elif tla.const_expr(dcp_m):
            _mx_tiles(
                query_norm,
                weight_uq,
                scale_mx,
                scale_uq,
                mm3,
                l1a,
                l1b,
                l1sa,
                l1sb,
                l1a2,
                l1b2,
                l1sa2,
                l1sb2,
                l0a,
                l0b,
                l0c,
                mx3,
                0,
                False,
                small_q,
                small_q_scale,
                256,
                192,
                (
                    weight_uk,
                    query,
                    l1a_f,
                    tla.recast_ptr(l1b, dtype=tla.BFloat16),
                    tla.recast_ptr(l1b2, dtype=tla.BFloat16),
                    l0a_f,
                    l0b_f,
                    bf,
                    ready,
                    mad_done,
                    fix_done,
                    b_next_ready,
                    retire,
                ),
                tile_m=dcp_m,
                c1v1=c1v1,
                absorb_events=absorb_events,
            )
        elif tla.const_expr(decode_tuned):
            next_decode_weight = (
                tla.allocate(256 * 256, token_x.ptr.dtype, tla.AddressSpace.l1, 512),
                tla.allocate(8 * 256, tla.Float8E8M0, tla.AddressSpace.l1, 512),
            )
            _mx_tiles(
                query_norm,
                weight_uq,
                scale_mx,
                scale_uq,
                mm3,
                l1a,
                l1b,
                l1sa,
                l1sb,
                l1a2,
                l1b2,
                l1sa2,
                l1sb2,
                l0a,
                l0b,
                l0c,
                mx3,
                0,
                ltp_m <= 64,
                small_q,
                small_q_scale,
                256,
                256,
                (
                    weight_uk,
                    query,
                    l1a_f,
                    tla.recast_ptr(l1b, dtype=tla.BFloat16),
                    tla.recast_ptr(l1b2, dtype=tla.BFloat16),
                    l0a_f,
                    l0b_f,
                    bf,
                    ready,
                    mad_done,
                    fix_done,
                    b_next_ready,
                    retire,
                ),
                tile_m=_TM,
                next_head_weight=next_decode_weight,
                # The 65-128 row Vector path reads FP32 RoPE from rotary_workspace.
                rotary=rotary,
                cache_first_panels=5,
                pair_ready=up_second,
                pair_free=up_second_free,
            )
        elif tla.const_expr(decode_d192):
            _mx_tiles(
                query_norm,
                weight_uq,
                scale_mx,
                scale_uq,
                mm3,
                l1a,
                l1b,
                l1sa,
                l1sb,
                l1a2,
                l1b2,
                l1sa2,
                l1sb2,
                l0a,
                l0b,
                l0c,
                mx3,
                0,
                ltp_m <= 64,
                small_q,
                small_q_scale,
                256,
                256,
                (
                    weight_uk,
                    query,
                    l1a_f,
                    tla.recast_ptr(l1b, dtype=tla.BFloat16),
                    tla.recast_ptr(l1b2, dtype=tla.BFloat16),
                    l0a_f,
                    l0b_f,
                    bf,
                    ready,
                    mad_done,
                    fix_done,
                    b_next_ready,
                    retire,
                ),
                tile_m=_TM,
                c1v1=c1v1,
                rotary=rotary,
            )
        else:
            if tla.const_expr(long_d192):
                _mx_tiles(
                    query_norm,
                    weight_uq,
                    scale_mx,
                    scale_uq,
                    mm3,
                    l1a,
                    l1b,
                    l1sa,
                    l1sb,
                    l1a2,
                    l1b2,
                    l1sa2,
                    l1sb2,
                    l0a,
                    l0b,
                    l0c,
                    mx3,
                    0,
                    False,
                    small_q,
                    small_q_scale,
                    256,
                    256,
                    tile_m=256,
                    pair_ready=up_second,
                    pair_free=up_second_free,
                    cache_first_panels=3,
                    rotary=rotary,
                )
            elif (
                query_norm.origin_shape[0] <= 64
                and query_norm.origin_shape[1] <= 2048
                and query_norm.origin_shape[1] % 256 == 0
            ):
                _mx_tiles(
                    query_norm,
                    weight_uq,
                    scale_mx,
                    scale_uq,
                    mm3,
                    l1a,
                    l1b,
                    l1sa,
                    l1sb,
                    l1a2,
                    l1b2,
                    l1sa2,
                    l1sb2,
                    l0a,
                    l0b,
                    l0c,
                    mx3,
                    0,
                    True,
                    small_q,
                    small_q_scale,
                    256,
                    rotary=rotary,
                )
            else:
                _mx_tiles(
                    query_norm,
                    weight_uq,
                    scale_mx,
                    scale_uq,
                    mm3,
                    l1a,
                    l1b,
                    l1sa,
                    l1sb,
                    l1a2,
                    l1b2,
                    l1sa2,
                    l1sb2,
                    l0a,
                    l0b,
                    l0c,
                    mx3,
                    0,
                    False,
                    small_q,
                    small_q_scale,
                    256,
                    rotary=rotary,
                )
            tla.sync_all()
            if tla.const_expr(long_d192):
                weight_slots = (
                    tla.recast_ptr(l1a, dtype=tla.BFloat16),
                    tla.recast_ptr(l1b, dtype=tla.BFloat16),
                    tla.recast_ptr(l1a2, dtype=tla.BFloat16),
                    tla.recast_ptr(l1b2, dtype=tla.BFloat16),
                )
                _bf16_absorb_d192(mm3, weight_uk, query, weight_slots, l1a_f, l0a_f, l0b_f, l0c, bf)
            else:
                _bf16_tiles(mm3, weight_uk, query, l1a_f, l1b_f, l0a_f, l0b_f, l0c, bf)
    with tla.vector():
        if tla.const_expr(dynamic):
            rotary_fp32 = _dense_rows(rotary_workspace, token_x.origin_shape[0], 64 * _KR)
        if not c1v1 or tla.arch.block_idx() < query_u8.origin_shape[0]:
            _prepare_norm_params(
                gamma_q,
                gamma_kv,
                scalars,
                norm_gamma,
                kv_gamma,
                (norm_eps, norm_alpha, norm_inv),
                kv_params,
                query_u8.origin_shape[1],
            )
        tla.pipe_barrier(tla.pipes.ALL)
        if tla.const_expr(publish_cq):
            _wait_head(cq_for_norm, c1v1)
        else:
            tla.sync_all()
        _norm_quant_query(
            mm1,
            query_u8,
            scale_u8,
            cast_f,
            cast_b,
            cast_scratch,
            norm_gamma,
            norm_eps,
            norm_alpha,
            norm_inv,
            norm_codes,
            cq_partial,
            vectors,
            (cq_tile_n == 192)
            or (wide_input and staged_heads and split_cq)
            or (staged_heads and ltp_m == 128)
            or absorb_m64
            or reuse_d192,
            dynamic,
        )
        tla.pipe_barrier(tla.pipes.ALL)
        tla.sync_all()
        _simd_kv_cache(
            mm2,
            sin,
            cos,
            index,
            cache,
            cast_f,
            kv_gamma,
            kv_params,
            cast_scratch,
            norm_codes,
            pack,
            cq_partial if not short_d192 else None,
            vectors,
            page,
            stride,
            capacity,
        )
        if tla.const_expr(ltp_ring):
            rows = mm3.origin_shape[0]
            core = tla.arch.block_idx()
            cores = tla.arch.block_num()
            jobs = (rows + ltp_m - 1) // ltp_m * 96
            for block in tla.range(core, jobs, cores):
                slot = (block // cores) % 3
                if slot == 0:
                    _wait_head(ready[0], False)
                elif slot == 1:
                    _wait_head(ready[1], False)
                else:
                    _wait_head(ready[2], False)
                row0 = (block // 96) * ltp_m
                take = tla.as_numeric(ltp_m)
                if row0 + take > rows:
                    take = rows - row0
                _rotate_owned_head(
                    mm3, sin, cos, query_rope, rope_fp, rope_trig, block % 96, 2, 96, row0, take, ltp_m // 2
                )
                if block + 3 * cores < jobs:
                    if slot == 0:
                        _head_ready_vector(released[0])
                    elif slot == 1:
                        _head_ready_vector(released[1])
                    else:
                        _head_ready_vector(released[2])
        elif tla.const_expr(short_d192 or (page > 0 and decode_d192)):
            # Match the producer's 28+28+8 or 32+32 head order. Never wait
            # for a third head on a core that owns only two.
            head = tla.arch.block_idx()
            step = tla.arch.block_num()
            trig = 16 if short_d192 else 64
            for wave in (0, 1, 2):
                owned = head + wave * step
                if owned < 64:
                    _wait_head(ready[wave], c1v1)
                    # Only the unsplit 9-16 row draft needs the generic SIMT rounding.
                    if tla.const_expr(short_d192 and page > 0 and not split_query):
                        _rotate_short_d192(rotary_fp32, sin, cos, query_rope, rope_fp, rope_trig, owned)
                    else:
                        _rotate_owned_head(
                            rotary_fp32,
                            sin,
                            cos,
                            query_rope,
                            rope_fp,
                            rope_trig,
                            owned,
                            vectors,
                            64,
                            trig_rows=trig,
                            head_dim=192,
                        )
        elif tla.const_expr(decode_d192):
            head = tla.arch.block_idx()
            _wait_head(ready[0], c1v1)
            _rotate_owned_head(
                rotary_fp32, sin, cos, query_rope, rope_fp, rope_trig, head, vectors, 64, trig_rows=64, head_dim=192
            )
            _wait_head(ready[1], c1v1)
            _rotate_owned_head(
                rotary_fp32,
                sin,
                cos,
                query_rope,
                rope_fp,
                rope_trig,
                head + 32,
                vectors,
                64,
                trig_rows=64,
                head_dim=192,
            )
        elif tla.const_expr(staged_heads):
            head = tla.arch.block_idx()
            step = tla.arch.block_num()
            _wait_head(ready[0], c1v1)
            _rotate_owned_head(
                mm3,
                sin,
                cos,
                query_rope,
                rope_fp,
                rope_trig,
                head,
                vectors,
                trig_rows=128 if ltp_m == 256 else (64 if ltp_m >= 64 else 32),
            )
            _wait_head(ready[1], c1v1)
            _rotate_owned_head(
                mm3,
                sin,
                cos,
                query_rope,
                rope_fp,
                rope_trig,
                head + step,
                vectors,
                trig_rows=128 if ltp_m == 256 else (64 if ltp_m >= 64 else 32),
            )
            _wait_head(ready[2], c1v1)
            _rotate_owned_head(
                mm3,
                sin,
                cos,
                query_rope,
                rope_fp,
                rope_trig,
                head + 2 * step,
                vectors,
                trig_rows=128 if ltp_m == 256 else (64 if ltp_m >= 64 else 32),
            )
        elif tla.const_expr(dcp_m):
            tokens = mm3.origin_shape[0]
            core = tla.arch.block_idx()
            cores = tla.arch.block_num()
            jobs = (tokens + dcp_m - 1) // dcp_m * 12
            for tile in tla.range(core, jobs, cores):
                if tile == core:
                    _wait_head(ready[0], c1v1)
                else:
                    _wait_head(ready[1], c1v1)
                start = (tile // 12) * dcp_m
                take = tla.as_numeric(dcp_m)
                if start + take > tokens:
                    take = tokens - start
                _rotate_owned_head(
                    mm3,
                    sin,
                    cos,
                    query_rope,
                    rope_fp,
                    rope_trig,
                    tile % 12,
                    vectors,
                    12,
                    start,
                    take,
                    dcp_m if c1v1 else dcp_m // 2,
                )
        else:
            tla.sync_all()
            if tla.const_expr(dynamic):
                _store_rope_d192(rotary_fp32, sin, cos, query_rope, rope_fp, rope_trig)
            else:
                _store_rope(mm3, sin, cos, weight_uk, query_rope, rope_fp, rope_trig)


mla_prolog_kernel = tla.kernel(_mla_prolog_kernel, core_ratio=tla.arch.C1V2)
mla_prolog_kernel_c1v1 = tla.kernel(_mla_prolog_kernel, core_ratio=tla.arch.C1V1)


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


def _dynamic_rows(bound):
    # Keep weights, layer constants and the packed cache static. Rebind every
    # alias of QueryNorm and its scales, including the byte views used by SIMT.
    for tensor in (bound[0], bound[5], *bound[11:14], *bound[15:24], bound[25]):
        tensor.mark_compact_shape_dynamic(mode=0)


def _d192_schedule(tokens: int, block_num: int, draft: bool) -> tuple[bool, bool, bool]:
    """Select the short pipeline, split-Cq projection and resident decode tile."""
    if block_num not in (28, 32):
        return False, False, False
    # Both layouts pipeline up to 16 rows. Preserve the Cq reduction order
    # of each layout across the BF16 rounding step.
    short = tokens <= 16
    split_short_cq = short and ((block_num == 28 and draft) or (block_num == 32 and tokens <= 8))
    decode = (block_num == 32 or draft) and 16 < tokens <= (64 if draft else 128)
    return short, split_short_cq, decode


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
):
    """Write packed KV in place and return split Query and MXFP8 QueryNorm."""
    device = token_x.device
    tokens, hidden = token_x.shape
    low_rank = gamma_cq.numel()
    heads, head_dim, kv_dim = weight_uk.shape
    block_num = int(torch.npu.get_device_properties(device).cube_core_num)
    dcp_m = 0
    if heads == 12 and head_dim == 128 and kv_dim == 512 and block_num == 32 and tokens <= 512:
        if tokens <= 32:
            dcp_m = 16
        elif tokens <= 64:
            dcp_m = 32
        elif tokens <= 128:
            dcp_m = 64
        elif tokens <= 256:
            dcp_m = 128
        else:
            dcp_m = 256
    long_ltp = heads == 96 and head_dim == 128 and kv_dim == 512 and block_num == 32 and 128 < tokens <= 512
    input_m = 256 if (dcp_m and tokens > 128) or long_ltp else _TM
    split_rows = (dcp_m and tokens <= 256) or (0 < tokens <= 256 and heads == 96)
    split_cq = (
        split_rows and head_dim == 128 and kv_dim == 512 and low_rank == 1536 and hidden % 1024 == 0 and block_num == 32
    )
    dynamic = (hidden, low_rank, heads, head_dim, kv_dim) == (6144, 2048, 64, 192, 512)
    draft = draft_layout is not None
    short_d192, split_short_cq, decode_d192 = (
        _d192_schedule(tokens, block_num, draft) if dynamic else (False, False, False)
    )
    short_physical = short_d192 and not draft
    # Per-call workspaces follow the PyTorch allocator on the current stream.
    # The asynchronous launch never shares a writable workspace across streams.
    split_query = split_cq or split_short_cq
    cq_width = low_rank * (2 if split_query else 1)
    mm1 = torch.empty((tokens, cq_width), dtype=torch.float32, device=device)
    mm2 = torch.empty((tokens, (_KV + _KR) * (2 if split_cq else 1)), dtype=torch.float32, device=device)
    mm3 = torch.empty((tokens, heads * (head_dim + _KR)), dtype=torch.bfloat16, device=device)
    # Only D192 needs a separate rotary projection. Other specializations
    # ignore this binding, so avoid allocating a dummy workspace for them.
    rotary_workspace = torch.empty((tokens, heads * _KR), device=device, dtype=torch.float32) if dynamic else mm1
    query_norm = torch.empty((tokens, low_rank), dtype=torch.float8_e4m3fn, device=device)
    norm_scale = torch.empty((tokens, low_rank // 32), dtype=torch.float8_e8m0fnu, device=device)
    query = torch.empty((tokens, heads, kv_dim), dtype=torch.bfloat16, device=device)
    query_rope = torch.empty((tokens, heads, _KR), dtype=torch.bfloat16, device=device)
    weight_flat = weight_uk.reshape(heads * head_dim, kv_dim)
    prepared = getattr(owner, "_catlass_mla_prolog_prepared", None)
    if prepared is None:
        scales = (scale_w_dq, scale_w_dkv_kr, scale_w_uq_qr)
        prepared = _PreparedInputs(device, eps_cq, eps_ckv, low_rank, scales)
        if owner is not None:
            owner._catlass_mla_prolog_prepared = prepared
    else:
        prepared.wait_ready(device)
    scalars = prepared.scalars
    # Narrow physical int64 slots in the Vector loop to avoid a separate Cast.
    direct_slots = short_physical and cache_index.dtype == torch.int64
    index = cache_index.contiguous() if draft or direct_slots else cache_index.to(torch.int32).contiguous()
    cache_bytes = kv_cache.view(torch.uint8).view(-1, _CACHE)
    bound = (
        _static_fp8(token_x),
        _weight_binding(weight_dq, hidden, low_rank),
        _weight_binding(weight_dkv_kr, hidden, _KV + _KR),
        _weight_binding(weight_uq_qr, low_rank, heads * (head_dim + _KR)),
        _static(weight_flat),
        *(
            _bind_scale_inplace(bits)
            for bits in (
                _prepare_scale_a(scale_x),
                *prepared.scales,
            )
        ),
        *map(_static, (gamma_cq, gamma_ckv, rope_sin, rope_cos, index, scalars, mm1, mm2, mm3)),
        _static(query.view(tokens, -1)),
        _static(query_rope.view(tokens, -1)),
        _static_fp8(query_norm),
        _static(norm_scale.view(torch.uint8)),
        _bind_scale_inplace(norm_scale),
        _static(query_norm.view(torch.uint8)),
        _static(cache_bytes),
        _static(rotary_workspace),
    )
    # The head-local absorb tile is 32 by 512, and three ready events
    # cover the 96 heads distributed across exactly 32 Cube cores.
    staged_heads = (
        tokens <= 512
        and heads == 96
        and head_dim == 128
        and kv_dim == 512
        and low_rank <= 2048
        and low_rank % 256 == 0
        and block_num == 32
    )
    ltp_m = 256 if staged_heads and tokens > 128 else (32 if tokens <= 32 else (64 if tokens <= 64 else 128))
    c1v1 = short_d192 or bool(dcp_m and tokens <= 32) or staged_heads and tokens <= 64 or decode_d192 and tokens <= 32
    ltp_ring = staged_heads and tokens > ltp_m
    cq_tile_n = 256 if split_short_cq else (192 if dcp_m and tokens > 256 and low_rank % 192 == 0 else _TN)
    coarse_short_cq = hidden == 7168 and low_rank == 1536 and tokens <= 128 and (dcp_m != 0 or staged_heads)
    coarse_cq = coarse_short_cq or (staged_heads and split_cq and 96 < tokens <= 128 and hidden % 1792 == 0)
    tiling = (
        staged_heads,
        split_cq,
        split_query,
        dcp_m,
        input_m,
        c1v1,
        ltp_m,
        ltp_ring,
        cq_tile_n,
        coarse_cq,
        short_d192,
        decode_d192,
        True,  # packed_nz
        dynamic,
        dynamic and tokens >= 512,
        dynamic and tokens > 768,
        *(draft_layout or (0, 0, 0)),
    )
    if dynamic:
        _dynamic_rows(bound)
    launch_key = (
        device,
        None if dynamic else tokens,
        hidden,
        low_rank,
        heads,
        head_dim,
        kv_dim,
        cache_bytes.shape[0],
        index.dtype,
        tiling,
    )
    with _COMPILE_LOCK:
        artifact = _COMPILED.get(launch_key)
        if artifact is None:
            kernel = mla_prolog_kernel_c1v1 if c1v1 else mla_prolog_kernel
            artifact = compile_with_cache_lock(kernel, *bound, *tiling, options="--npu-arch 3510")
            _COMPILED[launch_key] = artifact
            logger.info(
                "CATLASS MLA Prolog compiled rows=%d dynamic=%s cache_rows=%d", tokens, dynamic, cache_bytes.shape[0]
            )
    if compile_only:
        return
    artifact(*bound, block_num=block_num)
    return query, query_rope, query_norm, norm_scale
