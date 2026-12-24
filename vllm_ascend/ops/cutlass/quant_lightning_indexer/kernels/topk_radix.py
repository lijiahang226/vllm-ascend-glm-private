# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# See the License for the specific language governing permissions and limitations under the License.

"""Ascend 950 short-context TopK and shared radix selection primitives."""

from __future__ import annotations

from catlass import tla

from ...compiler import compile_with_cache_lock
from .kv_prefetch import _dcp_local_visible, _smax, _smin

TOPK = 2048
# Amortize history merges while keeping _TRUNK + TOPK within signed i16
# CDF counts and positions. 28K has the same merge count as larger trunks at 128K.
_TRUNK = 28672
_LANES = 128  # uint16 keys per vector register


@tla.jit
def _flat(ptr, size):
    return tla.make_tensor(ptr, tla.make_layout(tla.make_shape(size), tla.make_stride(1)))


@tla.jit
def _packed_bytes(merge, pair):
    # One native load extracts both byte planes from 256 adjacent keys.
    low, high = tla.tile_view(merge, tla.make_shape(2 * _LANES), tla.make_coord(pair)).load(
        tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_DINTLV_B8)
    )
    return low.bitcast(tla.UInt8), high.bitcast(tla.UInt8)


@tla.jit
def _cdf(merge, length, target, low_byte):
    """Accumulate 256 bins in two registers; low-byte bins filter by high byte."""
    acc0 = tla.params.HistogramsParams(
        mode=tla.params.HistogramsBinType.BIN0, type=tla.params.HistogramsType.ACCUMULATE
    )
    acc1 = tla.params.HistogramsParams(
        mode=tla.params.HistogramsBinType.BIN1, type=tla.params.HistogramsType.ACCUMULATE
    )
    bins0 = tla.full(0, tla.Int16)
    bins1 = tla.full(0, tla.Int16)
    # Full groups are unrolled to match the hardware selector. Only the tail
    # needs a length mask; DMA padding and stale UB lanes are never counted.
    groups = length // 1024
    for group in tla.range(0, groups, 1):
        for j in tla.range_constexpr(4):
            pair = group * 4 + j
            low, high = _packed_bytes(merge, pair)
            if tla.const_expr(low_byte):
                selected = tla.cmp(high, target, "eq")
                bins0 = tla.histograms(low, bins0, acc0, mask=selected)
                bins1 = tla.histograms(low, bins1, acc1, mask=selected)
            else:
                bins0 = tla.histograms(high, bins0, acc0)
                bins1 = tla.histograms(high, bins1, acc1)
    for tail in tla.range(groups * 4, (length + 255) // 256, 1):
        tail_low, tail_high = _packed_bytes(merge, tail)
        width = length - tail * 256
        if width > 256:
            width = tla.Int32(256)
        valid, _ = tla.update_mask(width, tla.UInt8)
        if tla.const_expr(low_byte):
            tail_mask = tla.bitwise_and(tla.cmp(tail_high, target, "eq"), valid)
            bins0 = tla.histograms(tail_low, bins0, acc0, mask=tail_mask)
            bins1 = tla.histograms(tail_low, bins1, acc1, mask=tail_mask)
        else:
            bins0 = tla.histograms(tail_high, bins0, acc0, mask=valid)
            bins1 = tla.histograms(tail_high, bins1, acc1, mask=valid)
    return bins0, bins1


@tla.jit
def _rank_bin(cdf0, cdf1, rank, lane, upper, mask):
    sentinel = tla.full(32767, tla.Int16)
    lo = tla.where(tla.cmp(cdf0, rank, "ge"), lane, sentinel)
    hi = tla.where(tla.cmp(cdf1, rank, "ge"), upper, sentinel)
    return tla.min(lo, hi, mask=mask).reduce(tla.ReductionOp.MIN, mask=mask)


@tla.extern(
    source=r"""
#include "c_api/asc_simd.h"
#include <cstdint>

using namespace __cce_simd;

extern "C" __aicore__ __attribute__((always_inline)) void catlass_emit_gt_eq_i16(
    uint64_t merge_addr, uint64_t pos_addr, uint64_t pivot_addr, int32_t length) {
    auto src = reinterpret_cast<__ubuf__ uint16_t *>(merge_addr);
    auto dst = reinterpret_cast<__ubuf__ int16_t *>(pos_addr);
    auto piv = reinterpret_cast<__ubuf__ uint16_t *>(pivot_addr);
    const auto mask = asc_create_mask_b16(PAT_ALL);
    vector_uint16_t cutoff;
    asc_loadalign(cutoff, piv);
    asc_squeeze_and_storeunalign_init();
    vector_store_unalign state;
    int32_t full = length / 128;
    int32_t rem = length - full * 128;
    uint32_t urem = static_cast<uint32_t>(rem > 0 ? rem : 1);
    vector_bool vm = asc_update_mask_b16(urem);

    // Pass 1: keys > cutoff
    vector_int16_t off;
    asc_arange(off, static_cast<int16_t>(0));
    for (int32_t c = 0; c < full; ++c) {
        vector_uint16_t k;
        vector_int16_t s;
        asc_loadalign(k, src + c * 128);
        vector_bool m = asc_gt(k, cutoff, mask);
        asc_squeeze_and_storeunalign(dst, s, state, off, m);
        asc_add_scalar(off, off, static_cast<int16_t>(128), mask);
    }
    if (rem > 0) {
        vector_uint16_t kt;
        vector_int16_t st;
        asc_loadalign(kt, src + full * 128);
        vector_bool mt = asc_and(asc_gt(kt, cutoff, mask), vm, mask);
        asc_squeeze_and_storeunalign(dst, st, state, off, mt);
    }

    // Pass 2: keys == cutoff (continuing exact same vstur stream)
    asc_arange(off, static_cast<int16_t>(0));
    for (int32_t c = 0; c < full; ++c) {
        vector_uint16_t k;
        vector_int16_t s;
        asc_loadalign(k, src + c * 128);
        vector_bool m = asc_eq(k, cutoff, mask);
        asc_squeeze_and_storeunalign(dst, s, state, off, m);
        asc_add_scalar(off, off, static_cast<int16_t>(128), mask);
    }
    if (rem > 0) {
        vector_uint16_t kt;
        vector_int16_t st;
        asc_loadalign(kt, src + full * 128);
        vector_bool mt = asc_and(asc_eq(kt, cutoff, mask), vm, mask);
        asc_squeeze_and_storeunalign(dst, st, state, off, mt);
    }
    asc_squeeze_and_storeunalign_finalize(dst, state);
    asc_mem_bar(VST_VLD);
}
"""
)
def catlass_emit_gt_eq_i16(
    merge: tla.Pointer[tla.UInt16, tla.AddressSpace.ub],
    positions: tla.Pointer[tla.Int16, tla.AddressSpace.ub],
    pivot: tla.Pointer[tla.UInt16, tla.AddressSpace.ub],
    length: tla.Int32,
) -> None: ...


@tla.jit
def _radix_cutoff_simd(merge, cdf, positions, length, pivot, target_k, EMIT: tla.Constexpr[bool]):
    """In-SIMD radix cutoff body; callers may fuse subsequent SIMD ops without leaving SIMD mode."""
    hi0, hi1 = _cdf(merge, length, None, False)
    mask, _ = tla.update_mask(_LANES, tla.Int16)
    lane = tla.arange(0, order="increase", dtype=tla.Int16)
    upper = tla.add(lane, tla.full(_LANES, tla.Int16), mask=mask)
    rank = tla.full((length - target_k + 1).to(tla.Int16), tla.Int16)
    high = tla.full(_rank_bin(hi0, hi1, rank, lane, upper, mask), tla.Int16)
    prev_bin = tla.sub(high, tla.full(1, tla.Int16), mask=mask)
    zero = tla.full(0, tla.Int16)
    prev0 = tla.where(tla.cmp(lane, prev_bin, "eq"), hi0, zero).reduce(tla.ReductionOp.ADD, mask=mask)
    prev1 = tla.where(tla.cmp(upper, prev_bin, "eq"), hi1, zero).reduce(tla.ReductionOp.ADD, mask=mask)
    low_rank = tla.sub(rank, tla.full(tla.add(prev0, prev1), tla.Int16), mask=mask)
    target = tla.bitwise_or(high, tla.shift_left(high, 8)).bitcast(tla.UInt8)
    lo0, lo1 = _cdf(merge, length, target, True)
    low = tla.full(_rank_bin(lo0, lo1, low_rank, lane, upper, mask), tla.Int16)
    cutoff = tla.bitwise_or(tla.shift_left(high, 8), low).bitcast(tla.UInt16)

    pivot.store(cutoff)
    tla.local_mem_bar(tla.params.MemType.VEC_ALL, tla.params.MemType.VEC_ALL)
    if tla.const_expr(EMIT):
        catlass_emit_gt_eq_i16(merge.ptr, positions.ptr, pivot.ptr, length)


@tla.jit
def _radix_cutoff(merge, cdf, positions, length, pivot, target_k, EMIT: tla.Constexpr[bool]):
    """Emit > cutoff, then == cutoff in candidate order; consume only TOPK."""
    with tla.vec.func(mode="simd"):
        _radix_cutoff_simd(merge, cdf, positions, length, pivot, target_k, EMIT)
    if tla.const_expr(EMIT):
        tla.pipe_barrier(tla.pipes.ALL)


@tla.jit
def _retain(values, members, kept_keys, kept_ids):
    tla.copy(_flat(values.ptr, TOPK), kept_keys)
    tla.copy(_flat(members.ptr, TOPK), kept_ids)
    tla.pipe_barrier(tla.pipes.ALL)


@tla.jit
def _row_visible(qend, klen, row, signed_batch, cap, global_end=None, period=0, rank_offset=0, interleave=1):
    batch = -signed_batch if signed_batch < 0 else signed_batch
    # Upper bound in prefix ends: empty batches (repeated ends) own no rows.
    lo = tla.Int32(0)
    hi = tla.Int32(batch)
    while lo < hi:
        mid = lo + (hi - lo) // 2
        if qend[mid] <= row:
            lo = mid + 1
        else:
            hi = mid
    visible = tla.Int32(0)
    if lo < batch:
        actual = _smin(_smax(klen[lo], tla.Int32(0)), cap)
        if tla.const_expr(global_end is not None):
            # Apply the causal offset in global coordinates before mapping to this rank.
            upper = global_end[lo] - (qend[lo] - 1 - row)
            visible = _dcp_local_visible(upper, actual, period, rank_offset, interleave)
        else:
            visible = actual if signed_batch < 0 else actual - (qend[lo] - 1 - row)
            visible = _smax(visible, tla.Int32(0))
    return visible


@tla.extern(
    source=r"""
#include "c_api/asc_simd.h"
#include <cstdint>

using namespace __cce_simd;

extern "C" __aicore__ __attribute__((noinline)) void catlass_topk_short_row_simd(
    uint64_t out_addr, int32_t visible) {
    auto dst = reinterpret_cast<__ubuf__ int32_t *>(out_addr);
    const auto mask32 = asc_create_mask_b32(PAT_ALL);
    vector_int32_t vis_v, neg1, idx;
    asc_duplicate_scalar(vis_v, visible, mask32);
    asc_duplicate_scalar(neg1, static_cast<int32_t>(-1), mask32);
    asc_arange(idx, static_cast<int32_t>(0));
    for (int32_t i = 0; i < 32; ++i) {
        vector_bool m = asc_lt(idx, vis_v, mask32);
        vector_int32_t out_v = asc_select(idx, neg1, m);
        asc_storealign(dst + i * 64, out_v, mask32);
        asc_add_scalar(idx, idx, static_cast<int32_t>(64), mask32);
    }
    asc_mem_bar(VST_VLD);
}
"""
)
def catlass_topk_short_row_simd(
    out_ub: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    visible: tla.Int32,
) -> None: ...


_TOPK_RADIX_HELPER_CPP = r"""
#include "c_api/asc_simd.h"
#include <cstdint>

using namespace __cce_simd;

static __simd_callee__ __attribute__((always_inline)) void catlass_topk_cdf_u16_impl(
    __ubuf__ uint16_t *keys, int32_t length, vector_uint8_t target, bool low_byte,
    vector_uint16_t &bins0, vector_uint16_t &bins1) {
    const auto mask16 = asc_create_mask_b16(PAT_ALL);
    const auto mask8 = asc_create_mask_b8(PAT_ALL);
    asc_duplicate_scalar(bins0, static_cast<uint16_t>(0), mask16);
    asc_duplicate_scalar(bins1, static_cast<uint16_t>(0), mask16);
    auto bytes = reinterpret_cast<__ubuf__ uint8_t *>(keys);
    int32_t full512 = length / 512;
    for (int32_t p = 0; p < full512; ++p) {
        vector_uint8_t lo0, hi0, lo1, hi1;
        asc_loadalign_deintlv(lo0, hi0, bytes + p * 1024);
        asc_loadalign_deintlv(lo1, hi1, bytes + p * 1024 + 512);
        if (low_byte) {
            vector_bool sel0 = asc_eq(hi0, target, mask8);
            vector_bool sel1 = asc_eq(hi1, target, mask8);
            asc_cumulative_histogram_bin0(bins0, lo0, sel0);
            asc_cumulative_histogram_bin1(bins1, lo0, sel0);
            asc_cumulative_histogram_bin0(bins0, lo1, sel1);
            asc_cumulative_histogram_bin1(bins1, lo1, sel1);
        } else {
            asc_cumulative_histogram_bin0(bins0, hi0, mask8);
            asc_cumulative_histogram_bin1(bins1, hi0, mask8);
            asc_cumulative_histogram_bin0(bins0, hi1, mask8);
            asc_cumulative_histogram_bin1(bins1, hi1, mask8);
        }
    }
    int32_t off256 = full512 * 2;
    int32_t full256 = length / 256;
    if (off256 < full256) {
        vector_uint8_t lo, hi;
        asc_loadalign_deintlv(lo, hi, bytes + off256 * 512);
        if (low_byte) {
            vector_bool sel = asc_eq(hi, target, mask8);
            asc_cumulative_histogram_bin0(bins0, lo, sel);
            asc_cumulative_histogram_bin1(bins1, lo, sel);
        } else {
            asc_cumulative_histogram_bin0(bins0, hi, mask8);
            asc_cumulative_histogram_bin1(bins1, hi, mask8);
        }
    }
    int32_t rem = length - full256 * 256;
    if (rem > 0) {
        vector_uint8_t lo, hi;
        asc_loadalign_deintlv(lo, hi, bytes + full256 * 512);
        uint32_t urem = static_cast<uint32_t>(rem);
        vector_bool vm = asc_update_mask_b8(urem);
        if (low_byte) {
            vector_bool sel = asc_and(asc_eq(hi, target, mask8), vm, mask8);
            asc_cumulative_histogram_bin0(bins0, lo, sel);
            asc_cumulative_histogram_bin1(bins1, lo, sel);
        } else {
            asc_cumulative_histogram_bin0(bins0, hi, vm);
            asc_cumulative_histogram_bin1(bins1, hi, vm);
        }
    }
}

static __simd_callee__ __attribute__((always_inline)) vector_int16_t catlass_topk_rank_bin_impl(
    vector_int16_t cdf0, vector_int16_t cdf1, vector_int16_t rank,
    vector_int16_t lane, vector_int16_t upper, vector_bool mask16) {
    vector_int16_t sentinel;
    asc_duplicate_scalar(sentinel, static_cast<int16_t>(32767), mask16);
    vector_int16_t lo = asc_select(lane, sentinel, asc_ge(cdf0, rank, mask16));
    vector_int16_t hi = asc_select(upper, sentinel, asc_ge(cdf1, rank, mask16));
    vector_int16_t m = asc_min(lo, hi, mask16);
    vector_int16_t rmin, brc;
    asc_reduce_min(rmin, m, mask16);
    asc_duplicate(brc, rmin, mask16);
    return brc;
}

static __simd_callee__ __attribute__((always_inline)) void catlass_topk_radix_emit_impl(
    __ubuf__ uint16_t *rk, __ubuf__ int16_t *pos_i16, int32_t length) {
    const auto mask16 = asc_create_mask_b16(PAT_ALL);
    const auto mask32 = asc_create_mask_b32(PAT_ALL);
    const auto mask8 = asc_create_mask_b8(PAT_ALL);

    vector_int16_t lane, upper, c128, zero16, one16, rank;
    asc_arange(lane, static_cast<int16_t>(0));
    asc_duplicate_scalar(c128, static_cast<int16_t>(128), mask16);
    asc_duplicate_scalar(zero16, static_cast<int16_t>(0), mask16);
    asc_duplicate_scalar(one16, static_cast<int16_t>(1), mask16);
    asc_add(upper, lane, c128, mask16);
    asc_duplicate_scalar(rank, static_cast<int16_t>(length - 2048 + 1), mask16);

    vector_uint16_t hi0u, hi1u, lo0u, lo1u;
    vector_uint8_t dummy_t;
    asc_duplicate_scalar(dummy_t, static_cast<uint8_t>(0), mask8);
    catlass_topk_cdf_u16_impl(rk, length, dummy_t, false, hi0u, hi1u);
    vector_int16_t hi0 = reinterpret_cast<vector_int16_t&>(hi0u);
    vector_int16_t hi1 = reinterpret_cast<vector_int16_t&>(hi1u);
    vector_int16_t high = catlass_topk_rank_bin_impl(hi0, hi1, rank, lane, upper, mask16);

    vector_int16_t prev_bin;
    asc_sub(prev_bin, high, one16, mask16);
    vector_int16_t p0v = asc_select(hi0, zero16, asc_eq(lane, prev_bin, mask16));
    vector_int16_t p1v = asc_select(hi1, zero16, asc_eq(upper, prev_bin, mask16));
    vector_int32_t s0_32, s1_32, s_tot32;
    asc_reduce_sum(s0_32, p0v, mask16);
    asc_reduce_sum(s1_32, p1v, mask16);
    asc_add(s_tot32, s0_32, s1_32, mask32);
    vector_int16_t s_tot16, prev_brc, low_rank;
    asc_int322int16(s_tot16, s_tot32, mask32, ASC_POSITION_EVEN);
    asc_duplicate(prev_brc, s_tot16, mask16);
    asc_sub(low_rank, rank, prev_brc, mask16);

    vector_int16_t high_sh8, target16;
    asc_shiftleft_scalar(high_sh8, high, 8, mask16);
    asc_or(target16, high, high_sh8, mask16);
    vector_uint8_t target8 = reinterpret_cast<vector_uint8_t&>(target16);

    catlass_topk_cdf_u16_impl(rk, length, target8, true, lo0u, lo1u);
    vector_int16_t lo0 = reinterpret_cast<vector_int16_t&>(lo0u);
    vector_int16_t lo1 = reinterpret_cast<vector_int16_t&>(lo1u);
    vector_int16_t low = catlass_topk_rank_bin_impl(lo0, lo1, low_rank, lane, upper, mask16);

    vector_int16_t cutoff_i16;
    asc_or(cutoff_i16, high_sh8, low, mask16);
    vector_uint16_t cutoff = reinterpret_cast<vector_uint16_t&>(cutoff_i16);

    asc_squeeze_and_storeunalign_init();
    vector_store_unalign state;
    int32_t full128 = length / 128;
    int32_t rem128 = length - full128 * 128;
    uint32_t urem = static_cast<uint32_t>(rem128 > 0 ? rem128 : 1);
    vector_bool vm = asc_update_mask_b16(urem);

    vector_int16_t off;
    asc_arange(off, static_cast<int16_t>(0));
    for (int32_t c = 0; c < full128; ++c) {
        vector_uint16_t k;
        vector_int16_t s;
        asc_loadalign(k, rk + c * 128);
        asc_squeeze_and_storeunalign(pos_i16, s, state, off, asc_gt(k, cutoff, mask16));
        asc_add_scalar(off, off, static_cast<int16_t>(128), mask16);
    }
    if (rem128 > 0) {
        vector_uint16_t kt;
        vector_int16_t st;
        asc_loadalign(kt, rk + full128 * 128);
        asc_squeeze_and_storeunalign(pos_i16, st, state, off, asc_and(asc_gt(kt, cutoff, mask16), vm, mask16));
    }
    asc_arange(off, static_cast<int16_t>(0));
    for (int32_t c = 0; c < full128; ++c) {
        vector_uint16_t k;
        vector_int16_t s;
        asc_loadalign(k, rk + c * 128);
        asc_squeeze_and_storeunalign(pos_i16, s, state, off, asc_eq(k, cutoff, mask16));
        asc_add_scalar(off, off, static_cast<int16_t>(128), mask16);
    }
    if (rem128 > 0) {
        vector_uint16_t kt;
        vector_int16_t st;
        asc_loadalign(kt, rk + full128 * 128);
        asc_squeeze_and_storeunalign(pos_i16, st, state, off, asc_and(asc_eq(kt, cutoff, mask16), vm, mask16));
    }
    asc_squeeze_and_storeunalign_finalize(pos_i16, state);
    asc_mem_bar(VST_VLD);
}
"""


@tla.extern(
    source=_TOPK_RADIX_HELPER_CPP
    + r"""
extern "C" __aicore__ __attribute__((noinline)) void catlass_topk_single_trunk_simd(
    uint64_t merge_addr, uint64_t pos_addr, uint64_t out_addr, int32_t length) {
    auto rk = reinterpret_cast<__ubuf__ uint16_t *>(merge_addr);
    auto pos_i16 = reinterpret_cast<__ubuf__ int16_t *>(pos_addr);
    auto pos_u16 = reinterpret_cast<__ubuf__ uint16_t *>(pos_addr);
    auto out_u32 = reinterpret_cast<__ubuf__ uint32_t *>(out_addr);
    const auto mask16 = asc_create_mask_b16(PAT_ALL);
    const auto mask32 = asc_create_mask_b32(PAT_ALL);

    catlass_topk_radix_emit_impl(rk, pos_i16, length);

    for (int32_t i = 0; i < 16; ++i) {
        vector_uint16_t p;
        asc_loadalign(p, pos_u16 + i * 128);
        vector_uint32_t pe, po, p0, p1;
        asc_uint162uint32(pe, p, mask16, ASC_POSITION_EVEN);
        asc_uint162uint32(po, p, mask16, ASC_POSITION_ODD);
        asc_intlv(p0, p1, pe, po);
        asc_storealign(out_u32 + i * 128, p0, mask32);
        asc_storealign(out_u32 + i * 128 + 64, p1, mask32);
    }
    asc_mem_bar(VST_VLD);
}
"""
)
def catlass_topk_single_trunk_simd(
    merge: tla.Pointer[tla.UInt16, tla.AddressSpace.ub],
    positions: tla.Pointer[tla.Int16, tla.AddressSpace.ub],
    out_ub: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    length: tla.Int32,
) -> None: ...


@tla.extern(
    source=_TOPK_RADIX_HELPER_CPP
    + r"""
extern "C" __aicore__ __attribute__((noinline)) void catlass_topk_multi_trunk_simd(
    uint64_t merge_addr, uint64_t pos_addr, uint64_t hist_k_addr,
    uint64_t src_i_addr, uint64_t dst_i_addr,
    int32_t length, int32_t prefix, int32_t begin) {
    auto rk = reinterpret_cast<__ubuf__ uint16_t *>(merge_addr);
    auto pos_i16 = reinterpret_cast<__ubuf__ int16_t *>(pos_addr);
    auto pos_u16 = reinterpret_cast<__ubuf__ uint16_t *>(pos_addr);
    auto hk = reinterpret_cast<__ubuf__ uint16_t *>(hist_k_addr);
    auto src_i = reinterpret_cast<__ubuf__ int32_t *>(src_i_addr);
    auto dst_i = reinterpret_cast<__ubuf__ int32_t *>(dst_i_addr);
    const auto mask16 = asc_create_mask_b16(PAT_ALL);
    const auto mask32 = asc_create_mask_b32(PAT_ALL);

    catlass_topk_radix_emit_impl(rk, pos_i16, length);

    vector_int32_t pref_v, base_v;
    asc_duplicate_scalar(pref_v, prefix, mask32);
    asc_duplicate_scalar(base_v, begin - prefix, mask32);
    for (int32_t i = 0; i < 16; ++i) {
        vector_uint16_t p, kv;
        asc_loadalign(p, pos_u16 + i * 128);
        asc_gather(kv, rk, p, mask16);
        asc_storealign(hk + i * 128, kv, mask16);

        vector_uint32_t pe, po, p0, p1;
        asc_uint162uint32(pe, p, mask16, ASC_POSITION_EVEN);
        asc_uint162uint32(po, p, mask16, ASC_POSITION_ODD);
        asc_intlv(p0, p1, pe, po);
        vector_int32_t p0_i = reinterpret_cast<vector_int32_t&>(p0);
        vector_int32_t p1_i = reinterpret_cast<vector_int32_t&>(p1);
        vector_int32_t new0, new1, old0, old1;
        asc_add(new0, p0_i, base_v, mask32);
        asc_add(new1, p1_i, base_v, mask32);
        if (prefix > 0) {
            vector_uint32_t z32, sp0, sp1;
            asc_duplicate_scalar(z32, static_cast<uint32_t>(0), mask32);
            vector_bool m0 = asc_lt(p0_i, pref_v, mask32);
            vector_bool m1 = asc_lt(p1_i, pref_v, mask32);
            sp0 = asc_select(p0, z32, m0);
            sp1 = asc_select(p1, z32, m1);
            asc_gather(old0, src_i, sp0, mask32);
            asc_gather(old1, src_i, sp1, mask32);
            new0 = asc_select(old0, new0, m0);
            new1 = asc_select(old1, new1, m1);
        }
        asc_storealign(dst_i + i * 128, new0, mask32);
        asc_storealign(dst_i + i * 128 + 64, new1, mask32);
    }
    asc_mem_bar(VST_VLD);
}
"""
)
def catlass_topk_multi_trunk_simd(
    merge: tla.Pointer[tla.UInt16, tla.AddressSpace.ub],
    positions: tla.Pointer[tla.Int16, tla.AddressSpace.ub],
    hist_k: tla.Pointer[tla.UInt16, tla.AddressSpace.ub],
    src_i: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    dst_i: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    length: tla.Int32,
    prefix: tla.Int32,
    begin: tla.Int32,
) -> None: ...


@tla.kernel
def qli_v4_topk(
    keys: tla.Tensor,
    qend: tla.Tensor,
    klen: tla.Tensor,
    out: tla.Tensor,
    B: tla.Int32,
    T: tla.Int32,
    CAP: tla.Int32,
) -> None:
    """Pure-SIMD double-buffered TopK over packed Q rows (TOPK=2048, dynamic B/T/CAP)."""
    merge_size = (_TRUNK + TOPK + 255) // 256 * 256
    merge = (
        _flat(tla.allocate(merge_size, tla.UInt16, tla.AddressSpace.ub, 256), merge_size),
        _flat(tla.allocate(merge_size, tla.UInt16, tla.AddressSpace.ub, 256), merge_size),
    )
    positions = _flat(tla.allocate(merge_size, tla.Int16, tla.AddressSpace.ub, 256), merge_size)
    out_ub = (
        _flat(tla.allocate(TOPK, tla.Int32, tla.AddressSpace.ub, 256), TOPK),
        _flat(tla.allocate(TOPK, tla.Int32, tla.AddressSpace.ub, 256), TOPK),
    )
    history_idx = _flat(tla.allocate(2 * TOPK, tla.Int32, tla.AddressSpace.ub, 256), 2 * TOPK)
    history_key = _flat(tla.allocate(TOPK, tla.UInt16, tla.AddressSpace.ub, 256), TOPK)

    m_in = (tla.mutex("tk_in0", id=0), tla.mutex("tk_in1", id=1))
    m_out = (tla.mutex("tk_out0", id=2), tla.mutex("tk_out1", id=3))

    with tla.vector():
        bid = tla.arch.block_idx()
        bnum = tla.arch.block_num()
        if CAP <= _TRUNK:
            # Fast single-trunk double-buffered 3-stage pipeline: MTE2 || VECTOR || MTE3 (zero BAR.ALL!)
            if bid < T:
                vis0 = _row_visible(qend, klen, bid, B, CAP)
                if vis0 > TOPK:
                    dma0 = (vis0 + 15) // 16 * 16
                    m_in[0].lock(pipe=tla.pipes.MTE2)
                    tla.copy(
                        _flat(merge[0].ptr, dma0),
                        _flat(keys.ptr + bid.to(tla.Int64) * CAP.to(tla.Int64), dma0),
                    )
                    m_in[0].unlock(pipe=tla.pipes.MTE2)

            total_steps = (T - bid + bnum - 1) // bnum if bid < T else tla.Int32(0)
            pairs = total_steps // 2
            for p_idx in tla.range(0, pairs, 1):
                for cur in (0, 1):
                    nxt = 1 - cur
                    row = bid + (p_idx * 2 + cur) * bnum
                    vis = _row_visible(qend, klen, row, B, CAP)
                    next_row = row + bnum
                    if next_row < T:
                        nvis = _row_visible(qend, klen, next_row, B, CAP)
                        if nvis > TOPK:
                            ndma = (nvis + 15) // 16 * 16
                            m_in[nxt].lock(pipe=tla.pipes.MTE2)
                            tla.copy(
                                _flat(merge[nxt].ptr, ndma),
                                _flat(keys.ptr + next_row.to(tla.Int64) * CAP.to(tla.Int64), ndma),
                            )
                            m_in[nxt].unlock(pipe=tla.pipes.MTE2)

                    m_out[cur].lock(pipe=tla.pipes.VECTOR)
                    if vis <= TOPK:
                        with tla.vec.func(mode="simd"):
                            catlass_topk_short_row_simd(out_ub[cur].ptr, vis)
                    else:
                        m_in[cur].lock(pipe=tla.pipes.VECTOR)
                        with tla.vec.func(mode="simd"):
                            catlass_topk_single_trunk_simd(merge[cur].ptr, positions.ptr, out_ub[cur].ptr, vis)
                        m_in[cur].unlock(pipe=tla.pipes.VECTOR)
                    m_out[cur].unlock(pipe=tla.pipes.VECTOR)

                    m_out[cur].lock(pipe=tla.pipes.MTE3)
                    tla.copy(
                        _flat(out.ptr + row.to(tla.Int64) * tla.Int64(TOPK), TOPK),
                        out_ub[cur],
                    )
                    m_out[cur].unlock(pipe=tla.pipes.MTE3)

            if (total_steps % 2) != 0:
                tail_row = bid + (pairs * 2) * bnum
                tail_vis = _row_visible(qend, klen, tail_row, B, CAP)
                m_out[0].lock(pipe=tla.pipes.VECTOR)
                if tail_vis <= TOPK:
                    with tla.vec.func(mode="simd"):
                        catlass_topk_short_row_simd(out_ub[0].ptr, tail_vis)
                else:
                    m_in[0].lock(pipe=tla.pipes.VECTOR)
                    with tla.vec.func(mode="simd"):
                        catlass_topk_single_trunk_simd(merge[0].ptr, positions.ptr, out_ub[0].ptr, tail_vis)
                    m_in[0].unlock(pipe=tla.pipes.VECTOR)
                m_out[0].unlock(pipe=tla.pipes.VECTOR)
                m_out[0].lock(pipe=tla.pipes.MTE3)
                tla.copy(
                    _flat(out.ptr + tail_row.to(tla.Int64) * tla.Int64(TOPK), TOPK),
                    out_ub[0],
                )
                m_out[0].unlock(pipe=tla.pipes.MTE3)
        else:
            # Multi-trunk pure-SIMD fallback for CAP > _TRUNK (e.g., 64K/128K in radix mode)
            for row in tla.range(bid, T, bnum):
                visible = _row_visible(qend, klen, row, B, CAP)
                final_slot = tla.Int32(0)
                if visible <= TOPK:
                    with tla.vec.func(mode="simd"):
                        catlass_topk_short_row_simd(history_idx.ptr, visible)
                    tla.pipe_barrier(tla.pipes.ALL)
                elif visible <= _TRUNK:
                    key_base = row.to(tla.Int64) * CAP.to(tla.Int64)
                    dma_count = (visible + 15) // 16 * 16
                    tla.copy(_flat(merge[0].ptr, dma_count), _flat(keys.ptr + key_base, dma_count))
                    tla.pipe_barrier(tla.pipes.ALL)
                    with tla.vec.func(mode="simd"):
                        catlass_topk_single_trunk_simd(merge[0].ptr, positions.ptr, history_idx.ptr, visible)
                    tla.pipe_barrier(tla.pipes.ALL)
                else:
                    key_base = row.to(tla.Int64) * CAP.to(tla.Int64)
                    ntrunks = (visible - 1) // _TRUNK + 1
                    for trunk in tla.range(0, ntrunks, 1):
                        begin = trunk * _TRUNK
                        count = visible - begin
                        if count > _TRUNK:
                            count = tla.Int32(_TRUNK)
                        prefix = tla.Int32(0)
                        if trunk > 0:
                            prefix = tla.Int32(TOPK)
                            tla.copy(_flat(merge[0].ptr, TOPK), history_key)
                            tla.pipe_barrier(tla.pipes.ALL)

                        dma_count = (count + 15) // 16 * 16
                        tla.copy(
                            _flat(merge[0].ptr + prefix.to(tla.Int64), dma_count),
                            _flat(keys.ptr + key_base + begin.to(tla.Int64), dma_count),
                        )
                        tla.pipe_barrier(tla.pipes.ALL)
                        dst_slot = (trunk % 2) * TOPK
                        src_slot = TOPK - dst_slot
                        with tla.vec.func(mode="simd"):
                            catlass_topk_multi_trunk_simd(
                                merge[0].ptr,
                                positions.ptr,
                                history_key.ptr,
                                history_idx.ptr + src_slot.to(tla.Int64),
                                history_idx.ptr + dst_slot.to(tla.Int64),
                                prefix + count,
                                prefix,
                                begin,
                            )
                        tla.pipe_barrier(tla.pipes.ALL)
                    final_slot = ((ntrunks - 1) % 2) * TOPK

                tla.copy(
                    _flat(out.ptr + row.to(tla.Int64) * tla.Int64(TOPK), TOPK),
                    _flat(history_idx.ptr + final_slot.to(tla.Int64), TOPK),
                )
                tla.pipe_barrier(tla.pipes.ALL)


def compile_qli_v4_topk(keys, qend, klen, out, B, T, CAP):
    """Compile dynamic TopK kernel."""
    return compile_with_cache_lock(
        qli_v4_topk,
        keys,
        qend,
        klen,
        out,
        tla.Int32(B),
        tla.Int32(T),
        tla.Int32(CAP),
        options="--npu-arch 3510",
    )


@tla.jit
def _piece_count(visible, span, split, splits: tla.Constexpr[int]):
    count = span
    if split == splits - 1:
        count = visible - split * span
    return count
