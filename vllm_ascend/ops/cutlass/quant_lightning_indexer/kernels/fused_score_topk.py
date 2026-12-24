# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, licensed under CANN Open Software License Agreement Version 2.0.

"""H32 MXFP8 fused score, on-chip radix selection and cross-core TopK merge."""

from __future__ import annotations

from catlass import tla

from .kv_prefetch import (
    _MX_UNIT_FLAG,
    DIM,
    MX_SCALES,
    PAGE,
    Q_CACHE_BLOCK,
    TILE_N,
    _load_mx_k_to_l0b,
    _prefetch_pair,
    _prefetch_scale_pair,
    _smax,
    _smin,
    _stagger_pair,
    _tile_pages,
)
from .score_grouped import (
    HEADS,
    K_PREFETCH_SLOTS,
    RAW_N_6Q,
    _send_mx_score_128_nobar,
    catlass_init_fixpipe_nz2nd_64h,
)
from .topk_radix import TOPK, _flat, _row_visible


@tla.extern(
    source=r"""
#include "c_api/asc_simd.h"
#include <cstdint>

using namespace __cce_simd;

static __simd_callee__ __attribute__((always_inline)) void catlass_fused_store_key(
    __ubuf__ uint16_t *dst, vector_bfloat16_t scores, vector_bool mask) {
    vector_int16_t bits = reinterpret_cast<vector_int16_t&>(scores);
    vector_int16_t fill, sign_bit, flip, key;
    asc_shiftright_scalar(fill, bits, 15, mask);
    asc_duplicate_scalar(sign_bit, static_cast<int16_t>(-32768));
    asc_or(flip, fill, sign_bit, mask);
    asc_xor(key, bits, flip, mask);
    asc_storealign(dst, reinterpret_cast<vector_uint16_t&>(key), mask);
}

// Single noinline machine-code copy (~1 KiB) shared across all call sites!
extern "C" __aicore__ __attribute__((noinline)) void catlass_reduce_two_32h_split(
    uint64_t page0_addr, uint64_t page1_addr, uint64_t weight_addr,
    uint64_t dst0_addr, uint64_t dst1_addr) {
    constexpr int32_t page = 128;
    constexpr int32_t heads = 32;
    constexpr int32_t stride = 256;
    auto x0 = reinterpret_cast<__ubuf__ bfloat16_t *>(page0_addr);
    auto x1 = reinterpret_cast<__ubuf__ bfloat16_t *>(page1_addr);
    auto w_row0 = reinterpret_cast<__ubuf__ bfloat16_t *>(weight_addr);
    auto w_row1 = reinterpret_cast<__ubuf__ bfloat16_t *>(weight_addr) + heads;
    auto d0_out = reinterpret_cast<__ubuf__ uint16_t *>(dst0_addr);
    auto d1_out = reinterpret_cast<__ubuf__ uint16_t *>(dst1_addr);
    const auto mask = asc_create_mask_b16(PAT_ALL);
    vector_bfloat16_t a0, a1, b0, b1, c0, c1, d0, d1;
    asc_duplicate_scalar(a0, static_cast<bfloat16_t>(0), mask);
    asc_duplicate_scalar(a1, static_cast<bfloat16_t>(0), mask);
    asc_duplicate_scalar(b0, static_cast<bfloat16_t>(0), mask);
    asc_duplicate_scalar(b1, static_cast<bfloat16_t>(0), mask);
    asc_duplicate_scalar(c0, static_cast<bfloat16_t>(0), mask);
    asc_duplicate_scalar(c1, static_cast<bfloat16_t>(0), mask);
    asc_duplicate_scalar(d0, static_cast<bfloat16_t>(0), mask);
    asc_duplicate_scalar(d1, static_cast<bfloat16_t>(0), mask);
    for (int32_t h = 0; h < heads; h += 2) {
        vector_bfloat16_t w00, w01, w10, w11, x;
        asc_loadalign_brc_postupdate(w00, w_row0, 1);
        asc_loadalign_brc_postupdate(w01, w_row0, 1);
        asc_loadalign_brc_postupdate(w10, w_row1, 1);
        asc_loadalign_brc_postupdate(w11, w_row1, 1);

        asc_loadalign(x, x0 + (h + 0) * stride); asc_mula(a0, x, w00, mask);
        asc_loadalign(x, x1 + (h + 0) * stride); asc_mula(b0, x, w00, mask);
        asc_loadalign(x, x0 + (h + 1) * stride); asc_mula(a1, x, w01, mask);
        asc_loadalign(x, x1 + (h + 1) * stride); asc_mula(b1, x, w01, mask);

        asc_loadalign(x, x0 + (heads + h + 0) * stride); asc_mula(c0, x, w10, mask);
        asc_loadalign(x, x1 + (heads + h + 0) * stride); asc_mula(d0, x, w10, mask);
        asc_loadalign(x, x0 + (heads + h + 1) * stride); asc_mula(c1, x, w11, mask);
        asc_loadalign(x, x1 + (heads + h + 1) * stride); asc_mula(d1, x, w11, mask);
    }
    asc_add(a0, a0, a1, mask);
    asc_add(b0, b0, b1, mask);
    asc_add(c0, c0, c1, mask);
    asc_add(d0, d0, d1, mask);
    catlass_fused_store_key(d0_out, a0, mask);
    catlass_fused_store_key(d0_out + page, b0, mask);
    catlass_fused_store_key(d1_out, c0, mask);
    catlass_fused_store_key(d1_out + page, d0, mask);
}
"""
)
def catlass_reduce_two_32h_split(
    page0: tla.Pointer[tla.BFloat16, tla.AddressSpace.ub],
    page1: tla.Pointer[tla.BFloat16, tla.AddressSpace.ub],
    weights: tla.Pointer[tla.BFloat16, tla.AddressSpace.ub],
    dst0: tla.Pointer[tla.UInt16, tla.AddressSpace.ub],
    dst1: tla.Pointer[tla.UInt16, tla.AddressSpace.ub],
) -> None: ...


# Epilogue variable-length pure-SIMD 2-pass exact radix cutoff + gather implementation (int32 global IDs)
# mode == 1: ids-only merge drain (writes 2048 ids to dst_id_addr, no key gather/copy-back)
# mode == 2: Stage-1 merge drain (writes 2048 keys to dst_k_addr AND 2048 ids to dst_id_addr)
# mode == 3: general rollover drain (writes keys/ids to dst_k/dst_id AND copies back into rk/ri[0..2047])
_RADIX_DRAIN_IMPL_CPP = r"""
static __simd_callee__ __attribute__((always_inline)) void catlass_cdf_u16_impl(
    __ubuf__ uint16_t *keys, int32_t length, vector_uint8_t target, bool low_byte,
    vector_uint16_t &bins0, vector_uint16_t &bins1) {
    const auto mask16 = asc_create_mask_b16(PAT_ALL);
    const auto mask8 = asc_create_mask_b8(PAT_ALL);
    asc_duplicate_scalar(bins0, static_cast<uint16_t>(0), mask16);
    asc_duplicate_scalar(bins1, static_cast<uint16_t>(0), mask16);
    auto bytes = reinterpret_cast<__ubuf__ uint8_t *>(keys);
    int32_t full256 = length / 256;
    for (int32_t p = 0; p < full256; ++p) {
        vector_uint8_t lo, hi;
        asc_loadalign_deintlv(lo, hi, bytes + p * 512);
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

static __simd_callee__ __attribute__((always_inline)) vector_int16_t catlass_rank_bin_impl(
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

static __aicore__ __attribute__((always_inline)) void catlass_radix_drain_impl(
    uint64_t rk_addr, uint64_t ri_addr, uint64_t pos_addr,
    uint64_t dst_k_addr, uint64_t dst_id_addr, int32_t length, int32_t mode, int32_t parity = -1) {
    auto rk = reinterpret_cast<__ubuf__ uint16_t *>(rk_addr);
    auto ri = reinterpret_cast<__ubuf__ int32_t *>(ri_addr);
    auto pos_i16 = reinterpret_cast<__ubuf__ int16_t *>(pos_addr);
    auto pos_u16 = reinterpret_cast<__ubuf__ uint16_t *>(pos_addr);
    auto kk = reinterpret_cast<__ubuf__ uint16_t *>(dst_k_addr);
    auto ki = reinterpret_cast<__ubuf__ int32_t *>(dst_id_addr);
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
    catlass_cdf_u16_impl(rk, length, dummy_t, false, hi0u, hi1u);
    vector_int16_t hi0 = reinterpret_cast<vector_int16_t&>(hi0u);
    vector_int16_t hi1 = reinterpret_cast<vector_int16_t&>(hi1u);
    vector_int16_t high = catlass_rank_bin_impl(hi0, hi1, rank, lane, upper, mask16);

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

    catlass_cdf_u16_impl(rk, length, target8, true, lo0u, lo1u);
    vector_int16_t lo0 = reinterpret_cast<vector_int16_t&>(lo0u);
    vector_int16_t lo1 = reinterpret_cast<vector_int16_t&>(lo1u);
    vector_int16_t low = catlass_rank_bin_impl(lo0, lo1, low_rank, lane, upper, mask16);

    vector_int16_t cutoff_i16;
    asc_or(cutoff_i16, high_sh8, low, mask16);
    vector_uint16_t cutoff = reinterpret_cast<vector_uint16_t&>(cutoff_i16);
    if (mode == 2 && length <= 5376) {
        asc_storealign(pos_u16 + 6400, cutoff, mask16);
    }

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

    for (int32_t i = 0; i < 16; ++i) {
        vector_uint16_t p;
        asc_loadalign(p, pos_u16 + i * 128);
        if (mode == 2 || mode == 3) {
            vector_uint16_t kv;
            asc_gather(kv, rk, p, mask16);
            asc_storealign(kk + i * 128, kv, mask16);
        }
        vector_int32_t id0, id1;
        vector_uint32_t pe, po, p0, p1;
        if (parity >= 16) {
            // B1: lanes are stored in logical (even, odd) pair order.
            // A position gives the shard, pair within the shard and byte.
            const bool small = parity < 24;
            const int32_t stride = small ? 1024 : 2048;
            vector_uint16_t low, tile, odd, high, m, v;
            asc_duplicate_scalar(m, static_cast<uint16_t>(255), mask16);
            asc_and(low,p,m,mask16);
            asc_duplicate_scalar(m, static_cast<uint16_t>(stride-256), mask16);
            asc_and(tile,p,m,mask16);
            asc_add(tile,tile,tile,mask16);
            asc_duplicate_scalar(m, static_cast<uint16_t>(stride), mask16);
            asc_and(odd,p,m,mask16);
            if (small) asc_shiftright_scalar(odd,odd,2,mask16);
            else asc_shiftright_scalar(odd,odd,3,mask16);
            asc_duplicate_scalar(m, static_cast<uint16_t>(-2*stride), mask16);
            asc_and(high,p,m,mask16);
            asc_or(v,low,tile,mask16);
            asc_or(v,v,odd,mask16);
            asc_or(v,v,high,mask16);
            asc_uint162uint32(pe,v,mask16,ASC_POSITION_EVEN);
            asc_uint162uint32(po,v,mask16,ASC_POSITION_ODD);
            asc_intlv(p0,p1,pe,po);
            int32_t start = (parity & 7) * stride * 8;
            asc_add_scalar(id0,reinterpret_cast<vector_int32_t&>(p0),start,mask32);
            asc_add_scalar(id1,reinterpret_cast<vector_int32_t&>(p1),start,mask32);
        } else if (parity >= 6) {
            // Four or eight lanes. Only the 128K four-lane case needs bit 16.
            vector_uint16_t packed;
            asc_gather(packed,reinterpret_cast<__ubuf__ uint16_t *>(ri),p,mask16);
            asc_uint162uint32(pe,packed,mask16,ASC_POSITION_EVEN);
            asc_uint162uint32(po,packed,mask16,ASC_POSITION_ODD);
            asc_intlv(p0,p1,pe,po);
            id0 = reinterpret_cast<vector_int32_t&>(p0);
            id1 = reinterpret_cast<vector_int32_t&>(p1);
            if (parity == 7) {
                vector_uint16_t edge, flag, z;
                asc_duplicate_scalar(edge,static_cast<uint16_t>(6144),mask16);
                asc_duplicate_scalar(z,static_cast<uint16_t>(0),mask16);
                asc_duplicate_scalar(flag,static_cast<uint16_t>(32768),mask16);
                flag = asc_select(flag,z,asc_ge(p,edge,mask16));
                asc_uint162uint32(pe,flag,mask16,ASC_POSITION_EVEN);
                asc_uint162uint32(po,flag,mask16,ASC_POSITION_ODD);
                asc_intlv(p0,p1,pe,po);
                vector_int32_t a = reinterpret_cast<vector_int32_t&>(p0);
                vector_int32_t b = reinterpret_cast<vector_int32_t&>(p1);
                asc_add(a,a,a,mask32);
                asc_add(b,b,b,mask32);
                asc_add(id0,id0,a,mask32);
                asc_add(id1,id1,b,mask32);
            }
        } else if (parity >= 0) {
            // Packed local IDs omit the alternating 256-token page-pair bit.
            vector_uint16_t packed, boundary, own, peer, bit;
            asc_gather(packed, reinterpret_cast<__ubuf__ uint16_t *>(ri), p, mask16);
            asc_duplicate_scalar(boundary, static_cast<uint16_t>(2688), mask16);
            asc_duplicate_scalar(own, static_cast<uint16_t>(parity * 256), mask16);
            asc_duplicate_scalar(peer, static_cast<uint16_t>((1-parity) * 256), mask16);
            bit = asc_select(peer, own, asc_ge(p,boundary,mask16));
            vector_uint32_t be, bo, b0, b1;
            asc_uint162uint32(be, bit, mask16, ASC_POSITION_EVEN);
            asc_uint162uint32(bo, bit, mask16, ASC_POSITION_ODD);
            asc_intlv(b0,b1,be,bo);
            asc_uint162uint32(pe, packed, mask16, ASC_POSITION_EVEN);
            asc_uint162uint32(po, packed, mask16, ASC_POSITION_ODD);
            asc_intlv(p0,p1,pe,po);
            id0 = reinterpret_cast<vector_int32_t&>(p0);
            id1 = reinterpret_cast<vector_int32_t&>(p1);
            vector_int32_t hi, h0, h1;
            asc_duplicate_scalar(hi, 65280, mask32);
            asc_and(h0,id0,hi,mask32);
            asc_and(h1,id1,hi,mask32);
            asc_add(id0,id0,h0,mask32);
            asc_add(id1,id1,h1,mask32);
            asc_add(id0,id0,reinterpret_cast<vector_int32_t&>(b0),mask32);
            asc_add(id1,id1,reinterpret_cast<vector_int32_t&>(b1),mask32);
        } else {
            asc_uint162uint32(pe, p, mask16, ASC_POSITION_EVEN);
            asc_uint162uint32(po, p, mask16, ASC_POSITION_ODD);
            asc_intlv(p0, p1, pe, po);
            asc_gather(id0, ri, p0, mask32);
            asc_gather(id1, ri, p1, mask32);
        }
        asc_storealign(ki + i * 128, id0, mask32);
        asc_storealign(ki + i * 128 + 64, id1, mask32);
    }
    asc_mem_bar(VST_VLD);
    if (mode == 3) {
        for (int32_t i = 0; i < 16; ++i) {
            vector_uint16_t kv;
            asc_loadalign(kv, kk + i * 128);
            asc_storealign(rk + i * 128, kv, mask16);
            vector_int32_t id0, id1;
            asc_loadalign(id0, ki + i * 128);
            asc_loadalign(id1, ki + i * 128 + 64);
            asc_storealign(ri + i * 128, id0, mask32);
            asc_storealign(ri + i * 128 + 64, id1, mask32);
        }
        asc_mem_bar(VST_VLD);
    }
}
"""


@tla.extern(
    source='#include "c_api/asc_simd.h"\n#include <cstdint>\nusing namespace __cce_simd;\n'
    + _RADIX_DRAIN_IMPL_CPP
    + r"""
extern "C" __aicore__ __attribute__((noinline)) void catlass_radix_drain_u16(
    uint64_t rk_addr, uint64_t ri_addr, uint64_t pos_addr,
    uint64_t dst_k_addr, uint64_t dst_id_addr, int32_t length, int32_t mode) {
    // Lengths are in H32 candidates. Keep the dynamic fallback for ragged groups.
    #define MERGE(N,M,P) catlass_radix_drain_impl(rk_addr,ri_addr,pos_addr,dst_k_addr,dst_id_addr,N,M,P)
    if (mode >= 24) MERGE(16384,2,mode);
    else if (mode >= 16) MERGE(8192,2,mode);
    else if (mode == 12) MERGE(4096,2,-1);
    else if (mode >= 10) MERGE(5376,2,mode-10);
    else if (mode == 8) MERGE(24576,1,mode);
    else if (mode >= 6) MERGE(12288,1,mode);
    else if (mode >= 4) MERGE(5376,1,mode-4);
    else if (mode == 2) {
        if (length == 16384) MERGE(16384,2,-1);
        else if (length == 8192) MERGE(8192,2,-1);
        else if (length == 4096) MERGE(4096,2,-1);
        else MERGE(length,2,-1);
    }
    else if (length == 4096) MERGE(4096,1,-1);
    else if (length == 8192) MERGE(8192,1,-1);
    else if (length == 16384) MERGE(16384,1,-1);
    else MERGE(length,mode,-1);
    #undef MERGE
}
"""
)
def catlass_radix_drain_u16(
    rk: tla.Pointer[tla.UInt16, tla.AddressSpace.ub],
    ri: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    pos: tla.Pointer[tla.Int16, tla.AddressSpace.ub],
    dst_k: tla.Pointer[tla.UInt16, tla.AddressSpace.ub],
    dst_id: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    length: tla.Int32,
    mode: tla.Int32,
) -> None: ...


@tla.extern(
    source=r"""
#include "c_api/asc_simd.h"
#include <cstdint>

using namespace __cce_simd;

extern "C" __aicore__ __attribute__((noinline)) void catlass_fused_short_row(
    uint64_t kept_i_addr, int32_t visible) {
    auto dst = reinterpret_cast<__ubuf__ int32_t *>(kept_i_addr);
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
def catlass_fused_short_row(
    kept_ids: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    visible: tla.Int32,
) -> None: ...


@tla.extern(
    source=r"""
#include "c_api/asc_simd.h"
#include <cstdint>

using namespace __cce_simd;

extern "C" __aicore__ __attribute__((noinline)) void catlass_add_offset_i32_2048(
    uint64_t ids_addr, int32_t offset) {
    auto p = reinterpret_cast<__ubuf__ int32_t *>(ids_addr);
    const auto mask32 = asc_create_mask_b32(PAT_ALL);
    for (int32_t i = 0; i < 32; ++i) {
        vector_int32_t v;
        asc_loadalign(v, p + i * 64);
        asc_add_scalar(v, v, offset, mask32);
        asc_storealign(p + i * 64, v, mask32);
    }
    asc_mem_bar(VST_VLD);
}
"""
)
def catlass_add_offset_i32_2048(
    ids: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    offset: tla.Int32,
) -> None: ...


# ---------------------------------------------------------------------------
# TLA JIT Helpers for Score Step & Staggered Quad Ingest
# ---------------------------------------------------------------------------


@tla.jit
def _step_pair_splitk(
    idx,
    pair_begin,
    pair_count,
    pair_end,
    need_sf_free,
    batch,
    pages,
    physical_pages,
    single_q_block,
    group_query,
    group_rows,
    end,
    kv,
    k,
    sk,
    table,
    l1_k,
    l1_sk,
    l0_q,
    l0_k,
    l0_c,
    l0c_ptrs,
    raw,
    scale_ub,
    ws_ub,
    batch_k_pool,
    buf_off,
    m_l1k,
    m_l0k,
    m_w,
    m_sf,
    ready,
    free,
    sf_ready,
    sf_free,
    SLOT: tla.Constexpr[int],
    HALF_IDX: tla.Constexpr[int],
    K_BANK: tla.Constexpr[int],
    PAGE_STRIDE: tla.Constexpr[int],
    SCALE_STRIDE: tla.Constexpr[int],
    WIDTH: tla.Constexpr[int],
    FULL_PREFIX: tla.Constexpr[bool],
):
    """Alternate AIV owners for one 128x256 prefill tile or three 64x256 decode tiles."""
    REUSE_Q = 4 if WIDTH == 4 else 6
    cur_pair = pair_begin + idx
    refill_k_idx = idx + K_PREFETCH_SLOTS
    refill_sf_idx = idx + K_PREFETCH_SLOTS
    SF_AIV = SLOT % 2
    min_row_vis = kv if FULL_PREFIX else kv - (end - group_query - 1)
    full_vis_pair = group_rows == REUSE_Q and cur_pair * TILE_N + TILE_N <= min_row_vis

    with tla.cube():
        cv0, cv1, _, _ = _tile_pages(table, batch, cur_pair, pages, physical_pages)
        if cv0 or cv1:
            tla.cross_core_wait_flag(sf_ready, tla.pipes.MTE1, aiv_id=SF_AIV)
            _load_mx_k_to_l0b(
                l1_k[SLOT],
                l1_sk[SLOT],
                l0_k[K_BANK],
                m_l1k[SLOT],
                m_l0k[K_BANK],
            )
            if refill_sf_idx < pair_count or need_sf_free != 0:
                tla.cross_core_set_flag(sf_free, tla.pipes.MTE1, aiv_id=SF_AIV)
        elif need_sf_free != 0 and refill_sf_idx >= pair_count:
            tla.cross_core_set_flag(sf_free, tla.pipes.MTE1, aiv_id=SF_AIV)
        if refill_k_idx < pair_count:
            _prefetch_pair(
                l1_k[SLOT],
                m_l1k[SLOT],
                k,
                table,
                batch,
                pair_begin + refill_k_idx,
                pair_end,
                pages,
                physical_pages,
                single_q_block,
                PAGE_STRIDE,
            )
        if cv0 or cv1:
            m_l0k[K_BANK].lock(pipe=tla.pipes.CUBE)
            if full_vis_pair:
                for qslot in (0,) if WIDTH == 4 else (0, 1, 2):
                    TILE_MOD = (SLOT * 3 + qslot) % 4
                    C_BANK = TILE_MOD % 2
                    RB = TILE_MOD // 2
                    tla.mmad_mx(
                        l0_c[C_BANK],
                        l0_q[qslot],
                        l0_k[K_BANK],
                        init_c=True,
                        unit_flag=_MX_UNIT_FLAG,
                    )
                    tla.cross_core_wait_flag(free[RB], tla.pipes.FIX, aiv_id=C_BANK)
                    _send_mx_score_128_nobar(l0c_ptrs[C_BANK], raw[RB], ready[RB], C_BANK, WIDTH)
            else:
                for qslot in (0,) if WIDTH == 4 else (0, 1, 2):
                    c_query = group_query + qslot * WIDTH
                    c_qr = _smin(tla.Int32(WIDTH), end - c_query)
                    c_vis = kv if FULL_PREFIX else kv - (end - c_query - c_qr)
                    if c_qr > 0 and cur_pair * TILE_N < c_vis:
                        TILE_MOD = (SLOT * 3 + qslot) % 4
                        C_BANK = TILE_MOD % 2
                        RB = TILE_MOD // 2
                        tla.mmad_mx(
                            l0_c[C_BANK],
                            l0_q[qslot],
                            l0_k[K_BANK],
                            init_c=True,
                            unit_flag=_MX_UNIT_FLAG,
                        )
                        tla.cross_core_wait_flag(free[RB], tla.pipes.FIX, aiv_id=C_BANK)
                        _send_mx_score_128_nobar(l0c_ptrs[C_BANK], raw[RB], ready[RB], C_BANK, WIDTH)
            m_l0k[K_BANK].unlock(pipe=tla.pipes.CUBE)

    with tla.vector():
        aiv = tla.arch.sub_block_idx()
        rv0, rv1, rt0, rt1 = _tile_pages(table, batch, cur_pair, pages, physical_pages)
        if refill_sf_idx < pair_count and aiv == SF_AIV:
            refill_pair = pair_begin + refill_sf_idx
            if rv0 or rv1:
                tla.cross_core_wait_flag(sf_free, tla.pipes.MTE3, aiv_id=SF_AIV)
            _prefetch_scale_pair(
                scale_ub,
                l1_sk[SLOT],
                m_sf,
                sk,
                table,
                batch,
                refill_pair,
                pair_end,
                pages,
                physical_pages,
                single_q_block,
                sf_ready,
                SF_AIV,
                SCALE_STRIDE,
            )

        if rv0 or rv1:
            reverse = rv0 and rv1 and rt0 > rt1
            first = tla.Int32(PAGE) if reverse else tla.Int32(0)
            second = PAGE - first
            h_off = buf_off + tla.Int64(HALF_IDX * TILE_N)
            # Unified single-copy qslot loop (halves Vector code size!)
            for qslot in (0,) if WIDTH == 4 else (0, 1, 2):
                TILE_MOD = (SLOT * 3 + qslot) % 4
                AIV = TILE_MOD % 2
                RB = TILE_MOD // 2
                if aiv == AIV:
                    v_live = full_vis_pair
                    if not v_live:
                        v_query = group_query + qslot * WIDTH
                        v_qr = _smin(tla.Int32(WIDTH), end - v_query)
                        v_vis = kv if FULL_PREFIX else kv - (end - v_query - v_qr)
                        v_live = v_qr > 0 and cur_pair * TILE_N < v_vis
                    if v_live:
                        r0_off = h_off + tla.Int64((qslot * 2) * 1024)
                        tla.cross_core_wait_flag(ready[RB], tla.pipes.VECTOR, aiv_id=AIV)
                        m_w.lock(pipe=tla.pipes.VECTOR)
                        with tla.vec.func(mode="simd"):
                            catlass_reduce_two_32h_split(
                                raw[RB] + first.to(tla.Int64),
                                raw[RB] + second.to(tla.Int64),
                                ws_ub[qslot],
                                batch_k_pool + r0_off,
                                batch_k_pool + r0_off + tla.Int64(1024),
                            )
                            if tla.const_expr(WIDTH == 4):
                                catlass_reduce_two_32h_split(
                                    raw[RB] + 16384 + first.to(tla.Int64),
                                    raw[RB] + 16384 + second.to(tla.Int64),
                                    ws_ub[qslot] + 64,
                                    batch_k_pool + r0_off + tla.Int64(2048),
                                    batch_k_pool + r0_off + tla.Int64(2048) + tla.Int64(1024),
                                )
                        m_w.unlock(pipe=tla.pipes.VECTOR)
                        tla.cross_core_set_flag(free[RB], tla.pipes.VECTOR, aiv_id=AIV)


_DRAIN_5376_IMPL_CPP = r"""
template<int32_t BLOCKS256>
static __simd_callee__ __attribute__((always_inline)) void catlass_cdf_const_impl(
    __ubuf__ uint16_t *keys, vector_uint8_t target, bool low_byte,
    vector_uint16_t &bins0, vector_uint16_t &bins1) {
    const auto mask16 = asc_create_mask_b16(PAT_ALL);
    const auto mask8 = asc_create_mask_b8(PAT_ALL);
    asc_duplicate_scalar(bins0, static_cast<uint16_t>(0), mask16);
    asc_duplicate_scalar(bins1, static_cast<uint16_t>(0), mask16);
    auto bytes = reinterpret_cast<__ubuf__ uint8_t *>(keys);
    for (int32_t p = 0; p < BLOCKS256; ++p) {
        vector_uint8_t lo, hi;
        asc_loadalign_deintlv(lo, hi, bytes + p * 512);
        if (low_byte) {
            vector_bool sel = asc_eq(hi, target, mask8);
            asc_cumulative_histogram_bin0(bins0, lo, sel);
            asc_cumulative_histogram_bin1(bins1, lo, sel);
        } else {
            asc_cumulative_histogram_bin0(bins0, hi, mask8);
            asc_cumulative_histogram_bin1(bins1, hi, mask8);
        }
    }
}

static __simd_callee__ __attribute__((always_inline)) vector_int16_t catlass_rank_bin_const_impl(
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

// Compact zero-pad of rk[occ .. n_elem - 1] (handles arbitrary occ <= n_elem, 128-aligned n_elem)
static __simd_callee__ __attribute__((always_inline)) void catlass_zero_pad_range_impl(
    __ubuf__ uint16_t *rk, int32_t occ, int32_t n_elem) {
    if (occ >= n_elem) return;
    const auto mask16 = asc_create_mask_b16(PAT_ALL);
    vector_uint16_t z16;
    asc_duplicate_scalar(z16, static_cast<uint16_t>(0), mask16);
    int32_t rem = occ & 127;
    if (rem != 0) {
        int32_t base128 = occ - rem;
        uint32_t urem = static_cast<uint32_t>(rem);
        vector_bool vm = asc_update_mask_b16(urem);
        vector_uint16_t kv;
        asc_loadalign(kv, rk + base128);
        kv = asc_select(kv, z16, vm);
        asc_storealign(rk + base128, kv, mask16);
        occ = base128 + 128;
    }
    for (int32_t p = occ; p < n_elem; p += 128) {
        asc_storealign(rk + p, z16, mask16);
    }
    asc_mem_bar(VST_VLD);
}

// Zero-pads rk[occ..N_ELEM-1], runs 2-pass CDF, stores exact 2048th cutoff to piv!
template<int32_t BLOCKS256>
static __simd_callee__ __attribute__((always_inline)) void catlass_drain_phaseA_const_impl(
    __ubuf__ uint16_t *rk, __ubuf__ uint16_t *piv, int32_t occ) {
    constexpr int32_t N_ELEM = BLOCKS256 * 256;
    const auto mask16 = asc_create_mask_b16(PAT_ALL);
    const auto mask32 = asc_create_mask_b32(PAT_ALL);
    const auto mask8 = asc_create_mask_b8(PAT_ALL);
    catlass_zero_pad_range_impl(rk, occ, N_ELEM);

    vector_int16_t lane, upper, c128, zero16, one16, rank;
    asc_arange(lane, static_cast<int16_t>(0));
    asc_duplicate_scalar(c128, static_cast<int16_t>(128), mask16);
    asc_duplicate_scalar(zero16, static_cast<int16_t>(0), mask16);
    asc_duplicate_scalar(one16, static_cast<int16_t>(1), mask16);
    asc_add(upper, lane, c128, mask16);
    asc_duplicate_scalar(rank, static_cast<int16_t>(N_ELEM - 2048 + 1), mask16);

    vector_uint16_t hi0u, hi1u, lo0u, lo1u;
    vector_uint8_t dummy_t;
    asc_duplicate_scalar(dummy_t, static_cast<uint8_t>(0), mask8);
    catlass_cdf_const_impl<BLOCKS256>(rk, dummy_t, false, hi0u, hi1u);
    vector_int16_t hi0 = reinterpret_cast<vector_int16_t&>(hi0u);
    vector_int16_t hi1 = reinterpret_cast<vector_int16_t&>(hi1u);
    vector_int16_t high = catlass_rank_bin_const_impl(hi0, hi1, rank, lane, upper, mask16);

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

    catlass_cdf_const_impl<BLOCKS256>(rk, target8, true, lo0u, lo1u);
    vector_int16_t lo0 = reinterpret_cast<vector_int16_t&>(lo0u);
    vector_int16_t lo1 = reinterpret_cast<vector_int16_t&>(lo1u);
    vector_int16_t low = catlass_rank_bin_const_impl(lo0, lo1, low_rank, lane, upper, mask16);

    vector_int16_t cutoff_i16;
    asc_or(cutoff_i16, high_sh8, low, mask16);
    vector_uint16_t cutoff = reinterpret_cast<vector_uint16_t&>(cutoff_i16);
    asc_storealign(piv, cutoff, mask16);
    asc_mem_bar(VST_VLD);
}

// Returns new_occ in {2048, 2176} (all elements >= cutoff kept when ge_cnt <= 2176; rare tie fallback picks exact
// 2048).
template<int32_t BLOCKS256>
static __simd_callee__ __attribute__((always_inline)) int32_t catlass_drain_phaseB_ge_const_impl(
    __ubuf__ uint16_t *rk, __ubuf__ uint16_t *ri16, __ubuf__ uint16_t *piv,
    __ubuf__ int16_t *pos_i16, __ubuf__ uint32_t *ar_u32) {
    constexpr int32_t BLOCKS128 = BLOCKS256 * 2;
    const auto mask16 = asc_create_mask_b16(PAT_ALL);
    auto pos_u16 = reinterpret_cast<__ubuf__ uint16_t *>(pos_i16);
    auto scratch_2k = pos_u16 + 2176;
    auto scratch_id2k = pos_u16 + 4352;
    vector_uint16_t cutoff;
    asc_loadalign(cutoff, piv);

    asc_squeeze_and_storeunalign_init();
    vector_store_unalign state;
    vector_int16_t off;
    asc_arange(off, static_cast<int16_t>(0));
    for (int32_t c = 0; c < BLOCKS128; ++c) {
        vector_uint16_t k;
        vector_int16_t s;
        asc_loadalign(k, rk + c * 128);
        asc_squeeze_and_storeunalign(pos_i16, s, state, off, asc_ge(k, cutoff, mask16));
        asc_add_scalar(off, off, static_cast<int16_t>(128), mask16);
    }
    asc_squeeze_and_storeunalign_finalize(pos_i16, state);
    sprsti(SPR_AR, ar_u32, 0);
    asc_mem_bar(VST_LD);
    int32_t ge_cnt = static_cast<int32_t>(ar_u32[0] >> 1);
    int32_t out_cnt = ge_cnt;
    if (ge_cnt > 2176) {
        asc_squeeze_and_storeunalign_init();
        vector_store_unalign st2;
        asc_arange(off, static_cast<int16_t>(0));
        for (int32_t c = 0; c < BLOCKS128; ++c) {
            vector_uint16_t k;
            vector_int16_t s;
            asc_loadalign(k, rk + c * 128);
            asc_squeeze_and_storeunalign(pos_i16, s, st2, off, asc_gt(k, cutoff, mask16));
            asc_add_scalar(off, off, static_cast<int16_t>(128), mask16);
        }
        asc_arange(off, static_cast<int16_t>(0));
        for (int32_t c = 0; c < BLOCKS128; ++c) {
            vector_uint16_t k;
            vector_int16_t s;
            asc_loadalign(k, rk + c * 128);
            asc_squeeze_and_storeunalign(pos_i16, s, st2, off, asc_eq(k, cutoff, mask16));
            asc_add_scalar(off, off, static_cast<int16_t>(128), mask16);
        }
        asc_squeeze_and_storeunalign_finalize(pos_i16, st2);
        out_cnt = 2048;
    }
    asc_mem_bar(VST_VLD);

    int32_t full128 = out_cnt >> 7;
    int32_t tail128 = out_cnt & 127;
    int32_t n_vec = full128 + (tail128 > 0 ? 1 : 0);
    vector_uint16_t z16;
    asc_duplicate_scalar(z16, static_cast<uint16_t>(0), mask16);
    if (full128 > 0) {
        for (int32_t i = 0; i < full128; ++i) {
            vector_uint16_t p, kv, iv;
            asc_loadalign(p, pos_u16 + i * 128);
            asc_gather(kv, rk, p, mask16);
            asc_gather(iv, ri16, p, mask16);
            asc_storealign(scratch_2k + i * 128, kv, mask16);
            asc_storealign(scratch_id2k + i * 128, iv, mask16);
        }
    }
    if (tail128 > 0) {
        uint32_t urem = static_cast<uint32_t>(tail128);
        vector_bool m_rem = asc_update_mask_b16(urem);
        vector_uint16_t p, kv, iv;
        asc_loadalign(p, pos_u16 + full128 * 128);
        p = asc_select(p, z16, m_rem);
        asc_gather(kv, rk, p, m_rem);
        asc_gather(iv, ri16, p, m_rem);
        kv = asc_select(kv, z16, m_rem);
        asc_storealign(scratch_2k + full128 * 128, kv, mask16);
        asc_storealign(scratch_id2k + full128 * 128, iv, mask16);
    }
    asc_mem_bar(VST_VLD);
    for (int32_t i = 0; i < n_vec; ++i) {
        vector_uint16_t kv, iv;
        asc_loadalign(kv, scratch_2k + i * 128);
        asc_loadalign(iv, scratch_id2k + i * 128);
        asc_storealign(rk + i * 128, kv, mask16);
        asc_storealign(ri16 + i * 128, iv, mask16);
    }
    asc_mem_bar(VST_VLD);
    return (out_cnt + 15) & ~15;
}

template<int32_t BLOCKS256>
static __simd_callee__ __attribute__((always_inline)) int32_t catlass_drain_fast_ge_impl(
    __ubuf__ uint16_t *rk, __ubuf__ uint16_t *ri16, __ubuf__ uint16_t *piv,
    __ubuf__ int16_t *pos_i16, __ubuf__ uint32_t *ar_u32, int32_t occ) {
    catlass_drain_phaseA_const_impl<BLOCKS256>(rk, piv, occ);
    return catlass_drain_phaseB_ge_const_impl<BLOCKS256>(rk, ri16, piv, pos_i16, ar_u32);
}

// Exact-2048 drain for final_mode 0/1/2 (used outside hot loop in catlass_finalize_rows_simd)
template<int32_t BLOCKS256>
static __simd_callee__ __attribute__((always_inline)) void catlass_drain_const_u16_impl(
    __ubuf__ uint16_t *rk, __ubuf__ uint16_t *ri16, __ubuf__ uint16_t *piv,
    __ubuf__ int16_t *pos_i16, int32_t occ) {
    constexpr int32_t N_ELEM = BLOCKS256 * 256;
    constexpr int32_t BLOCKS128 = BLOCKS256 * 2;
    const auto mask16 = asc_create_mask_b16(PAT_ALL);
    const auto mask32 = asc_create_mask_b32(PAT_ALL);
    const auto mask8 = asc_create_mask_b8(PAT_ALL);
    auto pos_u16 = reinterpret_cast<__ubuf__ uint16_t *>(pos_i16);
    auto scratch_2k = pos_u16 + 2048;
    auto scratch_id2k = pos_u16 + 4096;
    catlass_zero_pad_range_impl(rk, occ, N_ELEM);

    vector_int16_t lane, upper, c128, zero16, one16, rank;
    asc_arange(lane, static_cast<int16_t>(0));
    asc_duplicate_scalar(c128, static_cast<int16_t>(128), mask16);
    asc_duplicate_scalar(zero16, static_cast<int16_t>(0), mask16);
    asc_duplicate_scalar(one16, static_cast<int16_t>(1), mask16);
    asc_add(upper, lane, c128, mask16);
    asc_duplicate_scalar(rank, static_cast<int16_t>(N_ELEM - 2048 + 1), mask16);

    vector_uint16_t hi0u, hi1u, lo0u, lo1u;
    vector_uint8_t dummy_t;
    asc_duplicate_scalar(dummy_t, static_cast<uint8_t>(0), mask8);
    catlass_cdf_const_impl<BLOCKS256>(rk, dummy_t, false, hi0u, hi1u);
    vector_int16_t hi0 = reinterpret_cast<vector_int16_t&>(hi0u);
    vector_int16_t hi1 = reinterpret_cast<vector_int16_t&>(hi1u);
    vector_int16_t high = catlass_rank_bin_const_impl(hi0, hi1, rank, lane, upper, mask16);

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

    catlass_cdf_const_impl<BLOCKS256>(rk, target8, true, lo0u, lo1u);
    vector_int16_t lo0 = reinterpret_cast<vector_int16_t&>(lo0u);
    vector_int16_t lo1 = reinterpret_cast<vector_int16_t&>(lo1u);
    vector_int16_t low = catlass_rank_bin_const_impl(lo0, lo1, low_rank, lane, upper, mask16);

    vector_int16_t cutoff_i16;
    asc_or(cutoff_i16, high_sh8, low, mask16);
    vector_uint16_t cutoff = reinterpret_cast<vector_uint16_t&>(cutoff_i16);
    asc_storealign(piv, cutoff, mask16);

    asc_squeeze_and_storeunalign_init();
    vector_store_unalign state;
    vector_int16_t off;
    asc_arange(off, static_cast<int16_t>(0));
    for (int32_t c = 0; c < BLOCKS128; ++c) {
        vector_uint16_t k;
        vector_int16_t s;
        asc_loadalign(k, rk + c * 128);
        asc_squeeze_and_storeunalign(pos_i16, s, state, off, asc_gt(k, cutoff, mask16));
        asc_add_scalar(off, off, static_cast<int16_t>(128), mask16);
    }
    asc_arange(off, static_cast<int16_t>(0));
    for (int32_t c = 0; c < BLOCKS128; ++c) {
        vector_uint16_t k;
        vector_int16_t s;
        asc_loadalign(k, rk + c * 128);
        asc_squeeze_and_storeunalign(pos_i16, s, state, off, asc_eq(k, cutoff, mask16));
        asc_add_scalar(off, off, static_cast<int16_t>(128), mask16);
    }
    asc_squeeze_and_storeunalign_finalize(pos_i16, state);
    asc_mem_bar(VST_VLD);

    for (int32_t i = 0; i < 16; ++i) {
        vector_uint16_t p, kv, iv;
        asc_loadalign(p, pos_u16 + i * 128);
        asc_gather(kv, rk, p, mask16);
        asc_gather(iv, ri16, p, mask16);
        asc_storealign(scratch_2k + i * 128, kv, mask16);
        asc_storealign(scratch_id2k + i * 128, iv, mask16);
    }
    asc_mem_bar(VST_VLD);
    for (int32_t i = 0; i < 16; ++i) {
        vector_uint16_t kv, iv;
        asc_loadalign(kv, scratch_2k + i * 128);
        asc_loadalign(iv, scratch_id2k + i * 128);
        asc_storealign(rk + i * 128, kv, mask16);
        asc_storealign(ri16 + i * 128, iv, mask16);
    }
    asc_mem_bar(VST_VLD);
}

static __simd_callee__ __attribute__((always_inline)) void catlass_drain_5376_impl(
    __ubuf__ uint16_t *rk, __ubuf__ uint16_t *ri16, __ubuf__ uint16_t *piv,
    __ubuf__ int16_t *pos_i16, int32_t occ) {
    catlass_drain_const_u16_impl<21>(rk, ri16, piv, pos_i16, occ);
}

// One-time in-place expansion of 2048 uint16 local IDs -> 2048 int32 global IDs inside 12 KiB row_id_pool slot!
static __simd_callee__ __attribute__((always_inline)) void catlass_expand_u16_to_i32_inplace(
    __ubuf__ uint16_t *ri16, int32_t base_tok_w, int32_t slot_off, int32_t wide_id) {
    asc_mem_bar(VST_VLD);
    const auto mask16 = asc_create_mask_b16(PAT_ALL);
    const auto mask32 = asc_create_mask_b32(PAT_ALL);
    auto ri32 = reinterpret_cast<__ubuf__ int32_t *>(ri16);
    if (wide_id == 0) {
        for (int32_t i = 15; i >= 0; --i) {
            vector_uint16_t u16;
            asc_loadalign(u16, ri16 + i * 128);
            vector_uint32_t ue, uo, u0, u1;
            asc_uint162uint32(ue, u16, mask16, ASC_POSITION_EVEN);
            asc_uint162uint32(uo, u16, mask16, ASC_POSITION_ODD);
            asc_intlv(u0, u1, ue, uo);
            vector_int32_t id0 = reinterpret_cast<vector_int32_t&>(u0);
            vector_int32_t id1 = reinterpret_cast<vector_int32_t&>(u1);
            asc_add_scalar(id0, id0, base_tok_w, mask32);
            asc_add_scalar(id1, id1, base_tok_w, mask32);
            asc_storealign(ri32 + i * 128, id0, mask32);
            asc_storealign(ri32 + i * 128 + 64, id1, mask32);
        }
    } else {
        int32_t base_s = base_tok_w + slot_off * 256;
        vector_int32_t hi_mask32;
        asc_duplicate_scalar(hi_mask32, static_cast<int32_t>(0xFF00), mask32);
        for (int32_t i = 15; i >= 0; --i) {
            vector_uint16_t u16;
            asc_loadalign(u16, ri16 + i * 128);
            vector_uint32_t ue, uo, u0, u1;
            asc_uint162uint32(ue, u16, mask16, ASC_POSITION_EVEN);
            asc_uint162uint32(uo, u16, mask16, ASC_POSITION_ODD);
            asc_intlv(u0, u1, ue, uo);
            vector_int32_t id0 = reinterpret_cast<vector_int32_t&>(u0);
            vector_int32_t id1 = reinterpret_cast<vector_int32_t&>(u1);
            vector_int32_t h0, h1;
            asc_and(h0, id0, hi_mask32, mask32);
            asc_and(h1, id1, hi_mask32, mask32);
            asc_add(id0, id0, h0, mask32);
            asc_add(id1, id1, h1, mask32);
            asc_add_scalar(id0, id0, base_s, mask32);
            asc_add_scalar(id1, id1, base_s, mask32);
            asc_storealign(ri32 + i * 128, id0, mask32);
            asc_storealign(ri32 + i * 128 + 64, id1, mask32);
        }
    }
    asc_mem_bar(VST_VLD);
}
"""


@tla.extern(
    source=r"""
#include "c_api/asc_simd.h"
#include <cstdint>

extern "C" __aicore__ __attribute__((noinline)) void catlass_state_v_init(uint64_t state_v_addr, int32_t keep_pr) {
    auto s = reinterpret_cast<__ubuf__ int32_t *>(state_v_addr);
    if (keep_pr == 0) {
        for (int32_t i = 0; i < 32; ++i) s[i] = 0;
    } else {
        for (int32_t i = 0; i < 6; ++i) s[i] = 0;
        for (int32_t i = 12; i < 32; ++i) s[i] = 0;
    }
}
"""
)
def catlass_state_v_init(state_v: tla.Pointer[tla.Int32, tla.AddressSpace.ub], keep_pr: tla.Int32) -> None: ...


@tla.extern(
    source=r"""
#include "c_api/asc_simd.h"
#include <cstdint>
using namespace __cce_simd;

extern "C" __aicore__ __attribute__((noinline)) void catlass_update_piv_from_pos(
    uint64_t pos_addr, uint64_t piv_addr, uint64_t out16_addr) {
    auto src = reinterpret_cast<__ubuf__ uint16_t *>(pos_addr) + 6400;
    auto dst = reinterpret_cast<__ubuf__ uint16_t *>(piv_addr);
    auto out16 = reinterpret_cast<__ubuf__ uint16_t *>(out16_addr);
    const auto mask16 = asc_create_mask_b16(PAT_ALL);
    asc_mem_bar(VST_VLD);
    vector_uint16_t cur, old_p, best;
    asc_loadalign(cur, src);
    asc_loadalign(old_p, dst);
    asc_max(best, cur, old_p, mask16);
    asc_storealign(dst, best, mask16);
    asc_storealign(out16, best, mask16);
    asc_mem_bar(VST_VLD);
}
"""
)
def catlass_update_piv_from_pos(
    pos: tla.Pointer[tla.Int16, tla.AddressSpace.ub],
    piv: tla.Pointer[tla.UInt16, tla.AddressSpace.ub],
    out16: tla.Pointer[tla.UInt16, tla.AddressSpace.ub],
) -> None: ...


@tla.extern(
    source='#include "c_api/asc_simd.h"\n#include <cstdint>\nusing namespace __cce_simd;\n'
    + _DRAIN_5376_IMPL_CPP
    + r"""
extern "C" __aicore__ __attribute__((noinline)) void catlass_ingest_oct_rows_simd(
    uint64_t batch_base_addr, uint64_t rk_base_addr, uint64_t ri_base_addr, uint64_t piv_base_addr,
    uint64_t tmp_pos_addr, uint64_t state_v_addr,
    int32_t r_lo, int32_t r_end, int32_t aiv, int32_t p0_o,
    int32_t id_pair_base, int32_t wide_id, int32_t width, int32_t rvis_0, int32_t rvis_step, int32_t pair_limit,
    int32_t early_limit) {
    asc_mem_bar(VST_VLD);
    auto batch_base = reinterpret_cast<__ubuf__ uint16_t *>(batch_base_addr);
    auto rk_base = reinterpret_cast<__ubuf__ uint16_t *>(rk_base_addr);
    auto ri_base = reinterpret_cast<__ubuf__ uint16_t *>(ri_base_addr);
    auto piv_base = reinterpret_cast<__ubuf__ uint16_t *>(piv_base_addr);
    auto tmp_pos = reinterpret_cast<__ubuf__ int16_t *>(tmp_pos_addr);
    auto fpos = reinterpret_cast<__ubuf__ uint16_t *>(tmp_pos_addr);
    auto st_i32 = reinterpret_cast<__ubuf__ int32_t *>(state_v_addr);
    auto ar_u32 = reinterpret_cast<__ubuf__ uint32_t *>(state_v_addr + 96);

    const auto mask16 = asc_create_mask_b16(PAT_ALL);
    vector_uint16_t zero16;
    asc_duplicate_scalar(zero16, static_cast<uint16_t>(0), mask16);
    vector_int16_t hi_mask16;
    asc_duplicate_scalar(hi_mask16, static_cast<int16_t>(-256), mask16);
    int32_t base_tok_w = id_pair_base * 256;
    int16_t step_h = (wide_id == 0) ? static_cast<int16_t>(384) : static_cast<int16_t>(128);

    for (int32_t r = r_lo; r < r_end; ++r) {
        int32_t rvis = rvis_0 + r * rvis_step;


        int32_t slot_off = (width == 2 && (r == 2 || r == 3)) ? 1 - aiv : aiv;
        int32_t tok0 = (p0_o + slot_off) * 256;
        int32_t tok0_rel = tok0 - base_tok_w;
        int32_t base_w = ((p0_o + slot_off - id_pair_base) >> 1) << 8;
        int16_t idx_start16 = static_cast<int16_t>((wide_id == 0) ? tok0_rel : base_w);
        auto src = batch_base + r * 1024;
        auto rk = rk_base + r * 5376;
        auto ri = ri_base + r * 5376;
        auto piv = piv_base + r * 128;

        // Exact SIMD causal clip on the final boundary octet (eliminates decode straggler!)
        if (rvis > pair_limit) rvis = pair_limit;
        // Tail octet: only scan live alternating pairs. At most the last
        // pair needs a causal mask, including an odd final physical page.
        if (tok0 >= rvis) continue;
        int32_t live = 4;
        if (tok0 + 1792 > rvis) {
            live = (rvis - tok0 + 511) >> 9;
            int32_t rem = rvis - tok0 - (live - 1) * 512;
            for (int s = 0; s < 2; ++s) {
                auto dst = src + (live - 1) * 256 + s * 128;
                if (rem <= s * 128) {
                    asc_storealign(dst, zero16, mask16);
                } else if (rem < (s+1)*128) {
                    uint32_t valid = rem - s*128;
                    vector_uint16_t v;
                    asc_loadalign(v, dst);
                    v = asc_select(v, zero16, asc_update_mask_b16(valid));
                    asc_storealign(dst, v, mask16);
                }
            }
            asc_mem_bar(VST_VLD);
        }

        int32_t occ = st_i32[r];
        int32_t pr = st_i32[6 + r];

        // Full ROW_BUF=5376 overflow-only SINGLE-COPY 1-pass asc_ge drain (min drain count, zero register spills!)
        int32_t done = 0;
        if (pr == 0) {
            vector_int16_t v_idx;
            asc_arange(v_idx, idx_start16);
            for (int32_t h = 0; h < live; ++h) {
                vector_uint16_t kv0, kv1;
                int32_t off = h * 256;
                asc_loadalign(kv0, src + off);
                asc_storealign(rk + occ + off, kv0, mask16);
                asc_storealign(ri + occ + off, reinterpret_cast<vector_uint16_t&>(v_idx), mask16);
                asc_add_scalar(v_idx, v_idx, static_cast<int16_t>(128), mask16);
                asc_loadalign(kv1, src + off + 128);
                asc_storealign(rk + occ + off + 128, kv1, mask16);
                asc_storealign(ri + occ + off + 128, reinterpret_cast<vector_uint16_t&>(v_idx), mask16);
                asc_add_scalar(v_idx, v_idx, step_h, mask16);
            }
            occ += live * 256;
            done = 1;
        }
        int32_t do_drain = (done != 0 && occ > 4352) ? 1 : 0;
        for (int32_t step = 0; step < 3; ++step) {
            if (do_drain != 0) {
                asc_mem_bar(VST_VLD);
                occ = catlass_drain_fast_ge_impl<21>(rk, ri, piv, tmp_pos, ar_u32, occ);
                pr = 1;
                do_drain = 0;
                if (done != 0) break;
            }
            if (done != 0) break;
            vector_uint16_t cutoff;
            asc_loadalign(cutoff, piv);
            asc_squeeze_and_storeunalign_init();
            vector_store_unalign sp;
            vector_int16_t off;
            asc_arange(off, static_cast<int16_t>(0));
            if (live == 4) {
                for (int32_t c = 0; c < 8; ++c) {
                    vector_uint16_t kv, sq;
                    asc_loadalign(kv, src + c * 128);
                    asc_squeeze_and_storeunalign(fpos, sq, sp, reinterpret_cast<vector_uint16_t&>(off),
                                                 asc_gt(kv, cutoff, mask16));
                    asc_add_scalar(off, off, static_cast<int16_t>(128), mask16);
                }
            } else {
                for (int32_t c = 0; c < live * 2; ++c) {
                    vector_uint16_t kv, sq;
                    asc_loadalign(kv, src + c * 128);
                    asc_squeeze_and_storeunalign(fpos, sq, sp, reinterpret_cast<vector_uint16_t&>(off),
                                                 asc_gt(kv, cutoff, mask16));
                    asc_add_scalar(off, off, static_cast<int16_t>(128), mask16);
                }
            }
            asc_squeeze_and_storeunalign_finalize(fpos, sp);
            sprsti(SPR_AR, ar_u32, 0);
            asc_mem_bar(VST_LD);
            int32_t added = static_cast<int32_t>(ar_u32[0] >> 1);
            if (added > 0) {
                // Advance by 32-byte lines. The capacity check still covers the
                // entire last vector store, including its zero-filled lanes.
                int32_t padded = (added + 15) & ~15;
                if (occ + ((added + 127) & ~127) > 5376) {
                    do_drain = 1;
                    continue;
                }
                asc_mem_bar(VST_VLD);
                int16_t tok0_rel16 = static_cast<int16_t>(tok0_rel);
                int16_t base_w16 = static_cast<int16_t>(base_w);
                int32_t full_a = added >> 7;
                int32_t tail_a = added & 127;
                if (full_a > 0) {
                    if (wide_id == 0) {
                        for (int32_t bi = 0; bi < full_a; ++bi) {
                            int32_t base = bi * 128;
                            vector_uint16_t pos, vals;
                            asc_loadalign(pos, fpos + base);
                            asc_gather(vals, src, pos, mask16);
                            asc_storealign(rk + occ + base, vals, mask16);
                            vector_int16_t pi = reinterpret_cast<vector_int16_t&>(pos);
                            vector_int16_t h16, m16;
                            asc_and(h16, pi, hi_mask16, mask16);
                            asc_add(m16, pi, h16, mask16);
                            asc_add_scalar(m16, m16, tok0_rel16, mask16);
                            asc_storealign(ri + occ + base, reinterpret_cast<vector_uint16_t&>(m16), mask16);
                        }
                    } else {
                        for (int32_t bi = 0; bi < full_a; ++bi) {
                            int32_t base = bi * 128;
                            vector_uint16_t pos, vals;
                            asc_loadalign(pos, fpos + base);
                            asc_gather(vals, src, pos, mask16);
                            asc_storealign(rk + occ + base, vals, mask16);
                            vector_int16_t pi = reinterpret_cast<vector_int16_t&>(pos);
                            vector_int16_t m16;
                            asc_add_scalar(m16, pi, base_w16, mask16);
                            asc_storealign(ri + occ + base, reinterpret_cast<vector_uint16_t&>(m16), mask16);
                        }
                    }
                }
                if (tail_a > 0) {
                    int32_t base = full_a * 128;
                    uint32_t uw = static_cast<uint32_t>(tail_a);
                    vector_bool m_rem = asc_update_mask_b16(uw);
                    vector_uint16_t pos, vals;
                    asc_loadalign(pos, fpos + base);
                    pos = asc_select(pos, zero16, m_rem);
                    asc_gather(vals, src, pos, m_rem);
                    vals = asc_select(vals, zero16, m_rem);
                    asc_storealign(rk + occ + base, vals, mask16);
                    vector_int16_t pi = reinterpret_cast<vector_int16_t&>(pos);
                    vector_int16_t m16;
                    if (wide_id == 0) {
                        vector_int16_t h16;
                        asc_and(h16, pi, hi_mask16, mask16);
                        asc_add(m16, pi, h16, mask16);
                        asc_add_scalar(m16, m16, tok0_rel16, mask16);
                    } else {
                        asc_add_scalar(m16, pi, base_w16, mask16);
                    }
                    asc_storealign(ri + occ + base, reinterpret_cast<vector_uint16_t&>(m16), mask16);
                }
                occ += padded;
            }
            done = 1;
            break;
        }
        // Consume the penultimate octet while the Cube computes the last.
        // Keep the exact fallback for exceptionally dense final tails.
        if (early_limit > 0 && occ > early_limit) {
            asc_mem_bar(VST_VLD);
            occ = catlass_drain_fast_ge_impl<21>(rk, ri, piv, tmp_pos, ar_u32, occ);
            pr = 1;
        }
        st_i32[r] = occ;
        st_i32[6 + r] = pr;
    }
}
"""
)
def catlass_ingest_oct_rows_simd(
    batch_base: tla.Pointer[tla.UInt16, tla.AddressSpace.ub],
    rk_base: tla.Pointer[tla.UInt16, tla.AddressSpace.ub],
    ri_base: tla.Pointer[tla.UInt16, tla.AddressSpace.ub],
    piv_base: tla.Pointer[tla.UInt16, tla.AddressSpace.ub],
    tmp_pos: tla.Pointer[tla.Int16, tla.AddressSpace.ub],
    state_v: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    r_lo: tla.Int32,
    r_end: tla.Int32,
    aiv: tla.Int32,
    p0_o: tla.Int32,
    id_pair_base: tla.Int32,
    wide_id: tla.Int32,
    width: tla.Int32,
    rvis_0: tla.Int32,
    rvis_step: tla.Int32,
    pair_limit: tla.Int32,
    early_limit: tla.Int32,
) -> None: ...
@tla.extern(
    source='#include "c_api/asc_simd.h"\n#include <cstdint>\nusing namespace __cce_simd;\n'
    + _DRAIN_5376_IMPL_CPP
    + r"""
extern "C" __aicore__ __attribute__((noinline)) void catlass_finalize_rows_simd(
    uint64_t rk_base_addr, uint64_t ri_base_addr, uint64_t piv_base_addr,
    uint64_t tmp_pos_addr, uint64_t state_v_addr,
    int32_t r_lo, int32_t r_end, int32_t aiv, int32_t pair_begin, int32_t wide_id, int32_t width,
    int32_t rvis_0, int32_t rvis_step, int32_t final_mode) {
    asc_mem_bar(VST_VLD);
    auto rk_base = reinterpret_cast<__ubuf__ uint16_t *>(rk_base_addr);
    auto ri_base = reinterpret_cast<__ubuf__ uint16_t *>(ri_base_addr);
    auto piv_base = reinterpret_cast<__ubuf__ uint16_t *>(piv_base_addr);
    auto tmp_pos = reinterpret_cast<__ubuf__ int16_t *>(tmp_pos_addr);
    auto st_i32 = reinterpret_cast<__ubuf__ int32_t *>(state_v_addr);
    auto ar_u32 = reinterpret_cast<__ubuf__ uint32_t *>(state_v_addr + 96);
    int32_t base_tok_w = pair_begin * 256;

    for (int32_t r = r_lo; r < r_end; ++r) {
        int32_t rvis = rvis_0 + r * rvis_step;

        int32_t occ = st_i32[r];
        auto rk = rk_base + r * 5376;
        auto ri = ri_base + r * 5376;
        auto piv = piv_base + r * 128;
        st_i32[12 + r] = 0;
        {
            // The owner can keep its filtered tail and select only once.
            if (final_mode == 3 && occ <= 3072) {
                catlass_zero_pad_range_impl(rk, occ, 3072);
            } else if (final_mode == 4 && occ <= 2688) {
                catlass_zero_pad_range_impl(rk, occ, 2688);
            } else if (occ > 2048) {
                catlass_drain_5376_impl(rk, ri, piv, tmp_pos, occ);
                if (final_mode == 3) catlass_zero_pad_range_impl(rk, 2048, 3072);
                if (final_mode == 4) catlass_zero_pad_range_impl(rk, 2048, 2688);
                st_i32[r] = 2048;
                st_i32[6 + r] = 1;
            } else if (final_mode >= 1 && occ < 2048) {
                catlass_zero_pad_range_impl(rk, occ, 2048);
            }
            if (final_mode == 3) {
                asc_mem_bar(VST_VLD);
                const auto all = asc_create_mask_b16(PAT_ALL);
                for (int j = 0; j < 3072; j += 128) {
                    vector_uint16_t idx;
                    asc_loadalign(idx,ri+j);
                    asc_add_scalar(idx,idx,static_cast<uint16_t>(base_tok_w),all);
                    asc_storealign(ri+j,idx,all);
                }
            }
            if (final_mode == 0 || final_mode == 2) {
                int32_t slot_off = (width == 2 && (r == 2 || r == 3)) ? 1 - aiv : aiv;
                catlass_expand_u16_to_i32_inplace(ri, base_tok_w, slot_off, wide_id);
            }
        }
    }
}
"""
)
def catlass_finalize_rows_simd(
    rk_base: tla.Pointer[tla.UInt16, tla.AddressSpace.ub],
    ri_base: tla.Pointer[tla.UInt16, tla.AddressSpace.ub],
    piv_base: tla.Pointer[tla.UInt16, tla.AddressSpace.ub],
    tmp_pos: tla.Pointer[tla.Int16, tla.AddressSpace.ub],
    state_v: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    r_lo: tla.Int32,
    r_end: tla.Int32,
    aiv: tla.Int32,
    pair_begin: tla.Int32,
    wide_id: tla.Int32,
    width: tla.Int32,
    rvis_0: tla.Int32,
    rvis_step: tla.Int32,
    final_mode: tla.Int32,
) -> None: ...


@tla.extern(
    source=r"""
#include "c_api/asc_simd.h"
#include <cstdint>
using namespace __cce_simd;
extern "C" __aicore__ __attribute__((noinline)) void catlass_clip_b1(
    uint64_t addr, int32_t count, int32_t aiv) {
    auto src = reinterpret_cast<__ubuf__ uint16_t *>(addr);
    const auto all = asc_create_mask_b16(PAT_ALL);
    vector_uint16_t zero;
    asc_duplicate_scalar(zero,static_cast<uint16_t>(0),all);
    for (int r=0; r<count-1; ++r) {
        if (aiv == ((r==2 || r==3) ? 0 : 1)) {
            vector_uint16_t v;
            uint32_t keep = 128 - (count-1-r);
            auto m = asc_update_mask_b16(keep);
            asc_loadalign(v,src+r*1024+896);
            v = asc_select(v,zero,m);
            asc_storealign(src+r*1024+896,v,all);
        }
    }
}
"""
)
def catlass_clip_b1(src: tla.Pointer[tla.UInt16, tla.AddressSpace.ub], count: tla.Int32, aiv: tla.Int32) -> None: ...


@tla.kernel
def qli_v4_fused_mxfp8(
    q: tla.Tensor,
    k: tla.Tensor,
    w: tla.Tensor,
    sq: tla.Tensor,
    sk: tla.Tensor,
    qend: tla.Tensor,
    klen: tla.Tensor,
    table: tla.Tensor,
    out: tla.Tensor,
    partial_keys: tla.Tensor,
    partial_ids: tla.Tensor,
    ways: tla.Int32,
    B: tla.Int32,
    T: tla.Int32,
    CAP: tla.Int32,
    physical_pages: tla.Int32,
    WORKERS: tla.Constexpr[int],
    PAGE_STRIDE: tla.Constexpr[int],
    SCALE_STRIDE: tla.Constexpr[int],
    WIDTH: tla.Constexpr[int],
    FULL_PREFIX: tla.Constexpr[bool] = False,
    W_FP32: tla.Constexpr[bool] = False,
) -> None:
    """Zero-HBM-score fused MXFP8 Score + 2-AIV Split-K Streaming TopK=2048 + Inline Parallel Merge v4."""
    REUSE_Q = 4 if WIDTH == 4 else 6
    assert WORKERS > 0
    dtype = tla.Float8E4M3FN

    l1q_ptrs = tuple(
        tla.allocate((WIDTH * HEADS) * DIM, dtype, tla.AddressSpace.l1, 512)
        for _ in ((0,) if WIDTH == 4 else (0, 1, 2))
    )
    l1sq_ptrs = tuple(
        tla.allocate((WIDTH * HEADS) * MX_SCALES, tla.Float8E8M0, tla.AddressSpace.l1, 512)
        for _ in ((0,) if WIDTH == 4 else (0, 1, 2))
    )
    l1k_ptrs = tuple(tla.allocate(TILE_N * DIM, dtype, tla.AddressSpace.l1, 512) for _ in (0, 1, 2, 3))
    l1sk_ptrs = tuple(tla.allocate(MX_SCALES * TILE_N, tla.Float8E8M0, tla.AddressSpace.l1, 512) for _ in (0, 1, 2, 3))

    l0q_ptrs = tuple(
        tla.allocate((WIDTH * HEADS) * DIM, dtype, tla.AddressSpace.l0a, 1024)
        for _ in ((0,) if WIDTH == 4 else (0, 1, 2))
    )
    l0k_ptrs = tuple(tla.allocate(TILE_N * DIM, dtype, tla.AddressSpace.l0b, 1024) for _ in (0, 1))
    l0c_ptrs = tuple(tla.allocate((WIDTH * HEADS) * TILE_N, tla.Float32, tla.AddressSpace.l0c, 1024) for _ in (0, 1))
    raw_pool = tla.allocate(2 * (WIDTH * HEADS) * RAW_N_6Q + 128, tla.BFloat16, tla.AddressSpace.ub, 256)
    raw = (raw_pool, raw_pool + (WIDTH * HEADS) * RAW_N_6Q + 128)
    scale_ub = tla.allocate(MX_SCALES * TILE_N, tla.UInt8, tla.AddressSpace.ub, 256)
    ws_pool = tla.allocate(REUSE_Q * HEADS, tla.BFloat16, tla.AddressSpace.ub, 256)
    ws_f32_pool = (
        tla.allocate(REUSE_Q * HEADS, tla.Float32, tla.AddressSpace.ub, 256) if tla.const_expr(W_FP32) else None
    )
    ws_ub = (ws_pool, ws_pool + (WIDTH * HEADS), ws_pool + 2 * (WIDTH * HEADS))

    # 4 prefill or 6 decode rows per AIV. 5376 uint16 scores and compressed IDs each.
    # 6528 positions also hold three aligned 2176-element gather regions.
    batch_k_pool = tla.allocate(REUSE_Q * 2048, tla.UInt16, tla.AddressSpace.ub, 256)
    pool = tla.allocate(REUSE_Q * 10752, tla.UInt16, tla.AddressSpace.ub, 256)

    ids = pool + REUSE_Q * 5376
    pos = tla.allocate(6528, tla.Int16, tla.AddressSpace.ub, 256)
    piv = tla.allocate(768, tla.UInt16, tla.AddressSpace.ub, 256)
    state = tla.allocate(32, tla.Int32, tla.AddressSpace.ub, 256)
    kk = tla.recast_ptr(raw_pool, dtype=tla.UInt16)
    ki = tla.recast_ptr(raw_pool + 2048, dtype=tla.Int32)
    q_layout = tla.make_layout_with_tag(((WIDTH * HEADS), DIM), dtype, tla.arch.zN)
    sq_layout = tla.make_layout_with_tag(((WIDTH * HEADS), MX_SCALES), tla.Float8E8M0, tla.arch.zZMxScale)
    l1_q = tuple(tla.make_tensor(p, q_layout) for p in l1q_ptrs)
    l1_sq = tuple(tla.make_tensor(p, sq_layout) for p in l1sq_ptrs)
    l0_q = tuple(tla.make_tensor(p, q_layout) for p in l0q_ptrs)

    k_layout = tla.make_layout_with_tag((DIM, TILE_N), dtype, tla.arch.nZ)
    s_layout = tla.make_layout_with_tag((MX_SCALES, TILE_N), tla.Float8E8M0, tla.arch.nNMxScale)
    l1_k = tuple(tla.make_tensor(p, k_layout) for p in l1k_ptrs)
    l1_sk = tuple(tla.make_tensor(p, s_layout) for p in l1sk_ptrs)
    l0_k = (tla.make_tensor(l0k_ptrs[0], k_layout), tla.make_tensor(l0k_ptrs[1], k_layout))

    c_layout = tla.make_layout_with_tag(((WIDTH * HEADS), TILE_N), tla.Float32, tla.arch.L0Clayout)
    l0_c = (tla.make_tensor(l0c_ptrs[0], c_layout), tla.make_tensor(l0c_ptrs[1], c_layout))

    m_l1q = (tla.mutex("f_l1q0", id=0), tla.mutex("f_l1q1", id=4), tla.mutex("f_l1q2", id=12))
    m_l1k = (
        tla.mutex("f_l1k0", id=1),
        tla.mutex("f_l1k1", id=10),
        tla.mutex("f_l1k2", id=14),
        tla.mutex("f_l1k3", id=15),
    )
    m_l0q = tla.mutex("f_l0q", id=2)
    m_l0k = (tla.mutex("f_l0k0", id=3), tla.mutex("f_l0k1", id=11))
    m_w = tla.mutex("f_weights", id=5)

    # Exactly 6 binary cross_flag(mode=4) (sync_id 1..6, leaving sync_id=0 for sync_all_aiv, strictly < 8!)
    ready = (tla.cross_flag("f_r0", mode=4), tla.cross_flag("f_r1", mode=4))
    free = (tla.cross_flag("f_f0", mode=4), tla.cross_flag("f_f1", mode=4))

    m_sf = tla.mutex("f_scale", id=8)
    sf_ready = tla.cross_flag("f_sr", mode=4)
    sf_free = tla.cross_flag("f_sf", mode=4)

    with tla.cube():
        catlass_init_fixpipe_nz2nd_64h()

    # Distribute query groups cyclically. Each shard owns a disjoint
    # contiguous span, so all logical indices remain absolute int32.
    worker = tla.arch.block_idx()
    shard = worker % ways
    lanes = ways * 2
    # All cores derive identical modes from device metadata, retaining dynamic B.
    direct = tla.Int32(0)
    compact = tla.Int32(0)
    k0 = _smin(_smax(klen[0], tla.Int32(0)), CAP)
    if B == 1 and ways == 32 and WORKERS == 32 and T <= 6:
        if k0 == 65536:
            direct = tla.Int32(1024)
        elif k0 == 131072:
            direct = tla.Int32(2048)
    if tla.const_expr(WIDTH == 2):
        if T * lanes <= 384 and (lanes == 4 or lanes == 8):
            if k0 == 65536:
                compact = tla.Int32(6) if lanes == 4 else tla.Int32(8)
            elif lanes == 4 and k0 == 131072:
                compact = tla.Int32(7)
            for check_b in tla.range(B):
                if _smin(_smax(klen[check_b], tla.Int32(0)), CAP) != k0:
                    compact = tla.Int32(0)
    # 384 normal slots + up to 48 intermediate slots, or 384 x 1.5
    # compact slots. Only oversized sharded contexts need multiple waves.
    wave_slots = tla.Int32(max(384, WORKERS * 12))
    wave_size = _smax(T, tla.Int32(1)) if ways == 1 else wave_slots // lanes
    for wave_start in tla.range(0, T, wave_size):
        wave_end = _smin(T, wave_start + wave_size)
        wave_rows = wave_end - wave_start
        with tla.vector():
            for init_rb in (0, 1):
                tla.cross_core_set_flag(free[init_rb], tla.pipes.VECTOR, aiv_id=0)
                tla.cross_core_set_flag(free[init_rb], tla.pipes.VECTOR, aiv_id=1)

        prev = wave_start
        offset = tla.Int32(0)
        for batch in tla.range(B):
            original_end = qend[batch]
            end = _smax(wave_start, _smin(wave_end, original_end))
            actual_kv = _smin(_smax(klen[batch], tla.Int32(0)), CAP)
            kv = actual_kv if FULL_PREFIX else actual_kv - (original_end - end)
            rows = end - prev
            single_q_block = (rows <= Q_CACHE_BLOCK).to(tla.Int32)
            groups = (rows + REUSE_Q - 1) // REUSE_Q
            stride = WORKERS // ways
            active_workers = stride * ways
            first_group = (worker // ways + stride - offset) % stride
            group_limit = groups if worker < active_workers else tla.Int32(0)
            for group in tla.range(first_group, group_limit, stride):
                group_query = prev + group * REUSE_Q
                group_rows = _smin(tla.Int32(REUSE_Q), end - group_query)
                group_visible = kv if FULL_PREFIX else kv - (end - group_query - group_rows)
                pages = (_smax(group_visible, tla.Int32(0)) + PAGE - 1) // PAGE
                pairs = (pages + 1) // 2
                total_pair_begin = (pairs * shard) // ways
                total_pair_end = (pairs * (shard + 1)) // ways
                total_pair_count = total_pair_end - total_pair_begin
                pair_phase = tla.Int32(0)

                vis0 = kv if FULL_PREFIX else kv - (end - group_query - 1)
                step = tla.Int32(0) if FULL_PREFIX else tla.Int32(1)
                num_segs = (
                    (total_pair_count + tla.Int32(511)) // tla.Int32(512)
                    if (total_pair_count > 512 and group_visible > TOPK)
                    else tla.Int32(1)
                )

                for seg in tla.range(num_segs):
                    pair_begin = total_pair_begin + seg * tla.Int32(512) if num_segs > 1 else total_pair_begin
                    pair_end = _smin(total_pair_end, pair_begin + tla.Int32(512)) if num_segs > 1 else total_pair_end
                    pair_count = pair_end - pair_begin
                    need_sf_free = (ways > 1).to(tla.Int32) * (seg + tla.Int32(1) < num_segs).to(tla.Int32)
                    wide = (pair_count > 256).to(tla.Int32) + (ways == 1).to(tla.Int32)
                    with tla.vector():  # noqa: SIM117
                        with tla.vec.func(mode="simd"):
                            catlass_state_v_init(state, (seg > 0).to(tla.Int32))
                    if pair_count > 0 and group_visible > TOPK:
                        # Pipelined prologue:
                        # seg == 0 interleaves Q[0], K[0], Q[1..2], K[1..3] MTE2 BEFORE Q L1->L0A MTE1,
                        # and primes SF[0..1] BEFORE loading/casting W, then SF[2..3].
                        with tla.cube():
                            if seg == 0:
                                for qslot in (0,) if WIDTH == 4 else (0, 1, 2):
                                    query = group_query + qslot * WIDTH
                                    qr = _smin(tla.Int32(WIDTH), end - query)
                                    if qr > 0:
                                        qm = qr * HEADS
                                        gm_q = tla.make_tensor(
                                            q.ptr + query.to(tla.Int64) * tla.Int64(HEADS * DIM),
                                            tla.make_layout(
                                                tla.make_shape(qm, DIM),
                                                tla.make_stride(DIM, 1),
                                                layoutTag=tla.arch.RowMajor,
                                            ),
                                        )
                                        gm_sq = tla.make_tensor(
                                            sq.ptr + query.to(tla.Int64) * tla.Int64(HEADS * MX_SCALES),
                                            tla.make_layout(
                                                tla.make_shape((1, qm), (2, 2)),
                                                tla.make_stride((query - query, MX_SCALES), (1, 2)),
                                                origin_shape=tla.make_shape(qm, MX_SCALES),
                                                layoutTag=tla.arch.RowMajorMxScaleA,
                                            ),
                                        )
                                        m_l1q[qslot].lock(pipe=tla.pipes.MTE2)
                                        tla.copy(
                                            tla.get_tile(l1_q[qslot], tla.make_coord(0, 0), tla.make_shape(qm, DIM)),
                                            gm_q,
                                        )
                                        tla.copy(
                                            tla.get_tile(
                                                l1_sq[qslot], tla.make_coord(0, 0), tla.make_shape(qm, MX_SCALES)
                                            ),
                                            gm_sq,
                                        )
                                        m_l1q[qslot].unlock(pipe=tla.pipes.MTE2)
                                    if tla.const_expr(qslot == 0):
                                        _prefetch_pair(
                                            l1_k[0],
                                            m_l1k[0],
                                            k,
                                            table,
                                            batch,
                                            _stagger_pair(tla.Int32(0), pair_begin, pair_count, pair_phase),
                                            pair_end,
                                            pages,
                                            physical_pages,
                                            single_q_block,
                                            PAGE_STRIDE,
                                        )
                                for p_slot in (1, 2, 3):
                                    _prefetch_pair(
                                        l1_k[p_slot],
                                        m_l1k[p_slot],
                                        k,
                                        table,
                                        batch,
                                        _stagger_pair(tla.Int32(p_slot), pair_begin, pair_count, pair_phase),
                                        pair_end,
                                        pages,
                                        physical_pages,
                                        single_q_block,
                                        PAGE_STRIDE,
                                    )
                                m_l0q.lock(pipe=tla.pipes.MTE1)
                                for qslot_m1 in (0,) if WIDTH == 4 else (0, 1, 2):
                                    query_m1 = group_query + qslot_m1 * WIDTH
                                    if query_m1 < end:
                                        m_l1q[qslot_m1].lock(pipe=tla.pipes.MTE1)
                                        tla.copy(l0_q[qslot_m1], l1_q[qslot_m1], scale=l1_sq[qslot_m1])
                                        m_l1q[qslot_m1].unlock(pipe=tla.pipes.MTE1)
                                m_l0q.unlock(pipe=tla.pipes.MTE1)
                                m_l0q.lock(pipe=tla.pipes.CUBE)
                            else:
                                for p_slot in (0, 1, 2, 3):
                                    _prefetch_pair(
                                        l1_k[p_slot],
                                        m_l1k[p_slot],
                                        k,
                                        table,
                                        batch,
                                        _stagger_pair(tla.Int32(p_slot), pair_begin, pair_count, pair_phase),
                                        pair_end,
                                        pages,
                                        physical_pages,
                                        single_q_block,
                                        PAGE_STRIDE,
                                    )
                        with tla.vector():
                            aiv_p0 = tla.arch.sub_block_idx()
                            if seg == 0:
                                for sf_p0 in (0, 1):
                                    if tla.Int32(sf_p0) < pair_count and aiv_p0 == sf_p0:
                                        _prefetch_scale_pair(
                                            scale_ub,
                                            l1_sk[sf_p0],
                                            m_sf,
                                            sk,
                                            table,
                                            batch,
                                            _stagger_pair(tla.Int32(sf_p0), pair_begin, pair_count, pair_phase),
                                            pair_end,
                                            pages,
                                            physical_pages,
                                            single_q_block,
                                            sf_ready,
                                            sf_p0,
                                            SCALE_STRIDE,
                                        )
                                w_layout = tla.make_layout(
                                    tla.make_shape(group_rows * HEADS),
                                    tla.make_stride(1),
                                    layoutTag=tla.arch.RowMajor,
                                )
                                if tla.const_expr(W_FP32):
                                    m_w.lock(pipe=tla.pipes.MTE2)
                                    tla.copy(
                                        tla.make_tensor(ws_f32_pool, w_layout),
                                        tla.make_tensor(w.ptr + group_query.to(tla.Int64) * tla.Int64(HEADS), w_layout),
                                    )
                                    m_w.unlock(pipe=tla.pipes.MTE2)
                                    m_w.lock(pipe=tla.pipes.VECTOR)
                                    w_full_layout = tla.make_layout(
                                        tla.make_shape(REUSE_Q * HEADS),
                                        tla.make_stride(1),
                                        layoutTag=tla.arch.RowMajor,
                                    )
                                    w_f32_t = tla.make_tensor(ws_f32_pool, w_full_layout)
                                    w_bf_t = tla.make_tensor(ws_pool, w_full_layout)
                                    with tla.vec.func(mode="simd"):
                                        w_cast = tla.params.CastParams(
                                            reg_slot=tla.params.RegSlot.ZERO,
                                            sat_mode=tla.params.SatMode.SAT,
                                            round_mode=tla.params.RoundMode.CAST_RINT,
                                        )
                                        w_pack = tla.params.NormalStoreParams(
                                            store_dist=tla.params.StoreDist.DIST_PACK_B32
                                        )
                                        w_mask_f, _ = tla.update_mask(64, tla.Float32)
                                        w_mask_b, _ = tla.update_mask(128, tla.BFloat16)
                                        for wc in tla.range_constexpr(0, (REUSE_Q * HEADS) // 64, 1):
                                            wv = tla.tile_view(w_f32_t, tla.make_shape(64), tla.make_coord(wc)).load()
                                            tla.tile_view(w_bf_t, tla.make_shape(64), tla.make_coord(wc)).store(
                                                wv.to(tla.BFloat16, w_cast, w_mask_f), w_pack, mask=w_mask_b
                                            )
                                    m_w.unlock(pipe=tla.pipes.VECTOR)
                                else:
                                    m_w.lock(pipe=tla.pipes.MTE2)
                                    tla.copy(
                                        tla.make_tensor(ws_pool, w_layout),
                                        tla.make_tensor(w.ptr + group_query.to(tla.Int64) * tla.Int64(HEADS), w_layout),
                                    )
                                    m_w.unlock(pipe=tla.pipes.MTE2)
                                for sf_p0 in (2, 3):
                                    if tla.Int32(sf_p0) < pair_count and aiv_p0 == (sf_p0 % 2):
                                        _prefetch_scale_pair(
                                            scale_ub,
                                            l1_sk[sf_p0],
                                            m_sf,
                                            sk,
                                            table,
                                            batch,
                                            _stagger_pair(tla.Int32(sf_p0), pair_begin, pair_count, pair_phase),
                                            pair_end,
                                            pages,
                                            physical_pages,
                                            single_q_block,
                                            sf_ready,
                                            sf_p0 % 2,
                                            SCALE_STRIDE,
                                        )
                            else:
                                for sf_p0 in (0, 1, 2, 3):
                                    if aiv_p0 == (sf_p0 % 2):
                                        if ways > 1:
                                            tla.cross_core_wait_flag(sf_free, tla.pipes.MTE3, aiv_id=sf_p0 % 2)
                                        if tla.Int32(sf_p0) < pair_count:
                                            _prefetch_scale_pair(
                                                scale_ub,
                                                l1_sk[sf_p0],
                                                m_sf,
                                                sk,
                                                table,
                                                batch,
                                                _stagger_pair(tla.Int32(sf_p0), pair_begin, pair_count, pair_phase),
                                                pair_end,
                                                pages,
                                                physical_pages,
                                                single_q_block,
                                                sf_ready,
                                                sf_p0 % 2,
                                                SCALE_STRIDE,
                                            )
                        # Ping-pong octets. Interleave consumption of the previous
                        # rows with the next four-pair Cube work on each half.
                        octets = (pair_count + 7) // 8
                        for quad in tla.range(octets * 2):
                            octet = quad // 2
                            early_limit = tla.Int32(0)
                            if octet == octets - 1:
                                if ways == 1:
                                    early_limit = tla.Int32(2304)
                                elif compact != 0:
                                    early_limit = tla.Int32(2176)
                            half = quad % 2
                            current = ((octet % 2) * (REUSE_Q * 1024) + half * 512).to(tla.Int64)
                            last = ((1 - octet % 2) * (REUSE_Q * 1024)).to(tla.Int64)
                            for slot in (0, 1, 2, 3):
                                idx = quad * 4 + slot
                                if idx < pair_count:
                                    _step_pair_splitk(
                                        idx,
                                        pair_begin,
                                        pair_count,
                                        pair_end,
                                        need_sf_free,
                                        batch,
                                        pages,
                                        physical_pages,
                                        single_q_block,
                                        group_query,
                                        group_rows,
                                        end,
                                        kv,
                                        k,
                                        sk,
                                        table,
                                        l1_k,
                                        l1_sk,
                                        l0_q,
                                        l0_k,
                                        l0_c,
                                        l0c_ptrs,
                                        raw,
                                        scale_ub,
                                        ws_ub,
                                        batch_k_pool,
                                        current,
                                        m_l1k,
                                        m_l0k,
                                        m_w,
                                        m_sf,
                                        ready,
                                        free,
                                        sf_ready,
                                        sf_free,
                                        slot,
                                        slot // 2,
                                        slot % 2,
                                        PAGE_STRIDE,
                                        SCALE_STRIDE,
                                        WIDTH,
                                        FULL_PREFIX,
                                    )

                                with tla.vector():
                                    light = tla.arch.sub_block_idx()
                                    if tla.const_expr(WIDTH == 4):
                                        if direct == 0 and octet > 0 and slot < 2 and light != slot % 2:
                                            first = half * 2
                                            stop = _smin(group_rows, first + 2)
                                            with tla.vec.func(mode="simd"):
                                                catlass_ingest_oct_rows_simd(
                                                    batch_k_pool + last,
                                                    pool,
                                                    ids,
                                                    piv,
                                                    pos,
                                                    state,
                                                    first,
                                                    stop,
                                                    light,
                                                    pair_begin + (octet - 1) * 8,
                                                    pair_begin,
                                                    wide,
                                                    tla.Int32(WIDTH),
                                                    vis0,
                                                    step,
                                                    pair_end * 256,
                                                    early_limit,
                                                )
                                    else:
                                        if direct == 0 and octet > 0 and light == slot % 2:
                                            first = half * (REUSE_Q // 2) + slot // 2
                                            stop = _smin(group_rows, first + (1 if slot < 2 else 2))
                                            with tla.vec.func(mode="simd"):
                                                catlass_ingest_oct_rows_simd(
                                                    batch_k_pool + last,
                                                    pool,
                                                    ids,
                                                    piv,
                                                    pos,
                                                    state,
                                                    first,
                                                    stop,
                                                    light,
                                                    pair_begin + (octet - 1) * 8,
                                                    pair_begin,
                                                    wide,
                                                    tla.Int32(WIDTH),
                                                    vis0,
                                                    step,
                                                    pair_end * 256,
                                                    early_limit,
                                                )
                        with tla.vector():
                            final_buf = (((octets - 1) % 2) * (REUSE_Q * 1024)).to(tla.Int64)
                            last_aiv = tla.arch.sub_block_idx()
                            if direct == 0:
                                with tla.vec.func(mode="simd"):
                                    catlass_ingest_oct_rows_simd(
                                        batch_k_pool + final_buf,
                                        pool,
                                        ids,
                                        piv,
                                        pos,
                                        state,
                                        tla.Int32(0),
                                        group_rows,
                                        last_aiv,
                                        pair_begin + (octets - 1) * 8,
                                        pair_begin,
                                        wide,
                                        tla.Int32(WIDTH),
                                        vis0,
                                        step,
                                        pair_end * 256,
                                        tla.Int32(0),
                                    )
                            elif shard == 31 and step != 0:
                                with tla.vec.func(mode="simd"):
                                    catlass_clip_b1(batch_k_pool + final_buf, group_rows, last_aiv)
                    if ways == 1:
                        # Two FIX handshakes recycle the existing ping-pong flags.
                        # Both peers must finish the previous reads before reusing slots.
                        with tla.cube():
                            for phase in (0, 1):
                                tla.cross_core_wait_flag(free[0], tla.pipes.FIX, aiv_id=0)
                                tla.cross_core_wait_flag(free[0], tla.pipes.FIX, aiv_id=1)
                                tla.cross_core_set_flag(ready[0], tla.pipes.FIX, aiv_id=0)
                                tla.cross_core_set_flag(ready[0], tla.pipes.FIX, aiv_id=1)
                        with tla.vector():
                            owner = tla.arch.sub_block_idx()
                            mine = owner * (REUSE_Q // 2)
                            other = (1 - owner) * (REUSE_Q // 2)
                            mine_end = _smin(mine + REUSE_Q // 2, group_rows)
                            other_end = _smin(other + REUSE_Q // 2, group_rows)
                            shared = worker * 6
                            packed_ids = tla.recast_ptr(partial_ids.ptr, dtype=tla.UInt16)
                            with tla.vec.func(mode="simd"):
                                catlass_finalize_rows_simd(
                                    pool,
                                    ids,
                                    piv,
                                    pos,
                                    state,
                                    other,
                                    other_end,
                                    owner,
                                    pair_begin,
                                    wide,
                                    tla.Int32(WIDTH),
                                    vis0,
                                    step,
                                    tla.Int32(4),
                                )
                            tla.pipe_barrier(tla.pipes.ALL)
                            if owner == 0:
                                tla.cross_core_wait_flag(ready[0], tla.pipes.MTE3, aiv_id=0)
                            else:
                                tla.cross_core_wait_flag(ready[0], tla.pipes.MTE3, aiv_id=1)
                            for rs in tla.range(other, other_end):
                                send_dest = ((shared + rs) * 2688).to(tla.Int64)
                                send_base = (rs * 5376).to(tla.Int64)
                                tla.copy(_flat(partial_keys.ptr + send_dest, 2688), _flat(pool + send_base, 2688))
                                tla.copy(_flat(packed_ids + send_dest, 2688), _flat(ids + send_base, 2688))
                            if owner == 0:
                                tla.cross_core_set_flag(free[0], tla.pipes.MTE3, aiv_id=0)
                            else:
                                tla.cross_core_set_flag(free[0], tla.pipes.MTE3, aiv_id=1)
                            with tla.vec.func(mode="simd"):
                                catlass_finalize_rows_simd(
                                    pool,
                                    ids,
                                    piv,
                                    pos,
                                    state,
                                    mine,
                                    mine_end,
                                    owner,
                                    pair_begin,
                                    wide,
                                    tla.Int32(WIDTH),
                                    vis0,
                                    step,
                                    tla.Int32(4),
                                )
                            tla.pipe_barrier(tla.pipes.ALL)
                            if owner == 0:
                                tla.cross_core_wait_flag(ready[0], tla.pipes.MTE2, aiv_id=0)
                            else:
                                tla.cross_core_wait_flag(ready[0], tla.pipes.MTE2, aiv_id=1)
                            for rl in tla.range(mine, mine_end):
                                src = ((shared + rl) * 2688).to(tla.Int64)
                                load_dst = (rl * 5376 + 2688).to(tla.Int64)
                                tla.copy(_flat(pool + load_dst, 2688), _flat(partial_keys.ptr + src, 2688))
                                tla.copy(_flat(ids + load_dst, 2688), _flat(packed_ids + src, 2688))
                            tla.pipe_barrier(tla.pipes.ALL)
                            scratch_k = pool + (other * 5376).to(tla.Int64)
                            scratch_i = tla.recast_ptr(ids + (other * 5376).to(tla.Int64), dtype=tla.Int32)
                            for r in tla.range(mine, mine_end):
                                local_vis = vis0 + r * step
                                parity = owner
                                if tla.const_expr(WIDTH == 2):
                                    if r == 2 or r == 3:
                                        parity = 1 - owner
                                own_base = (r * 5376).to(tla.Int64)
                                acc_slot = (WORKERS * 8 + worker * 6 + r).to(tla.Int64) * tla.Int64(TOPK)
                                dst = (group_query + r).to(tla.Int64) * tla.Int64(TOPK)
                                if local_vis <= TOPK:
                                    if seg == num_segs - 1:
                                        with tla.vec.func(mode="simd"):
                                            catlass_fused_short_row(ki, local_vis)
                                        tla.pipe_barrier(tla.pipes.ALL)
                                        tla.copy(_flat(out.ptr + dst, TOPK), _flat(ki, TOPK))
                                        tla.pipe_barrier(tla.pipes.ALL)
                                elif num_segs == 1:
                                    with tla.vec.func(mode="simd"):
                                        catlass_radix_drain_u16(
                                            pool + own_base,
                                            tla.recast_ptr(ids + own_base, dtype=tla.Int32),
                                            pos,
                                            kk,
                                            ki,
                                            tla.Int32(5376),
                                            parity + 4,
                                        )
                                    tla.pipe_barrier(tla.pipes.ALL)
                                    tla.copy(_flat(out.ptr + dst, TOPK), _flat(ki, TOPK))
                                    tla.pipe_barrier(tla.pipes.ALL)
                                elif seg == 0:
                                    with tla.vec.func(mode="simd"):
                                        catlass_radix_drain_u16(
                                            pool + own_base,
                                            tla.recast_ptr(ids + own_base, dtype=tla.Int32),
                                            pos,
                                            kk,
                                            ki,
                                            tla.Int32(5376),
                                            parity + 10,
                                        )
                                        catlass_update_piv_from_pos(
                                            pos,
                                            piv + (r * 128).to(tla.Int64),
                                            tla.recast_ptr(pos + 6272, dtype=tla.UInt16),
                                        )
                                    tla.pipe_barrier(tla.pipes.ALL)
                                    tla.copy(_flat(partial_keys.ptr + acc_slot, TOPK), _flat(kk, TOPK))
                                    tla.copy(_flat(partial_ids.ptr + acc_slot, TOPK), _flat(ki, TOPK))
                                    tla.pipe_barrier(tla.pipes.ALL)
                                elif local_vis > pair_begin * 256:
                                    with tla.vec.func(mode="simd"):
                                        catlass_radix_drain_u16(
                                            pool + own_base,
                                            tla.recast_ptr(ids + own_base, dtype=tla.Int32),
                                            pos,
                                            kk,
                                            ki,
                                            tla.Int32(5376),
                                            parity + 10,
                                        )
                                        catlass_add_offset_i32_2048(ki, pair_begin * 256)
                                    tla.pipe_barrier(tla.pipes.ALL)
                                    tla.copy(_flat(scratch_k, TOPK), _flat(partial_keys.ptr + acc_slot, TOPK))
                                    tla.copy(_flat(scratch_i, TOPK), _flat(partial_ids.ptr + acc_slot, TOPK))
                                    tla.copy(_flat(scratch_k + TOPK, TOPK), _flat(kk, TOPK))
                                    tla.copy(_flat(scratch_i + TOPK, TOPK), _flat(ki, TOPK))
                                    tla.pipe_barrier(tla.pipes.ALL)
                                    with tla.vec.func(mode="simd"):
                                        catlass_radix_drain_u16(
                                            scratch_k, scratch_i, pos, kk, ki, tla.Int32(4096), tla.Int32(12)
                                        )
                                        catlass_update_piv_from_pos(
                                            pos,
                                            piv + (r * 128).to(tla.Int64),
                                            tla.recast_ptr(pos + 6272, dtype=tla.UInt16),
                                        )
                                    tla.pipe_barrier(tla.pipes.ALL)
                                    if seg == num_segs - 1:
                                        tla.copy(_flat(out.ptr + dst, TOPK), _flat(ki, TOPK))
                                    else:
                                        tla.copy(_flat(partial_keys.ptr + acc_slot, TOPK), _flat(kk, TOPK))
                                        tla.copy(_flat(partial_ids.ptr + acc_slot, TOPK), _flat(ki, TOPK))
                                    tla.pipe_barrier(tla.pipes.ALL)
                                elif seg == num_segs - 1:
                                    tla.copy(_flat(ki, TOPK), _flat(partial_ids.ptr + acc_slot, TOPK))
                                    tla.pipe_barrier(tla.pipes.ALL)
                                    tla.copy(_flat(out.ptr + dst, TOPK), _flat(ki, TOPK))
                                    tla.pipe_barrier(tla.pipes.ALL)
                            if owner == 0:
                                tla.cross_core_set_flag(free[0], tla.pipes.MTE3, aiv_id=0)
                            else:
                                tla.cross_core_set_flag(free[0], tla.pipes.MTE3, aiv_id=1)
                    else:
                        with tla.vector():
                            aiv_final = tla.arch.sub_block_idx()
                            if direct > 0:
                                # Each lane already holds one or two complete octets in UB.
                                tla.pipe_barrier(tla.pipes.ALL)
                                for dr in tla.range(group_rows):
                                    lane = aiv_final
                                    if dr == 2 or dr == 3:
                                        lane = 1 - aiv_final
                                    dst_b1 = ((dr * 64 + shard * 2 + lane) * direct).to(tla.Int64)
                                    src_b1 = (dr * 1024).to(tla.Int64)
                                    tla.copy(_flat(partial_keys.ptr + dst_b1, 1024), _flat(batch_k_pool + src_b1, 1024))
                                    if direct == 2048:
                                        tla.copy(
                                            _flat(partial_keys.ptr + dst_b1 + 1024, 1024),
                                            _flat(batch_k_pool + src_b1 + 6144, 1024),
                                        )
                                tla.pipe_barrier(tla.pipes.ALL)
                            elif compact > 0:
                                with tla.vec.func(mode="simd"):
                                    catlass_finalize_rows_simd(
                                        pool,
                                        ids,
                                        piv,
                                        pos,
                                        state,
                                        tla.Int32(0),
                                        group_rows,
                                        aiv_final,
                                        pair_begin,
                                        wide,
                                        tla.Int32(WIDTH),
                                        vis0,
                                        step,
                                        tla.Int32(3),
                                    )
                                tla.pipe_barrier(tla.pipes.ALL)
                                for cr in tla.range(group_rows):
                                    cdst = (((group_query + cr) * lanes + shard * 2 + aiv_final) * 3072).to(tla.Int64)
                                    csrc = (cr * 5376).to(tla.Int64)
                                    tla.copy(_flat(partial_keys.ptr + cdst, 3072), _flat(pool + csrc, 3072))
                                    tla.copy(
                                        _flat(tla.recast_ptr(partial_ids.ptr, dtype=tla.UInt16) + cdst, 3072),
                                        _flat(ids + csrc, 3072),
                                    )
                                tla.pipe_barrier(tla.pipes.ALL)
                            else:
                                with tla.vec.func(mode="simd"):
                                    catlass_finalize_rows_simd(
                                        pool,
                                        ids,
                                        piv,
                                        pos,
                                        state,
                                        tla.Int32(0),
                                        group_rows,
                                        aiv_final,
                                        pair_begin,
                                        wide,
                                        tla.Int32(WIDTH),
                                        vis0,
                                        step,
                                        tla.Int32(2),
                                    )
                                tla.pipe_barrier(tla.pipes.ALL)
                                if num_segs > 1 and seg > 0:
                                    # Local per-AIV G_piv super-chunk merge (no raw_pool usage, overlaps Cube seg+1
                                    # K prefetch!).
                                    w_merge_i = tla.recast_ptr(batch_k_pool, dtype=tla.Int32)
                                    w_seg_ki = tla.recast_ptr(batch_k_pool + 8192, dtype=tla.Int32)
                                    w_seg_kk = tla.recast_ptr(pos + 4224, dtype=tla.UInt16)
                                    for r_out in tla.range(group_rows):
                                        row_id = group_query + r_out
                                        local_vis_w = vis0 + r_out * step
                                        if local_vis_w > pair_begin * 256:
                                            slot_out = (row_id - wave_start) * lanes + shard * 2 + aiv_final
                                            dest = slot_out.to(tla.Int64) * tla.Int64(TOPK)
                                            base = (r_out * 5376).to(tla.Int64)
                                            tla.copy(
                                                _flat(pool + base + TOPK, TOPK), _flat(partial_keys.ptr + dest, TOPK)
                                            )
                                            tla.copy(
                                                _flat(w_merge_i, TOPK),
                                                _flat(tla.recast_ptr(ids + base, dtype=tla.Int32), TOPK),
                                            )
                                            tla.copy(_flat(w_merge_i + TOPK, TOPK), _flat(partial_ids.ptr + dest, TOPK))
                                            tla.pipe_barrier(tla.pipes.ALL)
                                            with tla.vec.func(mode="simd"):
                                                catlass_radix_drain_u16(
                                                    pool + base,
                                                    w_merge_i,
                                                    pos,
                                                    w_seg_kk,
                                                    w_seg_ki,
                                                    tla.Int32(4096),
                                                    tla.Int32(12),
                                                )
                                                catlass_update_piv_from_pos(
                                                    pos,
                                                    piv + (r_out * 128).to(tla.Int64),
                                                    tla.recast_ptr(pos + 6272, dtype=tla.UInt16),
                                                )
                                            tla.pipe_barrier(tla.pipes.ALL)
                                            tla.copy(_flat(partial_keys.ptr + dest, TOPK), _flat(w_seg_kk, TOPK))
                                            tla.copy(_flat(partial_ids.ptr + dest, TOPK), _flat(w_seg_ki, TOPK))
                                            tla.pipe_barrier(tla.pipes.ALL)
                                else:
                                    for r_out in tla.range(group_rows):
                                        row_id = group_query + r_out
                                        slot_out = (row_id - wave_start) * lanes + shard * 2 + tla.arch.sub_block_idx()
                                        dest = slot_out.to(tla.Int64) * tla.Int64(TOPK)
                                        base = (r_out * 5376).to(tla.Int64)
                                        tla.copy(_flat(partial_keys.ptr + dest, TOPK), _flat(pool + base, TOPK))
                                        tla.copy(
                                            _flat(partial_ids.ptr + dest, TOPK),
                                            _flat(tla.recast_ptr(ids + base, dtype=tla.Int32), TOPK),
                                        )
                                    tla.pipe_barrier(tla.pipes.ALL)
                if total_pair_count > 0 and group_visible > TOPK:
                    with tla.cube():
                        m_l0q.unlock(pipe=tla.pipes.CUBE)
            prev = end
            offset = (offset + groups) % stride

        # --- Cube epilogue: drain all 4 free flags cleanly ---
        with tla.cube():
            for end_rb in (0, 1):
                tla.cross_core_wait_flag(free[end_rb], tla.pipes.FIX, aiv_id=0)
                tla.cross_core_wait_flag(free[end_rb], tla.pipes.FIX, aiv_id=1)
            tla.pipe_barrier(tla.pipes.ALL)

        if ways > 1:
            with tla.vector():
                gid = tla.arch.block_idx() * 2 + tla.arch.sub_block_idx()
                # 16K keys, 16K int32 IDs, 16K positions reuse the raw and row buffers.
                if tla.const_expr(WIDTH == 4):
                    mi = tla.recast_ptr(raw_pool + 8192, dtype=tla.Int32)
                    mp = tla.recast_ptr(raw_pool + 40960, dtype=tla.Int16)
                else:
                    mi = tla.recast_ptr(pool + 16384, dtype=tla.Int32)
                    mp = tla.recast_ptr(raw_pool + 8192, dtype=tla.Int16)
                tla.sync_all_aiv()
                fan = lanes
                src_base = tla.Int32(0)
                if lanes > 8:
                    fan = (lanes + tla.Int32(7)) // tla.Int32(8)
                    src_base = wave_rows * lanes
                    for task in tla.range(gid, wave_rows * fan, WORKERS * 2):
                        if direct > 0:
                            width_b1 = direct * 8
                            start_b1 = task.to(tla.Int64) * width_b1.to(tla.Int64)
                            tla.copy(_flat(pool, width_b1), _flat(partial_keys.ptr + start_b1, width_b1))
                            tla.pipe_barrier(tla.pipes.ALL)
                            b1_mode = 16 + (direct // 1024 - 1) * 8 + task % 8
                            with tla.vec.func(mode="simd"):
                                catlass_radix_drain_u16(pool, mi, mp, kk, ki, width_b1, b1_mode)
                        else:
                            row1 = task // fan
                            chunk1 = task % fan
                            lane_begin = chunk1 * tla.Int32(8)
                            lane_cnt = _smin(tla.Int32(8), lanes - lane_begin)
                            elem_cnt = lane_cnt * tla.Int32(TOPK)
                            start1 = (row1 * lanes + lane_begin).to(tla.Int64) * tla.Int64(TOPK)
                            tla.copy(_flat(pool, elem_cnt), _flat(partial_keys.ptr + start1, elem_cnt))
                            tla.copy(_flat(mi, elem_cnt), _flat(partial_ids.ptr + start1, elem_cnt))
                            tla.pipe_barrier(tla.pipes.ALL)
                            with tla.vec.func(mode="simd"):
                                catlass_radix_drain_u16(pool, mi, mp, kk, ki, elem_cnt, tla.Int32(2))
                        tla.pipe_barrier(tla.pipes.ALL)
                        mid = (src_base + task).to(tla.Int64) * tla.Int64(TOPK)
                        tla.copy(_flat(partial_keys.ptr + mid, TOPK), _flat(kk, TOPK))
                        tla.copy(_flat(partial_ids.ptr + mid, TOPK), _flat(ki, TOPK))
                        tla.pipe_barrier(tla.pipes.ALL)
                    tla.sync_all_aiv()
                for row in tla.range(wave_start + gid, wave_end, WORKERS * 2):
                    visible = _row_visible(qend, klen, row, -B if FULL_PREFIX else B, CAP)
                    if visible <= TOPK:
                        with tla.vec.func(mode="simd"):
                            catlass_fused_short_row(ki, visible)
                    elif compact > 0:
                        ncompact = lanes * 3072
                        coff = row.to(tla.Int64) * ncompact.to(tla.Int64)
                        cids = tla.recast_ptr(pool + 24576, dtype=tla.Int32)
                        tla.copy(_flat(pool, ncompact), _flat(partial_keys.ptr + coff, ncompact))
                        tla.copy(
                            _flat(pool + 24576, ncompact),
                            _flat(tla.recast_ptr(partial_ids.ptr, dtype=tla.UInt16) + coff, ncompact),
                        )
                        tla.pipe_barrier(tla.pipes.ALL)
                        with tla.vec.func(mode="simd"):
                            catlass_radix_drain_u16(pool, cids, mp, kk, ki, ncompact, compact)
                    else:
                        begin = (src_base + (row - wave_start) * fan).to(tla.Int64) * tla.Int64(TOPK)
                        length = fan * TOPK
                        tla.copy(_flat(pool, length), _flat(partial_keys.ptr + begin, length))
                        tla.copy(_flat(mi, length), _flat(partial_ids.ptr + begin, length))
                        tla.pipe_barrier(tla.pipes.ALL)
                        with tla.vec.func(mode="simd"):
                            catlass_radix_drain_u16(pool, mi, mp, kk, ki, length, tla.Int32(1))
                    tla.pipe_barrier(tla.pipes.ALL)
                    tla.copy(_flat(out.ptr + row.to(tla.Int64) * tla.Int64(TOPK), TOPK), _flat(ki, TOPK))
                    tla.pipe_barrier(tla.pipes.ALL)

        if wave_end < T:
            with tla.vector():
                tla.pipe_barrier(tla.pipes.ALL)
                tla.sync_all_aiv()
