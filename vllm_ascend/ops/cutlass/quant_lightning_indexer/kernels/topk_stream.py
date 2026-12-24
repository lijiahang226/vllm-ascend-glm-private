# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# See the License for the specific language governing permissions and limitations under the License.

"""Shared streaming TopK for sortable BF16 keys, with optional DCP visibility and score output."""

from __future__ import annotations

from catlass import tla

from .topk_radix import (
    _LANES,
    TOPK,
    _flat,
    _piece_count,
    _radix_cutoff,
    _radix_cutoff_simd,
    _retain,
    _row_visible,
)

# ---------------------------------------------------------------------------
# Pure-SIMD C++ primitives (ZERO SIMT -> unlocks full 248 KiB UB)
# ---------------------------------------------------------------------------


@tla.extern(
    source=r"""
#include "c_api/asc_simd.h"
#include <cstdint>

using namespace __cce_simd;

extern "C" __aicore__ __attribute__((always_inline)) void catlass_scan1x_gt_u16(
    uint64_t ingress_addr, uint64_t dst_addr, uint64_t pivot_addr, int32_t count) {
    auto src = reinterpret_cast<__ubuf__ uint16_t *>(ingress_addr);
    auto dst = reinterpret_cast<__ubuf__ uint16_t *>(dst_addr);
    auto piv = reinterpret_cast<__ubuf__ uint16_t *>(pivot_addr);
    const auto mask = asc_create_mask_b16(PAT_ALL);
    vector_uint16_t cutoff;
    asc_loadalign(cutoff, piv);
    asc_squeeze_and_storeunalign_init();
    vector_store_unalign state;
    vector_int16_t off0, off1, off2, off3;
    asc_arange(off0, static_cast<int16_t>(0));
    asc_add_scalar(off1, off0, static_cast<int16_t>(128), mask);
    asc_add_scalar(off2, off0, static_cast<int16_t>(256), mask);
    asc_add_scalar(off3, off0, static_cast<int16_t>(384), mask);

    int32_t groups = count / 512;
    for (int32_t g = 0; g < groups; ++g) {
        auto p = src + g * 512;
        vector_uint16_t k0, k1, k2, k3, s0, s1, s2, s3;
        asc_loadalign(k0, p + 0);
        asc_loadalign(k1, p + 128);
        asc_loadalign(k2, p + 256);
        asc_loadalign(k3, p + 384);
        vector_bool m0 = asc_gt(k0, cutoff, mask);
        vector_bool m1 = asc_gt(k1, cutoff, mask);
        vector_bool m2 = asc_gt(k2, cutoff, mask);
        vector_bool m3 = asc_gt(k3, cutoff, mask);
        asc_squeeze_and_storeunalign(dst, s0, state, reinterpret_cast<vector_uint16_t&>(off0), m0);
        asc_squeeze_and_storeunalign(dst, s1, state, reinterpret_cast<vector_uint16_t&>(off1), m1);
        asc_squeeze_and_storeunalign(dst, s2, state, reinterpret_cast<vector_uint16_t&>(off2), m2);
        asc_squeeze_and_storeunalign(dst, s3, state, reinterpret_cast<vector_uint16_t&>(off3), m3);
        asc_add_scalar(off0, off0, static_cast<int16_t>(512), mask);
        asc_add_scalar(off1, off1, static_cast<int16_t>(512), mask);
        asc_add_scalar(off2, off2, static_cast<int16_t>(512), mask);
        asc_add_scalar(off3, off3, static_cast<int16_t>(512), mask);
    }
    int32_t done = groups * 512;
    for (int32_t first = done; first < count; first += 128) {
        vector_uint16_t kt, st;
        vector_int16_t ot;
        asc_loadalign(kt, src + first);
        int32_t w = count - first;
        uint32_t uw = static_cast<uint32_t>(w > 128 ? 128 : w);
        vector_bool vm = asc_update_mask_b16(uw);
        vector_bool mt = asc_and(asc_gt(kt, cutoff, mask), vm, mask);
        asc_arange(ot, static_cast<int16_t>(first));
        asc_squeeze_and_storeunalign(dst, st, state, reinterpret_cast<vector_uint16_t&>(ot), mt);
    }
    asc_squeeze_and_storeunalign_finalize(dst, state);
    asc_mem_bar(VST_VLD);
}
"""
)
def catlass_scan1x_gt_u16(
    ingress: tla.Pointer[tla.UInt16, tla.AddressSpace.ub],
    dst: tla.Pointer[tla.UInt16, tla.AddressSpace.ub],
    pivot: tla.Pointer[tla.UInt16, tla.AddressSpace.ub],
    count: tla.Int32,
) -> None: ...


@tla.extern(
    source=r"""
#include "c_api/asc_simd.h"
#include <cstdint>

using namespace __cce_simd;

// 4-way lane-wise vmax pre-filter: reduces expensive 4-cycle vsqz calls by 4x!
// Emits base offsets g*512 + lane for groups 0 .. (count/512 - 1); tail <512 handled in refine4x.
extern "C" __aicore__ __attribute__((always_inline)) void catlass_scan4x_gt_u16(
    uint64_t ingress_addr, uint64_t cand_addr, uint64_t pivot_addr, int32_t count) {
    auto src = reinterpret_cast<__ubuf__ uint16_t *>(ingress_addr);
    auto dst = reinterpret_cast<__ubuf__ uint16_t *>(cand_addr);
    auto piv = reinterpret_cast<__ubuf__ uint16_t *>(pivot_addr);
    const auto mask = asc_create_mask_b16(PAT_ALL);
    vector_uint16_t cutoff;
    asc_loadalign(cutoff, piv);
    asc_squeeze_and_storeunalign_init();
    vector_store_unalign state;
    vector_int16_t off0, off1;
    asc_arange(off0, static_cast<int16_t>(0));
    asc_add_scalar(off1, off0, static_cast<int16_t>(512), mask);

    int32_t pairs = count / 1024;
    for (int32_t g = 0; g < pairs; ++g) {
        auto p = src + g * 1024;
        vector_uint16_t k0, k1, k2, k3, k4, k5, k6, k7;
        vector_uint16_t a0, a1, a2, a3, mx0, mx1, s0, s1;
        asc_loadalign(k0, p + 0);   asc_loadalign(k1, p + 128);
        asc_loadalign(k2, p + 256); asc_loadalign(k3, p + 384);
        asc_max(a0, k0, k1, mask);  asc_max(a1, k2, k3, mask);
        asc_max(mx0, a0, a1, mask);
        asc_loadalign(k4, p + 512); asc_loadalign(k5, p + 640);
        asc_loadalign(k6, p + 768); asc_loadalign(k7, p + 896);
        asc_max(a2, k4, k5, mask);  asc_max(a3, k6, k7, mask);
        asc_max(mx1, a2, a3, mask);
        vector_bool m0 = asc_gt(mx0, cutoff, mask);
        vector_bool m1 = asc_gt(mx1, cutoff, mask);
        asc_squeeze_and_storeunalign(dst, s0, state, reinterpret_cast<vector_uint16_t&>(off0), m0);
        asc_squeeze_and_storeunalign(dst, s1, state, reinterpret_cast<vector_uint16_t&>(off1), m1);
        asc_add_scalar(off0, off0, static_cast<int16_t>(1024), mask);
        asc_add_scalar(off1, off1, static_cast<int16_t>(1024), mask);
    }
    int32_t done = pairs * 1024;
    if (done + 512 <= count) {
        auto p = src + done;
        vector_uint16_t k0, k1, k2, k3, a0, a1, mx0, s0;
        asc_loadalign(k0, p + 0);   asc_loadalign(k1, p + 128);
        asc_loadalign(k2, p + 256); asc_loadalign(k3, p + 384);
        asc_max(a0, k0, k1, mask);  asc_max(a1, k2, k3, mask);
        asc_max(mx0, a0, a1, mask);
        vector_bool m0 = asc_gt(mx0, cutoff, mask);
        asc_squeeze_and_storeunalign(dst, s0, state, reinterpret_cast<vector_uint16_t&>(off0), m0);
    }
    asc_squeeze_and_storeunalign_finalize(dst, state);
    asc_mem_bar(VST_VLD);
}
"""
)
def catlass_scan4x_gt_u16(
    ingress: tla.Pointer[tla.UInt16, tla.AddressSpace.ub],
    cand: tla.Pointer[tla.UInt16, tla.AddressSpace.ub],
    pivot: tla.Pointer[tla.UInt16, tla.AddressSpace.ub],
    count: tla.Int32,
) -> None: ...


@tla.extern(
    source=r"""
#include "c_api/asc_simd.h"
#include <cstdint>

using namespace __cce_simd;

// Unrolled 4-way candidate refinement + <512 tail scan into pos_dst (exact offsets > cutoff).
extern "C" __aicore__ __attribute__((always_inline)) void catlass_refine4x_pos_u16(
    uint64_t ingress_addr, uint64_t cand_addr, uint64_t pivot_addr,
    uint64_t pos_dst_addr, int32_t n_cand, int32_t count) {
    auto ing = reinterpret_cast<__ubuf__ uint16_t *>(ingress_addr);
    auto cand = reinterpret_cast<__ubuf__ uint16_t *>(cand_addr);
    auto piv = reinterpret_cast<__ubuf__ uint16_t *>(pivot_addr);
    auto pdst = reinterpret_cast<__ubuf__ uint16_t *>(pos_dst_addr);
    const auto mask16 = asc_create_mask_b16(PAT_ALL);
    vector_uint16_t cutoff;
    asc_loadalign(cutoff, piv);

    asc_squeeze_and_storeunalign_init();
    vector_store_unalign sp;

    int32_t full = n_cand / 128;
    for (int32_t i = 0; i < full; ++i) {
        vector_uint16_t p, v0, v1, v2, v3, s0, s1, s2, s3;
        vector_int16_t p1, p2, p3;
        asc_loadalign(p, cand + i * 128);
        asc_gather(v0, ing + 0,   p, mask16);
        asc_gather(v1, ing + 128, p, mask16);
        asc_gather(v2, ing + 256, p, mask16);
        asc_gather(v3, ing + 384, p, mask16);
        vector_bool m0 = asc_gt(v0, cutoff, mask16);
        vector_bool m1 = asc_gt(v1, cutoff, mask16);
        vector_bool m2 = asc_gt(v2, cutoff, mask16);
        vector_bool m3 = asc_gt(v3, cutoff, mask16);
        asc_add_scalar(p1, reinterpret_cast<vector_int16_t&>(p), static_cast<int16_t>(128), mask16);
        asc_add_scalar(p2, reinterpret_cast<vector_int16_t&>(p), static_cast<int16_t>(256), mask16);
        asc_add_scalar(p3, reinterpret_cast<vector_int16_t&>(p), static_cast<int16_t>(384), mask16);
        asc_squeeze_and_storeunalign(pdst, s0, sp, p, m0);
        asc_squeeze_and_storeunalign(pdst, s1, sp, reinterpret_cast<vector_uint16_t&>(p1), m1);
        asc_squeeze_and_storeunalign(pdst, s2, sp, reinterpret_cast<vector_uint16_t&>(p2), m2);
        asc_squeeze_and_storeunalign(pdst, s3, sp, reinterpret_cast<vector_uint16_t&>(p3), m3);
    }
    int32_t rem = n_cand - full * 128;
    if (rem > 0) {
        vector_uint16_t p, v0, v1, v2, v3, s0, s1, s2, s3, zero16;
        vector_int16_t p1, p2, p3;
        uint32_t urem = static_cast<uint32_t>(rem);
        vector_bool vm = asc_update_mask_b16(urem);
        asc_duplicate_scalar(zero16, static_cast<uint16_t>(0), mask16);
        asc_loadalign(p, cand + full * 128);
        p = asc_select(p, zero16, vm);
        asc_gather(v0, ing + 0,   p, vm);
        asc_gather(v1, ing + 128, p, vm);
        asc_gather(v2, ing + 256, p, vm);
        asc_gather(v3, ing + 384, p, vm);
        vector_bool m0 = asc_and(asc_gt(v0, cutoff, mask16), vm, mask16);
        vector_bool m1 = asc_and(asc_gt(v1, cutoff, mask16), vm, mask16);
        vector_bool m2 = asc_and(asc_gt(v2, cutoff, mask16), vm, mask16);
        vector_bool m3 = asc_and(asc_gt(v3, cutoff, mask16), vm, mask16);
        asc_add_scalar(p1, reinterpret_cast<vector_int16_t&>(p), static_cast<int16_t>(128), mask16);
        asc_add_scalar(p2, reinterpret_cast<vector_int16_t&>(p), static_cast<int16_t>(256), mask16);
        asc_add_scalar(p3, reinterpret_cast<vector_int16_t&>(p), static_cast<int16_t>(384), mask16);
        asc_squeeze_and_storeunalign(pdst, s0, sp, p, m0);
        asc_squeeze_and_storeunalign(pdst, s1, sp, reinterpret_cast<vector_uint16_t&>(p1), m1);
        asc_squeeze_and_storeunalign(pdst, s2, sp, reinterpret_cast<vector_uint16_t&>(p2), m2);
        asc_squeeze_and_storeunalign(pdst, s3, sp, reinterpret_cast<vector_uint16_t&>(p3), m3);
    }

    // Handle tail [tail_start .. count - 1] (at most 511 elements = 4 vectors)
    int32_t tail_start = (count / 512) * 512;
    for (int32_t first = tail_start; first < count; first += 128) {
        vector_uint16_t kt, st;
        vector_int16_t ot;
        asc_loadalign(kt, ing + first);
        int32_t w = count - first;
        uint32_t uw = static_cast<uint32_t>(w > 128 ? 128 : w);
        vector_bool vm2 = asc_update_mask_b16(uw);
        vector_bool mt = asc_and(asc_gt(kt, cutoff, mask16), vm2, mask16);
        asc_arange(ot, static_cast<int16_t>(first));
        asc_squeeze_and_storeunalign(pdst, st, sp, reinterpret_cast<vector_uint16_t&>(ot), mt);
    }
    asc_squeeze_and_storeunalign_finalize(pdst, sp);
    asc_mem_bar(VST_VLD);
}
"""
)
def catlass_refine4x_pos_u16(
    ingress: tla.Pointer[tla.UInt16, tla.AddressSpace.ub],
    cand: tla.Pointer[tla.UInt16, tla.AddressSpace.ub],
    pivot: tla.Pointer[tla.UInt16, tla.AddressSpace.ub],
    pos_dst: tla.Pointer[tla.Int16, tla.AddressSpace.ub],
    n_cand: tla.Int32,
    count: tla.Int32,
) -> None: ...


@tla.extern(
    source=r"""
#include "c_api/asc_simd.h"
#include <cstdint>

using namespace __cce_simd;

// Pure-SIMD 128-aligned gather of values & members; zeroes [added .. pad-1] in val_dst.
extern "C" __aicore__ __attribute__((always_inline)) void catlass_gather_chunk_aligned(
    uint64_t ingress_addr, uint64_t pos_addr, uint64_t val_dst_addr, uint64_t mem_dst_addr,
    int32_t added, int32_t base_id) {
    auto ing = reinterpret_cast<__ubuf__ uint16_t *>(ingress_addr);
    auto pos_buf = reinterpret_cast<__ubuf__ uint16_t *>(pos_addr);
    auto vdst = reinterpret_cast<__ubuf__ uint16_t *>(val_dst_addr);
    auto mdst = reinterpret_cast<__ubuf__ int32_t *>(mem_dst_addr);
    const auto mask16 = asc_create_mask_b16(PAT_ALL);
    const auto mask32 = asc_create_mask_b32(PAT_ALL);
    vector_uint16_t zero16;
    asc_duplicate_scalar(zero16, static_cast<uint16_t>(0), mask16);
    int32_t full = added / 128;
    for (int32_t i = 0; i < full; ++i) {
        vector_uint16_t pos, vals;
        asc_loadalign(pos, pos_buf + i * 128);
        asc_gather(vals, ing, pos, mask16);
        asc_storealign(vdst + i * 128, vals, mask16);
        vector_uint32_t pe, po, p0, p1;
        asc_uint162uint32(pe, pos, mask16, ASC_POSITION_EVEN);
        asc_uint162uint32(po, pos, mask16, ASC_POSITION_ODD);
        asc_intlv(p0, p1, pe, po);
        vector_int32_t m0, m1;
        asc_add_scalar(m0, reinterpret_cast<vector_int32_t&>(p0), base_id, mask32);
        asc_add_scalar(m1, reinterpret_cast<vector_int32_t&>(p1), base_id, mask32);
        asc_storealign(mdst + i * 128, m0, mask32);
        asc_storealign(mdst + i * 128 + 64, m1, mask32);
    }
    int32_t rem = added - full * 128;
    if (rem > 0) {
        vector_uint16_t pos, vals;
        asc_loadalign(pos, pos_buf + full * 128);
        uint32_t ur16 = static_cast<uint32_t>(rem);
        vector_bool m16 = asc_update_mask_b16(ur16);
        pos = asc_select(pos, zero16, m16);
        asc_gather(vals, ing, pos, m16);
        vals = asc_select(vals, zero16, m16);
        asc_storealign(vdst + full * 128, vals, mask16);
        vector_uint32_t pe, po, p0, p1;
        asc_uint162uint32(pe, pos, mask16, ASC_POSITION_EVEN);
        asc_uint162uint32(po, pos, mask16, ASC_POSITION_ODD);
        asc_intlv(p0, p1, pe, po);
        vector_int32_t m0, m1;
        asc_add_scalar(m0, reinterpret_cast<vector_int32_t&>(p0), base_id, mask32);
        asc_add_scalar(m1, reinterpret_cast<vector_int32_t&>(p1), base_id, mask32);
        asc_storealign(mdst + full * 128, m0, mask32);
        asc_storealign(mdst + full * 128 + 64, m1, mask32);
    }
    asc_mem_bar(VST_VLD);
}
"""
)
def catlass_gather_chunk_aligned(
    ingress: tla.Pointer[tla.UInt16, tla.AddressSpace.ub],
    pos_src: tla.Pointer[tla.Int16, tla.AddressSpace.ub],
    val_dst: tla.Pointer[tla.UInt16, tla.AddressSpace.ub],
    mem_dst: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    added: tla.Int32,
    base_id: tla.Int32,
) -> None: ...


@tla.extern(
    source=r"""
#include "c_api/asc_simd.h"
#include <cstdint>

using namespace __cce_simd;

extern "C" __aicore__ __attribute__((always_inline)) void catlass_gather_chunk_aligned_u16(
    uint64_t ingress_addr, uint64_t pos_addr, uint64_t val_dst_addr, uint64_t mem_dst_addr,
    int32_t added, int32_t base_id) {
    auto ing = reinterpret_cast<__ubuf__ uint16_t *>(ingress_addr);
    auto pos_buf = reinterpret_cast<__ubuf__ uint16_t *>(pos_addr);
    auto vdst = reinterpret_cast<__ubuf__ uint16_t *>(val_dst_addr);
    auto mdst = reinterpret_cast<__ubuf__ int32_t *>(mem_dst_addr);
    const auto mask16 = asc_create_mask_b16(PAT_ALL);
    const auto mask32 = asc_create_mask_b32(PAT_ALL);
    vector_uint16_t zero16;
    asc_duplicate_scalar(zero16, static_cast<uint16_t>(0), mask16);
    int32_t full = added / 128;
    for (int32_t i = 0; i < full; ++i) {
        vector_uint16_t pos, vals;
        asc_loadalign(pos, pos_buf + i * 128);
        asc_gather(vals, ing, pos, mask16);
        asc_storealign(vdst + i * 128, vals, mask16);
        vector_uint32_t pe, po, p0, p1;
        asc_uint162uint32(pe, pos, mask16, ASC_POSITION_EVEN);
        asc_uint162uint32(po, pos, mask16, ASC_POSITION_ODD);
        asc_intlv(p0, p1, pe, po);
        vector_int32_t m0, m1;
        asc_add_scalar(m0, reinterpret_cast<vector_int32_t&>(p0), base_id, mask32);
        asc_add_scalar(m1, reinterpret_cast<vector_int32_t&>(p1), base_id, mask32);
        asc_storealign(mdst + i * 128, m0, mask32);
        asc_storealign(mdst + i * 128 + 64, m1, mask32);
    }
    int32_t rem = added - full * 128;
    if (rem > 0) {
        vector_uint16_t pos, vals;
        asc_loadalign(pos, pos_buf + full * 128);
        uint32_t ur16 = static_cast<uint32_t>(rem);
        vector_bool m16 = asc_update_mask_b16(ur16);
        pos = asc_select(pos, zero16, m16);
        asc_gather(vals, ing, pos, m16);
        vals = asc_select(vals, zero16, m16);
        asc_storealign(vdst + full * 128, vals, mask16);
        vector_uint32_t pe, po, p0, p1;
        asc_uint162uint32(pe, pos, mask16, ASC_POSITION_EVEN);
        asc_uint162uint32(po, pos, mask16, ASC_POSITION_ODD);
        asc_intlv(p0, p1, pe, po);
        vector_int32_t m0, m1;
        asc_add_scalar(m0, reinterpret_cast<vector_int32_t&>(p0), base_id, mask32);
        asc_add_scalar(m1, reinterpret_cast<vector_int32_t&>(p1), base_id, mask32);
        asc_storealign(mdst + full * 128, m0, mask32);
        asc_storealign(mdst + full * 128 + 64, m1, mask32);
    }
    asc_mem_bar(VST_VLD);
}
"""
)
def catlass_gather_chunk_aligned_u16(
    ingress: tla.Pointer[tla.UInt16, tla.AddressSpace.ub],
    pos_src: tla.Pointer[tla.UInt16, tla.AddressSpace.ub],
    val_dst: tla.Pointer[tla.UInt16, tla.AddressSpace.ub],
    mem_dst: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    added: tla.Int32,
    base_id: tla.Int32,
) -> None: ...


@tla.extern(
    source=r"""
#include "c_api/asc_simd.h"
#include <cstdint>

using namespace __cce_simd;

// Pure-SIMD compaction of padded (values, members) with 0-padding -> contiguous (kept_keys, kept_ids).
// Only called in _global_sample when 0 < used_real <= TOPK; also zeroes kept_keys[used_real .. pad128-1].
extern "C" __aicore__ __attribute__((always_inline)) void catlass_compact_nonzero(
    uint64_t val_addr, uint64_t mem_addr, uint64_t pos_tmp_addr,
    uint64_t kept_k_addr, uint64_t kept_i_addr, int32_t used_pad, int32_t used_real) {
    auto vals = reinterpret_cast<__ubuf__ uint16_t *>(val_addr);
    auto mem = reinterpret_cast<__ubuf__ int32_t *>(mem_addr);
    auto pos_tmp = reinterpret_cast<__ubuf__ uint16_t *>(pos_tmp_addr);
    auto kk = reinterpret_cast<__ubuf__ uint16_t *>(kept_k_addr);
    auto ki = reinterpret_cast<__ubuf__ int32_t *>(kept_i_addr);
    const auto mask16 = asc_create_mask_b16(PAT_ALL);
    const auto mask32 = asc_create_mask_b32(PAT_ALL);
    vector_uint16_t zero16;
    asc_duplicate_scalar(zero16, static_cast<uint16_t>(0), mask16);

    int32_t vecs = used_pad / 128;
    // Pass 1: squeeze nonzero keys into kept_keys
    asc_squeeze_and_storeunalign_init();
    vector_store_unalign st_v;
    for (int32_t i = 0; i < vecs; ++i) {
        vector_uint16_t v, sv;
        asc_loadalign(v, vals + i * 128);
        vector_bool m = asc_gt(v, zero16, mask16);
        asc_squeeze_and_storeunalign(kk, sv, st_v, v, m);
    }
    asc_squeeze_and_storeunalign_finalize(kk, st_v);

    // Pass 2: squeeze nonzero positions into pos_tmp
    asc_squeeze_and_storeunalign_init();
    vector_store_unalign st_p;
    vector_int16_t off;
    asc_arange(off, static_cast<int16_t>(0));
    for (int32_t i = 0; i < vecs; ++i) {
        vector_uint16_t v, sp;
        asc_loadalign(v, vals + i * 128);
        vector_bool m = asc_gt(v, zero16, mask16);
        asc_squeeze_and_storeunalign(pos_tmp, sp, st_p, reinterpret_cast<vector_uint16_t&>(off), m);
        asc_add_scalar(off, off, static_cast<int16_t>(128), mask16);
    }
    asc_squeeze_and_storeunalign_finalize(pos_tmp, st_p);
    asc_mem_bar(VST_VLD);

    // Pass 3: gather members[pos_tmp] into kept_ids, and zero tail of kept_keys
    int32_t full = used_real / 128;
    for (int32_t i = 0; i < full; ++i) {
        vector_uint16_t p;
        asc_loadalign(p, pos_tmp + i * 128);
        vector_uint32_t pe, po, p0, p1;
        asc_uint162uint32(pe, p, mask16, ASC_POSITION_EVEN);
        asc_uint162uint32(po, p, mask16, ASC_POSITION_ODD);
        asc_intlv(p0, p1, pe, po);
        vector_int32_t id0, id1;
        asc_gather(id0, mem, p0, mask32);
        asc_gather(id1, mem, p1, mask32);
        asc_storealign(ki + i * 128, id0, mask32);
        asc_storealign(ki + i * 128 + 64, id1, mask32);
    }
    int32_t rem = used_real - full * 128;
    if (rem > 0) {
        uint32_t ur16 = static_cast<uint32_t>(rem);
        vector_bool m16 = asc_update_mask_b16(ur16);
        vector_uint16_t p, kv;
        asc_loadalign(p, pos_tmp + full * 128);
        p = asc_select(p, zero16, m16);
        vector_uint32_t pe, po, p0, p1;
        asc_uint162uint32(pe, p, mask16, ASC_POSITION_EVEN);
        asc_uint162uint32(po, p, mask16, ASC_POSITION_ODD);
        asc_intlv(p0, p1, pe, po);
        vector_int32_t id0, id1;
        asc_gather(id0, mem, p0, mask32);
        asc_gather(id1, mem, p1, mask32);
        asc_storealign(ki + full * 128, id0, mask32);
        asc_storealign(ki + full * 128 + 64, id1, mask32);
        asc_loadalign(kv, kk + full * 128);
        kv = asc_select(kv, zero16, m16);
        asc_storealign(kk + full * 128, kv, mask16);
    }
    asc_mem_bar(VST_VLD);
}
"""
)
def catlass_compact_nonzero(
    values: tla.Pointer[tla.UInt16, tla.AddressSpace.ub],
    members: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    pos_tmp: tla.Pointer[tla.Int16, tla.AddressSpace.ub],
    kept_keys: tla.Pointer[tla.UInt16, tla.AddressSpace.ub],
    kept_ids: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    used_pad: tla.Int32,
    used_real: tla.Int32,
) -> None: ...


@tla.extern(
    source=r"""
#include <cstdint>

// Cold-path fallback gather only used in _stream when sampling fails. Zero SIMT.
extern "C" __aicore__ __attribute__((always_inline)) void catlass_gather_chunk_contig(
    uint64_t ingress_addr, uint64_t pos_addr, uint64_t val_addr, uint64_t mem_addr,
    int32_t used, int32_t added, int32_t base_id) {
    auto ing = reinterpret_cast<__ubuf__ uint16_t *>(ingress_addr);
    auto pos = reinterpret_cast<__ubuf__ uint16_t *>(pos_addr);
    auto vdst = reinterpret_cast<__ubuf__ uint16_t *>(val_addr);
    auto mdst = reinterpret_cast<__ubuf__ int32_t *>(mem_addr);
    for (int32_t j = 0; j < added; ++j) {
        uint16_t p = pos[j];
        vdst[used + j] = ing[p];
        mdst[used + j] = base_id + static_cast<int32_t>(p);
    }
}
"""
)
def catlass_gather_chunk_contig(
    ingress: tla.Pointer[tla.UInt16, tla.AddressSpace.ub],
    pos_src: tla.Pointer[tla.UInt16, tla.AddressSpace.ub],
    val_dst: tla.Pointer[tla.UInt16, tla.AddressSpace.ub],
    mem_dst: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    used: tla.Int32,
    added: tla.Int32,
    base_id: tla.Int32,
) -> None: ...


@tla.extern(
    source=r"""
#include "c_api/asc_simd.h"
#include <cstdint>

using namespace __cce_simd;

// Pure-SIMD TOPK = 2048 gather fused right after catlass_emit_gt_eq_i16 in the same SIMD block.
extern "C" __aicore__ __attribute__((always_inline)) void catlass_simd_drain_gather(
    uint64_t val_addr, uint64_t mem_addr, uint64_t pos_addr,
    uint64_t kept_k_addr, uint64_t kept_i_addr,
    int32_t seed_base, int32_t seeded, int32_t write_keys) {
    auto vals = reinterpret_cast<__ubuf__ uint16_t *>(val_addr);
    auto mem = reinterpret_cast<__ubuf__ int32_t *>(mem_addr);
    auto pos = reinterpret_cast<__ubuf__ uint16_t *>(pos_addr);
    auto kk = reinterpret_cast<__ubuf__ uint16_t *>(kept_k_addr);
    auto ki = reinterpret_cast<__ubuf__ int32_t *>(kept_i_addr);
    const auto mask16 = asc_create_mask_b16(PAT_ALL);
    const auto mask32 = asc_create_mask_b32(PAT_ALL);
    for (int32_t i = 0; i < 16; ++i) {
        vector_uint16_t p;
        asc_loadalign(p, pos + i * 128);
        if (write_keys != 0) {
            vector_uint16_t kv;
            asc_gather(kv, vals, p, mask16);
            asc_storealign(kk + i * 128, kv, mask16);
        }
        vector_uint32_t pe, po, p0, p1;
        asc_uint162uint32(pe, p, mask16, ASC_POSITION_EVEN);
        asc_uint162uint32(po, p, mask16, ASC_POSITION_ODD);
        asc_intlv(p0, p1, pe, po);
        vector_int32_t id0, id1;
        if (seeded != 0) {
            asc_gather(id0, mem, p0, mask32);
            asc_gather(id1, mem, p1, mask32);
        } else {
            asc_add_scalar(id0, reinterpret_cast<vector_int32_t&>(p0), seed_base, mask32);
            asc_add_scalar(id1, reinterpret_cast<vector_int32_t&>(p1), seed_base, mask32);
        }
        asc_storealign(ki + i * 128, id0, mask32);
        asc_storealign(ki + i * 128 + 64, id1, mask32);
    }
    asc_mem_bar(VST_VLD);
}
"""
)
def catlass_simd_drain_gather(
    values: tla.Pointer[tla.UInt16, tla.AddressSpace.ub],
    members: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    positions: tla.Pointer[tla.Int16, tla.AddressSpace.ub],
    kept_keys: tla.Pointer[tla.UInt16, tla.AddressSpace.ub],
    kept_ids: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    seed_base: tla.Int32,
    seeded: tla.Int32,
    write_keys: tla.Int32,
) -> None: ...


@tla.extern(
    source=r"""
#include "c_api/asc_simd.h"
#include <cstdint>

using namespace __cce_simd;

extern "C" __aicore__ __attribute__((always_inline)) void catlass_simd_short_row(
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
def catlass_simd_short_row(
    kept_ids: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    visible: tla.Int32,
) -> None: ...


@tla.extern(
    source=r"""
#include "c_api/asc_simd.h"
#include <cstdint>

using namespace __cce_simd;

extern "C" __aicore__ __attribute__((always_inline)) void catlass_simd_copy_short_ids(
    uint64_t kept_i_addr, int32_t begin, int32_t count, int32_t dma_width) {
    auto dst = reinterpret_cast<__ubuf__ int32_t *>(kept_i_addr);
    const auto mask32 = asc_create_mask_b32(PAT_ALL);
    vector_int32_t cnt_v, neg1, idx;
    asc_duplicate_scalar(cnt_v, count, mask32);
    asc_duplicate_scalar(neg1, static_cast<int32_t>(-1), mask32);
    asc_arange(idx, static_cast<int32_t>(0));
    int32_t vecs = (dma_width + 63) / 64;
    for (int32_t i = 0; i < vecs; ++i) {
        vector_bool m = asc_lt(idx, cnt_v, mask32);
        vector_int32_t val;
        asc_add_scalar(val, idx, begin, mask32);
        vector_int32_t out_v = asc_select(val, neg1, m);
        asc_storealign(dst + i * 64, out_v, mask32);
        asc_add_scalar(idx, idx, static_cast<int32_t>(64), mask32);
    }
    asc_mem_bar(VST_VLD);
}
"""
)
def catlass_simd_copy_short_ids(
    kept_ids: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    begin: tla.Int32,
    count: tla.Int32,
    dma_width: tla.Int32,
) -> None: ...


@tla.extern(
    source=r"""
#include <cstdint>

extern "C" __aicore__ __attribute__((always_inline)) void catlass_u16_nonzero(
    uint64_t buf_addr, uint64_t out_i16_addr) {
    auto p = reinterpret_cast<__ubuf__ uint16_t *>(buf_addr);
    auto out = reinterpret_cast<__ubuf__ int16_t *>(out_i16_addr);
    out[0] = p[0] != 0 ? static_cast<int16_t>(1) : static_cast<int16_t>(0);
}
"""
)
def catlass_u16_nonzero(
    buf: tla.Pointer[tla.UInt16, tla.AddressSpace.ub],
    out_i16: tla.Pointer[tla.Int16, tla.AddressSpace.ub],
) -> None: ...


# ---------------------------------------------------------------------------
# TLA JIT helpers (100% pure SIMD)
# ---------------------------------------------------------------------------


@tla.jit
def _decode_scores_inplace(history_key):
    with tla.vec.func(mode="simd"):
        mask = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.UInt16)
        sign = tla.full(0x8000, tla.UInt16)
        inverted = tla.full(0xFFFF, tla.UInt16)
        for group in tla.range(TOPK // (4 * _LANES)):
            c0 = group * 4
            v0 = tla.tile_view(history_key, tla.make_shape(_LANES), tla.make_coord(c0))
            v1 = tla.tile_view(history_key, tla.make_shape(_LANES), tla.make_coord(c0 + 1))
            v2 = tla.tile_view(history_key, tla.make_shape(_LANES), tla.make_coord(c0 + 2))
            v3 = tla.tile_view(history_key, tla.make_shape(_LANES), tla.make_coord(c0 + 3))
            k0 = v0.load()
            k1 = v1.load()
            k2 = v2.load()
            k3 = v3.load()
            f0 = tla.where(tla.cmp(k0, sign, "ge", mask=mask), sign, inverted)
            f1 = tla.where(tla.cmp(k1, sign, "ge", mask=mask), sign, inverted)
            f2 = tla.where(tla.cmp(k2, sign, "ge", mask=mask), sign, inverted)
            f3 = tla.where(tla.cmp(k3, sign, "ge", mask=mask), sign, inverted)
            v0.store(tla.bitwise_xor(k0, f0, mask=mask), mask=mask)
            v1.store(tla.bitwise_xor(k1, f1, mask=mask), mask=mask)
            v2.store(tla.bitwise_xor(k2, f2, mask=mask), mask=mask)
            v3.store(tla.bitwise_xor(k3, f3, mask=mask), mask=mask)
        tla.local_mem_bar(tla.params.MemType.VEC_ALL, tla.params.MemType.VEC_ALL)
    tla.pipe_barrier(tla.pipes.ALL)


@tla.jit
def _short_scores(keys, key_base, visible, history_key):
    if visible > 0:
        width = (visible + 15) // 16 * 16
        tla.copy(_flat(history_key.ptr, width), _flat(keys.ptr + key_base, width))
        tla.pipe_barrier(tla.pipes.ALL)
    with tla.vec.func(mode="simd"):
        mask16 = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.UInt16)
        sign = tla.full(0x8000, tla.UInt16)
        inverted = tla.full(0xFFFF, tla.UInt16)
        neginf = tla.full(0xFF80, tla.UInt16)
        vis16 = tla.full(visible.to(tla.Int16), tla.Int16)
        for chunk in tla.range(TOPK // _LANES):
            v = tla.tile_view(history_key, tla.make_shape(_LANES), tla.make_coord(chunk))
            k = v.load()
            flip = tla.where(tla.cmp(k, sign, "ge", mask=mask16), sign, inverted)
            dec = tla.bitwise_xor(k, flip, mask=mask16)
            pos16 = tla.arange(chunk * _LANES, order="increase", dtype=tla.Int16)
            valid16 = tla.cmp(pos16, vis16, "lt")
            v.store(tla.where(valid16, dec, neginf), mask=mask16)
        tla.local_mem_bar(tla.params.MemType.VEC_ALL, tla.params.MemType.VEC_ALL)
    tla.pipe_barrier(tla.pipes.ALL)


@tla.jit
def _finish_scores(keys, row, cap, visible, kept_keys):
    # Only final results are decoded. Partial merges always compare sortable uint16 keys.
    if visible <= TOPK:
        _short_scores(keys, row.to(tla.Int64) * cap.to(tla.Int64), visible, kept_keys)
    else:
        _decode_scores_inplace(kept_keys)


@tla.jit
def _short_row_simd(kept_ids, visible):
    with tla.vec.func(mode="simd"):
        catlass_simd_short_row(kept_ids.ptr, visible)


@tla.jit
def _copy_short_piece_simd(keys, key_base, begin, count, dma_width, kept_keys, kept_ids):
    tla.copy(_flat(kept_keys.ptr, dma_width), _flat(keys.ptr + key_base, dma_width))
    with tla.vec.func(mode="simd"):
        catlass_simd_copy_short_ids(kept_ids.ptr, begin, count, dma_width)
    tla.pipe_barrier(tla.pipes.ALL)


@tla.jit
def _scan1x(ingress, positions, pivot, count):
    with tla.vec.func(mode="simd"):
        catlass_scan1x_gt_u16(ingress.ptr, positions.ptr, pivot.ptr, count)
    tla.pipe_barrier(tla.pipes.ALL)
    return (tla.arch.get_ar() // tla.Int64(2)).to(tla.Int32)


@tla.jit
def _drain(
    values,
    members,
    positions,
    cdf,
    pivot,
    kept_keys,
    kept_ids,
    count,
    seed_base,
    seeded,
    WRITE_KEYS: tla.Constexpr[bool] = True,
    BARRIER: tla.Constexpr[bool] = True,
):
    # Single fused SIMD block: radix cutoff + emit + TOPK gather (no intermediate pipe_barrier!)
    with tla.vec.func(mode="simd"):
        _radix_cutoff_simd(values, cdf, positions, count, pivot, TOPK, True)
        catlass_simd_drain_gather(
            values.ptr,
            members.ptr,
            positions.ptr,
            kept_keys.ptr,
            kept_ids.ptr,
            seed_base,
            tla.Int32(1) if seeded else tla.Int32(0),
            tla.Int32(1) if WRITE_KEYS else tla.Int32(0),
        )
    if tla.const_expr(BARRIER):
        tla.pipe_barrier(tla.pipes.ALL)


@tla.jit
def _stream(
    keys,
    base,
    logical,
    length,
    ingress,
    offsets,
    values,
    members,
    positions,
    cdf,
    pivot,
    kept_keys,
    kept_ids,
    TILE: tla.Constexpr[int],
    LIMIT: tla.Constexpr[int],
):
    seed = length
    if seed > LIMIT:
        seed = tla.Int32(LIMIT)
    width = (seed + 15) // 16 * 16
    tla.copy(_flat(values.ptr, width), _flat(keys.ptr + base, width))
    tla.pipe_barrier(tla.pipes.ALL)
    _drain(values, members, positions, cdf, pivot, kept_keys, kept_ids, seed, logical, False, True, True)
    if seed < length:
        _retain(values, members, kept_keys, kept_ids)
        occupied = tla.Int32(TOPK)
        for begin in tla.range(seed, length, TILE):
            count = length - begin
            if count > TILE:
                count = tla.Int32(TILE)
            dma = (count + 15) // 16 * 16
            tla.copy(_flat(ingress.ptr, dma), _flat(keys.ptr + base + begin.to(tla.Int64), dma))
            tla.pipe_barrier(tla.pipes.ALL)
            added = _scan1x(ingress, offsets, pivot, count)
            pad_added = (added + tla.Int32(127)) // tla.Int32(128) * tla.Int32(128)
            catlass_u16_nonzero(pivot.ptr, cdf.ptr)
            piv_nz = cdf[0].to(tla.Int32)
            occ_mod = occupied % tla.Int32(128)
            use_fast = tla.Int32(0)
            if piv_nz != 0:
                if occ_mod == 0:
                    use_fast = tla.Int32(1)
            need = added
            if use_fast != 0:
                need = pad_added
            if occupied + need > LIMIT:
                _drain(values, members, positions, cdf, pivot, kept_keys, kept_ids, occupied, logical, True, True, True)
                _retain(values, members, kept_keys, kept_ids)
                occupied = tla.Int32(TOPK)
                catlass_u16_nonzero(pivot.ptr, cdf.ptr)
                use_fast = cdf[0].to(tla.Int32)
            if added > 0:
                if use_fast != 0:
                    with tla.vec.func(mode="simd"):
                        catlass_gather_chunk_aligned_u16(
                            ingress.ptr,
                            offsets.ptr,
                            values.ptr + occupied.to(tla.Int64),
                            members.ptr + occupied.to(tla.Int64),
                            added,
                            logical + begin,
                        )
                    tla.pipe_barrier(tla.pipes.ALL)
                    occupied = occupied + pad_added
                else:
                    catlass_gather_chunk_contig(
                        ingress.ptr,
                        offsets.ptr,
                        values.ptr,
                        members.ptr,
                        occupied,
                        added,
                        logical + begin,
                    )
                    tla.pipe_barrier(tla.pipes.ALL)
                    occupied = occupied + added
        if occupied > TOPK:
            _drain(values, members, positions, cdf, pivot, kept_keys, kept_ids, occupied, logical, True, True, True)


@tla.jit
def _prefetch_sample_and_in0(
    keys, base, length, sample_buf, ingress, m2v_s, m2v0, HALF: tla.Constexpr[int], SAMPLE: tla.Constexpr[int]
):
    # Reuse the first SAMPLE keys for selection. The exact fallback covers
    # nonrepresentative prefixes, ties and candidate overflow.
    tla.copy(_flat(ingress.ptr, SAMPLE), _flat(keys.ptr + base, SAMPLE))
    tla.set_flag(m2v_s)
    c0 = length
    if c0 > HALF:
        c0 = tla.Int32(HALF)
    w0 = (c0 + 15) // 16 * 16
    tla.copy(_flat(ingress.ptr + SAMPLE, w0 - SAMPLE), _flat(keys.ptr + base + SAMPLE, w0 - SAMPLE))
    tla.set_flag(m2v0)


@tla.jit
def _scan_range_db_prefetched(
    keys,
    base,
    logical,
    length,
    ingress,
    cand,
    positions,
    values,
    members,
    pivot,
    m2v0,
    TILE: tla.Constexpr[int],
    LIMIT: tla.Constexpr[int],
    TAG: tla.Constexpr[str] = "a",
):
    """Double-buffered SIMD 4-way vmax scan; always writes 128-aligned zero-padded chunks into (values, members)."""
    HALF = TILE // 2
    in0 = _flat(ingress.ptr, HALF)
    in1 = _flat(ingress.ptr + HALF, HALF)
    vs = tla.flag(f"{TAG}_vs", tla.pipes.VECTOR, tla.pipes.SCALAR, id=0)
    v2m0 = tla.flag(f"{TAG}_v2m0", tla.pipes.VECTOR, tla.pipes.MTE2, id=0)
    used_real = tla.Int32(0)
    used_pad = tla.Int32(0)
    overflow = tla.Int32(0)
    if length <= HALF:
        tla.wait_flag(m2v0)
        with tla.vec.func(mode="simd"):
            catlass_scan4x_gt_u16(in0.ptr, cand.ptr, pivot.ptr, length)
        tla.set_flag(vs)
        tla.wait_flag(vs)
        n_cand = (tla.arch.get_ar() // tla.Int64(2)).to(tla.Int32)
        if n_cand * tla.Int32(4) + tla.Int32(512) <= LIMIT:
            with tla.vec.func(mode="simd"):
                catlass_refine4x_pos_u16(in0.ptr, cand.ptr, pivot.ptr, positions.ptr, n_cand, length)
            tla.set_flag(vs)
            tla.wait_flag(vs)
            added = (tla.arch.get_ar() // tla.Int64(2)).to(tla.Int32)
            pad_added = (added + tla.Int32(127)) // tla.Int32(128) * tla.Int32(128)
            if added > 0 and pad_added <= LIMIT:
                with tla.vec.func(mode="simd"):
                    catlass_gather_chunk_aligned(in0.ptr, positions.ptr, values.ptr, members.ptr, added, logical)
                used_real = added
                used_pad = pad_added
            elif added > 0:
                overflow = tla.Int32(1)
        else:
            overflow = tla.Int32(1)
        # Ensure VECTOR finishes reading sample_buf & in0 before any next-row MTE2 prefetch!
        tla.set_flag(v2m0)
        tla.wait_flag(v2m0)
    else:
        m2v1 = tla.flag(f"{TAG}_m2v1", tla.pipes.MTE2, tla.pipes.VECTOR, id=1)
        v2m1 = tla.flag(f"{TAG}_v2m1", tla.pipes.VECTOR, tla.pipes.MTE2, id=1)
        tla.set_flag(v2m1)
        steps = (length + HALF - 1) // HALF
        for step in tla.range(steps):
            begin = step * HALF
            nxt_begin = begin + HALF
            cur = step % 2
            if nxt_begin < length:
                nc = length - nxt_begin
                if nc > HALF:
                    nc = tla.Int32(HALF)
                nw = (nc + 15) // 16 * 16
                if cur == 0:
                    tla.wait_flag(v2m1)
                    tla.copy(_flat(ingress.ptr + HALF, nw), _flat(keys.ptr + base + nxt_begin.to(tla.Int64), nw))
                    tla.set_flag(m2v1)
                else:
                    tla.wait_flag(v2m0)
                    tla.copy(_flat(ingress.ptr, nw), _flat(keys.ptr + base + nxt_begin.to(tla.Int64), nw))
                    tla.set_flag(m2v0)
            count = length - begin
            if count > HALF:
                count = tla.Int32(HALF)
            if cur == 0:
                tla.wait_flag(m2v0)
            else:
                tla.wait_flag(m2v1)
            if overflow == 0:
                chunk_ptr = in0.ptr if cur == 0 else in1.ptr
                with tla.vec.func(mode="simd"):
                    catlass_scan4x_gt_u16(chunk_ptr, cand.ptr, pivot.ptr, count)
                tla.set_flag(vs)
                tla.wait_flag(vs)
                n_cand = (tla.arch.get_ar() // tla.Int64(2)).to(tla.Int32)
                if n_cand * tla.Int32(4) + tla.Int32(512) <= LIMIT and used_real + n_cand <= LIMIT:
                    with tla.vec.func(mode="simd"):
                        catlass_refine4x_pos_u16(chunk_ptr, cand.ptr, pivot.ptr, positions.ptr, n_cand, count)
                    tla.set_flag(vs)
                    tla.wait_flag(vs)
                    added = (tla.arch.get_ar() // tla.Int64(2)).to(tla.Int32)
                    if added > 0:
                        pad_added = (added + tla.Int32(127)) // tla.Int32(128) * tla.Int32(128)
                        if used_pad + pad_added <= LIMIT:
                            with tla.vec.func(mode="simd"):
                                catlass_gather_chunk_aligned(
                                    chunk_ptr,
                                    positions.ptr,
                                    values.ptr + used_pad.to(tla.Int64),
                                    members.ptr + used_pad.to(tla.Int64),
                                    added,
                                    logical + begin,
                                )
                            used_pad = used_pad + pad_added
                            used_real = used_real + added
                        else:
                            overflow = tla.Int32(1)
                else:
                    overflow = tla.Int32(1)
            if cur == 0:
                tla.set_flag(v2m0)
            else:
                tla.set_flag(v2m1)
        tla.wait_flag(v2m0)
        tla.wait_flag(v2m1)
    if overflow != 0:
        used_real = tla.Int32(LIMIT + 1)
        used_pad = tla.Int32(LIMIT + 1)
    return used_real, used_pad


@tla.jit
def _sampled_pipelined(
    keys,
    qend,
    klen,
    row,
    base,
    logical,
    length,
    loop_end,
    B,
    CAP,
    global_end,
    period,
    rank_offset,
    interleave,
    sample_buf,
    ingress,
    cand,
    values,
    members,
    positions,
    cdf,
    pivot,
    kept_keys,
    kept_ids,
    m3v,
    m2v_s,
    m2v0,
    prefetched,
    TILE: tla.Constexpr[int],
    LIMIT: tla.Constexpr[int],
    EXPECTED: tla.Constexpr[int],
    SAMPLE: tla.Constexpr[int],
):
    HALF = TILE // 2
    sample = tla.Int32(SAMPLE)
    if prefetched == 0:
        _prefetch_sample_and_in0(keys, base, length, sample_buf, ingress, m2v_s, m2v0, HALF, SAMPLE)

    tla.wait_flag(m2v_s)
    tail_rank = (sample * EXPECTED) // length
    if tail_rank < 1:
        tail_rank = tla.Int32(1)
    in0_sample = _flat(ingress.ptr, SAMPLE)
    _radix_cutoff(in0_sample, cdf, positions, sample, pivot, tail_rank, False)

    used_real, used_pad = _scan_range_db_prefetched(
        keys,
        base,
        logical,
        length,
        ingress,
        cand,
        positions,
        values,
        members,
        pivot,
        m2v0,
        TILE,
        LIMIT,
        "s",
    )
    next_prefetched = tla.Int32(0)
    if used_real >= TOPK and used_real <= LIMIT:
        # sample_buf & ingress are 100% free from VECTOR now; overlap next row's sample+in0 MTE2 with _drain!
        nxt_row = row + tla.arch.block_num()
        if nxt_row < loop_end:
            nxt_vis = _row_visible(qend, klen, nxt_row, B, CAP, global_end, period, rank_offset, interleave)
            if nxt_vis > LIMIT:
                nxt_base = nxt_row.to(tla.Int64) * CAP.to(tla.Int64)
                _prefetch_sample_and_in0(keys, nxt_base, nxt_vis, sample_buf, ingress, m2v_s, m2v0, HALF, SAMPLE)
                next_prefetched = tla.Int32(1)
        tla.wait_flag(m3v)
        if tla.const_expr(global_end is not None):
            _drain(values, members, positions, cdf, pivot, kept_keys, kept_ids, used_pad, logical, True, True, True)
        else:
            _drain(values, members, positions, cdf, pivot, kept_keys, kept_ids, used_pad, logical, True, False, False)
    else:
        tla.wait_flag(m3v)
        tla.pipe_barrier(tla.pipes.ALL)
        _stream(
            keys,
            base,
            logical,
            length,
            ingress,
            cand,
            values,
            members,
            positions,
            cdf,
            pivot,
            kept_keys,
            kept_ids,
            min(TILE, LIMIT - TOPK),
            LIMIT,
        )
    return next_prefetched


@tla.jit
def _global_sample(
    keys,
    base,
    logical,
    length,
    row_base,
    visible,
    sample_buf,
    ingress,
    cand,
    values,
    members,
    positions,
    cdf,
    pivot,
    kept_keys,
    kept_ids,
    TILE: tla.Constexpr[int],
    LIMIT: tla.Constexpr[int],
    EXPECTED: tla.Constexpr[int],
    SAMPLE: tla.Constexpr[int],
    pk,
    pi,
    count_gm,
    count_ub,
    task,
    DIRECT: tla.Constexpr[bool],
    keep_local=0,
):
    HALF = TILE // 2
    m2v_s = tla.flag("g_m2v_s", tla.pipes.MTE2, tla.pipes.VECTOR, id=2)
    m2v0 = tla.flag("g_m2v0", tla.pipes.MTE2, tla.pipes.VECTOR, id=0)
    for sample_id in (0, 1, 2, 3):
        start = (visible // 64) * 16 * sample_id
        tla.copy(
            _flat(sample_buf.ptr + sample_id * (SAMPLE // 4), SAMPLE // 4),
            _flat(keys.ptr + row_base + start.to(tla.Int64), SAMPLE // 4),
        )
    tla.set_flag(m2v_s)

    c0 = length
    if c0 > HALF:
        c0 = tla.Int32(HALF)
    w0 = (c0 + 15) // 16 * 16
    tla.copy(_flat(ingress.ptr, w0), _flat(keys.ptr + base, w0))
    tla.set_flag(m2v0)

    tla.wait_flag(m2v_s)
    rank = SAMPLE * EXPECTED // visible
    if rank < 1:
        rank = tla.Int32(1)
    _radix_cutoff(sample_buf, cdf, positions, tla.Int32(SAMPLE), pivot, rank, False)
    used_real, used_pad = _scan_range_db_prefetched(
        keys,
        base,
        logical,
        length,
        ingress,
        cand,
        positions,
        values,
        members,
        pivot,
        m2v0,
        TILE,
        LIMIT,
        "g",
    )
    returned = used_real
    if used_real > LIMIT:
        tla.pipe_barrier(tla.pipes.ALL)
        _stream(
            keys,
            base,
            logical,
            length,
            ingress,
            cand,
            values,
            members,
            positions,
            cdf,
            pivot,
            kept_keys,
            kept_ids,
            min(TILE, LIMIT - TOPK),
            LIMIT,
        )
        returned = tla.Int32(TOPK)
    elif used_real > TOPK:
        _drain(values, members, positions, cdf, pivot, kept_keys, kept_ids, used_pad, logical, True, True, True)
        returned = tla.Int32(TOPK)
    elif used_real > 0:
        # Pure-SIMD compaction of 128-padded chunks -> contiguous kept_keys / kept_ids with zeroed tail!
        with tla.vec.func(mode="simd"):
            catlass_compact_nonzero(
                values.ptr,
                members.ptr,
                positions.ptr,
                kept_keys.ptr,
                kept_ids.ptr,
                used_pad,
                used_real,
            )
        tla.pipe_barrier(tla.pipes.ALL)
    if tla.const_expr(DIRECT):
        dma_out = (returned + 15) // 16 * 16
        if keep_local != 0:
            if returned > 0:
                tla.copy(_flat(values.ptr, dma_out), _flat(kept_keys.ptr, dma_out))
                tla.copy(_flat(members.ptr, dma_out), _flat(kept_ids.ptr, dma_out))
                tla.pipe_barrier(tla.pipes.ALL)
        else:
            part_base = task.to(tla.Int64) * tla.Int64(TOPK)
            if returned > 0:
                tla.copy(_flat(pk.ptr + part_base, dma_out), _flat(kept_keys.ptr, dma_out))
                tla.copy(_flat(pi.ptr + part_base, dma_out), _flat(kept_ids.ptr, dma_out))
            with tla.vec.func(mode="simd"):
                valid_out, _ = tla.update_mask(8, tla.Int32)
                count_ub.store(tla.full(returned, tla.Int32), mask=valid_out)
                tla.local_mem_bar(tla.params.MemType.VEC_ALL, tla.params.MemType.VEC_ALL)
            tla.pipe_barrier(tla.pipes.ALL)
            tla.copy(_flat(count_gm.ptr + task.to(tla.Int64) * tla.Int64(32), 8), count_ub)
            tla.pipe_barrier(tla.pipes.ALL)
    return returned


@tla.jit
def _merge_inline(
    keys,
    qend,
    klen,
    out,
    partial_keys,
    partial_ids,
    counts,
    ingress,
    cand,
    values,
    members,
    pos,
    cdf,
    pivot,
    kept_keys,
    kept_ids,
    lens,
    B,
    T,
    CAP,
    SPLITS: tla.Constexpr[int],
    TILE: tla.Constexpr[int],
    LIMIT: tla.Constexpr[int],
    global_end,
    period,
    rank_offset,
    interleave,
    scores,
    p0_real=0,
    HAS_P0: tla.Constexpr[bool] = False,
):
    for row in tla.range(tla.arch.block_idx(), T, tla.arch.block_num()):
        visible = _row_visible(qend, klen, row, B, CAP, global_end, period, rank_offset, interleave)
        if visible <= TOPK:
            _short_row_simd(kept_ids, visible)
            tla.pipe_barrier(tla.pipes.ALL)
        elif visible <= 32768:
            short_base = row.to(tla.Int64) * CAP.to(tla.Int64)
            _stream(
                keys,
                short_base,
                tla.Int32(0),
                visible,
                ingress,
                cand,
                values,
                members,
                pos,
                cdf,
                pivot,
                kept_keys,
                kept_ids,
                min(TILE, LIMIT - TOPK),
                LIMIT,
            )
        else:
            task = row.to(tla.Int64) * tla.Int64(SPLITS)
            tla.copy(lens, _flat(counts.ptr + task * tla.Int64(32), SPLITS * 32))
            tla.pipe_barrier(tla.pipes.ALL)
            length = (p0_real + 15) // 16 * 16 if (HAS_P0 and p0_real > 0) else tla.Int32(0)
            real = p0_real if HAS_P0 else tla.Int32(0)
            for part in tla.range(1 if HAS_P0 else 0, SPLITS, 1):
                n = lens[part * 32]
                if n > 0:
                    dma = (n + 15) // 16 * 16
                    if tla.const_expr(SPLITS * TOPK > LIMIT):
                        if length + dma > LIMIT:
                            tla.pipe_barrier(tla.pipes.ALL)
                            _drain(
                                values,
                                members,
                                pos,
                                cdf,
                                pivot,
                                kept_keys,
                                kept_ids,
                                length,
                                tla.Int32(0),
                                True,
                                True,
                                True,
                            )
                            _retain(values, members, kept_keys, kept_ids)
                            length = tla.Int32(TOPK)
                    off = (task + part.to(tla.Int64)) * tla.Int64(TOPK)
                    tla.copy(_flat(values.ptr + length, dma), _flat(partial_keys.ptr + off, dma))
                    tla.copy(_flat(members.ptr + length, dma), _flat(partial_ids.ptr + off, dma))
                    length = length + dma
                    real = real + n
            tla.pipe_barrier(tla.pipes.ALL)
            if real >= TOPK:
                _drain(
                    values,
                    members,
                    pos,
                    cdf,
                    pivot,
                    kept_keys,
                    kept_ids,
                    length,
                    tla.Int32(0),
                    True,
                    scores is not None,
                    True,
                )
            else:
                base = row.to(tla.Int64) * CAP.to(tla.Int64)
                _stream(
                    keys,
                    base,
                    tla.Int32(0),
                    visible,
                    ingress,
                    cand,
                    values,
                    members,
                    pos,
                    cdf,
                    pivot,
                    kept_keys,
                    kept_ids,
                    min(TILE, LIMIT - TOPK),
                    LIMIT,
                )
        if tla.const_expr(scores is not None):
            _finish_scores(keys, row, CAP, visible, kept_keys)
            tla.copy(_flat(scores.ptr + row.to(tla.Int64) * tla.Int64(TOPK), TOPK), kept_keys)
        tla.copy(_flat(out.ptr + row.to(tla.Int64) * tla.Int64(TOPK), TOPK), kept_ids)
        tla.pipe_barrier(tla.pipes.ALL)


@tla.jit
def _tail_wave_split2(
    keys,
    qend,
    klen,
    out,
    pk,
    pi,
    counts,
    count_ub,
    sample_buf,
    ingress,
    cand,
    values,
    members,
    pos,
    cdf,
    pivot,
    kept_keys,
    kept_ids,
    lens,
    B,
    T,
    CAP,
    TILE: tla.Constexpr[int],
    LIMIT: tla.Constexpr[int],
    EXPECTED: tla.Constexpr[int],
    SAMPLE: tla.Constexpr[int],
):
    """2-way split for tail rows 64..T-1 (T <= 96) using all 64 AIVs in wave 2."""
    bid = tla.arch.block_idx()
    tail = T - tla.Int32(64)
    p0_real = tla.Int32(0)
    if bid < tail * tla.Int32(2):
        t_row = bid % tail
        part = bid // tail
        row = tla.Int32(64) + t_row
        slot_id = t_row * tla.Int32(2) + part
        vis = _row_visible(qend, klen, row, B, CAP)
        if vis > 32768:
            span = (vis + 31) // 32 * 16
            log = part * span
            cnt = _piece_count(vis, span, part, 2)
            rb = row.to(tla.Int64) * CAP.to(tla.Int64)
            sel = _global_sample(
                keys,
                rb + log.to(tla.Int64),
                log,
                cnt,
                rb,
                vis,
                sample_buf,
                ingress,
                cand,
                values,
                members,
                pos,
                cdf,
                pivot,
                kept_keys,
                kept_ids,
                TILE,
                LIMIT,
                EXPECTED,
                SAMPLE,
                pk,
                pi,
                counts,
                count_ub,
                slot_id,
                True,
                (part == 0).to(tla.Int32),
            )
            if part == 0:
                p0_real = sel
    tla.sync_all_aiv()
    if bid < tail:
        m_row = tla.Int32(64) + bid
        m_vis = _row_visible(qend, klen, m_row, B, CAP)
        if m_vis <= TOPK:
            _short_row_simd(kept_ids, m_vis)
            tla.pipe_barrier(tla.pipes.ALL)
        elif m_vis <= 32768:
            _stream(
                keys,
                m_row.to(tla.Int64) * CAP.to(tla.Int64),
                tla.Int32(0),
                m_vis,
                ingress,
                cand,
                values,
                members,
                pos,
                cdf,
                pivot,
                kept_keys,
                kept_ids,
                min(TILE, LIMIT - TOPK),
                LIMIT,
            )
        else:
            task = bid.to(tla.Int64) * tla.Int64(2)
            tla.copy(lens, _flat(counts.ptr + task * tla.Int64(32), 64))
            tla.pipe_barrier(tla.pipes.ALL)
            length = (p0_real + 15) // 16 * 16 if p0_real > 0 else tla.Int32(0)
            real = p0_real
            n = lens[32]
            if n > 0:
                dma = (n + 15) // 16 * 16
                off = (task + tla.Int64(1)) * tla.Int64(TOPK)
                tla.copy(_flat(values.ptr + length, dma), _flat(pk.ptr + off, dma))
                tla.copy(_flat(members.ptr + length, dma), _flat(pi.ptr + off, dma))
                length = length + dma
                real = real + n
            tla.pipe_barrier(tla.pipes.ALL)
            if real >= TOPK:
                _drain(values, members, pos, cdf, pivot, kept_keys, kept_ids, length, tla.Int32(0), True, False, True)
            else:
                _stream(
                    keys,
                    m_row.to(tla.Int64) * CAP.to(tla.Int64),
                    tla.Int32(0),
                    m_vis,
                    ingress,
                    cand,
                    values,
                    members,
                    pos,
                    cdf,
                    pivot,
                    kept_keys,
                    kept_ids,
                    min(TILE, LIMIT - TOPK),
                    LIMIT,
                )
        tla.copy(_flat(out.ptr + m_row.to(tla.Int64) * tla.Int64(TOPK), TOPK), kept_ids)
        tla.pipe_barrier(tla.pipes.ALL)


@tla.jit
def _stream_topk(
    keys: tla.Tensor,
    qend: tla.Tensor,
    klen: tla.Tensor,
    out: tla.Tensor,
    partial_keys: tla.Tensor,
    partial_ids: tla.Tensor,
    counts: tla.Tensor,
    global_end,
    scores,
    period,
    rank_offset,
    interleave,
    B: tla.Int32,
    T: tla.Int32,
    CAP: tla.Int32,
    SPLITS: tla.Constexpr[int],
    TILE: tla.Constexpr[int],
    LIMIT: tla.Constexpr[int],
    EXPECTED: tla.Constexpr[int],
    SAMPLE: tla.Constexpr[int] = 4096,
    HAS_P0: tla.Constexpr[bool] = False,
    USE_TAIL: tla.Constexpr[bool] = False,
):
    assert TOPK < LIMIT < 32768 and 0 < TILE <= 65536
    FALLBACK_TILE = min(TILE, LIMIT - TOPK)
    CAND_N = max(TILE // 8, FALLBACK_TILE)
    # Short rows in split plans are handled once by the merge worker.
    PARTIAL_THRESHOLD = 32768 if SPLITS > 1 else TOPK
    assert TILE % 256 == 0 and LIMIT % 256 == 0
    if tla.const_expr(USE_TAIL):
        assert LIMIT >= 2 * TOPK and scores is None
    ingress = _flat(tla.allocate(TILE, tla.UInt16, tla.AddressSpace.ub, 256), TILE)
    sample_buf = _flat(tla.allocate(SAMPLE, tla.UInt16, tla.AddressSpace.ub, 256), SAMPLE)
    cand = _flat(tla.allocate(CAND_N, tla.UInt16, tla.AddressSpace.ub, 256), CAND_N)
    values = _flat(tla.allocate(LIMIT, tla.UInt16, tla.AddressSpace.ub, 256), LIMIT)
    members = _flat(tla.allocate(LIMIT, tla.Int32, tla.AddressSpace.ub, 256), LIMIT)
    pos = _flat(tla.allocate(LIMIT, tla.Int16, tla.AddressSpace.ub, 256), LIMIT)
    cdf = _flat(tla.allocate(256, tla.Int16, tla.AddressSpace.ub, 256), 256)
    pivot = _flat(tla.allocate(_LANES, tla.UInt16, tla.AddressSpace.ub, 256), _LANES)
    kept_keys = _flat(tla.allocate(TOPK, tla.UInt16, tla.AddressSpace.ub, 256), TOPK)
    kept_ids = _flat(tla.allocate(TOPK, tla.Int32, tla.AddressSpace.ub, 256), TOPK)
    LENS_N = max(SPLITS, 2 if USE_TAIL else 1) * 32
    lens = _flat(tla.allocate(LENS_N, tla.Int32, tla.AddressSpace.ub, 256), LENS_N)
    count_ub = _flat(tla.allocate(8, tla.Int32, tla.AddressSpace.ub, 256), 8)
    with tla.vector():
        p0_real = tla.Int32(0)
        prefetched = tla.Int32(0)
        m3v = tla.flag("out_m3v", tla.pipes.MTE3, tla.pipes.VECTOR, id=0)
        vm3 = tla.flag("out_vm3", tla.pipes.VECTOR, tla.pipes.MTE3, id=0)
        m2v_s = tla.flag("s_m2v_s", tla.pipes.MTE2, tla.pipes.VECTOR, id=2)
        m2v0 = tla.flag("s_m2v0", tla.pipes.MTE2, tla.pipes.VECTOR, id=0)
        if tla.const_expr(SPLITS == 1):
            tla.set_flag(m3v)
        loop_end = tla.Int32(64) if USE_TAIL else T * SPLITS
        for task in tla.range(tla.arch.block_idx(), loop_end, tla.arch.block_num()):
            row = task % T if HAS_P0 else task // SPLITS
            part = task // T if HAS_P0 else task % SPLITS
            slot_id = row * SPLITS + part
            visible = _row_visible(qend, klen, row, B, CAP, global_end, period, rank_offset, interleave)
            if visible <= PARTIAL_THRESHOLD:
                if tla.const_expr(SPLITS == 1):
                    tla.wait_flag(m3v)
                    _short_row_simd(kept_ids, visible)
            else:
                logical = tla.Int32(0)
                count = visible
                if tla.const_expr(SPLITS > 1):
                    span = (visible + 16 * SPLITS - 1) // (16 * SPLITS) * 16
                    logical = part * span
                    count = _piece_count(visible, span, part, SPLITS)
                base = row.to(tla.Int64) * CAP.to(tla.Int64) + logical.to(tla.Int64)
                selected = count
                if count > TOPK:
                    selected = tla.Int32(TOPK)
                    if tla.const_expr(SPLITS > 1):
                        if visible > 32768:
                            selected = _global_sample(
                                keys,
                                base,
                                logical,
                                count,
                                row.to(tla.Int64) * CAP.to(tla.Int64),
                                visible,
                                sample_buf,
                                ingress,
                                cand,
                                values,
                                members,
                                pos,
                                cdf,
                                pivot,
                                kept_keys,
                                kept_ids,
                                TILE,
                                LIMIT,
                                EXPECTED,
                                SAMPLE,
                                partial_keys,
                                partial_ids,
                                counts,
                                count_ub,
                                slot_id,
                                True,
                                (part == 0).to(tla.Int32) if HAS_P0 else tla.Int32(0),
                            )
                            if tla.const_expr(HAS_P0):
                                if part == 0:
                                    p0_real = selected
                        else:
                            _stream(
                                keys,
                                base,
                                logical,
                                count,
                                ingress,
                                cand,
                                values,
                                members,
                                pos,
                                cdf,
                                pivot,
                                kept_keys,
                                kept_ids,
                                FALLBACK_TILE,
                                LIMIT,
                            )
                    else:
                        if count > LIMIT:
                            prefetched = _sampled_pipelined(
                                keys,
                                qend,
                                klen,
                                row,
                                base,
                                logical,
                                count,
                                loop_end,
                                B,
                                CAP,
                                global_end,
                                period,
                                rank_offset,
                                interleave,
                                sample_buf,
                                ingress,
                                cand,
                                values,
                                members,
                                pos,
                                cdf,
                                pivot,
                                kept_keys,
                                kept_ids,
                                m3v,
                                m2v_s,
                                m2v0,
                                prefetched,
                                TILE,
                                LIMIT,
                                EXPECTED,
                                SAMPLE,
                            )
                        else:
                            if tla.const_expr(SPLITS == 1):
                                tla.wait_flag(m3v)
                                tla.pipe_barrier(tla.pipes.ALL)
                            _stream(
                                keys,
                                base,
                                logical,
                                count,
                                ingress,
                                cand,
                                values,
                                members,
                                pos,
                                cdf,
                                pivot,
                                kept_keys,
                                kept_ids,
                                FALLBACK_TILE,
                                LIMIT,
                            )
                else:
                    if tla.const_expr(SPLITS > 1):
                        short_dma = (count + 15) // 16 * 16
                        _copy_short_piece_simd(keys, base, logical, count, short_dma, kept_keys, kept_ids)
            if tla.const_expr(SPLITS == 1):
                if tla.const_expr(scores is not None):
                    _finish_scores(keys, row, CAP, visible, kept_keys)
                tla.set_flag(vm3)
                tla.wait_flag(vm3)
                tla.copy(_flat(out.ptr + row.to(tla.Int64) * tla.Int64(TOPK), TOPK), kept_ids)
                if tla.const_expr(scores is not None):
                    tla.copy(_flat(scores.ptr + row.to(tla.Int64) * tla.Int64(TOPK), TOPK), kept_keys)
                tla.set_flag(m3v)
        if tla.const_expr(SPLITS == 1):
            tla.wait_flag(m3v)
            tla.pipe_barrier(tla.pipes.ALL)
        if tla.const_expr(SPLITS > 1):
            tla.sync_all_aiv()
            _merge_inline(
                keys,
                qend,
                klen,
                out,
                partial_keys,
                partial_ids,
                counts,
                ingress,
                cand,
                values,
                members,
                pos,
                cdf,
                pivot,
                kept_keys,
                kept_ids,
                lens,
                B,
                T,
                CAP,
                SPLITS,
                TILE,
                LIMIT,
                global_end,
                period,
                rank_offset,
                interleave,
                scores,
                p0_real,
                HAS_P0,
            )
        if tla.const_expr(USE_TAIL):
            _tail_wave_split2(
                keys,
                qend,
                klen,
                out,
                partial_keys,
                partial_ids,
                counts,
                count_ub,
                sample_buf,
                ingress,
                cand,
                values,
                members,
                pos,
                cdf,
                pivot,
                kept_keys,
                kept_ids,
                lens,
                B,
                T,
                CAP,
                TILE,
                LIMIT,
                EXPECTED,
                SAMPLE,
            )


@tla.kernel
def qli_v4_stream(
    keys: tla.Tensor,
    qend: tla.Tensor,
    klen: tla.Tensor,
    out: tla.Tensor,
    partial_keys: tla.Tensor,
    partial_ids: tla.Tensor,
    counts: tla.Tensor,
    B: tla.Int32,
    T: tla.Int32,
    CAP: tla.Int32,
    SPLITS: tla.Constexpr[int],
    TILE: tla.Constexpr[int],
    LIMIT: tla.Constexpr[int],
    EXPECTED: tla.Constexpr[int],
    SAMPLE: tla.Constexpr[int] = 4096,
    HAS_P0: tla.Constexpr[bool] = False,
    USE_TAIL: tla.Constexpr[bool] = False,
):
    _stream_topk(
        keys,
        qend,
        klen,
        out,
        partial_keys,
        partial_ids,
        counts,
        None,
        None,
        0,
        0,
        1,
        B,
        T,
        CAP,
        SPLITS,
        TILE,
        LIMIT,
        EXPECTED,
        SAMPLE,
        HAS_P0,
        USE_TAIL,
    )


@tla.kernel
def qli_dcp_topk(
    keys: tla.Tensor,
    qend: tla.Tensor,
    klen: tla.Tensor,
    global_end: tla.Tensor,
    indices: tla.Tensor,
    scores: tla.Tensor,
    partial_keys: tla.Tensor,
    partial_ids: tla.Tensor,
    counts: tla.Tensor,
    B: tla.Int32,
    T: tla.Int32,
    CAP: tla.Int32,
    PERIOD: tla.Int32,
    RANK_OFFSET: tla.Int32,
    INTERLEAVE: tla.Int32,
    SPLITS: tla.Constexpr[int] = 1,
    TILE_CFG: tla.Constexpr[int] = 44032,
    LIMIT_CFG: tla.Constexpr[int] = 10752,
    SAMPLE_CFG: tla.Constexpr[int] = 4096,
):
    # The DCP plan ensures T * SPLITS <= vector_cores for split rows.
    _stream_topk(
        keys,
        qend,
        klen,
        indices,
        partial_keys,
        partial_ids,
        counts,
        global_end,
        scores,
        PERIOD,
        RANK_OFFSET,
        INTERLEAVE,
        B,
        T,
        CAP,
        SPLITS,
        TILE_CFG,
        LIMIT_CFG,
        3456,
        SAMPLE_CFG,
        SPLITS > 1,
        False,
    )
