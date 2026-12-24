"""Shared MXFP8 page prefetch, scale transfer and L0B loading for SplitN and fused V4."""

from __future__ import annotations

from catlass import tla

PAGE = 128
DIM = 128
TILE_N = 2 * PAGE
TOPK = 2048
MX_SCALES = 4
K_PREFETCH_SLOTS = 4
Q_CACHE_BLOCK = 6


@tla.jit
def _smin(a, b):
    return min(b, a)


@tla.jit
def _smax(a, b):
    return max(b, a)


@tla.jit
def _tile_pages(table, batch, pair, pages, physical_pages):
    first = pair * 2
    page0 = table[batch, first]
    page1 = tla.Int32(-1)
    if first + 1 < pages:
        page1 = table[batch, first + 1]
    valid0 = page0 >= 0 and page0 < physical_pages
    valid1 = page1 >= 0 and page1 < physical_pages
    token0 = page0.to(tla.Int64) * tla.Int64(PAGE)
    token1 = page1.to(tla.Int64) * tla.Int64(PAGE)
    return valid0, valid1, token0, token1


_K_PAGE_COPY = r"""
#include "c_api/asc_simd.h"
#include <cstdint>

extern "C" __aicore__ __attribute__((always_inline)) void catlass_mx_copy_k_pages_v4(
    uint64_t src_addr, uint64_t dst_addr, int64_t gap, int32_t pages, int32_t single_q_block) {
    constexpr uint64_t page = 128;
    constexpr uint64_t head_dim = 128;
    constexpr uint64_t tile_keys = 2 * page;
    constexpr uint64_t n_stride = 1;
    const auto cache = single_q_block ? asc_load_l2_cache_mode::NOTALLOC_KEEP
                                      : asc_load_l2_cache_mode::NORMAL_LAST_VICTIM;
    const uint64_t nz = uint64_t(pages) | (n_stride << 16) | (tile_keys << 32) | (page << 48);
    asc_set_gm2l1_nz_para(nz);
    asc_copy_gm2l1_nd2nz(reinterpret_cast<__cbuf__ uint8_t *>(dst_addr),
                        reinterpret_cast<__gm__ uint8_t *>(src_addr),
                        head_dim, cache, page, head_dim, gap, false);
}
"""


@tla.extern(source=_K_PAGE_COPY)
def catlass_mx_copy_k_pages_v4(
    src: tla.Pointer[tla.UInt8, tla.AddressSpace.gm],
    dst: tla.Pointer[tla.UInt8, tla.AddressSpace.l1],
    gap: tla.Int64,
    pages: tla.Int32,
    single_q_block: tla.Int32,
) -> None: ...


@tla.jit
def _mx_page_sources(valid0, valid1, token0, token1):
    reverse = valid0 and valid1 and token0 > token1
    src0 = token0 if valid0 and not reverse else token1
    src1 = token1 if valid1 and not reverse else token0
    return src0, src1


@tla.jit
def _prefetch_mx_k(l1, m_l1, k, src0, src1, single_q_block, PAGE_STRIDE: tla.Constexpr[int]):
    offset0 = (src0 // tla.Int64(PAGE)) * tla.Int64(PAGE_STRIDE)
    offset1 = (src1 // tla.Int64(PAGE)) * tla.Int64(PAGE_STRIDE)
    dst = tla.recast_ptr(l1.ptr, dtype=tla.UInt8)
    m_l1.lock(pipe=tla.pipes.MTE2)
    if offset1 > offset0:
        catlass_mx_copy_k_pages_v4(
            tla.recast_ptr(k.ptr + offset0, dtype=tla.UInt8),
            dst,
            offset1 - offset0,
            tla.Int32(2),
            single_q_block,
        )
    else:
        for duplicate_half in (0, 1):
            catlass_mx_copy_k_pages_v4(
                tla.recast_ptr(k.ptr + offset0, dtype=tla.UInt8),
                dst + duplicate_half * PAGE * 32,
                tla.Int64(0),
                tla.Int32(1),
                single_q_block,
            )
    m_l1.unlock(pipe=tla.pipes.MTE2)


@tla.jit
def _prefetch_pair(
    l1, mutex, k, table, batch, pair, end, pages, physical_pages, single_q_block, PAGE_STRIDE: tla.Constexpr[int]
):
    if pair < end:
        valid0, valid1, token0, token1 = _tile_pages(table, batch, pair, pages, physical_pages)
        if valid0 or valid1:
            src0, src1 = _mx_page_sources(valid0, valid1, token0, token1)
            _prefetch_mx_k(l1, mutex, k, src0, src1, single_q_block, PAGE_STRIDE)


@tla.extern(
    source=r"""
#include "c_api/asc_simd.h"
#include <cstdint>

extern "C" __aicore__ __attribute__((always_inline)) void catlass_mx_read_scales_v4(
    uint64_t src_addr, uint64_t dst_addr, int64_t gap, int32_t single_q_block) {
    constexpr uint32_t scale_page_bytes = 128 * 4;
    auto src = reinterpret_cast<__gm__ uint8_t *>(src_addr);
    auto dst = reinterpret_cast<__ubuf__ uint8_t *>(dst_addr);
    const auto cache = single_q_block ? asc_load_l2_cache_mode::NOTALLOC_KEEP
                                      : asc_load_l2_cache_mode::NORMAL_LAST_VICTIM;
    if (gap > 0) {
        asc_set_gm2ub_loop_size(2, 1);
        asc_set_gm2ub_loop1_stride(gap, scale_page_bytes);
        asc_copy_gm2ub_align(dst, src, 1, scale_page_bytes, 0, 0, false, cache,
                             scale_page_bytes, scale_page_bytes);
        asc_set_gm2ub_loop_size(1, 1);
    } else {
        asc_copy_gm2ub_align(dst, src, 1, scale_page_bytes, 0, 0, false, cache,
                             scale_page_bytes, scale_page_bytes);
        asc_copy_gm2ub_align(dst + scale_page_bytes, src, 1, scale_page_bytes, 0, 0, false,
                             cache, scale_page_bytes, scale_page_bytes);
    }
}
"""
)
def catlass_mx_read_scales_v4(
    src: tla.Pointer[tla.UInt8, tla.AddressSpace.gm],
    dst: tla.Pointer[tla.UInt8, tla.AddressSpace.ub],
    gap: tla.Int64,
    single_q_block: tla.Int32,
) -> None: ...


@tla.extern(
    source=r"""
#include "c_api/asc_simd.h"
#include <cstdint>

extern "C" __aicore__ __attribute__((always_inline)) void catlass_mx_pack_scales_v4(uint64_t addr) {
    using namespace __cce_simd;
    auto scales = reinterpret_cast<__ubuf__ int16_t *>(addr);
    constexpr int16_t keys_per_fragment = 16;
    constexpr int16_t pairs_per_fragment = 2 * keys_per_fragment;
    constexpr uint32_t pairs_per_vector = 128;
    constexpr uint32_t tile_pairs = 2 * 128 * 2;
    const auto mask = asc_create_mask_b16(PAT_ALL);
    vector_int16_t lane, token, pair, fragment, indices, scalar;
    asc_arange(lane, static_cast<int16_t>(0));
    asc_duplicate_scalar(scalar, static_cast<int16_t>(keys_per_fragment - 1));
    asc_and(token, lane, scalar, mask);
    asc_shiftleft_scalar(token, token, 1, mask);
    asc_duplicate_scalar(scalar, keys_per_fragment);
    asc_and(pair, lane, scalar, mask);
    asc_shiftright_scalar(pair, pair, 4, mask);
    asc_duplicate_scalar(scalar, static_cast<int16_t>(-pairs_per_fragment));
    asc_and(fragment, lane, scalar, mask);
    asc_add(indices, token, pair, mask);
    asc_add(indices, indices, fragment, mask);
    for (uint32_t offset = 0; offset < tile_pairs; offset += pairs_per_vector) {
        vector_int16_t input, output;
        asc_loadalign(input, scales + offset);
        asc_gather(output, input, reinterpret_cast<vector_uint16_t&>(indices));
        asc_storealign(scales + offset, output, mask);
    }
}
"""
)
def catlass_mx_pack_scales_v4(scales: tla.Pointer[tla.UInt8, tla.AddressSpace.ub]) -> None: ...


@tla.extern(
    source=r"""
#include "c_api/asc_simd.h"
#include <cstdint>

extern "C" __aicore__ __attribute__((always_inline)) void catlass_mx_publish_scales_v4(
    uint64_t src_addr, uint64_t dst_addr) {
    constexpr uint32_t scale_tile_bytes = 2 * 128 * 4;
    asc_copy_ub2l1(reinterpret_cast<__cbuf__ uint8_t *>(dst_addr),
                   reinterpret_cast<__ubuf__ uint8_t *>(src_addr), scale_tile_bytes);
}
"""
)
def catlass_mx_publish_scales_v4(
    src: tla.Pointer[tla.UInt8, tla.AddressSpace.ub],
    dst: tla.Pointer[tla.UInt8, tla.AddressSpace.l1],
) -> None: ...


@tla.jit
def _prefetch_mx_scale(ub, mutex, sk, src0, src1, single_q_block, PAGE_STRIDE: tla.Constexpr[int]):
    scale_offset = (src0 // tla.Int64(PAGE)) * tla.Int64(PAGE_STRIDE)
    gap = ((src1 - src0) // tla.Int64(PAGE)) * tla.Int64(PAGE_STRIDE)
    mutex.lock(pipe=tla.pipes.MTE2)
    catlass_mx_read_scales_v4(tla.recast_ptr(sk.ptr + scale_offset, dtype=tla.UInt8), ub, gap, single_q_block)
    mutex.unlock(pipe=tla.pipes.MTE2)


@tla.jit
def _publish_mx_scale(ub, l1, mutex):
    mutex.lock(pipe=tla.pipes.VECTOR)
    with tla.vec.func(mode="simd"):
        catlass_mx_pack_scales_v4(ub)
    mutex.unlock(pipe=tla.pipes.VECTOR)
    mutex.lock(pipe=tla.pipes.MTE3)
    catlass_mx_publish_scales_v4(ub, tla.recast_ptr(l1.ptr, dtype=tla.UInt8))
    mutex.unlock(pipe=tla.pipes.MTE3)


@tla.jit
def _prefetch_scale_pair(
    ub,
    l1,
    mutex,
    sk,
    table,
    batch,
    pair,
    pair_end,
    pages,
    physical_pages,
    single_q_block,
    ready,
    OWNER: tla.Constexpr[int],
    PAGE_STRIDE: tla.Constexpr[int],
):
    if pair < pair_end:
        valid0, valid1, token0, token1 = _tile_pages(table, batch, pair, pages, physical_pages)
        if valid0 or valid1:
            src0, src1 = _mx_page_sources(valid0, valid1, token0, token1)
            _prefetch_mx_scale(ub, mutex, sk, src0, src1, single_q_block, PAGE_STRIDE)
            _publish_mx_scale(ub, l1, mutex)
            tla.cross_core_set_flag(ready, tla.pipes.MTE3, aiv_id=OWNER)


@tla.jit
def _load_mx_k_to_l0b(l1, l1_scale, l0, m_l1, m_l0):
    m_l1.lock(pipe=tla.pipes.MTE1)
    m_l0.lock(pipe=tla.pipes.MTE1)
    tla.copy(l0, l1, scale=l1_scale)
    m_l0.unlock(pipe=tla.pipes.MTE1)
    m_l1.unlock(pipe=tla.pipes.MTE1)


_MX_UNIT_FLAG = 3


@tla.jit
def _stagger_pair(idx, pair_begin, pair_count, pair_phase):
    res = pair_begin + pair_count
    if idx < pair_count:
        off = idx + pair_phase
        if off >= pair_count:
            off = off - pair_count
        res = pair_begin + off
    return res


@tla.jit
def _dcp_local_visible(upper, local_length, period, rank_offset, interleave):
    u = _smax(upper, tla.Int32(0))
    cycles = u // period
    tail = _smin(_smax(u % period - rank_offset, tla.Int32(0)), interleave)
    return _smin(local_length, cycles * interleave + tail)
