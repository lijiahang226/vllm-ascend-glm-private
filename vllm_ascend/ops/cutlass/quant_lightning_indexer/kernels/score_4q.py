"""CATLASS PA128 MXFP8 score with independent K and scale prefetch."""

from __future__ import annotations

from catlass import tla

from .kv_prefetch import _dcp_local_visible

PAGE = 128
GROUP = 4
SUPERGROUP = 2 * GROUP
HEADS = 32
DIM = 128
TOPK = 2048
TILE_M = GROUP * HEADS
TILE_N = 2 * PAGE


@tla.jit
def _smin(a, b):
    return a if a < b else b  # noqa: FURB136 (DSL scalar comparison)


@tla.jit
def _smax(a, b):
    return a if a > b else b  # noqa: FURB136 (DSL scalar comparison)


@tla.jit
def _live_pairs(rows, kv, groups):
    """Prefix of the flattened (four-query group, live page pair) tasks."""
    full = _smin(groups, rows // GROUP)
    skip = _smin(full, _smax(tla.Int32(0), (rows - kv) // GROUP))
    count = full - skip
    first = kv - rows + GROUP * (skip + 1) + TILE_N - 1
    prefix = tla.Int64(0)
    if count > 0:
        period = TILE_N // GROUP
        head = (first % TILE_N) // GROUP
        end = head + count
        wraps = end // period
        prefix = (
            count.to(tla.Int64) * (first // TILE_N).to(tla.Int64)
            + wraps.to(tla.Int64) * (wraps - 1).to(tla.Int64) * tla.Int64(period // 2)
            + wraps.to(tla.Int64) * (end % period).to(tla.Int64)
        )
    if groups > full:
        prefix = prefix + ((kv + TILE_N - 1) // TILE_N).to(tla.Int64)
    return prefix


@tla.jit
def _live_supergroup_pairs(rows, kv, groups):
    """Prefix of the flattened (eight-query group, live page pair) tasks."""
    full = _smin(groups, rows // SUPERGROUP)
    skip = _smin(full, _smax(tla.Int32(0), (rows - kv) // SUPERGROUP))
    count = full - skip
    first = kv - rows + SUPERGROUP * (skip + 1) + TILE_N - 1
    prefix = tla.Int64(0)
    if count > 0:
        period = TILE_N // SUPERGROUP
        head = (first % TILE_N) // SUPERGROUP
        end = head + count
        wraps = end // period
        prefix = (
            count.to(tla.Int64) * (first // TILE_N).to(tla.Int64)
            + wraps.to(tla.Int64) * (wraps - 1).to(tla.Int64) * tla.Int64(period // 2)
            + wraps.to(tla.Int64) * (end % period).to(tla.Int64)
        )
    if groups > full:
        prefix = prefix + ((kv + TILE_N - 1) // TILE_N).to(tla.Int64)
    return prefix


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


@tla.jit
def _owner_live_pairs(rows, kv, count, reuse: tla.Constexpr[bool]):
    if tla.const_expr(reuse):
        total = _live_supergroup_pairs(rows, kv, count)
    else:
        total = _live_pairs(rows, kv, count)
    return total


@tla.jit
def _write_owner(
    keys,
    src,
    query,
    qr,
    visible,
    pair,
    valid0,
    valid1,
    CAP,
    FULL_PREFIX: tla.Constexpr[bool] = False,
):
    page = pair * 2
    begin = query.to(tla.Int64) * CAP.to(tla.Int64) + page.to(tla.Int64) * tla.Int64(PAGE)
    if qr == GROUP and valid0 and valid1 and (page + 1) * PAGE < (visible if FULL_PREFIX else visible - (GROUP - 1)):
        shape = tla.make_shape(GROUP, TILE_N)
        gm = tla.make_layout(shape, tla.make_stride(CAP, 1), layoutTag=tla.arch.RowMajor)
        ub = tla.make_layout(shape, tla.make_stride(TILE_N, 1), layoutTag=tla.arch.RowMajor)
        tla.copy(tla.make_tensor(keys.ptr + begin, gm), tla.make_tensor(src, ub))
    else:
        layout = tla.make_layout(tla.make_shape(PAGE), tla.make_stride(1), layoutTag=tla.arch.RowMajor)
        for row in tla.range(qr):
            row_visible = visible if FULL_PREFIX else visible - (qr - 1 - row)
            row_begin = begin + row.to(tla.Int64) * CAP.to(tla.Int64)
            for half in (0, 1):
                valid = valid0 if half == 0 else valid1
                if valid and (page + half) * PAGE < row_visible:
                    tla.copy(
                        tla.make_tensor(keys.ptr + row_begin + half * PAGE, layout),
                        tla.make_tensor(src + row * TILE_N + half * PAGE, layout),
                    )


RAW_N = 320  # Must match the BF16 score stride in catlass_reduce_four.
MX_SCALES = 4
K_PREFETCH_SLOTS = 4
Q_CACHE_BLOCK = 16  # 512 Q-head rows per cache block at 32 heads.


_K_PAGE_COPY = r"""
#include "c_api/asc_simd.h"
#include <cstdint>

extern "C" __aicore__ __attribute__((always_inline)) void catlass_mx_copy_k_pages(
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
def catlass_mx_copy_k_pages(
    src: tla.Pointer[tla.UInt8, tla.AddressSpace.gm],
    dst: tla.Pointer[tla.UInt8, tla.AddressSpace.l1],
    gap: tla.Int64,
    pages: tla.Int32,
    single_q_block: tla.Int32,
) -> None: ...


@tla.jit
def _mx_page_sources(valid0, valid1, token0, token1):
    # The combined load uses a positive GM stride. Reduction maps the two
    # physical pages back to their logical order.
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
        catlass_mx_copy_k_pages(
            tla.recast_ptr(k.ptr + offset0, dtype=tla.UInt8),
            dst,
            offset1 - offset0,
            tla.Int32(2),
            single_q_block,
        )
    else:
        # Duplicate the valid page in the unused half of a tail tile.
        for duplicate_half in (0, 1):
            catlass_mx_copy_k_pages(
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

extern "C" __aicore__ __attribute__((always_inline)) void catlass_mx_read_scales(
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
def catlass_mx_read_scales(
    src: tla.Pointer[tla.UInt8, tla.AddressSpace.gm],
    dst: tla.Pointer[tla.UInt8, tla.AddressSpace.ub],
    gap: tla.Int64,
    single_q_block: tla.Int32,
) -> None: ...


@tla.extern(
    source=r"""
#include "c_api/asc_simd.h"
#include <cstdint>

extern "C" __aicore__ __attribute__((always_inline)) void catlass_mx_pack_scales(uint64_t addr) {
    using namespace __cce_simd;
    auto scales = reinterpret_cast<__ubuf__ int16_t *>(addr);
    constexpr int16_t keys_per_fragment = 16;
    constexpr int16_t pairs_per_fragment = 2 * keys_per_fragment;
    constexpr uint32_t pairs_per_vector = 128;
    constexpr uint32_t tile_pairs = 2 * 128 * 2;
    const auto mask = asc_create_mask_b16(PAT_ALL);
    vector_int16_t lane, token, pair, fragment, indices, scalar;
    asc_arange(lane, static_cast<int16_t>(0));
    // Within each 16-key fragment, place all first pairs before all second pairs.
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
def catlass_mx_pack_scales(scales: tla.Pointer[tla.UInt8, tla.AddressSpace.ub]) -> None: ...


@tla.extern(
    source=r"""
#include "c_api/asc_simd.h"
#include <cstdint>

extern "C" __aicore__ __attribute__((always_inline)) void catlass_mx_publish_scales(
    uint64_t src_addr, uint64_t dst_addr) {
    constexpr uint32_t scale_tile_bytes = 2 * 128 * 4;
    asc_copy_ub2l1(reinterpret_cast<__cbuf__ uint8_t *>(dst_addr),
                   reinterpret_cast<__ubuf__ uint8_t *>(src_addr), scale_tile_bytes);
}
"""
)
def catlass_mx_publish_scales(
    src: tla.Pointer[tla.UInt8, tla.AddressSpace.ub],
    dst: tla.Pointer[tla.UInt8, tla.AddressSpace.l1],
) -> None: ...


@tla.jit
def _prefetch_mx_scale(ub, mutex, sk, src0, src1, single_q_block, PAGE_STRIDE: tla.Constexpr[int]):
    scale_offset = (src0 // tla.Int64(PAGE)) * tla.Int64(PAGE_STRIDE)
    gap = ((src1 - src0) // tla.Int64(PAGE)) * tla.Int64(PAGE_STRIDE)
    mutex.lock(pipe=tla.pipes.MTE2)
    catlass_mx_read_scales(tla.recast_ptr(sk.ptr + scale_offset, dtype=tla.UInt8), ub, gap, single_q_block)
    mutex.unlock(pipe=tla.pipes.MTE2)


@tla.jit
def _publish_mx_scale(ub, l1, mutex):
    mutex.lock(pipe=tla.pipes.VECTOR)
    with tla.vec.func(mode="simd"):
        catlass_mx_pack_scales(ub)
    mutex.unlock(pipe=tla.pipes.VECTOR)
    mutex.lock(pipe=tla.pipes.MTE3)
    catlass_mx_publish_scales(ub, tla.recast_ptr(l1.ptr, dtype=tla.UInt8))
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


# Ascend 950 unit flag ENABLE_UPDATE: link the MAD and Fixpipe through
# the L0C bank's hardware state.
_MX_UNIT_FLAG = 3


@tla.jit
def _mx_mmad(c, q, k, m_k):
    m_k.lock(pipe=tla.pipes.CUBE)
    tla.mmad_mx(c, q, k, init_c=True, unit_flag=_MX_UNIT_FLAG)
    m_k.unlock(pipe=tla.pipes.CUBE)


@tla.jit
def _send_mx_score(c, raw, ready, owner: tla.Constexpr[int]):
    mode = (tla.params.L0C2UBMode.NO_SPLIT_VEC_0, tla.params.L0C2UBMode.NO_SPLIT_VEC_1)[owner]
    target = tla.make_tensor(
        raw,
        tla.make_layout(
            tla.make_shape(TILE_M, TILE_N),
            tla.make_stride(RAW_N, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    tla.copy(
        target,
        c,
        tla.params.CopyL0C2DstParams(
            l0c2ub_mode=mode,
            relu_enable=True,
            unit_flag=_MX_UNIT_FLAG,
        ),
    )
    tla.cross_core_set_flag(ready, tla.pipes.FIX, aiv_id=owner)


@tla.extern(
    source=r"""
#include "c_api/asc_simd.h"
#include <cstdint>

using namespace __cce_simd;

__simd_callee__ __attribute__((always_inline)) inline void catlass_mx_store_key(
    __ubuf__ uint16_t *dst, vector_bfloat16_t value, vector_bool mask) {
    vector_int16_t bits = reinterpret_cast<vector_int16_t&>(value);
    vector_int16_t fill, sign_bit, flip, key;
    asc_shiftright_scalar(fill, bits, 15, mask);
    asc_duplicate_scalar(sign_bit, static_cast<int16_t>(-32768));
    asc_or(flip, fill, sign_bit, mask);
    asc_xor(key, bits, flip, mask);
    asc_storealign(dst, reinterpret_cast<vector_uint16_t&>(key), mask);
}


extern "C" __aicore__ __attribute__((always_inline)) void catlass_reduce_four(
    uint64_t page0_addr, uint64_t page1_addr, uint64_t weight_addr, uint64_t key_addr) {
    constexpr int32_t page = 128;
    constexpr int32_t heads = 32;
    constexpr int32_t stride = 320;
    constexpr int32_t rows = 4;
    auto x0 = reinterpret_cast<__ubuf__ bfloat16_t *>(page0_addr);
    auto x1 = reinterpret_cast<__ubuf__ bfloat16_t *>(page1_addr);
    auto weights = reinterpret_cast<__ubuf__ bfloat16_t *>(weight_addr);
    auto keys = reinterpret_cast<__ubuf__ uint16_t *>(key_addr);
    const auto mask = asc_create_mask_b16(PAT_ALL);
    vector_bfloat16_t a[rows], b[rows];
    #pragma unroll
    for (int32_t r = 0; r < rows; ++r) {
        asc_duplicate_scalar(a[r], static_cast<bfloat16_t>(0), mask);
        asc_duplicate_scalar(b[r], static_cast<bfloat16_t>(0), mask);
    }
    // Visit heads in the same order for each row and overlap their BF16 FMA chains.
    for (int32_t h = 0; h < heads; ++h) {
        #pragma unroll
        for (int32_t r = 0; r < rows; ++r) {
            auto weight = weights + r * heads + h;
            auto offset = (r * heads + h) * stride;
            vector_bfloat16_t w, x;
            asc_loadalign_brc_postupdate(w, weight, 1);
            asc_loadalign(x, x0 + offset);
            asc_mula(a[r], x, w, mask);
            asc_loadalign(x, x1 + offset);
            asc_mula(b[r], x, w, mask);
        }
    }
    #pragma unroll
    for (int32_t r = 0; r < rows; ++r) {
        catlass_mx_store_key(keys + r * (2 * page), a[r], mask);
        catlass_mx_store_key(keys + r * (2 * page) + page, b[r], mask);
    }
}
"""
)
def catlass_reduce_four(
    page0: tla.Pointer[tla.BFloat16, tla.AddressSpace.ub],
    page1: tla.Pointer[tla.BFloat16, tla.AddressSpace.ub],
    weights: tla.Pointer[tla.BFloat16, tla.AddressSpace.ub],
    keys: tla.Pointer[tla.UInt16, tla.AddressSpace.ub],
) -> None: ...


@tla.jit
def _accumulate_owner_bf16_row(raw_tile, ws, r, reverse):
    bfmask = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.BFloat16)
    # One full BF16 vector per PA128 page.
    normal = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_NORM)
    broadcast = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B16)
    acc0 = tla.full(0.0, tla.BFloat16)
    acc1 = acc0
    first_page = tla.Int32(PAGE) if reverse else tla.Int32(0)
    second_page = PAGE - first_page
    for h in tla.range(HEADS):
        i = r * HEADS + h
        weight = tla.make_tensor(
            ws.ptr + i.to(tla.Int64),
            tla.make_layout(tla.make_shape(1), tla.make_stride(1)),
        ).load(params=broadcast)
        x0 = tla.make_tensor(
            raw_tile.ptr + (i * RAW_N + first_page).to(tla.Int64),
            tla.make_layout(tla.make_shape(PAGE), tla.make_stride(1), origin_shape=tla.make_shape(PAGE)),
        ).load(params=normal)
        acc0 = tla.arch.mul_inplace_add(acc0, x0, weight, mask=bfmask)
        x1 = tla.make_tensor(
            raw_tile.ptr + (i * RAW_N + second_page).to(tla.Int64),
            tla.make_layout(tla.make_shape(PAGE), tla.make_stride(1), origin_shape=tla.make_shape(PAGE)),
        ).load(params=normal)
        acc1 = tla.arch.mul_inplace_add(acc1, x1, weight, mask=bfmask)
    return acc0, acc1


@tla.jit
def _mx_reduce_tail(raw, ws, keys, qr, visible, pair, valid0, valid1, reverse, FULL_PREFIX: tla.Constexpr[bool]):
    raw_tile = tla.make_tensor(raw, tla.make_layout(tla.make_shape(TILE_M, TILE_N), tla.make_stride(RAW_N, 1)))
    weights = tla.make_tensor(ws, tla.make_layout(tla.make_shape(TILE_M), tla.make_stride(1)))
    target = tla.make_tensor(keys, tla.make_layout(tla.make_shape(GROUP, TILE_N), tla.make_stride(TILE_N, 1)))
    page = pair * 2
    with tla.vec.func(mode="simd"):
        full16 = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.UInt16)
        sign = tla.full(0x8000, tla.UInt16)
        negative = tla.full(0xFFFF, tla.UInt16)
        for row in tla.range(qr):
            row_visible = visible if FULL_PREFIX else visible - (qr - 1 - row)
            write0 = valid0 and page * PAGE < row_visible
            write1 = valid1 and (page + 1) * PAGE < row_visible
            if write0 or write1:
                acc = _accumulate_owner_bf16_row(raw_tile, weights, row, reverse)
                for seg in (0, 1):
                    write = write0 if seg == 0 else write1
                    if write:
                        bits = acc[seg].bitcast(tla.UInt16)
                        flip = tla.where(tla.cmp(bits, sign, "ge", mask=full16), negative, sign)
                        dst = tla.tile_view(target, tla.make_shape(1, PAGE), tla.make_coord(row, seg))
                        dst.store(tla.bitwise_xor(bits, flip, mask=full16), mask=full16)


@tla.jit
def _mx_owner_reduce(raw, ws, keys, qr, visible, pair, valid0, valid1, reverse, FULL_PREFIX: tla.Constexpr[bool]):
    if qr == GROUP:
        # _write_owner applies page validity and causal visibility on the GM store.
        first = tla.Int32(PAGE) if reverse else tla.Int32(0)
        second = PAGE - first
        x0 = raw + first.to(tla.Int64)
        x1 = raw + second.to(tla.Int64)
        with tla.vec.func(mode="simd"):
            catlass_reduce_four(x0, x1, ws, keys)
    else:
        _mx_reduce_tail(raw, ws, keys, qr, visible, pair, valid0, valid1, reverse, FULL_PREFIX)


@tla.jit
def _mx_live_pairs(rows, kv, groups, REUSE_K: tla.Constexpr[bool], FULL_PREFIX: tla.Constexpr[bool]):
    count = tla.Int64(0)
    if FULL_PREFIX:
        count = groups.to(tla.Int64) * ((kv + TILE_N - 1) // TILE_N).to(tla.Int64)
    else:
        count = _owner_live_pairs(rows, kv, groups, REUSE_K)
    return count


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
def _mx_describe_stage(
    table,
    batch,
    pair,
    pair_end,
    group_query,
    q_end,
    kv,
    pages,
    physical_pages,
    share_k,
    stage: tla.Constexpr[int],
    FULL_PREFIX: tla.Constexpr[bool] = False,
):
    query = group_query + (stage * GROUP if share_k else 0)
    rows = _smin(tla.Int32(GROUP), q_end - query)
    visible = kv if FULL_PREFIX else kv - (q_end - query - rows)
    v0 = tla.Int32(0) != 0
    v1, t0, t1 = v0, tla.Int64(0), tla.Int64(0)
    if pair < pair_end:
        v0, v1, t0, t1 = _tile_pages(table, batch, pair, pages, physical_pages)
    return pair, query, rows, visible, v0, v1, t0, t1, (v0 or v1) and rows > 0 and pair * TILE_N < visible


@tla.kernel
def qli_ltp_score_mxfp8(
    q: tla.Tensor,
    k: tla.Tensor,
    w: tla.Tensor,
    sq: tla.Tensor,
    sk: tla.Tensor,
    qend: tla.Tensor,
    klen: tla.Tensor,
    table: tla.Tensor,
    keys: tla.Tensor,
    global_end: tla.Tensor,
    B: tla.Int32,
    T: tla.Int32,
    CAP: tla.Int32,
    physical_pages: tla.Int32,
    dcp_period: tla.Int32,
    dcp_rank_offset: tla.Int32,
    dcp_interleave: tla.Int32,
    WORKERS: tla.Constexpr[int],
    REUSE_K: tla.Constexpr[bool],
    PAGE_STRIDE: tla.Constexpr[int],
    SCALE_PAGE_STRIDE: tla.Constexpr[int],
    FULL_PREFIX: tla.Constexpr[bool] = False,
    IS_DCP: tla.Constexpr[bool] = False,
) -> None:
    """Apply packed UE8M0 in the Cube and emit LTP's BF16 ranking keys."""
    min_keys = 1 if (FULL_PREFIX or IS_DCP) else TOPK + 1
    use_full = FULL_PREFIX or IS_DCP
    group_width = SUPERGROUP if REUSE_K else GROUP
    # One stage per owner for 4Q. The 8Q path uses two stages for its shared K tile.
    score_stages = (0, 1) if REUSE_K else (0,)
    assert WORKERS > 0
    dtype = tla.Float8E4M3FN
    # Four L1 slots hold prefetched page pairs. The two L0B slots
    # track Cube operands independently of the L1 ring.
    l1sq = tla.allocate(TILE_M * MX_SCALES, tla.Float8E8M0, tla.AddressSpace.l1, 512)
    l1sk = tuple(tla.allocate(MX_SCALES * TILE_N, tla.Float8E8M0, tla.AddressSpace.l1, 512) for _ in (0, 1, 2, 3))
    l1q = tla.allocate(TILE_M * DIM, dtype, tla.AddressSpace.l1, 512)
    l1k = tuple(tla.allocate(TILE_N * DIM, dtype, tla.AddressSpace.l1, 512) for _ in (0, 1, 2, 3))
    l0q = tuple(tla.allocate(TILE_M * DIM, dtype, tla.AddressSpace.l0a, 1024) for _ in (0, 1))
    l0k = tuple(tla.allocate(TILE_N * DIM, dtype, tla.AddressSpace.l0b, 1024) for _ in (0, 1))
    # Cube and Fixpipe alternate across the two 128 KiB result banks.
    l0c = tuple(tla.allocate(TILE_M * TILE_N, tla.Float32, tla.AddressSpace.l0c, 1024) for _ in (0, 1))
    raw = tuple(tla.allocate(TILE_M * RAW_N, tla.BFloat16, tla.AddressSpace.ub, 256) for _ in score_stages)
    # Each AIV stages the scales for two disjoint L1 slots.
    scale_ub = tuple(tla.allocate(MX_SCALES * TILE_N, tla.UInt8, tla.AddressSpace.ub, 256) for _ in (0, 1))
    key_ub = tuple(tla.allocate(GROUP * TILE_N, tla.UInt16, tla.AddressSpace.ub, 256) for _ in score_stages)
    ws_ub = tuple(tla.allocate(TILE_M, tla.BFloat16, tla.AddressSpace.ub, 256) for _ in (0, 1))

    q_layout = tla.make_layout_with_tag((TILE_M, DIM), dtype, tla.arch.zN)
    l1_q = tla.make_tensor(l1q, q_layout)
    l0_q = (tla.make_tensor(l0q[0], q_layout), tla.make_tensor(l0q[1], q_layout))
    k_layout = tla.make_layout_with_tag((DIM, TILE_N), dtype, tla.arch.nZ)
    s_layout = tla.make_layout_with_tag((MX_SCALES, TILE_N), tla.Float8E8M0, tla.arch.nNMxScale)
    l1_sk = tuple(tla.make_tensor(ptr, s_layout) for ptr in l1sk)
    l1_k = tuple(tla.make_tensor(ptr, k_layout) for ptr in l1k)
    l0_k = (tla.make_tensor(l0k[0], k_layout), tla.make_tensor(l0k[1], k_layout))
    c_layout = tla.make_layout_with_tag((TILE_M, TILE_N), tla.Float32, tla.arch.L0Clayout)
    l0_c = (tla.make_tensor(l0c[0], c_layout), tla.make_tensor(l0c[1], c_layout))

    m_l1q = tla.mutex("ltp_l1q", id=0)
    m_l1k = (
        tla.mutex("ltp_l1k0", id=1),
        tla.mutex("ltp_l1k1", id=10),
        tla.mutex("ltp_l1k2", id=14),
        tla.mutex("ltp_l1k3", id=15),
    )
    m_l0q = (tla.mutex("ltp_l0q0", id=2), tla.mutex("ltp_l0q1", id=13))
    m_l0k = (tla.mutex("ltp_l0k0", id=3), tla.mutex("ltp_l0k1", id=11))
    m_w = tla.mutex("ltp_weights", id=5)
    m_key = tuple(tla.mutex(name, id=idx) for name, idx in (("ltp_key0", 6), ("ltp_key1", 7))[: len(score_stages)])
    ready = tuple(tla.cross_flag(name, mode=4) for name in ("ltp_ready0", "ltp_ready1")[: len(score_stages)])
    free = tla.cross_flag("ltp_score_group_free", mode=4)

    m_sf = (tla.mutex("ltp_scale0", id=8), tla.mutex("ltp_scale1", id=9))
    # Each scale flag addresses one scale stage on one AIV.
    sf_ready = (tla.cross_flag("ltp_scale_ready0", mode=4), tla.cross_flag("ltp_scale_ready1", mode=4))
    sf_free = (tla.cross_flag("ltp_scale_free0", mode=4), tla.cross_flag("ltp_scale_free1", mode=4))

    with tla.vector():
        tla.cross_core_set_flag(free, tla.pipes.VECTOR, aiv_id=0)
        tla.cross_core_set_flag(free, tla.pipes.VECTOR, aiv_id=1)

    # Partition this exact live-pair count into WORKERS contiguous intervals.
    # Use int64 for the prefix and pointer products, even with int32 metadata.
    total = tla.Int64(0)
    first_pairs = tla.Int64(-1)
    uniform = tla.Int32(1)
    prev = tla.Int32(0)
    metadata_ok = tla.Int32(1)
    for check_b in tla.range(B):
        check_end = qend[check_b]
        raw_check_kv = _smin(_smax(klen[check_b], tla.Int32(0)), CAP)
        check_kv = (
            _dcp_local_visible(global_end[check_b], raw_check_kv, dcp_period, dcp_rank_offset, dcp_interleave)
            if tla.const_expr(IS_DCP)
            else raw_check_kv
        )
        bp = tla.Int64(0)
        if check_end < prev or check_end > T:
            metadata_ok = 0
        elif check_end > prev and check_kv >= min_keys:
            check_rows = check_end - prev
            bp = _mx_live_pairs(check_rows, check_kv, (check_rows + group_width - 1) // group_width, REUSE_K, use_full)
            total = total + bp
        if first_pairs < tla.Int64(0):
            first_pairs = bp
        elif bp != first_pairs:
            uniform = 0
        prev = check_end

    zero64 = tla.Int64(0)
    workers64 = tla.Int64(WORKERS)
    if metadata_ok != 0 and prev == T and total > zero64:
        worker = tla.arch.block_idx().to(tla.Int64)
        # Put the larger partitions first, so short workloads use cores
        # 0..total-1 rather than stranding live pairs on the last core.
        per_worker = total // workers64
        extra = total % workers64
        work_begin = worker * per_worker + _smin(worker, extra)
        work_end = work_begin + per_worker
        if worker < extra:
            work_end = work_end + tla.Int64(1)
        if uniform != 0 and B > 1 and WORKERS % B == 0:
            wpb = workers64 // B.to(tla.Int64)
            b_id = worker // wpb
            sub_w = worker % wpb
            pw = first_pairs // wpb
            ex = first_pairs % wpb
            work_begin = b_id * first_pairs + sub_w * pw + _smin(sub_w, ex)
            work_end = work_begin + pw
            if sub_w < ex:
                work_end = work_end + tla.Int64(1)
        if work_begin < work_end and worker < workers64:
            prev = tla.Int32(0)
            batch_begin = tla.Int64(0)
            owner_phase = tla.Int32(0)
            for batch in tla.range(B):
                end = qend[batch]
                raw_kv = _smin(_smax(klen[batch], tla.Int32(0)), CAP)
                kv = (
                    _dcp_local_visible(global_end[batch], raw_kv, dcp_period, dcp_rank_offset, dcp_interleave)
                    if tla.const_expr(IS_DCP)
                    else raw_kv
                )
                if end > prev and kv >= min_keys and batch_begin < work_end:
                    rows = end - prev
                    single_q_block = (rows <= Q_CACHE_BLOCK).to(tla.Int32)
                    groups = (rows + group_width - 1) // group_width
                    batch_end = batch_begin + _mx_live_pairs(rows, kv, groups, REUSE_K, use_full)
                    if batch_end > work_begin and batch_end > batch_begin:
                        local_begin = _smax(work_begin, batch_begin) - batch_begin
                        local_end = _smin(work_end, batch_end) - batch_begin
                        lo = tla.Int32(0)
                        hi = groups
                        while lo < hi:
                            mid = lo + (hi - lo) // 2
                            if _mx_live_pairs(rows, kv, mid + 1, REUSE_K, use_full) <= local_begin:
                                lo = mid + 1
                            else:
                                hi = mid
                        group = lo
                        group_base = _mx_live_pairs(rows, kv, group, REUSE_K, use_full)
                        while group_base < local_end:
                            group_query = prev + group * group_width
                            group_rows = _smin(tla.Int32(group_width), end - group_query)
                            group_visible = kv if use_full else kv - (end - group_query - group_rows)
                            pages = (group_visible + PAGE - 1) // PAGE
                            pairs = (pages + 1) // 2
                            pair_begin = _smax(local_begin - group_base, tla.Int64(0)).to(tla.Int32)
                            pair_end = _smin(local_end - group_base, pairs.to(tla.Int64)).to(tla.Int32)
                            pair_count = pair_end - pair_begin
                            pair_phase = tla.Int32(0)
                            if pair_count > 1:
                                pair_phase = ((worker * tla.Int64(37)) % pair_count.to(tla.Int64)).to(tla.Int32)

                            for qslot in (0, 1):
                                query = group_query + qslot * GROUP
                                qr = _smin(tla.Int32(GROUP), end - query)
                                if qr > 0 and (qslot == 0 or REUSE_K):
                                    with tla.cube():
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
                                        l1_sq = tla.make_tensor(
                                            l1sq,
                                            tla.make_layout_with_tag(
                                                (TILE_M, MX_SCALES),
                                                tla.Float8E8M0,
                                                tla.arch.zZMxScale,
                                            ),
                                        )
                                        m_l1q.lock(pipe=tla.pipes.MTE2)
                                        tla.copy(
                                            tla.get_tile(
                                                l1_q,
                                                tla.make_coord(0, 0),
                                                tla.make_shape(qm, DIM),
                                            ),
                                            gm_q,
                                        )
                                        tla.copy(
                                            tla.get_tile(
                                                l1_sq,
                                                tla.make_coord(0, 0),
                                                tla.make_shape(qm, MX_SCALES),
                                            ),
                                            gm_sq,
                                        )
                                        m_l1q.unlock(pipe=tla.pipes.MTE2)
                                        m_l1q.lock(pipe=tla.pipes.MTE1)
                                        m_l0q[qslot].lock(pipe=tla.pipes.MTE1)
                                        tla.copy(l0_q[qslot], l1_q, scale=l1_sq)
                                        m_l0q[qslot].unlock(pipe=tla.pipes.MTE1)
                                        m_l1q.unlock(pipe=tla.pipes.MTE1)

                                    with tla.vector():
                                        w_layout = tla.make_layout(
                                            tla.make_shape(qr * HEADS),
                                            tla.make_stride(1),
                                            layoutTag=tla.arch.RowMajor,
                                        )
                                        m_w.lock(pipe=tla.pipes.MTE2)
                                        tla.copy(
                                            tla.make_tensor(ws_ub[qslot], w_layout),
                                            tla.make_tensor(
                                                w.ptr + query.to(tla.Int64) * tla.Int64(HEADS),
                                                w_layout,
                                            ),
                                        )
                                        m_w.unlock(pipe=tla.pipes.MTE2)

                            # Prime only this worker's assigned page pairs.
                            with tla.cube():
                                for slot in (0, 1, 2, 3):
                                    _prefetch_pair(
                                        l1_k[slot],
                                        m_l1k[slot],
                                        k,
                                        table,
                                        batch,
                                        _stagger_pair(tla.Int32(slot), pair_begin, pair_count, pair_phase),
                                        pair_end,
                                        pages,
                                        physical_pages,
                                        single_q_block,
                                        PAGE_STRIDE,
                                    )

                            with tla.vector():
                                for slot in (0, 1, 2, 3):
                                    if tla.arch.sub_block_idx() == slot % 2:
                                        _prefetch_scale_pair(
                                            scale_ub[slot // 2],
                                            l1_sk[slot],
                                            m_sf[slot // 2],
                                            sk,
                                            table,
                                            batch,
                                            _stagger_pair(tla.Int32(slot), pair_begin, pair_count, pair_phase),
                                            pair_end,
                                            pages,
                                            physical_pages,
                                            single_q_block,
                                            sf_ready[slot // 2],
                                            slot % 2,
                                            SCALE_PAGE_STRIDE,
                                        )

                            share_k = group_rows > GROUP if REUSE_K else False
                            # Q is immutable until all K pairs of this group have been issued.
                            with tla.cube():
                                m_l0q[0].lock(pipe=tla.pipes.CUBE)
                                if share_k:
                                    m_l0q[1].lock(pipe=tla.pipes.CUBE)
                            stride = tla.Int32(1) if share_k else tla.Int32(len(score_stages))
                            batches = (pair_end - pair_begin + stride - 1) // stride
                            for batch_tile in tla.range(batches):
                                idx_base = batch_tile * stride
                                # Scale production is independent of score ownership.
                                # Refill only after MTE1 has copied the preceding scale out of L1.
                                with tla.vector():
                                    for scale_step in score_stages:
                                        scale_idx = idx_base + scale_step
                                        refill_idx = scale_idx + K_PREFETCH_SLOTS
                                        if (scale_step == 0 or not share_k) and refill_idx < pair_count:
                                            scale_pair = _stagger_pair(scale_idx, pair_begin, pair_count, pair_phase)
                                            refill = _stagger_pair(refill_idx, pair_begin, pair_count, pair_phase)
                                            for slot in (0, 1, 2, 3):
                                                if (
                                                    scale_idx % K_PREFETCH_SLOTS == slot
                                                    and tla.arch.sub_block_idx() == slot % 2
                                                ):
                                                    sv0, sv1, _, _ = _tile_pages(
                                                        table,
                                                        batch,
                                                        scale_pair,
                                                        pages,
                                                        physical_pages,
                                                    )
                                                    if sv0 or sv1:
                                                        tla.cross_core_wait_flag(
                                                            sf_free[slot // 2],
                                                            tla.pipes.MTE3,
                                                            aiv_id=slot % 2,
                                                        )
                                                    _prefetch_scale_pair(
                                                        scale_ub[slot // 2],
                                                        l1_sk[slot],
                                                        m_sf[slot // 2],
                                                        sk,
                                                        table,
                                                        batch,
                                                        refill,
                                                        pair_end,
                                                        pages,
                                                        physical_pages,
                                                        single_q_block,
                                                        sf_ready[slot // 2],
                                                        slot % 2,
                                                        SCALE_PAGE_STRIDE,
                                                    )

                                for target in (0, 1):
                                    if owner_phase == target:
                                        with tla.cube():
                                            group_sent = tla.Int32(0)
                                            for stage in score_stages:
                                                cube_idx = idx_base if share_k else idx_base + stage
                                                cube_pair = _stagger_pair(cube_idx, pair_begin, pair_count, pair_phase)
                                                cube_query = group_query + (stage * GROUP if share_k else 0)
                                                cube_qr = _smin(tla.Int32(GROUP), end - cube_query)
                                                cube_vis = kv if use_full else kv - (end - cube_query - cube_qr)
                                                if cube_pair < pair_end:
                                                    cv0, cv1, _, _ = _tile_pages(
                                                        table,
                                                        batch,
                                                        cube_pair,
                                                        pages,
                                                        physical_pages,
                                                    )
                                                    for k_bank in (0, 1):
                                                        k_select = target if share_k else cube_idx % 2
                                                        if k_select == k_bank:
                                                            if stage == 0 or not share_k:
                                                                for slot in (0, 1, 2, 3):
                                                                    if cube_idx % K_PREFETCH_SLOTS == slot:
                                                                        if cv0 or cv1:
                                                                            tla.cross_core_wait_flag(
                                                                                sf_ready[slot // 2],
                                                                                tla.pipes.MTE1,
                                                                                aiv_id=slot % 2,
                                                                            )
                                                                            _load_mx_k_to_l0b(
                                                                                l1_k[slot],
                                                                                l1_sk[slot],
                                                                                l0_k[k_bank],
                                                                                m_l1k[slot],
                                                                                m_l0k[k_bank],
                                                                            )
                                                                            if cube_idx + K_PREFETCH_SLOTS < pair_count:
                                                                                tla.cross_core_set_flag(
                                                                                    sf_free[slot // 2],
                                                                                    tla.pipes.MTE1,
                                                                                    aiv_id=slot % 2,
                                                                                )
                                                                        # MTE1 has released this L1 slot.
                                                                        _prefetch_pair(
                                                                            l1_k[slot],
                                                                            m_l1k[slot],
                                                                            k,
                                                                            table,
                                                                            batch,
                                                                            _stagger_pair(
                                                                                cube_idx + K_PREFETCH_SLOTS,
                                                                                pair_begin,
                                                                                pair_count,
                                                                                pair_phase,
                                                                            ),
                                                                            pair_end,
                                                                            pages,
                                                                            physical_pages,
                                                                            single_q_block,
                                                                            PAGE_STRIDE,
                                                                        )
                                                            if cv0 or cv1:
                                                                if cube_qr > 0 and cube_pair * TILE_N < cube_vis:
                                                                    for c_bank in (0, 1):
                                                                        c_select = stage if REUSE_K else k_bank
                                                                        if c_select == c_bank:
                                                                            for q_bank in (0, 1):
                                                                                q_select = stage if share_k else 0
                                                                                if q_select == q_bank:
                                                                                    _mx_mmad(
                                                                                        l0_c[c_bank],
                                                                                        l0_q[q_bank],
                                                                                        l0_k[k_bank],
                                                                                        m_l0k[k_bank],
                                                                                    )
                                                                            if group_sent == 0:
                                                                                tla.cross_core_wait_flag(
                                                                                    free, tla.pipes.FIX, aiv_id=target
                                                                                )
                                                                                group_sent = 1
                                                                            _send_mx_score(
                                                                                l0_c[c_bank],
                                                                                raw[stage],
                                                                                ready[stage],
                                                                                target,
                                                                            )

                                        with tla.vector():
                                            if tla.arch.sub_block_idx() == target:
                                                descriptions = tuple(
                                                    _mx_describe_stage(
                                                        table,
                                                        batch,
                                                        _stagger_pair(
                                                            idx_base if share_k else idx_base + index,
                                                            pair_begin,
                                                            pair_count,
                                                            pair_phase,
                                                        ),
                                                        pair_end,
                                                        group_query,
                                                        end,
                                                        kv,
                                                        pages,
                                                        physical_pages,
                                                        share_k,
                                                        index,
                                                        use_full,
                                                    )
                                                    for index in score_stages
                                                )
                                                active_count = tla.Int32(0)
                                                # Start reducing each tile as soon as Fixpipe publishes it.
                                                for stage in score_stages:
                                                    rp, _, rr, rv, rv0, rv1, rt0, rt1, ractive = descriptions[stage]
                                                    if ractive:
                                                        active_count = active_count + 1
                                                        tla.cross_core_wait_flag(
                                                            ready[stage], tla.pipes.VECTOR, aiv_id=target
                                                        )
                                                        reverse = rv0 and rv1 and rt0 > rt1
                                                        m_w.lock(pipe=tla.pipes.VECTOR)
                                                        m_key[stage].lock(pipe=tla.pipes.VECTOR)
                                                        if share_k:
                                                            _mx_owner_reduce(
                                                                raw[stage],
                                                                ws_ub[stage],
                                                                key_ub[stage],
                                                                rr,
                                                                rv,
                                                                rp,
                                                                rv0,
                                                                rv1,
                                                                reverse,
                                                                use_full,
                                                            )
                                                        else:
                                                            _mx_owner_reduce(
                                                                raw[stage],
                                                                ws_ub[0],
                                                                key_ub[stage],
                                                                rr,
                                                                rv,
                                                                rp,
                                                                rv0,
                                                                rv1,
                                                                reverse,
                                                                use_full,
                                                            )
                                                        m_key[stage].unlock(pipe=tla.pipes.VECTOR)
                                                        m_w.unlock(pipe=tla.pipes.VECTOR)
                                                if active_count > 0:
                                                    tla.cross_core_set_flag(free, tla.pipes.VECTOR, aiv_id=target)

                                                # Write keys after reducing this owner group.
                                                for stage in score_stages:
                                                    wp, wq, wr, wv, wv0, wv1, _, _, wactive = descriptions[stage]
                                                    if wactive:
                                                        m_key[stage].lock(pipe=tla.pipes.MTE3)
                                                        _write_owner(
                                                            keys,
                                                            key_ub[stage],
                                                            wq,
                                                            wr,
                                                            wv,
                                                            wp,
                                                            wv0,
                                                            wv1,
                                                            CAP,
                                                            use_full,
                                                        )
                                                        m_key[stage].unlock(pipe=tla.pipes.MTE3)
                                owner_phase = 1 - owner_phase
                            with tla.cube():
                                if share_k:
                                    m_l0q[1].unlock(pipe=tla.pipes.CUBE)
                                m_l0q[0].unlock(pipe=tla.pipes.CUBE)
                            group_base = group_base + pairs.to(tla.Int64)
                            group = group + 1
                    batch_begin = batch_end
                prev = end

    with tla.cube():
        tla.cross_core_wait_flag(free, tla.pipes.FIX, aiv_id=0)
        tla.cross_core_wait_flag(free, tla.pipes.FIX, aiv_id=1)
        tla.pipe_barrier(tla.pipes.ALL)
    with tla.vector():
        tla.pipe_barrier(tla.pipes.ALL)
