"""CATLASS PA128 MXFP8 score for 32 heads, GROUP=2/4 (TILE_M=64/128, TILE_N=256), 6Q/12Q L0A-resident K-reuse."""

from __future__ import annotations

from catlass import tla

from .kv_prefetch import (
    DIM,
    K_PREFETCH_SLOTS,
    MX_SCALES,
    PAGE,
    Q_CACHE_BLOCK,
    TILE_N,
    TOPK,
    _dcp_local_visible,
    _load_mx_k_to_l0b,
    _prefetch_pair,
    _prefetch_scale_pair,
    _smax,
    _smin,
    _stagger_pair,
    _tile_pages,
)

HEADS = 32
GROUP = 2
REUSE_Q = 6  # 3 tiles of GROUP=2 (TILE_M=64) = 24 KiB, all 3 permanently resident in 64 KiB L0A!
TILE_M = GROUP * HEADS  # 64
RAW_N_6Q = 256
_MX_UNIT_FLAG = 3


@tla.jit
def _live_pairs_group(rows, kv, groups, WIDTH: tla.Constexpr[int]):
    """Exact prefix of flattened (query supergroup, live page pair) tasks."""
    # Every period the number of live K tiles increases by three.
    PERIOD = TILE_N // WIDTH
    full = _smin(groups, rows // (3 * WIDTH))
    skip = _smin(full, _smax(tla.Int32(0), (rows - kv) // (3 * WIDTH)))
    count = full - skip
    prefix = tla.Int64(0)
    if count > 0:
        first = kv - rows + (3 * WIDTH) * (skip + 1) + TILE_N - 1
        q_full = (count // PERIOD).to(tla.Int64)
        rem = count % PERIOD
        base_q = (first // TILE_N).to(tla.Int64)
        base_r = ((first % TILE_N) // WIDTH).to(tla.Int64)
        prefix = q_full * (tla.Int64(PERIOD) * base_q + base_r + tla.Int64(PERIOD - 1)) + tla.Int64(
            3 * PERIOD // 2
        ) * q_full * (q_full - tla.Int64(1))
        tail_start = first.to(tla.Int64) + q_full * tla.Int64(768)
        for r in tla.range(rem):
            prefix = prefix + (tail_start + r.to(tla.Int64) * tla.Int64(3 * WIDTH)) // tla.Int64(TILE_N)
    if groups > full:
        prefix = prefix + ((kv + TILE_N - 1) // TILE_N).to(tla.Int64)
    return prefix


@tla.jit
def _mx_live_pairs_6q(rows, kv, groups, FULL_PREFIX: tla.Constexpr[bool], WIDTH: tla.Constexpr[int] = 2):
    count = tla.Int64(0)
    if FULL_PREFIX:
        count = groups.to(tla.Int64) * ((kv + TILE_N - 1) // TILE_N).to(tla.Int64)
    else:
        count = _live_pairs_group(rows, kv, groups, WIDTH)
    return count


@tla.extern(
    source=r"""
#include "c_api/asc_cube.h"
#include <cstdint>

extern "C" __aicore__ __attribute__((always_inline)) void catlass_init_fixpipe_nz2nd_64h() {
    asc_set_l0c2gm_nz2nd(1, 0, 0);
}
"""
)
def catlass_init_fixpipe_nz2nd_64h() -> None: ...


@tla.extern(
    source=r"""
#include "c_api/asc_cube.h"
#include <cstdint>

extern "C" __aicore__ __attribute__((always_inline)) void catlass_l0c2ub_bf16_relu_64x256_nobar(
    uint64_t dst_addr, uint64_t src_addr, int32_t owner) {
    asc_copy_l0c2ub(
        reinterpret_cast<__ubuf__ bfloat16_t *>(dst_addr),
        reinterpret_cast<__cc__ float *>(src_addr),
        256, 64, 256, 64,
        static_cast<int8_t>(owner),
        asc_dual_dst_mode::DUAL_DST_DISABLE,
        asc_unit_flag_mode::ENABLE_UPDATE,
        QuantMode_t::F322BF16,
        asc_relu_pre_mode::NORMAL,
        false, true, false, false);
}
"""
)
def catlass_l0c2ub_bf16_relu_64x256_nobar(
    dst: tla.Pointer[tla.BFloat16, tla.AddressSpace.ub],
    src: tla.Pointer[tla.Float32, tla.AddressSpace.l0c],
    owner: tla.Int32,
) -> None: ...


@tla.extern(
    source=r"""
#include "c_api/asc_cube.h"
#include <cstdint>

extern "C" __aicore__ __attribute__((always_inline)) void catlass_l0c2ub_bf16_relu_128x256_nobar(
    uint64_t dst_addr, uint64_t src_addr, int32_t owner) {
    asc_copy_l0c2ub(
        reinterpret_cast<__ubuf__ bfloat16_t *>(dst_addr),
        reinterpret_cast<__cc__ float *>(src_addr),
        256, 128, 256, 128,
        static_cast<int8_t>(owner),
        asc_dual_dst_mode::DUAL_DST_DISABLE,
        asc_unit_flag_mode::ENABLE_UPDATE,
        QuantMode_t::F322BF16,
        asc_relu_pre_mode::NORMAL,
        false, true, false, false);
}
"""
)
def catlass_l0c2ub_bf16_relu_128x256_nobar(
    dst: tla.Pointer[tla.BFloat16, tla.AddressSpace.ub],
    src: tla.Pointer[tla.Float32, tla.AddressSpace.l0c],
    owner: tla.Int32,
) -> None: ...


@tla.extern(
    source=r"""
#include "c_api/asc_simd.h"
#include <cstdint>

using namespace __cce_simd;

__simd_callee__ __attribute__((always_inline)) inline void catlass_mx_store_key_64h(
    __ubuf__ uint16_t *dst, vector_bfloat16_t value, vector_bool mask) {
    vector_int16_t bits = reinterpret_cast<vector_int16_t&>(value);
    vector_int16_t fill, sign_bit, flip, key;
    asc_shiftright_scalar(fill, bits, 15, mask);
    asc_duplicate_scalar(sign_bit, static_cast<int16_t>(-32768));
    asc_or(flip, fill, sign_bit, mask);
    asc_xor(key, bits, flip, mask);
    asc_storealign(dst, reinterpret_cast<vector_uint16_t&>(key), mask);
}

extern "C" __aicore__ __attribute__((always_inline)) void catlass_reduce_two_64h(
    uint64_t page0_addr, uint64_t page1_addr, uint64_t weight_addr, uint64_t key_addr) {
    constexpr int32_t page = 128;
    constexpr int32_t heads = 32;
    constexpr int32_t stride = 256;
    auto x0 = reinterpret_cast<__ubuf__ bfloat16_t *>(page0_addr);
    auto x1 = reinterpret_cast<__ubuf__ bfloat16_t *>(page1_addr);
    auto w_row0 = reinterpret_cast<__ubuf__ bfloat16_t *>(weight_addr);
    auto w_row1 = reinterpret_cast<__ubuf__ bfloat16_t *>(weight_addr) + heads;
    auto keys = reinterpret_cast<__ubuf__ uint16_t *>(key_addr);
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
    catlass_mx_store_key_64h(keys, a0, mask);
    catlass_mx_store_key_64h(keys + page, b0, mask);
    catlass_mx_store_key_64h(keys + 2 * page, c0, mask);
    catlass_mx_store_key_64h(keys + 3 * page, d0, mask);
}
"""
)
def catlass_reduce_two_64h(
    page0: tla.Pointer[tla.BFloat16, tla.AddressSpace.ub],
    page1: tla.Pointer[tla.BFloat16, tla.AddressSpace.ub],
    weights: tla.Pointer[tla.BFloat16, tla.AddressSpace.ub],
    keys: tla.Pointer[tla.UInt16, tla.AddressSpace.ub],
) -> None: ...


@tla.jit
def _reduce_group(raw, ws, keys, reverse, WIDTH: tla.Constexpr[int]):
    first = tla.Int32(PAGE) if reverse else tla.Int32(0)
    second = PAGE - first
    x0 = raw + first.to(tla.Int64)
    x1 = raw + second.to(tla.Int64)
    with tla.vec.func(mode="simd"):
        catlass_reduce_two_64h(x0, x1, ws, keys)
        if tla.const_expr(WIDTH == 4):
            catlass_reduce_two_64h(x0 + 2 * HEADS * TILE_N, x1 + 2 * HEADS * TILE_N, ws + 2 * HEADS, keys + 2 * TILE_N)


@tla.jit
def _send_mx_score_128_nobar(c_ptr, raw, ready, owner: tla.Constexpr[int], WIDTH: tla.Constexpr[int] = 2):
    # Direct hardware Fixpipe L0C->UB without AscendC's per-tile PipeBarrier<PIPE_FIX>() or set_loop3_para().
    if tla.const_expr(WIDTH == 4):
        catlass_l0c2ub_bf16_relu_128x256_nobar(raw, c_ptr, tla.Int32(owner))
    else:
        catlass_l0c2ub_bf16_relu_64x256_nobar(raw, c_ptr, tla.Int32(owner))
    tla.cross_core_set_flag(ready, tla.pipes.FIX, aiv_id=owner)


@tla.jit
def _write_scores(
    keys,
    src,
    query,
    qr,
    visible,
    pair,
    valid0,
    valid1,
    cap,
    WIDTH: tla.Constexpr[int],
    FULL_PREFIX: tla.Constexpr[bool] = False,
):
    page = pair * 2
    begin = query.to(tla.Int64) * cap.to(tla.Int64) + page.to(tla.Int64) * tla.Int64(PAGE)
    if qr == WIDTH and valid0 and valid1 and (page + 1) * PAGE < (visible if FULL_PREFIX else visible - (WIDTH - 1)):
        gm_layout = tla.make_layout(tla.make_shape(WIDTH, TILE_N), tla.make_stride(cap, 1), layoutTag=tla.arch.RowMajor)
        ub_layout = tla.make_layout(
            tla.make_shape(WIDTH, TILE_N), tla.make_stride(TILE_N, 1), layoutTag=tla.arch.RowMajor
        )
        tla.copy(tla.make_tensor(keys.ptr + begin, gm_layout), tla.make_tensor(src, ub_layout))
    else:
        layout = tla.make_layout(tla.make_shape(PAGE), tla.make_stride(1), layoutTag=tla.arch.RowMajor)
        for row in tla.range(qr):
            row_vis = visible if FULL_PREFIX else visible - (qr - 1 - row)
            row_begin = begin + row.to(tla.Int64) * cap.to(tla.Int64)
            for half in (0, 1):
                valid = valid0 if half == 0 else valid1
                if valid and (page + half) * PAGE < row_vis:
                    tla.copy(
                        tla.make_tensor(keys.ptr + row_begin + half * PAGE, layout),
                        tla.make_tensor(src + row * TILE_N + half * PAGE, layout),
                    )


@tla.jit
def _step_pair_6q(
    idx,
    pair_begin,
    pair_count,
    pair_phase,
    pair_end,
    batch,
    pages,
    physical_pages,
    single_q_block,
    group_query,
    group_rows,
    end,
    kv,
    CAP,
    k,
    sk,
    table,
    keys,
    l1_k,
    l1_sk,
    l0_q,
    l0_k,
    l0_c,
    l0c_ptrs,
    raw,
    scale_ub,
    key_ub,
    ws_ub,
    m_l1k,
    m_l0k,
    m_w,
    m_key,
    m_sf,
    ready,
    free,
    sf_ready,
    sf_free,
    SLOT: tla.Constexpr[int],
    K_BANK: tla.Constexpr[int],
    PAGE_STRIDE: tla.Constexpr[int],
    SCALE_STRIDE: tla.Constexpr[int],
    WIDTH: tla.Constexpr[int],
    FULL_PREFIX: tla.Constexpr[bool],
):
    """Execute one K page-pair with compile-time SLOT, K_BANK, C_BANK, AIV, and RB."""
    cur_pair = _stagger_pair(idx, pair_begin, pair_count, pair_phase)
    refill_idx = idx + K_PREFETCH_SLOTS
    SF_SLOT = SLOT // 2
    SF_AIV = SLOT % 2
    min_row_vis = kv if FULL_PREFIX else kv - (end - group_query - 1)
    # The selector clips each row to its true length. Match _write_scores:
    # the fast DMA is valid once both pages intersect every query row.
    full_vis_pair = group_rows == (3 * WIDTH) and cur_pair * TILE_N + PAGE < min_row_vis

    with tla.cube():
        cv0, cv1, _, _ = _tile_pages(table, batch, cur_pair, pages, physical_pages)
        if cv0 or cv1:
            tla.cross_core_wait_flag(sf_ready[SF_SLOT], tla.pipes.MTE1, aiv_id=SF_AIV)
            _load_mx_k_to_l0b(
                l1_k[SLOT],
                l1_sk[SLOT],
                l0_k[K_BANK],
                m_l1k[SLOT],
                m_l0k[K_BANK],
            )
            if refill_idx < pair_count:
                tla.cross_core_set_flag(sf_free[SF_SLOT], tla.pipes.MTE1, aiv_id=SF_AIV)
        if refill_idx < pair_count:
            _prefetch_pair(
                l1_k[SLOT],
                m_l1k[SLOT],
                k,
                table,
                batch,
                _stagger_pair(refill_idx, pair_begin, pair_count, pair_phase),
                pair_end,
                pages,
                physical_pages,
                single_q_block,
                PAGE_STRIDE,
            )
        if cv0 or cv1:
            m_l0k[K_BANK].lock(pipe=tla.pipes.CUBE)
            if full_vis_pair:
                for qslot in (0, 1, 2):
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
                for qslot in (0, 1, 2):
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

    # Single deduplicated _tile_pages lookup on Vector: refill SF[idx+2] FIRST (keeps Cube MTE1 fed), then reduce
    # cur_pair!
    with tla.vector():
        rv0, rv1, rt0, rt1 = _tile_pages(table, batch, cur_pair, pages, physical_pages)
        if refill_idx < pair_count and tla.arch.sub_block_idx() == SF_AIV:
            refill_pair = _stagger_pair(refill_idx, pair_begin, pair_count, pair_phase)
            if rv0 or rv1:
                tla.cross_core_wait_flag(sf_free[SF_SLOT], tla.pipes.MTE3, aiv_id=SF_AIV)
            _prefetch_scale_pair(
                scale_ub[SF_SLOT],
                l1_sk[SLOT],
                m_sf[SF_SLOT],
                sk,
                table,
                batch,
                refill_pair,
                pair_end,
                pages,
                physical_pages,
                single_q_block,
                sf_ready[SF_SLOT],
                SF_AIV,
                SCALE_STRIDE,
            )

        if rv0 or rv1:
            reverse = rv0 and rv1 and rt0 > rt1
            if full_vis_pair and rv0 and rv1:
                gm_layout = tla.make_layout(
                    tla.make_shape(WIDTH, TILE_N), tla.make_stride(CAP, 1), layoutTag=tla.arch.RowMajor
                )
                ub_layout = tla.make_layout(
                    tla.make_shape(WIDTH, TILE_N), tla.make_stride(TILE_N, 1), layoutTag=tla.arch.RowMajor
                )
                pair_off = cur_pair.to(tla.Int64) * tla.Int64(TILE_N)
                for qslot in (0, 1, 2):
                    TILE_MOD = (SLOT * 3 + qslot) % 4
                    AIV = TILE_MOD % 2
                    RB = TILE_MOD // 2
                    if tla.arch.sub_block_idx() == AIV:
                        v_query = group_query + qslot * WIDTH
                        tla.cross_core_wait_flag(ready[RB], tla.pipes.VECTOR, aiv_id=AIV)
                        m_w.lock(pipe=tla.pipes.VECTOR)
                        m_key[RB].lock(pipe=tla.pipes.VECTOR)
                        _reduce_group(raw[RB], ws_ub[qslot], key_ub[RB], reverse, WIDTH)
                        m_key[RB].unlock(pipe=tla.pipes.VECTOR)
                        m_w.unlock(pipe=tla.pipes.VECTOR)
                        tla.cross_core_set_flag(free[RB], tla.pipes.VECTOR, aiv_id=AIV)

                        m_key[RB].lock(pipe=tla.pipes.MTE3)
                        begin = v_query.to(tla.Int64) * CAP.to(tla.Int64) + pair_off
                        tla.copy(
                            tla.make_tensor(keys.ptr + begin, gm_layout),
                            tla.make_tensor(key_ub[RB], ub_layout),
                        )
                        m_key[RB].unlock(pipe=tla.pipes.MTE3)
            else:
                for qslot in (0, 1, 2):
                    TILE_MOD = (SLOT * 3 + qslot) % 4
                    AIV = TILE_MOD % 2
                    RB = TILE_MOD // 2
                    if tla.arch.sub_block_idx() == AIV:
                        v_query = group_query + qslot * WIDTH
                        v_qr = _smin(tla.Int32(WIDTH), end - v_query)
                        v_vis = kv if FULL_PREFIX else kv - (end - v_query - v_qr)
                        if v_qr > 0 and cur_pair * TILE_N < v_vis:
                            tla.cross_core_wait_flag(ready[RB], tla.pipes.VECTOR, aiv_id=AIV)
                            m_w.lock(pipe=tla.pipes.VECTOR)
                            m_key[RB].lock(pipe=tla.pipes.VECTOR)
                            _reduce_group(raw[RB], ws_ub[qslot], key_ub[RB], reverse, WIDTH)
                            m_key[RB].unlock(pipe=tla.pipes.VECTOR)
                            m_w.unlock(pipe=tla.pipes.VECTOR)
                            tla.cross_core_set_flag(free[RB], tla.pipes.VECTOR, aiv_id=AIV)

                            m_key[RB].lock(pipe=tla.pipes.MTE3)
                            _write_scores(
                                keys,
                                key_ub[RB],
                                v_query,
                                v_qr,
                                v_vis,
                                cur_pair,
                                rv0,
                                rv1,
                                CAP,
                                WIDTH,
                                FULL_PREFIX,
                            )
                            m_key[RB].unlock(pipe=tla.pipes.MTE3)


@tla.kernel
def qli_v4_score_mxfp8_splitn(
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
    PAGE_STRIDE: tla.Constexpr[int],
    SCALE_STRIDE: tla.Constexpr[int],
    WIDTH: tla.Constexpr[int],
    FULL_PREFIX: tla.Constexpr[bool] = False,
    W_FP32: tla.Constexpr[bool] = False,
    IS_DCP: tla.Constexpr[bool] = False,
) -> None:
    """HEADS = 32 MXFP8 score: raw no-barrier Fixpipe, 3-slot pipelined Q/K/SF prologue, 4-way unrolled hot loop."""
    min_keys = 1 if (FULL_PREFIX or IS_DCP) else TOPK + 1
    use_full = FULL_PREFIX or IS_DCP
    assert WORKERS > 0
    dtype = tla.Float8E4M3FN

    # Three L1 Q/scale slots feed the resident L0A tiles.
    l1q_ptrs = tuple(tla.allocate((WIDTH * HEADS) * DIM, dtype, tla.AddressSpace.l1, 512) for _ in (0, 1, 2))
    l1sq_ptrs = tuple(
        tla.allocate((WIDTH * HEADS) * MX_SCALES, tla.Float8E8M0, tla.AddressSpace.l1, 512) for _ in (0, 1, 2)
    )
    l1k_ptrs = tuple(tla.allocate(TILE_N * DIM, dtype, tla.AddressSpace.l1, 512) for _ in (0, 1, 2, 3))
    l1sk_ptrs = tuple(tla.allocate(MX_SCALES * TILE_N, tla.Float8E8M0, tla.AddressSpace.l1, 512) for _ in (0, 1, 2, 3))

    l0q_ptrs = tuple(tla.allocate((WIDTH * HEADS) * DIM, dtype, tla.AddressSpace.l0a, 1024) for _ in (0, 1, 2))
    l0k_ptrs = tuple(tla.allocate(TILE_N * DIM, dtype, tla.AddressSpace.l0b, 1024) for _ in (0, 1))
    l0c_ptrs = tuple(tla.allocate((WIDTH * HEADS) * TILE_N, tla.Float32, tla.AddressSpace.l0c, 1024) for _ in (0, 1))

    # Bank-staggered UB raw buffers: offset raw[1] by +128 BF16 (256B) to avoid UB bank conflicts with raw[0]
    raw_pool = tla.allocate(2 * (WIDTH * HEADS) * RAW_N_6Q + 128, tla.BFloat16, tla.AddressSpace.ub, 256)
    raw = (raw_pool, raw_pool + (WIDTH * HEADS) * RAW_N_6Q + 128)
    scale_ub = tuple(tla.allocate(MX_SCALES * TILE_N, tla.UInt8, tla.AddressSpace.ub, 256) for _ in (0, 1))
    key_ub = tuple(tla.allocate(WIDTH * TILE_N, tla.UInt16, tla.AddressSpace.ub, 256) for _ in (0, 1))
    # One contiguous weight region for all three query tiles.
    ws_pool = tla.allocate((3 * WIDTH) * HEADS, tla.BFloat16, tla.AddressSpace.ub, 256)
    ws_f32_pool = (
        tla.allocate((3 * WIDTH) * HEADS, tla.Float32, tla.AddressSpace.ub, 256) if tla.const_expr(W_FP32) else None
    )
    ws_ub = (ws_pool, ws_pool + (WIDTH * HEADS), ws_pool + 2 * (WIDTH * HEADS))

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

    m_l1q = (tla.mutex("v4h64_l1q0", id=0), tla.mutex("v4h64_l1q1", id=4), tla.mutex("v4h64_l1q2", id=12))
    m_l1k = (
        tla.mutex("v4h64_l1k0", id=1),
        tla.mutex("v4h64_l1k1", id=10),
        tla.mutex("v4h64_l1k2", id=14),
        tla.mutex("v4h64_l1k3", id=15),
    )
    m_l0q = tla.mutex("v4h64_l0q", id=2)
    m_l0k = (tla.mutex("v4h64_l0k0", id=3), tla.mutex("v4h64_l0k1", id=11))
    m_w = tla.mutex("v4h64_weights", id=5)
    m_key = (tla.mutex("v4h64_key0", id=6), tla.mutex("v4h64_key1", id=7))

    ready = (tla.cross_flag("v4h64_ready0", mode=4), tla.cross_flag("v4h64_ready1", mode=4))
    free = (tla.cross_flag("v4h64_free0", mode=4), tla.cross_flag("v4h64_free1", mode=4))

    m_sf = (tla.mutex("v4h64_scale0", id=8), tla.mutex("v4h64_scale1", id=9))
    sf_ready = (tla.cross_flag("v4h64_scale_ready0", mode=4), tla.cross_flag("v4h64_scale_ready1", mode=4))
    sf_free = (tla.cross_flag("v4h64_scale_free0", mode=4), tla.cross_flag("v4h64_scale_free1", mode=4))

    # Configure Fixpipe NZ2ND LOOP3_PARA ONCE per kernel (eliminates per-tile SPR write + PipeBarrier<PIPE_FIX>)
    with tla.cube():
        catlass_init_fixpipe_nz2nd_64h()

    with tla.vector():
        for init_rb in (0, 1):
            tla.cross_core_set_flag(free[init_rb], tla.pipes.VECTOR, aiv_id=0)
            tla.cross_core_set_flag(free[init_rb], tla.pipes.VECTOR, aiv_id=1)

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
            if check_rows <= (3 * WIDTH):
                bp = ((check_kv + TILE_N - 1) // TILE_N).to(tla.Int64)
            else:
                bp = _mx_live_pairs_6q(
                    check_rows, check_kv, (check_rows + (3 * WIDTH) - 1) // (3 * WIDTH), use_full, WIDTH
                )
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
        per_worker = total // workers64
        extra = total % workers64
        work_begin = worker * per_worker + _smin(worker, extra)
        work_end = work_begin + per_worker
        if worker < extra:
            work_end = work_end + tla.Int64(1)
        b_start = tla.Int32(0)
        b_stop = B
        batch_begin = tla.Int64(0)
        prev = tla.Int32(0)
        rr_wpb = tla.Int32(0)
        rr_sub = tla.Int32(0)
        if uniform != 0 and B > 0 and WORKERS % B == 0:
            wpb = workers64 // B.to(tla.Int64)
            b_id = worker // wpb
            sub_w = worker % wpb
            pw = first_pairs // wpb
            ex = first_pairs % wpb
            work_begin = b_id * first_pairs + sub_w * pw + _smin(sub_w, ex)
            work_end = work_begin + pw
            if sub_w < ex:
                work_end = work_end + tla.Int64(1)
            b_start = b_id.to(tla.Int32)
            b_stop = b_start + tla.Int32(1)
            batch_begin = b_id * first_pairs
            rr_wpb = wpb.to(tla.Int32)
            rr_sub = sub_w.to(tla.Int32)
            if b_start > 0:
                prev = qend[b_start - tla.Int32(1)]
        elif uniform != 0 and B > WORKERS and B % WORKERS == 0:
            bpw = B // tla.Int32(WORKERS)
            b_start = worker.to(tla.Int32) * bpw
            b_stop = b_start + bpw
            batch_begin = b_start.to(tla.Int64) * first_pairs
            work_begin = batch_begin
            work_end = b_stop.to(tla.Int64) * first_pairs
            if b_start > 0:
                prev = qend[b_start - tla.Int32(1)]

        if work_begin < work_end and worker < workers64:
            for batch in tla.range(b_start, b_stop, 1):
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
                    # Keep the small Q6 working set in L2 across decode steps.
                    if rows == 6 and B >= 2 and B <= 4 and CAP == 131072:
                        single_q_block = tla.Int32(0)
                    groups = (rows + (3 * WIDTH) - 1) // (3 * WIDTH)
                    batch_pairs = (
                        ((kv + TILE_N - 1) // TILE_N).to(tla.Int64)
                        if rows <= (3 * WIDTH)
                        else _mx_live_pairs_6q(rows, kv, groups, use_full, WIDTH)
                    )
                    batch_end = batch_begin + batch_pairs
                    if batch_end > work_begin and batch_end > batch_begin:
                        local_begin = _smax(work_begin, batch_begin) - batch_begin
                        local_end = _smin(work_end, batch_end) - batch_begin
                        rr_mode = tla.Int32(0)
                        group = tla.Int32(0)
                        group_base = tla.Int64(0)
                        group_step = tla.Int32(1)
                        rr_min_g = rr_wpb * tla.Int32(2)
                        # Keep page-pair balancing for long contexts using streaming TopK.
                        if kv < 32768 and rr_wpb > 0 and groups >= rr_min_g:
                            # Balanced round-robin group scheduling for Prefill: eliminates causal-triangle
                            # worker-0 straggler imbalance, skips visible<=TOPK groups, and shares K in L2!
                            rr_mode = tla.Int32(1)
                            start_g = tla.Int32(0)
                            if not use_full:
                                start_g = _smax(tla.Int32(0), (rows - kv + tla.Int32(TOPK)) // tla.Int32(3 * WIDTH))
                            group = start_g + rr_sub
                            group_step = rr_wpb
                        elif groups > 1:
                            lo = tla.Int32(0)
                            hi = groups
                            while lo < hi:
                                mid = lo + (hi - lo) // 2
                                if _mx_live_pairs_6q(rows, kv, mid + 1, use_full, WIDTH) <= local_begin:
                                    lo = mid + 1
                                else:
                                    hi = mid
                            group = lo
                            group_base = _mx_live_pairs_6q(rows, kv, group, use_full, WIDTH)
                        while (rr_mode != 0 and group < groups) or (rr_mode == 0 and group_base < local_end):
                            group_query = prev + group * (3 * WIDTH)
                            group_rows = _smin(tla.Int32(3 * WIDTH), end - group_query)
                            group_visible = kv if use_full else kv - (end - group_query - group_rows)
                            pages = (group_visible + PAGE - 1) // PAGE
                            pairs = (pages + 1) // 2
                            pair_begin = tla.Int32(0)
                            pair_end = pairs
                            if rr_mode == 0:
                                pair_begin = _smax(local_begin - group_base, tla.Int64(0)).to(tla.Int32)
                                pair_end = _smin(local_end - group_base, pairs.to(tla.Int64)).to(tla.Int32)
                            pair_count = pair_end - pair_begin
                            # In decode (rows <= 6), workers own disjoint K pages: skip pair_phase stagger modulo!
                            pair_phase = tla.Int32(0)
                            if groups > 1 and pair_count > 1:
                                pair_phase = ((worker * tla.Int64(37)) % pair_count.to(tla.Int64)).to(tla.Int32)

                            # Pipelined prologue:
                            # 1) Cube MTE2 issues Q[0], K[0], Q[1], Q[2], K[1..3] in one burst (no serial MTE1 wait!)
                            # 2) Vector primes SF[0]/SF[1] FIRST (critical path!), then loads all weights in 1 DMA,
                            # then SF[2]/SF[3]!
                            with tla.cube():
                                for qslot in (0, 1, 2):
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
                                for qslot_m1 in (0, 1, 2):
                                    query_m1 = group_query + qslot_m1 * WIDTH
                                    if query_m1 < end:
                                        m_l1q[qslot_m1].lock(pipe=tla.pipes.MTE1)
                                        tla.copy(l0_q[qslot_m1], l1_q[qslot_m1], scale=l1_sq[qslot_m1])
                                        m_l1q[qslot_m1].unlock(pipe=tla.pipes.MTE1)
                                m_l0q.unlock(pipe=tla.pipes.MTE1)

                            with tla.vector():
                                # Critical path first: prime SF[0] (AIV0) and SF[1] (AIV1) BEFORE weights!
                                for sf_p0 in (0, 1):
                                    if tla.arch.sub_block_idx() == sf_p0:
                                        _prefetch_scale_pair(
                                            scale_ub[0],
                                            l1_sk[sf_p0],
                                            m_sf[0],
                                            sk,
                                            table,
                                            batch,
                                            _stagger_pair(tla.Int32(sf_p0), pair_begin, pair_count, pair_phase),
                                            pair_end,
                                            pages,
                                            physical_pages,
                                            single_q_block,
                                            sf_ready[0],
                                            sf_p0,
                                            SCALE_STRIDE,
                                        )
                                # Load the group weights in one DMA (cast FP32->BF16 in UB if needed).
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
                                        tla.make_shape((3 * WIDTH) * HEADS),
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
                                        for wc in tla.range_constexpr(0, ((3 * WIDTH) * HEADS) // 64, 1):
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
                                # Prime SF[2] (AIV0) and SF[3] (AIV1)
                                for sf_p1 in (2, 3):
                                    if tla.arch.sub_block_idx() == sf_p1 % 2:
                                        _prefetch_scale_pair(
                                            scale_ub[1],
                                            l1_sk[sf_p1],
                                            m_sf[1],
                                            sk,
                                            table,
                                            batch,
                                            _stagger_pair(tla.Int32(sf_p1), pair_begin, pair_count, pair_phase),
                                            pair_end,
                                            pages,
                                            physical_pages,
                                            single_q_block,
                                            sf_ready[1],
                                            sf_p1 % 2,
                                            SCALE_STRIDE,
                                        )

                            with tla.cube():
                                m_l0q.lock(pipe=tla.pipes.CUBE)

                            # 4-way unrolled hot loop: SLOT, K_BANK, C_BANK, AIV, RB are all compile-time constants!
                            quads = pair_count // 4
                            for q_idx in tla.range(quads):
                                base_idx = q_idx * 4
                                for slot in (0, 1, 2, 3):
                                    _step_pair_6q(
                                        base_idx + slot,
                                        pair_begin,
                                        pair_count,
                                        pair_phase,
                                        pair_end,
                                        batch,
                                        pages,
                                        physical_pages,
                                        single_q_block,
                                        group_query,
                                        group_rows,
                                        end,
                                        kv,
                                        CAP,
                                        k,
                                        sk,
                                        table,
                                        keys,
                                        l1_k,
                                        l1_sk,
                                        l0_q,
                                        l0_k,
                                        l0_c,
                                        l0c_ptrs,
                                        raw,
                                        scale_ub,
                                        key_ub,
                                        ws_ub,
                                        m_l1k,
                                        m_l0k,
                                        m_w,
                                        m_key,
                                        m_sf,
                                        ready,
                                        free,
                                        sf_ready,
                                        sf_free,
                                        slot,
                                        slot % 2,
                                        PAGE_STRIDE,
                                        SCALE_STRIDE,
                                        WIDTH,
                                        use_full,
                                    )

                            # Tail (0..3 remaining pairs)
                            tail_base = quads * 4
                            for tail_slot in (0, 1, 2):
                                if tail_base + tail_slot < pair_count:
                                    _step_pair_6q(
                                        tail_base + tail_slot,
                                        pair_begin,
                                        pair_count,
                                        pair_phase,
                                        pair_end,
                                        batch,
                                        pages,
                                        physical_pages,
                                        single_q_block,
                                        group_query,
                                        group_rows,
                                        end,
                                        kv,
                                        CAP,
                                        k,
                                        sk,
                                        table,
                                        keys,
                                        l1_k,
                                        l1_sk,
                                        l0_q,
                                        l0_k,
                                        l0_c,
                                        l0c_ptrs,
                                        raw,
                                        scale_ub,
                                        key_ub,
                                        ws_ub,
                                        m_l1k,
                                        m_l0k,
                                        m_w,
                                        m_key,
                                        m_sf,
                                        ready,
                                        free,
                                        sf_ready,
                                        sf_free,
                                        tail_slot,
                                        tail_slot % 2,
                                        PAGE_STRIDE,
                                        SCALE_STRIDE,
                                        WIDTH,
                                        use_full,
                                    )

                            with tla.cube():
                                m_l0q.unlock(pipe=tla.pipes.CUBE)
                            group_base = group_base + pairs.to(tla.Int64)
                            group = group + group_step
                    batch_begin = batch_end
                prev = end

    with tla.cube():
        for end_rb in (0, 1):
            tla.cross_core_wait_flag(free[end_rb], tla.pipes.FIX, aiv_id=0)
            tla.cross_core_wait_flag(free[end_rb], tla.pipes.FIX, aiv_id=1)
        tla.pipe_barrier(tla.pipes.ALL)
    with tla.vector():
        tla.pipe_barrier(tla.pipes.ALL)
