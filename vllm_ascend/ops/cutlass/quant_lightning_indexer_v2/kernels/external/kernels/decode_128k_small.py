"""Catlass DSL decode 128k small for GLM QLI on Ascend 950."""

from __future__ import annotations

import catlass.tla as tla

MX_SCALE_GROUP_NUM = 32
WEIGHT_ROW_OFFSETS = (0, 128, 512, 640)  # BF16 elements

# ---- TopK 常量（全部与 max_k 无关） ---------------------------------------
CHUNK = 128  # 一次向量处理的元素数
N_BINS = 256  # 8-bit 直方图 bin 数
SIMT_THREADS = 256
MAX_SHARE = 8


# =========================================================================
# S1: QK + per-head ReLU 加权 BF16 归约
# =========================================================================
@tla.jit
def _store_score_row(scores, row, acc, zero, mask):
    # Canonicalize signed zero so the radix order agrees with BF16 comparisons.
    tla.tile_view(scores, tla.make_shape(1, 128), tla.make_coord(row, 0)).store(
        tla.add(acc, zero, mask=mask),
        mask=mask,
    )


@tla.jit
def _reduce_score_page(raw, weights, score_full, raw_pitch, query_heads, tile_rows):
    lanes = tla.make_layout(tla.make_shape(128), tla.make_stride(1))
    single = tla.make_layout(tla.make_shape(1), tla.make_stride(1))
    row_stride = query_heads * raw_pitch
    dot0 = raw
    dot1 = raw + row_stride
    dot2 = raw + row_stride * 2
    dot3 = raw + row_stride * 3
    wgt0 = weights + WEIGHT_ROW_OFFSETS[0]
    wgt1 = weights + WEIGHT_ROW_OFFSETS[1]
    wgt2 = weights + WEIGHT_ROW_OFFSETS[2]
    wgt3 = weights + WEIGHT_ROW_OFFSETS[3]
    with tla.vec.func(mode="simd"):
        mask = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.BFloat16)
        zero = tla.full(0.0, tla.BFloat16)
        broadcast = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B16)
        acc0 = zero
        acc1 = zero
        acc2 = zero
        acc3 = zero
        # Interleave QK and weight loads from independent query rows.
        for part in tla.range(0, query_heads // 2, 1):
            for step in tla.range_constexpr(0, 2, 1):
                head = part * 2 + step
                dot_offset = head * raw_pitch
                d0 = tla.make_tensor(dot0 + dot_offset, lanes).load()
                if tla.const_expr(tile_rows >= 4):
                    w1 = tla.make_tensor(wgt1 + head, single).load(params=broadcast)
                if tla.const_expr(tile_rows >= 6):
                    d2 = tla.make_tensor(dot2 + dot_offset, lanes).load()
                w0 = tla.make_tensor(wgt0 + head, single).load(params=broadcast)
                if tla.const_expr(tile_rows >= 4):
                    d1 = tla.make_tensor(dot1 + dot_offset, lanes).load()
                if tla.const_expr(tile_rows >= 8):
                    w3 = tla.make_tensor(wgt3 + head, single).load(params=broadcast)
                    d3 = tla.make_tensor(dot3 + dot_offset, lanes).load()
                if tla.const_expr(tile_rows >= 6):
                    w2 = tla.make_tensor(wgt2 + head, single).load(params=broadcast)
                acc0 = tla.arch.mul_inplace_add(acc0, d0, w0, mask=mask)
                if tla.const_expr(tile_rows >= 4):
                    acc1 = tla.arch.mul_inplace_add(acc1, d1, w1, mask=mask)
                if tla.const_expr(tile_rows >= 6):
                    acc2 = tla.arch.mul_inplace_add(acc2, d2, w2, mask=mask)
                if tla.const_expr(tile_rows >= 8):
                    acc3 = tla.arch.mul_inplace_add(acc3, d3, w3, mask=mask)
        _store_score_row(score_full, 0, acc0, zero, mask)
        if tla.const_expr(tile_rows >= 4):
            _store_score_row(score_full, 1, acc1, zero, mask)
        if tla.const_expr(tile_rows >= 6):
            _store_score_row(score_full, 2, acc2, zero, mask)
        if tla.const_expr(tile_rows >= 8):
            _store_score_row(score_full, 3, acc3, zero, mask)


_FIX_SOURCE = r"""
#include "kernel_operator.h"

extern "C" {
[aicore] __attribute__((always_inline)) void qli_init_fix() {
  // One NZ-to-ND tile, with no batch offsets. Set once for the cube loop.
  set_loop3_para(1ULL);
  AscendC::PipeBarrier<PIPE_FIX>();
}

[aicore] __attribute__((always_inline)) void qli_fix_bf16(
    uint64_t dst_addr, uint64_t src_addr, int32_t n, int32_t pitch,
    int32_t m0, int32_t m1, int32_t src_stride) {
  auto dst = reinterpret_cast<__ubuf__ bfloat16_t*>(dst_addr);
  auto src = reinterpret_cast<__cc__ float*>(src_addr);
  constexpr uint64_t quant_mode = static_cast<uint64_t>(QuantMode_t::F322BF16);
  copy_matrix_cc_to_ub(
      dst, src, 0, n, m0, pitch, src_stride, 0, false, 0, 0,
      quant_mode, 1, false, true, 0, 0, false, false, 0, false, false,
      false, false, false, false);
  if (m1 > 0) {
    // L0C stores M in 16-column fractal rows.
    copy_matrix_cc_to_ub(
        dst, src + m0 * 16, 0, n, m1, pitch, src_stride, 0, true, 0, 0,
        quant_mode, 1, false, true, 0, 0, false, false, 0, false, false,
        false, false, false, false);
  }
}
}
"""


@tla.extern(source=_FIX_SOURCE, name="qli_init_fix")
def _init_fix() -> None: ...


@tla.extern(source=_FIX_SOURCE, name="qli_fix_bf16")
def _fix_to_aivs(
    dst: tla.Pointer[tla.BFloat16, tla.AddressSpace.ub],
    src: tla.Pointer[tla.Float32, tla.AddressSpace.l0c],
    n: tla.Int32,
    pitch: tla.Int32,
    m0: tla.Int32,
    m1: tla.Int32,
    src_stride: tla.Int32,
) -> None: ...


BLOCK_CHUNKS = 32
BLOCK_ELEMS = BLOCK_CHUNKS * CHUNK
# Each hardware CDF is i16. Widen after at most 16384 keys.
HIST_BLOCKS = 4


@tla.jit
def _load_score_block(load_t, scores_row, key_block, max_k, block_elems=BLOCK_ELEMS):
    tail = max_k % block_elems
    if tail > 0 and key_block == max_k // block_elems:
        tile = tla.make_shape(tail)
        tla.copy(
            tla.tile_view(load_t, tile, tla.make_coord(0)),
            tla.make_tensor(
                scores_row.ptr + key_block * block_elems,
                tla.make_layout(tile, tla.make_stride(1)),
            ),
        )
    else:
        tla.copy(
            load_t,
            tla.tile_view(scores_row, tla.make_shape(block_elems), tla.make_coord(key_block)),
        )
    tla.pipe_barrier(tla.pipes.ALL)


@tla.jit
def _score_key(bits):
    sign = tla.full(-32768, tla.Int16).bitcast(tla.UInt16)
    return tla.where(tla.cmp(bits, sign, "ge"), tla.bitwise_not(bits), tla.bitwise_xor(bits, sign))


@tla.jit
def _accumulate_cdf(load_t, hist_t, vis, base, high_bin, digit, complete):
    with tla.vec.func(mode="simd"):
        half = tla.create_mask(pattern=tla.mask.H, dtype=tla.UInt8)
        high_i16 = tla.full(high_bin.to(tla.Int16), tla.Int16)
        match_high = tla.where(
            half,
            tla.pack(high_i16, part=tla.RegPart.LOW),
            tla.pack(high_i16, part=tla.RegPart.HIGH),
        )
        low_view = tla.tile_view(hist_t, tla.make_shape(CHUNK), tla.make_coord(0))
        high_view = tla.tile_view(hist_t, tla.make_shape(CHUNK), tla.make_coord(1))
        cdf0 = low_view.load()
        cdf1 = high_view.load()
        params0 = tla.params.HistogramsParams(
            mode=tla.params.HistogramsBinType.BIN0, type=tla.params.HistogramsType.ACCUMULATE
        )
        params1 = tla.params.HistogramsParams(
            mode=tla.params.HistogramsBinType.BIN1, type=tla.params.HistogramsType.ACCUMULATE
        )
        for pair in tla.range_constexpr(0, BLOCK_CHUNKS // 2, 1):
            score0 = tla.tile_view(load_t, tla.make_shape(CHUNK), tla.make_coord(2 * pair)).load()
            score1 = tla.tile_view(load_t, tla.make_shape(CHUNK), tla.make_coord(2 * pair + 1)).load()
            key0 = _score_key(score0.bitcast(tla.UInt16)).bitcast(tla.Int16)
            key1 = _score_key(score1.bitcast(tla.UInt16)).bitcast(tla.Int16)
            high = tla.where(
                half,
                tla.pack(tla.shift_right(key0, 8), part=tla.RegPart.LOW),
                tla.pack(tla.shift_right(key1, 8), part=tla.RegPart.HIGH),
            )
            if tla.const_expr(complete):
                valid = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.UInt8)
            else:
                width = vis - base - 2 * pair * CHUNK
                if width > 2 * CHUNK:
                    width = 2 * CHUNK
                if width < 0:
                    width = 0
                valid, _ = tla.update_mask(width, tla.UInt8)
            if digit == 0:
                cdf0 = tla.histograms(high, cdf0, params0, mask=valid)
                cdf1 = tla.histograms(high, cdf1, params1, mask=valid)
            else:
                low = tla.where(half, tla.pack(key0, part=tla.RegPart.LOW), tla.pack(key1, part=tla.RegPart.HIGH))
                hit = tla.bitwise_and(valid, tla.cmp(high, match_high, "eq"))
                cdf0 = tla.histograms(low, cdf0, params0, mask=hit)
                cdf1 = tla.histograms(low, cdf1, params1, mask=hit)
        low_view.store(cdf0)
        high_view.store(cdf1)
    tla.pipe_barrier(tla.pipes.ALL)


@tla.jit
def _radix_cdf(
    load_t,
    hist_t,
    cdf_t,
    scores_row,
    first,
    last,
    vis,
    high_bin,
    digit,
    max_k,
    cached=False,
    cache_first=0,
):
    if tla.const_expr(max_k == 131072):
        if last - first <= 4:
            _clear_cdf(hist_t)
            for kb in tla.range(first, last, 1):
                block_load = tla.make_tensor(
                    scores_row.ptr + (kb - cache_first) * BLOCK_ELEMS,
                    tla.make_layout(tla.make_shape(BLOCK_ELEMS), tla.make_stride(1)),
                )
                if (kb + 1) * BLOCK_ELEMS <= vis:
                    _accumulate_cdf(block_load, hist_t, vis, kb * BLOCK_ELEMS, high_bin, digit, True)
                else:
                    _accumulate_cdf(block_load, hist_t, vis, kb * BLOCK_ELEMS, high_bin, digit, False)
            _widen_cdf(hist_t, cdf_t)
        else:
            with tla.vec.func(mode="simt", thread_block_dim=SIMT_THREADS):
                tid_zero, _, _ = tla.arch.thread_idx()
                cdf_t[tid_zero] = tla.Int32(0)
            tla.pipe_barrier(tla.pipes.ALL)
            for group in tla.range(first, last, HIST_BLOCKS):
                with tla.vec.func(mode="simd"):
                    zero = tla.full(0, tla.Int16)
                    tla.tile_view(hist_t, tla.make_shape(CHUNK), tla.make_coord(0)).store(zero)
                    tla.tile_view(hist_t, tla.make_shape(CHUNK), tla.make_coord(1)).store(zero)
                tla.pipe_barrier(tla.pipes.ALL)
                end = group + HIST_BLOCKS
                if end > last:
                    end = last
                for kb in tla.range(group, end, 1):
                    if tla.const_expr(cached):
                        block_load = tla.make_tensor(
                            scores_row.ptr + (kb - cache_first) * BLOCK_ELEMS,
                            tla.make_layout(tla.make_shape(BLOCK_ELEMS), tla.make_stride(1)),
                        )
                    else:
                        _load_score_block(load_t, scores_row, kb, max_k)
                        block_load = load_t
                    if (kb + 1) * BLOCK_ELEMS <= vis:
                        _accumulate_cdf(block_load, hist_t, vis, kb * BLOCK_ELEMS, high_bin, digit, True)
                    else:
                        _accumulate_cdf(block_load, hist_t, vis, kb * BLOCK_ELEMS, high_bin, digit, False)
                with tla.vec.func(mode="simt", thread_block_dim=SIMT_THREADS):
                    tid_add, _, _ = tla.arch.thread_idx()
                    cdf_t[tid_add] = cdf_t[tid_add] + hist_t[tid_add].to(tla.Int32)
                tla.pipe_barrier(tla.pipes.ALL)


@tla.jit
def _find_radix_bin(cdf_t, quota):
    with tla.vec.func(mode="simt", thread_block_dim=SIMT_THREADS):
        tid_rank, _, _ = tla.arch.thread_idx()
        if tid_rank == 0:
            total = cdf_t[N_BINS - 1]
            rank = total - quota + 1
            lower = tla.Int32(0)
            upper = tla.Int32(N_BINS - 1)
            for step in tla.range_constexpr(0, 8, 1):
                mid = (lower + upper) // 2
                if cdf_t[mid] < rank:
                    lower = mid + 1
                else:
                    upper = mid
            left = quota - (total - cdf_t[lower])
            cdf_t[0] = lower
            cdf_t[1] = left
    tla.pipe_barrier(tla.pipes.ALL)


@tla.jit
def _pack_matching_raw(load_t, packed_lanes, base, vis, raw, comparison, signed):
    with tla.vec.func(mode="simd"):
        tla.arch.clear_ar()
        lane = tla.arange(dtype=tla.Int16)
        target = tla.full(raw, tla.Int16)
        layout = tla.make_layout(tla.make_shape(CHUNK), tla.make_stride(1))
        append = tla.params.UnalignStoreParams(
            post_mode=tla.params.PostMode.POST_MODE_UPDATE_NBYTES,
        )
        valid_count = vis - base
        if valid_count > BLOCK_ELEMS:
            valid_count = BLOCK_ELEMS
        full_chunks = valid_count // CHUNK
        for chunk in tla.range(0, full_chunks, 1):
            offset = chunk * CHUNK
            bits = tla.make_tensor(load_t.ptr + offset, layout).load().bitcast(tla.Int16)
            if tla.const_expr(signed):
                keep = tla.cmp(bits, target, comparison)
            else:
                keep = tla.cmp(bits.bitcast(tla.UInt16), target.bitcast(tla.UInt16), comparison)
            packed_lanes.store(
                tla.squeeze(lane + tla.full(offset.to(tla.Int16), tla.Int16), keep, record_nbytes=True),
                append,
            )
        tail = valid_count % CHUNK
        if tail > 0:
            tail_offset = full_chunks * CHUNK
            tail_bits = tla.make_tensor(load_t.ptr + tail_offset, layout).load().bitcast(tla.Int16)
            if tla.const_expr(signed):
                tail_keep = tla.cmp(tail_bits, target, comparison)
            else:
                tail_keep = tla.cmp(tail_bits.bitcast(tla.UInt16), target.bitcast(tla.UInt16), comparison)
            valid, _ = tla.update_mask(tail, tla.Int16)
            tail_keep = tla.bitwise_and(tail_keep, valid)
            packed_lanes.store(
                tla.squeeze(lane + tla.full(tail_offset.to(tla.Int16), tla.Int16), tail_keep, record_nbytes=True),
                append,
            )
    tla.pipe_barrier(tla.pipes.ALL)
    return (tla.arch.get_ar() // tla.Int64(2)).to(tla.Int32)


@tla.jit
def _pack_matching_lanes(load_t, packed_lanes, base, vis, threshold, complete, compare):
    raw = (threshold ^ 32768).to(tla.Int16)
    if threshold < 32768:
        raw = (65535 - threshold).to(tla.Int16)
    count = tla.Int32(0)
    if tla.const_expr(compare == "eq"):
        count = _pack_matching_raw(load_t, packed_lanes, base, vis, raw, "eq", True)
    elif threshold >= 32768:
        count = _pack_matching_raw(load_t, packed_lanes, base, vis, raw, "gt", True)
    else:
        count = _pack_matching_raw(load_t, packed_lanes, base, vis, raw, "lt", False)
    return count


@tla.jit
def _emit_block(
    load_t,
    gt_lane_t,
    eq_lane_t,
    idx_t,
    val_t,
    eq_idx_t,
    base,
    vis,
    offset,
    threshold,
    quota,
    used_gt,
    used_eq,
    complete,
    source_idx,
    compact,
):
    ng = _pack_matching_lanes(load_t, gt_lane_t, base, vis, threshold, complete, "gt")
    ne = _pack_matching_lanes(load_t, eq_lane_t, base, vis, threshold, complete, "eq")
    if ne > quota - used_eq:
        ne = quota - used_eq
    score_bits = tla.make_tensor(
        tla.recast_ptr(load_t.ptr, dtype=tla.Int16),
        tla.make_layout(tla.make_shape(BLOCK_ELEMS), tla.make_stride(1)),
    )
    with tla.vec.func(mode="simt", thread_block_dim=SIMT_THREADS):
        tid, _, _ = tla.arch.thread_idx()
        for gi in tla.range(tid, ng, SIMT_THREADS):
            local_gt = gt_lane_t[gi].to(tla.Int32)
            val_t[used_gt + gi] = score_bits[local_gt]
            if tla.const_expr(compact):
                idx_t[used_gt + gi] = source_idx[base + local_gt]
            else:
                idx_t[used_gt + gi] = offset + base + local_gt
        for ei in tla.range(tid, ne, SIMT_THREADS):
            local = eq_lane_t[ei].to(tla.Int32)
            if tla.const_expr(compact):
                eq_idx_t[used_eq + ei] = source_idx[base + local]
            else:
                eq_idx_t[used_eq + ei] = offset + base + local
    tla.pipe_barrier(tla.pipes.ALL)
    return used_gt + ng, used_eq + ne


@tla.jit
def _write_topk(out_idx, out_val, idx_t, val_t, row, topk):
    layout_topk = tla.make_layout(tla.make_shape(topk), tla.make_stride(1))
    tla.copy(tla.make_tensor(out_idx.ptr + row * topk, layout_topk), idx_t)
    tla.copy(tla.make_tensor(tla.recast_ptr(out_val.ptr, dtype=tla.Int16) + row * topk, layout_topk), val_t)
    tla.pipe_barrier(tla.pipes.ALL)


@tla.jit
def _write_visible_prefix(scores_row, out_idx, out_val, idx_t, val_t, row, vis, offset, max_k, topk):
    prefix_size = min(max_k, topk)
    prefix_layout = tla.make_layout(tla.make_shape(prefix_size), tla.make_stride(1))
    prefix_src = tla.make_tensor(tla.recast_ptr(scores_row.ptr, dtype=tla.Int16), prefix_layout)
    prefix_dst = tla.make_tensor(val_t.ptr, prefix_layout)
    if tla.const_expr(topk == 2048 and max_k % CHUNK == 0):
        # SIMD generates padded positions and scores for complete output blocks.
        if vis > 0:
            tla.copy(prefix_dst, prefix_src)
        tla.pipe_barrier(tla.pipes.ALL)
        with tla.vec.func(mode="simd"):
            lanes = tla.arange(dtype=tla.Int32)
            invalid = tla.full(-1, tla.Int32)
            for idx_chunk in tla.range(0, topk // 64, 1):
                start = idx_chunk * 64
                pos = lanes + tla.full(start, tla.Int32)
                idx_valid = tla.cmp(pos, tla.full(vis, tla.Int32), "lt")
                ids = tla.where(idx_valid, pos + tla.full(offset, tla.Int32), invalid)
                tla.tile_view(idx_t, tla.make_shape(64), tla.make_coord(idx_chunk)).store(ids)
            invalid_val = tla.full(-128, tla.Int16)
            lane16 = tla.arange(dtype=tla.Int16)
            for value_chunk in tla.range(0, prefix_size // CHUNK, 1):
                width = vis - value_chunk * CHUNK
                val_valid = tla.cmp(lane16, tla.full(width.to(tla.Int16), tla.Int16), "lt")
                dest = tla.tile_view(val_t, tla.make_shape(CHUNK), tla.make_coord(value_chunk))
                dest.store(tla.where(val_valid, dest.load(), invalid_val))
            for pad_chunk in tla.range_constexpr(prefix_size // CHUNK, topk // CHUNK, 1):
                tla.tile_view(val_t, tla.make_shape(CHUNK), tla.make_coord(pad_chunk)).store(invalid_val)
        tla.pipe_barrier(tla.pipes.ALL)
    else:
        tla.copy(prefix_dst, prefix_src)
        tla.pipe_barrier(tla.pipes.ALL)
        with tla.vec.func(mode="simt", thread_block_dim=SIMT_THREADS):
            tid, _, _ = tla.arch.thread_idx()
            for i in tla.range(tid, topk, SIMT_THREADS):
                if i < vis:
                    idx_t[i] = offset + i
                else:
                    idx_t[i] = tla.Int32(-1)
                    val_t[i] = tla.Int16(-128)
        tla.pipe_barrier(tla.pipes.ALL)
    _write_topk(out_idx, out_val, idx_t, val_t, row, topk)


@tla.jit
def _merge_candidates(work, idx_t, val_t, counts_t, share, quota, threshold, want, topk):
    # Each aligned slot contains eight i32 count lanes, then GT indices,
    # GT score bits, and EQ indices. EQ values are all the same score.
    stride = 3 * topk + 8
    values = tla.make_tensor(
        tla.recast_ptr(work.ptr, dtype=tla.Int16),
        tla.make_layout(tla.make_shape(2 * MAX_SHARE * stride), tla.make_stride(1)),
    )
    with tla.vec.func(mode="simt", thread_block_dim=SIMT_THREADS):
        tid_merge, _, _ = tla.arch.thread_idx()
        if tid_merge == 0:
            pos = tla.Int32(0)
            eq_left = quota
            for slot in tla.range(0, share, 1):
                ng = work[slot * stride]
                ne = work[slot * stride + 1]
                if ne > eq_left:
                    ne = eq_left
                counts_t[4 * slot] = pos
                counts_t[4 * slot + 1] = ng
                counts_t[4 * slot + 2] = ne
                pos = pos + ng + ne
                eq_left = eq_left - ne
        tla.arch.sync_threads()
        eq_bits = (threshold ^ 32768).to(tla.Int16)
        if threshold < 32768:
            eq_bits = (65535 - threshold).to(tla.Int16)
        for part in tla.range(0, share, 1):
            dst = counts_t[4 * part]
            gt_count = counts_t[4 * part + 1]
            eq_count = counts_t[4 * part + 2]
            part_base = part * stride + 8
            for gt_i in tla.range(tid_merge, gt_count, SIMT_THREADS):
                idx_t[dst + gt_i] = work[part_base + gt_i]
                val_t[dst + gt_i] = values[2 * (part_base + topk) + gt_i]
            for eq_i in tla.range(tid_merge, eq_count, SIMT_THREADS):
                idx_t[dst + gt_count + eq_i] = work[part_base + 2 * topk + eq_i]
                val_t[dst + gt_count + eq_i] = eq_bits
        for pad_i in tla.range(want + tid_merge, topk, SIMT_THREADS):
            idx_t[pad_i] = tla.Int32(-1)
            val_t[pad_i] = tla.Int16(-128)
    tla.pipe_barrier(tla.pipes.ALL)


# Pick a score cutoff from spaced samples, then retain every score at
# or above it. The cutoff only affects performance: the radix selection is
# exact when the candidates fit and number at least K, otherwise scan all.
FILTER_CAPACITY = 8192
FILTER_MIN_KEYS = 262144
PREFILL_FILTER_MIN_KEYS = 32768
# The packed lane index is a signed i16, so at most 32768 keys fit.
FILTER_CHUNKS = 256
FILTER_ELEMS = FILTER_CHUNKS * CHUNK


@tla.jit
def _clear_cdf(hist_t):
    with tla.vec.func(mode="simd"):
        zero = tla.full(0, tla.Int16)
        tla.tile_view(hist_t, tla.make_shape(CHUNK), tla.make_coord(0)).store(zero)
        tla.tile_view(hist_t, tla.make_shape(CHUNK), tla.make_coord(1)).store(zero)
    tla.pipe_barrier(tla.pipes.ALL)


@tla.jit
def _widen_cdf(hist_t, cdf_t):
    with tla.vec.func(mode="simt", thread_block_dim=SIMT_THREADS):
        tid, _, _ = tla.arch.thread_idx()
        cdf_t[tid] = hist_t[tid].to(tla.Int32)
    tla.pipe_barrier(tla.pipes.ALL)


@tla.jit
def _reduce_partials(cdf_t, partial, active, shard, share):
    if share > 1:
        if active:
            tla.copy(tla.tile_view(partial, tla.make_shape(N_BINS), tla.make_coord(shard)), cdf_t)
        tla.sync_all_aiv()
        if active:
            with tla.vec.func(mode="simt", thread_block_dim=SIMT_THREADS):
                tid, _, _ = tla.arch.thread_idx()
                acc = tla.Int32(0)
                for part in tla.range(0, share, 1):
                    acc = acc + partial[part * N_BINS + tid]
                cdf_t[tid] = acc
        tla.pipe_barrier(tla.pipes.ALL)


@tla.jit
def _sample_cutoff(scores_row, load_t, hist_t, cdf_t, vis, topk, sample_blocks=1):
    # Estimate the cutoff for about 2 * topk candidates in the full row.
    pages = vis // CHUNK
    layout = tla.make_layout(tla.make_shape(CHUNK), tla.make_stride(1))
    chunks = BLOCK_CHUNKS * sample_blocks
    for i in tla.range(0, chunks, 1):
        page = (2 * i + 1) * pages // (2 * chunks)
        source = tla.make_tensor(scores_row.ptr + page * CHUNK, layout)
        tla.copy(tla.tile_view(load_t, tla.make_shape(CHUNK), tla.make_coord(i)), source)
    tla.pipe_barrier(tla.pipes.ALL)
    block_layout = tla.make_layout(tla.make_shape(BLOCK_ELEMS), tla.make_stride(1))
    sample_rank = (2 * topk * BLOCK_ELEMS * sample_blocks + vis - 1) // vis
    _clear_cdf(hist_t)
    for b in tla.range_constexpr(0, sample_blocks, 1):
        sample_block = tla.make_tensor(load_t.ptr + b * BLOCK_ELEMS, block_layout)
        _accumulate_cdf(sample_block, hist_t, BLOCK_ELEMS, 0, tla.Int32(0), 0, True)
    _widen_cdf(hist_t, cdf_t)
    _find_radix_bin(cdf_t, sample_rank)
    hi = cdf_t[0]
    quota = cdf_t[1]
    _clear_cdf(hist_t)
    for b in tla.range_constexpr(0, sample_blocks, 1):
        sample_block = tla.make_tensor(load_t.ptr + b * BLOCK_ELEMS, block_layout)
        _accumulate_cdf(sample_block, hist_t, BLOCK_ELEMS, 0, hi, 1, True)
    _widen_cdf(hist_t, cdf_t)
    _find_radix_bin(cdf_t, quota)
    return hi * 256 + cdf_t[0]


@tla.jit
def _filter_score_block(load_t, packed_lanes, width, raw_cutoff, complete, positive):
    with tla.vec.func(mode="simd"):
        tla.arch.clear_ar()
        target = tla.full(raw_cutoff.to(tla.Int16), tla.Int16)
        lane = tla.arange(dtype=tla.Int16)
        append = tla.params.UnalignStoreParams(
            post_mode=tla.params.PostMode.POST_MODE_UPDATE_NBYTES,
        )
        for ch in tla.range(0, FILTER_CHUNKS, 1):
            bits = tla.tile_view(load_t, tla.make_shape(CHUNK), tla.make_coord(ch)).load().bitcast(tla.Int16)
            if tla.const_expr(positive):
                keep = tla.cmp(bits, target, "ge")
            else:
                keep = tla.cmp(bits.bitcast(tla.UInt16), target.bitcast(tla.UInt16), "le")
            if tla.const_expr(not complete):
                n_valid = width - ch * CHUNK
                if n_valid < 0:
                    n_valid = 0
                if n_valid > CHUNK:
                    n_valid = CHUNK
                valid, _ = tla.update_mask(n_valid, tla.Int16)
                keep = tla.bitwise_and(keep, valid)
            packed_lanes.store(
                tla.squeeze(lane + tla.full((ch * CHUNK).to(tla.Int16), tla.Int16), keep, record_nbytes=True),
                append,
            )
    tla.pipe_barrier(tla.pipes.ALL)
    return (tla.arch.get_ar() // tla.Int64(2)).to(tla.Int32)


@tla.jit
def _filter_scores(
    scores_row,
    load_t,
    packed_lanes,
    compact_scores,
    compact_idx,
    first,
    last,
    vis,
    offset,
    pivot,
    max_k,
):
    src_bits = tla.make_tensor(
        tla.recast_ptr(load_t.ptr, dtype=tla.Int16),
        tla.make_layout(tla.make_shape(FILTER_ELEMS), tla.make_stride(1)),
    )
    compact_bits = tla.make_tensor(
        tla.recast_ptr(compact_scores.ptr, dtype=tla.Int16),
        tla.make_layout(tla.make_shape(FILTER_CAPACITY), tla.make_stride(1)),
    )
    # Compare the raw BF16 bits directly against the inverse radix key.
    # Signed comparison rejects negative bits at nonnegative cutoffs.
    # For negative cutoffs the qualifying raw bits form an unsigned prefix.
    positive = pivot >= 32768
    raw_cutoff = pivot - 32768
    if not positive:
        raw_cutoff = 65535 - pivot
    filled = tla.Int32(0)
    for kb in tla.range(first, last, 1):
        if filled <= FILTER_CAPACITY:
            _load_score_block(load_t, scores_row, kb, max_k, FILTER_ELEMS)
            width = vis - kb * FILTER_ELEMS
            count = tla.Int32(0)
            if positive:
                if width >= FILTER_ELEMS:
                    count = _filter_score_block(load_t, packed_lanes, width, raw_cutoff, True, True)
                else:
                    count = _filter_score_block(load_t, packed_lanes, width, raw_cutoff, False, True)
            else:
                if width >= FILTER_ELEMS:
                    count = _filter_score_block(load_t, packed_lanes, width, raw_cutoff, True, False)
                else:
                    count = _filter_score_block(load_t, packed_lanes, width, raw_cutoff, False, False)
            if filled + count <= FILTER_CAPACITY and count > 0:
                with tla.vec.func(mode="simt", thread_block_dim=SIMT_THREADS):
                    tid, _, _ = tla.arch.thread_idx()
                    for i in tla.range(tid, count, SIMT_THREADS):
                        local = packed_lanes[i].to(tla.Int32)
                        compact_bits[filled + i] = src_bits[local]
                        compact_idx[filled + i] = offset + kb * FILTER_ELEMS + local
                tla.pipe_barrier(tla.pipes.ALL)
            filled = filled + count
    return filled


@tla.jit
def _filter_is_exact(filled, active, shard, share, cand_ptr, topk, count_t):
    okay = filled >= topk and filled <= FILTER_CAPACITY
    if share > 1:
        stride = 3 * topk + 8
        # GT scores occupy only half of their i32 reservation. Use an
        # isolated DMA line in its unused half for the filter count, so
        # SIMT cache lines holding counts cannot alias the final merge.
        filter_count_ptr = cand_ptr + topk + 8 + topk * 3 // 4
        if active:
            count_layout = tla.make_layout(tla.make_shape(8), tla.make_stride(1))
            with tla.vec.func(mode="simt", thread_block_dim=SIMT_THREADS):
                tid_count, _, _ = tla.arch.thread_idx()
                if tid_count < 8:
                    count_t[tid_count] = filled
            tla.pipe_barrier(tla.pipes.ALL)
            tla.copy(
                tla.make_tensor(filter_count_ptr + shard * stride, count_layout),
                tla.make_tensor(count_t.ptr, count_layout),
            )
        tla.sync_all_aiv()
        # Spare blocks in the launch read row 0's result and still join every
        # subsequent barrier. The row owners never read these counts again.
        counts = tla.make_tensor(
            filter_count_ptr, tla.make_layout(tla.make_shape((MAX_SHARE - 1) * stride + 8), tla.make_stride(1))
        )
        with tla.vec.func(mode="simt", thread_block_dim=SIMT_THREADS):
            tid_check, _, _ = tla.arch.thread_idx()
            if tid_check == 0:
                total = tla.Int32(0)
                bad = tla.Int32(0)
                for i in tla.range(0, share, 1):
                    n = counts[i * stride]
                    if n > FILTER_CAPACITY:
                        bad = tla.Int32(1)
                    total = total + n
                if total < topk:
                    bad = tla.Int32(1)
                count_t[0] = bad
        tla.pipe_barrier(tla.pipes.ALL)
        okay = count_t[0] == 0
    return okay


@tla.jit
def _compact_cdf(compact_scores, hist_t, cdf_t, filled, high_bin, digit):
    _clear_cdf(hist_t)
    for cb in tla.range(0, (filled + BLOCK_ELEMS - 1) // BLOCK_ELEMS, 1):
        block_view = tla.make_tensor(
            compact_scores.ptr + cb * BLOCK_ELEMS,
            tla.make_layout(tla.make_shape(BLOCK_ELEMS), tla.make_stride(1)),
        )
        _accumulate_cdf(block_view, hist_t, filled, cb * BLOCK_ELEMS, high_bin, digit, False)
    _widen_cdf(hist_t, cdf_t)


@tla.jit
def _split_topk(scores, visible, offsets, rpart, candidates, out_idx, out_val, rows: tla.Constexpr[int]):
    max_k = 131072
    topk = 2048
    enable_candidate_filter = False
    layout_block = tla.make_layout(tla.make_shape(BLOCK_ELEMS), tla.make_stride(1))
    layout_bins = tla.make_layout(tla.make_shape(N_BINS), tla.make_stride(1))
    layout_topk = tla.make_layout(tla.make_shape(topk), tla.make_stride(1))
    layout_row = tla.make_layout(tla.make_shape(max_k), tla.make_stride(1))
    layout_parts = tla.make_layout(tla.make_shape(MAX_SHARE * N_BINS), tla.make_stride(1))

    load_t = tla.make_tensor(tla.allocate(BLOCK_ELEMS, tla.BFloat16, tla.AddressSpace.ub, 256), layout_block)
    hist_t = tla.make_tensor(tla.allocate(N_BINS, tla.Int16, tla.AddressSpace.ub, 256), layout_bins)
    cdf_t = tla.make_tensor(tla.allocate(N_BINS, tla.Int32, tla.AddressSpace.ub, 256), layout_bins)
    idx_t = tla.make_tensor(tla.allocate(topk, tla.Int32, tla.AddressSpace.ub, 256), layout_topk)
    val_t = tla.make_tensor(tla.allocate(topk, tla.Int16, tla.AddressSpace.ub, 256), layout_topk)
    eq_idx_t = tla.make_tensor(tla.allocate(topk, tla.Int32, tla.AddressSpace.ub, 256), layout_topk)

    # With enough independent queries to occupy the AIVs, each long row
    # can use the larger scan blocks at shorter key lengths as well.
    filter_min_keys = PREFILL_FILTER_MIN_KEYS if rows >= 64 else FILTER_MIN_KEYS
    # Reuse the GM read for both radix digits and the emission pass.
    cache_row = True
    cache_size = max_k // (8 if rows == 6 else 4)
    cache_ptr = tla.allocate(cache_size, tla.BFloat16, tla.AddressSpace.ub, 256)
    use_candidate_filter = enable_candidate_filter and not cache_row and max_k >= filter_min_keys and topk == 2048
    filter_size = FILTER_ELEMS if use_candidate_filter else 1
    filter_layout = tla.make_layout(tla.make_shape(filter_size), tla.make_stride(1))
    # The prefilter and output emission run in separate phases. Reuse UB
    # across them to fit both 32768-element filter buffers.
    emit_size = 2 * BLOCK_ELEMS
    scratch = tla.allocate(max(2 * filter_size, emit_size), tla.Int16, tla.AddressSpace.ub, 256)
    filter_load = tla.make_tensor(tla.recast_ptr(scratch, dtype=tla.BFloat16), filter_layout)
    filter_lanes = tla.make_tensor(scratch + filter_size, filter_layout)
    gt_lane_t = tla.make_tensor(scratch, layout_block)
    eq_lane_t = tla.make_tensor(scratch + BLOCK_ELEMS, layout_block)
    compact_size = FILTER_CAPACITY if use_candidate_filter else 1
    compact_layout = tla.make_layout(tla.make_shape(compact_size), tla.make_stride(1))
    compact_scores = tla.make_tensor(tla.allocate(compact_size, tla.BFloat16, tla.AddressSpace.ub, 256), compact_layout)
    compact_idx = tla.make_tensor(tla.allocate(compact_size, tla.Int32, tla.AddressSpace.ub, 256), compact_layout)

    blocks = 2 * tla.arch.block_num()
    block = 2 * tla.arch.block_idx() + tla.arch.sub_block_idx()
    share = 8 if rows == 6 else 4
    shard = block % share
    start = block // share
    # Spare AIVs take an empty task and join the collective.
    end = start + 1
    for task in tla.range(start, end, blocks // share):
        row = task
        active = row < rows
        if not active:
            row = 0
        vis = visible[row]
        offset = offsets[row]
        want = tla.Int32(topk)
        if want > vis:
            want = vis
        n_blocks = (vis + BLOCK_ELEMS - 1) // BLOCK_ELEMS
        first = n_blocks * shard // share
        last = n_blocks * (shard + 1) // share
        if not active:
            last = first

        scores_row = tla.make_tensor(scores.ptr + row.to(tla.Int64) * tla.Int64(max_k), layout_row)
        if max_k <= topk or (share == 1 and vis <= topk):
            _write_visible_prefix(scores_row, out_idx, out_val, idx_t, val_t, row, vis, offset, max_k, topk)
        else:
            part_ptr = rpart.ptr + row * 2 * MAX_SHARE * N_BINS
            high_part = tla.make_tensor(part_ptr, layout_parts)
            low_part = tla.make_tensor(part_ptr + MAX_SHARE * N_BINS, layout_parts)
            use_filter = tla.Int32(0)
            filled = tla.Int32(0)
            used_gt = tla.Int32(0)
            used_eq = tla.Int32(0)
            if tla.const_expr(use_candidate_filter):
                if vis >= filter_min_keys:
                    # A larger sample reduces full-scan fallback on long prefill rows.
                    if tla.const_expr(rows >= 4096 and max_k >= 524288):
                        cut = _sample_cutoff(
                            scores_row,
                            filter_load,
                            hist_t,
                            cdf_t,
                            vis,
                            topk,
                            sample_blocks=2,
                        )
                    else:
                        cut = _sample_cutoff(scores_row, load_t, hist_t, cdf_t, vis, topk)
                    filter_blocks = (vis + FILTER_ELEMS - 1) // FILTER_ELEMS
                    filter_first = filter_blocks * shard // share
                    filter_last = filter_blocks * (shard + 1) // share
                    if not active:
                        filter_last = filter_first
                    filled = _filter_scores(
                        scores_row,
                        filter_load,
                        filter_lanes,
                        compact_scores,
                        compact_idx,
                        filter_first,
                        filter_last,
                        vis,
                        offset,
                        cut,
                        max_k,
                    )
                # Both branches feed the same collective at each digit.
                # This lets different rows fall back independently.
                cand_ptr_filter = candidates.ptr + row * MAX_SHARE * (3 * topk + 8)
                if _filter_is_exact(filled, active, shard, share, cand_ptr_filter, topk, cdf_t):
                    use_filter = tla.Int32(1)

            if tla.const_expr(cache_row):
                cache_layout = tla.make_layout(tla.make_shape(cache_size), tla.make_stride(1))
                cache = tla.make_tensor(cache_ptr, cache_layout)
                if active:
                    source = tla.make_tensor(scores_row.ptr + first * BLOCK_ELEMS, cache_layout)
                    tla.copy(cache, source)
                tla.pipe_barrier(tla.pipes.ALL)
            else:
                cache = scores_row
            high_bin = tla.Int32(0)
            quota = want
            for digit in (0, 1):
                if use_candidate_filter and use_filter != 0:
                    _compact_cdf(compact_scores, hist_t, cdf_t, filled, high_bin, digit)
                else:
                    _radix_cdf(
                        load_t,
                        hist_t,
                        cdf_t,
                        cache,
                        first,
                        last,
                        vis,
                        high_bin,
                        digit,
                        max_k,
                        cache_row,
                        first,
                    )
                partial_digit = high_part if digit == 0 else low_part
                _reduce_partials(cdf_t, partial_digit, active, shard, share)
                _find_radix_bin(cdf_t, quota)
                quota = cdf_t[1]
                if digit == 0:
                    high_bin = cdf_t[0]
            threshold = high_bin * 256 + cdf_t[0]

            if use_candidate_filter and use_filter != 0:
                for cb in tla.range(0, (filled + BLOCK_ELEMS - 1) // BLOCK_ELEMS, 1):
                    compact_block = tla.make_tensor(compact_scores.ptr + cb * BLOCK_ELEMS, layout_block)
                    used_gt, used_eq = _emit_block(
                        compact_block,
                        gt_lane_t,
                        eq_lane_t,
                        idx_t,
                        val_t,
                        eq_idx_t,
                        cb * BLOCK_ELEMS,
                        filled,
                        offset,
                        threshold,
                        quota,
                        used_gt,
                        used_eq,
                        False,
                        compact_idx,
                        True,
                    )
            else:
                for emit_block in tla.range(first, last, 1):
                    if tla.const_expr(cache_row):
                        emit_load = tla.make_tensor(cache_ptr + (emit_block - first) * BLOCK_ELEMS, layout_block)
                    else:
                        _load_score_block(load_t, scores_row, emit_block, max_k)
                        emit_load = load_t
                    if (emit_block + 1) * BLOCK_ELEMS <= vis:
                        used_gt, used_eq = _emit_block(
                            emit_load,
                            gt_lane_t,
                            eq_lane_t,
                            idx_t,
                            val_t,
                            eq_idx_t,
                            emit_block * BLOCK_ELEMS,
                            vis,
                            offset,
                            threshold,
                            quota,
                            used_gt,
                            used_eq,
                            True,
                            idx_t,
                            False,
                        )
                    else:
                        used_gt, used_eq = _emit_block(
                            emit_load,
                            gt_lane_t,
                            eq_lane_t,
                            idx_t,
                            val_t,
                            eq_idx_t,
                            emit_block * BLOCK_ELEMS,
                            vis,
                            offset,
                            threshold,
                            quota,
                            used_gt,
                            used_eq,
                            False,
                            idx_t,
                            False,
                        )

            if share > 1:
                stride = 3 * topk + 8
                cand_ptr = candidates.ptr + row * MAX_SHARE * stride
                if active:
                    slot_ptr = cand_ptr + shard * stride
                    with tla.vec.func(mode="simt", thread_block_dim=SIMT_THREADS):
                        tid_count, _, _ = tla.arch.thread_idx()
                        if tid_count < 8:
                            count = tla.Int32(0)
                            if tid_count == 0:
                                count = used_gt
                            if tid_count == 1:
                                count = used_eq
                            cdf_t[tid_count] = count
                    tla.pipe_barrier(tla.pipes.ALL)
                    layout_count = tla.make_layout(tla.make_shape(8), tla.make_stride(1))
                    tla.copy(tla.make_tensor(slot_ptr, layout_count), tla.make_tensor(cdf_t.ptr, layout_count))
                    tla.copy(tla.make_tensor(slot_ptr + 8, layout_topk), idx_t)
                    tla.copy(tla.make_tensor(tla.recast_ptr(slot_ptr + 8 + topk, dtype=tla.Int16), layout_topk), val_t)
                    tla.copy(tla.make_tensor(slot_ptr + 8 + 2 * topk, layout_topk), eq_idx_t)
                tla.sync_all_aiv()
                if active and shard == 0:
                    work = tla.make_tensor(
                        cand_ptr, tla.make_layout(tla.make_shape(MAX_SHARE * stride), tla.make_stride(1))
                    )
                    _merge_candidates(work, idx_t, val_t, cdf_t, share, quota, threshold, want, topk)
                    _write_topk(out_idx, out_val, idx_t, val_t, row, topk)
            else:
                with tla.vec.func(mode="simt", thread_block_dim=SIMT_THREADS):
                    tid_final, _, _ = tla.arch.thread_idx()
                    eq_bits = (threshold ^ 32768).to(tla.Int16)
                    if threshold < 32768:
                        eq_bits = (65535 - threshold).to(tla.Int16)
                    for ei in tla.range(tid_final, used_eq, SIMT_THREADS):
                        idx_t[used_gt + ei] = eq_idx_t[ei]
                        val_t[used_gt + ei] = eq_bits
                    for pi in tla.range(want + tid_final, topk, SIMT_THREADS):
                        idx_t[pi] = tla.Int32(-1)
                        val_t[pi] = tla.Int16(-128)
                tla.pipe_barrier(tla.pipes.ALL)
                _write_topk(out_idx, out_val, idx_t, val_t, row, topk)


@tla.kernel
def qli_scores(
    q: tla.Tensor,  # fp4 packed [rows*32, 128]
    k: tla.Tensor,  # fp4 packed, column-major (128, pages*page)
    sq: tla.Tensor,  # e8m0 [rows*32, 4]
    sk: tla.Tensor,  # e8m0 column-major (4, pages*page)
    w: tla.Tensor,  # f32 [rows, 32]
    block_table: tla.Tensor,  # i32 [1, pages]
    key_lengths: tla.Tensor,  # i32 [batch]
    scores: tla.Tensor,  # bf16 [rows, pages*page]
    visible_rows: tla.Tensor,
    offsets: tla.Tensor,
    partial: tla.Tensor,
    candidates: tla.Tensor,
    output_idx: tla.Tensor,
    output_val: tla.Tensor,
    page_size: tla.Constexpr[int],
    rows: tla.Constexpr[int],
    query_heads: tla.Constexpr[int],
    head_dim: tla.Constexpr[int],
    tile_rows: tla.Constexpr[int],
    batch_count: tla.Constexpr[int],
) -> None:
    dtype_a = q.ptr.dtype
    dtype_b = k.ptr.dtype

    tile_m = tile_rows * query_heads
    raw_pitch = 2 * page_size
    pages = block_table.origin_shape[1]
    max_blocks = pages * page_size
    sk_cols = (head_dim // MX_SCALE_GROUP_NUM + 1) // 2 * 2

    # --- On-chip buffers ---------------------------------------------------
    l1_q = tla.allocate(tile_m * head_dim, dtype_a, tla.AddressSpace.l1, 512)
    l1_ks = (
        tla.allocate(head_dim * page_size, dtype_b, tla.AddressSpace.l1, 512),
        tla.allocate(head_dim * page_size, dtype_b, tla.AddressSpace.l1, 512),
    )
    l1_sq = tla.allocate(tile_m * sk_cols, tla.Float8E8M0, tla.AddressSpace.l1, 512)
    l1_sks = (
        tla.allocate(sk_cols * page_size, tla.Float8E8M0, tla.AddressSpace.l1, 512),
        tla.allocate(sk_cols * page_size, tla.Float8E8M0, tla.AddressSpace.l1, 512),
    )
    l0_q = tla.allocate(tile_m * head_dim, dtype_a, tla.AddressSpace.l0a, 1024)
    l0_ks = (
        tla.allocate(head_dim * page_size, dtype_b, tla.AddressSpace.l0b, 1024),
        tla.allocate(head_dim * page_size, dtype_b, tla.AddressSpace.l0b, 1024),
    )
    l0_cs = (
        tla.allocate(tile_m * page_size, tla.Float32, tla.AddressSpace.l0c, 1024),
        tla.allocate(tile_m * page_size, tla.Float32, tla.AddressSpace.l0c, 1024),
    )
    # FIXP and Vector access different 256-byte halves of each 512-byte
    # UB row while producing and consuming adjacent 128-key pages.
    raw_ub = tla.allocate(tile_m // 2 * raw_pitch + page_size, tla.BFloat16, tla.AddressSpace.ub, 512)
    raw_slots = (raw_ub, raw_ub + page_size)
    score_slots = (
        tla.allocate(
            (tile_m // 2) // query_heads * page_size,
            tla.BFloat16,
            tla.AddressSpace.ub,
            256,
        ),
        tla.allocate(
            (tile_m // 2) // query_heads * page_size,
            tla.BFloat16,
            tla.AddressSpace.ub,
            256,
        ),
    )
    w_ub = tla.allocate(tile_rows * query_heads, tla.Float32, tla.AddressSpace.ub, 256)

    # Separate the rows' broadcast addresses across UB banks.
    weight_ub_size = WEIGHT_ROW_OFFSETS[-1] + 128
    w_bf16_ub = tla.allocate(weight_ub_size, tla.BFloat16, tla.AddressSpace.ub, 256)

    # --- Intra-core buffer ownership ---------------------------------------
    mutex_l1q = tla.mutex(resource="qli_l1q", id=0)
    mutex_l1sq = tla.mutex(resource="qli_l1sq", id=1)
    mutex_l1ks = (
        tla.mutex(resource="qli_l1k0", id=2),
        tla.mutex(resource="qli_l1k1", id=11),
    )
    mutex_l1sks = (
        tla.mutex(resource="qli_l1sk0", id=3),
        tla.mutex(resource="qli_l1sk1", id=12),
    )
    mutex_l0q = tla.mutex(resource="qli_l0q", id=4)
    mutex_l0ks = (
        tla.mutex(resource="qli_l0k0", id=5),
        tla.mutex(resource="qli_l0k1", id=13),
    )
    mutex_l0cs = (
        tla.mutex(resource="qli_l0c0", id=6),
        tla.mutex(resource="qli_l0c1", id=10),
    )
    mutex_w = tla.mutex(resource="qli_w", id=7)
    score_mutexes = (
        tla.mutex(resource="qli_score0", id=8),
        tla.mutex(resource="qli_score1", id=9),
    )

    ready_flags = (
        tla.cross_flag("qli_ready_0", mode=4),
        tla.cross_flag("qli_ready_1", mode=4),
    )
    free_flags = (
        tla.cross_flag("qli_free_0", mode=4),
        tla.cross_flag("qli_free_1", mode=4),
    )

    # --- 2D task decomposition ---------------------------------------------
    # tiles_q: query 方向的 tile 数
    # page_groups: key(page) 方向的并行组数
    # Stride query tiles across AICs as soon as they outnumber the cores.
    tiles_per_batch = rows // tile_rows
    tiles_q = batch_count * tiles_per_batch
    blocks = tla.arch.block_num()
    page_groups = blocks // tiles_q
    if page_groups < 1:
        page_groups = 1
    if page_groups > pages:
        page_groups = pages
    task_count = tiles_q * page_groups

    with tla.cube():
        _init_fix()
        for cube_task in tla.range(tla.arch.block_idx(), task_count, blocks):
            cube_qt = cube_task // page_groups
            batch = cube_qt // tiles_per_batch
            local_tile = cube_qt % tiles_per_batch
            page_group = cube_task % page_groups
            visible = key_lengths[batch] + (local_tile + 1) * tile_rows - rows
            if visible < 0:
                visible = 0
            page_limit = (visible + page_size - 1) // page_size
            page_begin = page_limit * page_group // page_groups
            page_end = page_limit * (page_group + 1) // page_groups
            gm_q = tla.tile_view(q, tla.make_shape(tile_m, head_dim), tla.make_coord(cube_qt, 0))
            gm_sq = tla.tile_view(sq, tla.make_shape(tile_m, sk_cols), tla.make_coord(cube_qt, 0))
            l1_q_t = tla.make_tensor_like(l1_q, gm_q, tla.arch.zN)
            l1_sq_t = tla.make_tensor_like(l1_sq, gm_sq, tla.arch.zZMxScale)
            mutex_l1q.lock(pipe=tla.pipes.MTE2)
            tla.copy(l1_q_t, gm_q)
            mutex_l1q.unlock(pipe=tla.pipes.MTE2)
            mutex_l1sq.lock(pipe=tla.pipes.MTE2)
            tla.copy(l1_sq_t, gm_sq)
            mutex_l1sq.unlock(pipe=tla.pipes.MTE2)
            l0_q_t = tla.make_tensor_like(l0_q, l1_q_t, tla.arch.zN)
            mutex_l1q.lock(pipe=tla.pipes.MTE1)
            mutex_l1sq.lock(pipe=tla.pipes.MTE1)
            mutex_l0q.lock(pipe=tla.pipes.MTE1)
            tla.copy(l0_q_t, l1_q_t, scale=l1_sq_t)
            mutex_l0q.unlock(pipe=tla.pipes.MTE1)
            mutex_l1sq.unlock(pipe=tla.pipes.MTE1)
            mutex_l1q.unlock(pipe=tla.pipes.MTE1)
            active_rows = tile_rows
            first_m = (active_rows + 1) // 2 * query_heads
            second_m = active_rows * query_heads - first_m
            page_n = page_end - page_begin
            pair_n = (page_n + 1) // 2
            for pair_i in tla.range(0, pair_n, 1):
                for slot in (0, 1):
                    cube_page = page_begin + pair_i * 2 + slot
                    if cube_page >= page_end:
                        cube_page = page_end - 1
                    l1_k = l1_ks[slot]
                    mutex_l1k = mutex_l1ks[slot]
                    l1_sk = l1_sks[slot]
                    mutex_l1sk = mutex_l1sks[slot]
                    l0_k = l0_ks[slot]
                    mutex_l0k = mutex_l0ks[slot]
                    physical_page = block_table[batch, cube_page]
                    gm_k = tla.tile_view(
                        k,
                        tla.make_shape(head_dim, page_size),
                        tla.make_coord(0, physical_page),
                    )
                    gm_sk = tla.tile_view(
                        sk,
                        tla.make_shape(sk_cols, page_size),
                        tla.make_coord(0, physical_page),
                    )
                    l1_k_t = tla.make_tensor_like(l1_k, gm_k, tla.arch.nZ)
                    l1_sk_t = tla.make_tensor_like(l1_sk, gm_sk, tla.arch.nNMxScale)
                    mutex_l1k.lock(pipe=tla.pipes.MTE2)
                    tla.copy(l1_k_t, gm_k)
                    mutex_l1k.unlock(pipe=tla.pipes.MTE2)
                    mutex_l1sk.lock(pipe=tla.pipes.MTE2)
                    tla.copy(l1_sk_t, gm_sk)
                    mutex_l1sk.unlock(pipe=tla.pipes.MTE2)

                    l0_k_t = tla.make_tensor_like(l0_k, l1_k_t, tla.arch.nZ)
                    mutex_l1k.lock(pipe=tla.pipes.MTE1)
                    mutex_l1sk.lock(pipe=tla.pipes.MTE1)
                    mutex_l0k.lock(pipe=tla.pipes.MTE1)
                    tla.copy(l0_k_t, l1_k_t, scale=l1_sk_t)
                    mutex_l0k.unlock(pipe=tla.pipes.MTE1)
                    mutex_l1sk.unlock(pipe=tla.pipes.MTE1)
                    mutex_l1k.unlock(pipe=tla.pipes.MTE1)

                    mutex_l0c = mutex_l0cs[slot]
                    l0_c_t = tla.make_tensor_like(l0_cs[slot], gm_q, tla.arch.L0Clayout)
                    mutex_l0q.lock(pipe=tla.pipes.CUBE)
                    mutex_l0k.lock(pipe=tla.pipes.CUBE)
                    mutex_l0c.lock(pipe=tla.pipes.CUBE)
                    tla.mmad_mx(l0_c_t, l0_q_t, l0_k_t, init_c=True)
                    mutex_l0c.unlock(pipe=tla.pipes.CUBE)
                    mutex_l0k.unlock(pipe=tla.pipes.CUBE)
                    mutex_l0q.unlock(pipe=tla.pipes.CUBE)

                    # Only FIXP needs to wait for the paired AIVs to release
                    # the UB slot. K copies and MMAD can already proceed.
                    tla.cross_core_wait_flag(free_flags[slot], tla.pipes.FIX, aiv_id=0)
                    tla.cross_core_wait_flag(free_flags[slot], tla.pipes.FIX, aiv_id=1)
                    mutex_l0c.lock(pipe=tla.pipes.FIX)
                    _fix_to_aivs(
                        raw_slots[slot],
                        l0_cs[slot],
                        page_size,
                        raw_pitch,
                        first_m,
                        second_m,
                        first_m + second_m,
                    )
                    mutex_l0c.unlock(pipe=tla.pipes.FIX)
                    tla.cross_core_set_flag(ready_flags[slot], tla.pipes.FIX, aiv_id=0)
                    tla.cross_core_set_flag(ready_flags[slot], tla.pipes.FIX, aiv_id=1)
        tla.pipe_barrier(tla.pipes.ALL)

    with tla.vector():
        tla.arch.set_ctrl(tla.params.CTRLValue(saturation_strategy=tla.params.OverrideStrategy.USE_API))
        sub = tla.arch.sub_block_idx()
        for prime_slot in (0, 1):
            tla.cross_core_set_flag(free_flags[prime_slot], tla.pipes.VECTOR, aiv_id=0)
            tla.cross_core_set_flag(free_flags[prime_slot], tla.pipes.VECTOR, aiv_id=1)
        for vector_task in tla.range(tla.arch.block_idx(), task_count, blocks):
            vector_qt = vector_task // page_groups
            batch = vector_qt // tiles_per_batch
            local_tile = vector_qt % tiles_per_batch
            page_group = vector_task % page_groups
            visible = key_lengths[batch] + (local_tile + 1) * tile_rows - rows
            if visible < 0:
                visible = 0
            page_limit = (visible + page_size - 1) // page_size
            page_begin = page_limit * page_group // page_groups
            page_end = page_limit * (page_group + 1) // page_groups
            row_start = vector_qt * tile_rows
            aiv_rows = tile_rows
            first_rows = (aiv_rows + 1) // 2
            aiv_row_start = row_start + sub * first_rows
            aiv_m = aiv_rows - sub * first_rows
            if aiv_m > first_rows:
                aiv_m = first_rows
            gm_w = tla.make_tensor(
                w.ptr + aiv_row_start * query_heads,
                tla.make_layout(
                    tla.make_shape(tile_rows, query_heads),
                    tla.make_stride(query_heads, 1),
                    origin_shape=tla.make_shape(aiv_m, query_heads),
                    layoutTag=tla.arch.RowMajor,
                ),
            )
            w_ub_t = tla.make_tensor(
                w_ub,
                tla.make_layout(
                    tla.make_shape(tile_rows, query_heads),
                    tla.make_stride(query_heads, 1),
                    origin_shape=tla.make_shape(aiv_m, query_heads),
                ),
            )
            mutex_w.lock(pipe=tla.pipes.MTE2)
            tla.copy(w_ub_t, gm_w)
            mutex_w.unlock(pipe=tla.pipes.MTE2)
            w_flat = tla.make_tensor(
                w_ub,
                tla.make_layout(tla.make_shape(tile_rows * query_heads), tla.make_stride(1)),
            )
            mutex_w.lock(pipe=tla.pipes.VECTOR)
            with tla.vec.func(mode="simd"):
                cast_rint = tla.params.CastParams(
                    reg_slot=tla.params.RegSlot.ZERO,
                    sat_mode=tla.params.SatMode.SAT,
                    round_mode=tla.params.RoundMode.CAST_RINT,
                )
                pack = tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_PACK_B32)
                mask_f, _ = tla.update_mask(64, tla.Float32)
                mask_b, _ = tla.update_mask(128, tla.BFloat16)
                weights_64 = tla.make_layout(tla.make_shape(64), tla.make_stride(1))
                for row in tla.range_constexpr(0, tile_rows // 2, 1):
                    source = tla.make_tensor(w_flat.ptr + row * query_heads, weights_64)
                    dest = tla.make_tensor(w_bf16_ub + WEIGHT_ROW_OFFSETS[row], weights_64)
                    dest.store(source.load().to(tla.BFloat16, cast_rint, mask_f), pack, mask=mask_b)
            page_n = page_end - page_begin
            pair_n = (page_n + 1) // 2
            for pair_i in tla.range(0, pair_n, 1):
                for slot in (0, 1):
                    vector_page = page_begin + pair_i * 2 + slot
                    if vector_page >= page_end:
                        vector_page = page_end - 1
                    tla.cross_core_wait_flag(ready_flags[slot], tla.pipes.VECTOR, aiv_id=0)
                    tla.cross_core_wait_flag(ready_flags[slot], tla.pipes.VECTOR, aiv_id=1)
                    mutex_score = score_mutexes[slot]
                    mutex_score.lock(pipe=tla.pipes.VECTOR)
                    score_full = tla.make_tensor(
                        score_slots[slot],
                        tla.make_layout(
                            tla.make_shape(tile_rows // 2, page_size),
                            tla.make_stride(page_size, 1),
                        ),
                    )
                    _reduce_score_page(
                        raw_slots[slot],
                        w_bf16_ub,
                        score_full,
                        raw_pitch,
                        query_heads,
                        tile_rows,
                    )
                    mutex_score.unlock(pipe=tla.pipes.VECTOR)
                    tla.cross_core_set_flag(free_flags[slot], tla.pipes.VECTOR, aiv_id=0)
                    tla.cross_core_set_flag(free_flags[slot], tla.pipes.VECTOR, aiv_id=1)
                    score_gm = tla.make_tensor(
                        scores.ptr
                        + aiv_row_start.to(tla.Int64) * tla.Int64(max_blocks)
                        + (vector_page * page_size).to(tla.Int64),
                        tla.make_layout(
                            tla.make_shape(aiv_m, page_size),
                            tla.make_stride(max_blocks, 1),
                            origin_shape=tla.make_shape(aiv_m, page_size),
                            layoutTag=tla.arch.RowMajor,
                        ),
                    )
                    score_ub_t = tla.make_tensor(
                        score_slots[slot],
                        tla.make_layout(
                            tla.make_shape(tile_m // 2 // query_heads, page_size),
                            tla.make_stride(page_size, 1),
                            origin_shape=tla.make_shape(aiv_m, page_size),
                        ),
                    )
                    mutex_score.lock(pipe=tla.pipes.MTE3)
                    tla.copy(score_gm, score_ub_t)
                    mutex_score.unlock(pipe=tla.pipes.MTE3)
            mutex_w.unlock(pipe=tla.pipes.VECTOR)
        tla.sync_all_aiv()
        _split_topk(scores, visible_rows, offsets, partial, candidates, output_idx, output_val, batch_count * rows)
        tla.pipe_barrier(tla.pipes.ALL)
