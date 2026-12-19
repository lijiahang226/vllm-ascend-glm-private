"""Fused paged MXFP8 prefill and exact TopK for QLI V2 on Ascend 950."""

from __future__ import annotations

import catlass.tla as tla

from .pa128 import FP32_PREFILL_TILE_ROWS, FP32_SPLIT_M_ROWS
from .pa128.score_common import (
    MX_SCALE_GROUP_NUM,
    WEIGHT_ROW_OFFSETS,
    _fix_split_m_pf,
    _fix_to_aivs_fp32_pf,
)
from .pa128.score_common import (
    _fix_to_aivs_pf as _fix_to_aivs,
)
from .pa128.score_common import (
    _init_fix_pf as _init_fix,
)

# ---- TopK 常量（全部与 max_k 无关） ---------------------------------------
CHUNK = 128  # 一次向量处理的元素数
N_BINS = 256  # 8-bit 直方图 bin 数
SIMT_THREADS = 256
MAX_SHARE = 8
PREFILL_TILE_ROWS = 8


# =========================================================================
# S1: QK + per-head ReLU and weighted reduction
# =========================================================================
@tla.jit
def _store_score_row(scores, row, acc, zero, mask):
    # Canonicalize signed zero so the radix order agrees with BF16 comparisons.
    tla.tile_view(scores, tla.make_shape(1, 128), tla.make_coord(row, 0)).store(
        _encode_score(tla.add(acc, zero, mask=mask).bitcast(tla.UInt16)).bitcast(tla.BFloat16),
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


@tla.jit
def _reduce_score_page_fp32(raw, weights, score_full, raw_pitch, query_heads, tile_rows, split_m):
    lanes = tla.make_layout(tla.make_shape(128), tla.make_stride(1))
    scalar = tla.make_layout(tla.make_shape(1), tla.make_stride(1))
    with tla.vec.func(mode="simd"):
        split = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_DINTLV_B32)
        broadcast = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32)
        cast_even = tla.params.CastParams(
            reg_slot=tla.params.RegSlot.ZERO,
            sat_mode=tla.params.SatMode.SAT,
            round_mode=tla.params.RoundMode.CAST_RINT,
        )
        cast_odd = tla.params.CastParams(
            reg_slot=tla.params.RegSlot.ONE,
            sat_mode=tla.params.SatMode.SAT,
            round_mode=tla.params.RoundMode.CAST_RINT,
        )
        lane = tla.arange(0, dtype=tla.Int16)
        even_lanes = tla.cmp(tla.bitwise_and(lane, tla.full(1, tla.Int16)), 0, "eq")
        mask_f32, _ = tla.update_mask(64, tla.Float32)
        mask_bf16, _ = tla.update_mask(128, tla.BFloat16)
        zero_bf16 = tla.full(0.0, tla.BFloat16)
        if tla.const_expr(split_m):
            zero = tla.full(0.0, tla.Float32)
        for row in tla.range_constexpr(0, tile_rows // 2, 1):
            row_qk = raw + row * query_heads * raw_pitch
            row_weights = weights + row * query_heads
            first_weight = tla.make_tensor(row_weights, scalar).load(params=broadcast)
            even, odd = tla.make_tensor(row_qk, lanes).load(params=split)
            if tla.const_expr(split_m):
                even = tla.max(even, zero)
                odd = tla.max(odd, zero)
            acc_even = tla.mul(even, first_weight)
            acc_odd = tla.mul(odd, first_weight)
            for head in tla.range(1, query_heads, 1):
                weight = tla.make_tensor(row_weights + head, scalar).load(params=broadcast)
                even, odd = tla.make_tensor(row_qk + head * raw_pitch, lanes).load(params=split)
                if tla.const_expr(split_m):
                    even = tla.max(even, zero)
                    odd = tla.max(odd, zero)
                acc_even = tla.arch.mul_inplace_add(acc_even, even, weight)
                acc_odd = tla.arch.mul_inplace_add(acc_odd, odd, weight)
            score = tla.where(
                even_lanes,
                acc_even.to(tla.BFloat16, cast_even, mask_f32),
                acc_odd.to(tla.BFloat16, cast_odd, mask_f32),
            )
            _store_score_row(score_full, row, score, zero_bf16, mask_bf16)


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
def _encode_score(bits):
    sign = tla.full(-32768, tla.Int16).bitcast(tla.UInt16)
    return tla.where(tla.cmp(bits, sign, "ge"), tla.bitwise_not(bits), tla.bitwise_xor(bits, sign))


@tla.jit
def _score_key(bits):
    return bits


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
):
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
                    scores_row.ptr + kb * BLOCK_ELEMS,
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
        tid, _, _ = tla.arch.thread_idx()
        total = cdf_t[N_BINS - 1]
        rank = total - quota + 1
        value = cdf_t[tid]
        previous = value
        if tid > 0:
            previous = cdf_t[tid - 1]
        hit = (rank <= value and (tid == 0 or previous < rank)) or (tid == N_BINS - 1 and rank > total)
        left = quota - (total - value)
        tla.arch.sync_threads()
        if hit:
            cdf_t[0] = tid
            cdf_t[1] = left
    tla.pipe_barrier(tla.pipes.ALL)


@tla.jit
def _pack_matching_lanes(load_t, packed_lanes, base, vis, threshold, complete, compare):
    with tla.vec.func(mode="simd"):
        tla.arch.clear_ar()
        target = tla.full(threshold.to(tla.Int16), tla.Int16).bitcast(tla.UInt16)
        lane = tla.arange(dtype=tla.Int16)
        append = tla.params.UnalignStoreParams(
            post_mode=tla.params.PostMode.POST_MODE_UPDATE_NBYTES,
        )
        for ch in tla.range(0, BLOCK_CHUNKS, 1):
            orig = tla.tile_view(load_t, tla.make_shape(CHUNK), tla.make_coord(ch)).load()
            key = _score_key(orig.bitcast(tla.UInt16))
            keep = tla.cmp(key, target, compare)
            if tla.const_expr(not complete):
                width = vis - base - ch * CHUNK
                if width > CHUNK:
                    width = CHUNK
                if width < 0:
                    width = 0
                valid, _ = tla.update_mask(width, tla.UInt16)
                keep = tla.bitwise_and(keep, valid)
            local = lane + tla.full((ch * CHUNK).to(tla.Int16), tla.Int16)
            packed_lanes.store(tla.squeeze(local, keep, record_nbytes=True), append)
    tla.pipe_barrier(tla.pipes.ALL)
    return (tla.arch.get_ar() // tla.Int64(2)).to(tla.Int32)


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
            key = score_bits[local_gt].bitcast(tla.UInt16).to(tla.Int32)
            raw = key ^ 32768
            if key < 32768:
                raw = 65535 - key
            val_t[used_gt + gi] = raw.to(tla.Int16)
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
                key = dest.load().bitcast(tla.UInt16)
                sign = tla.full(-32768, tla.Int16).bitcast(tla.UInt16)
                bits = tla.where(tla.cmp(key, sign, "ge"), tla.bitwise_xor(key, sign), tla.bitwise_not(key))
                dest.store(tla.where(val_valid, bits.bitcast(tla.Int16), invalid_val))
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


# Pick a score cutoff from spaced samples, then retain every score at
# or above it. The cutoff only affects performance: the radix selection is
# exact when the candidates fit and number at least K, otherwise scan all.
FILTER_CAPACITY = 8192
SHORT_FILTER_CAPACITY = 6144
PREFILL_FILTER_MIN_KEYS = 32768
SHORT_PREFILL_FILTER_MIN_KEYS = 24576
# The packed lane index is a signed i16, so at most 32768 keys fit.
FILTER_CHUNKS = 128
SPLIT_M_FILTER_CHUNKS = 64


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
def _sample_cutoff(scores_row, load_t, hist_t, cdf_t, vis, topk, sample_blocks=1, short_prefill=False):
    # Estimate a cutoff above the exact top-k rank, leaving room for sampling error.
    span = 4 * CHUNK
    sample_groups = BLOCK_CHUNKS * sample_blocks // 4
    intervals = vis // span
    layout = tla.make_layout(tla.make_shape(span), tla.make_stride(1))
    for i in tla.range(0, sample_groups, 1):
        segment = (2 * i + 1) * intervals // (2 * sample_groups)
        sample = tla.make_tensor(scores_row.ptr + segment * span, layout)
        tla.copy(tla.tile_view(load_t, tla.make_shape(span), tla.make_coord(i)), sample)
    tla.pipe_barrier(tla.pipes.ALL)
    block_layout = tla.make_layout(tla.make_shape(BLOCK_ELEMS), tla.make_stride(1))
    if tla.const_expr(short_prefill):
        sample_rank = (3 * topk * BLOCK_ELEMS * sample_blocks + 2 * vis - 1) // (2 * vis)
    else:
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
def _filter_score_block(load_t, packed_lanes, width, raw_cutoff, complete, positive, filter_chunks):
    with tla.vec.func(mode="simd"):
        tla.arch.clear_ar()
        target = tla.full(raw_cutoff.to(tla.Int16), tla.Int16)
        lane = tla.arange(dtype=tla.Int16)
        append = tla.params.UnalignStoreParams(
            post_mode=tla.params.PostMode.POST_MODE_UPDATE_NBYTES,
        )
        for ch in tla.range(0, filter_chunks, 1):
            bits = tla.tile_view(load_t, tla.make_shape(CHUNK), tla.make_coord(ch)).load().bitcast(tla.Int16)
            keep = tla.cmp(bits.bitcast(tla.UInt16), target.bitcast(tla.UInt16), "ge")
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
    filter_capacity,
    filter_chunks,
):
    filter_elems = filter_chunks * CHUNK
    src_bits = tla.make_tensor(
        tla.recast_ptr(load_t.ptr, dtype=tla.Int16),
        tla.make_layout(tla.make_shape(filter_elems), tla.make_stride(1)),
    )
    compact_bits = tla.make_tensor(
        tla.recast_ptr(compact_scores.ptr, dtype=tla.Int16),
        tla.make_layout(tla.make_shape(filter_capacity), tla.make_stride(1)),
    )
    # Compare the raw BF16 bits directly against the inverse radix key.
    # Signed comparison rejects negative bits at nonnegative cutoffs.
    # For negative cutoffs the qualifying raw bits form an unsigned prefix.
    positive = True
    raw_cutoff = pivot
    filled = tla.Int32(0)
    for kb in tla.range(first, last, 1):
        if filled <= filter_capacity:
            _load_score_block(load_t, scores_row, kb, max_k, filter_elems)
            width = vis - kb * filter_elems
            count = tla.Int32(0)
            if positive:
                if width >= filter_elems:
                    count = _filter_score_block(load_t, packed_lanes, width, raw_cutoff, True, True, filter_chunks)
                else:
                    count = _filter_score_block(load_t, packed_lanes, width, raw_cutoff, False, True, filter_chunks)
            else:
                if width >= filter_elems:
                    count = _filter_score_block(load_t, packed_lanes, width, raw_cutoff, True, False, filter_chunks)
                else:
                    count = _filter_score_block(load_t, packed_lanes, width, raw_cutoff, False, False, filter_chunks)
            if filled + count <= filter_capacity and count > 0:
                with tla.vec.func(mode="simt", thread_block_dim=SIMT_THREADS):
                    tid, _, _ = tla.arch.thread_idx()
                    for i in tla.range(tid, count, SIMT_THREADS):
                        local = packed_lanes[i].to(tla.Int32)
                        compact_bits[filled + i] = src_bits[local]
                        compact_idx[filled + i] = offset + kb * filter_elems + local
                tla.pipe_barrier(tla.pipes.ALL)
            filled = filled + count
    return filled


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
def _tile_topk(
    scores,
    visible,
    out_idx,
    out_val,
    query_row,
    ring_row,
    tile_rows: tla.Constexpr[int],
    max_k,
    short_prefill: tla.Constexpr[bool],
    key_length=None,
    query_length=None,
    query_offset=None,
    cache_16k=False,
    split_m=False,
):
    filter_chunks = SPLIT_M_FILTER_CHUNKS if split_m else FILTER_CHUNKS
    filter_elems = filter_chunks * CHUNK
    topk = 2048
    layout_block = tla.make_layout(tla.make_shape(BLOCK_ELEMS), tla.make_stride(1))
    layout_bins = tla.make_layout(tla.make_shape(N_BINS), tla.make_stride(1))
    layout_topk = tla.make_layout(tla.make_shape(topk), tla.make_stride(1))
    layout_row = tla.make_layout(tla.make_shape(max_k), tla.make_stride(1))

    hist_t = tla.make_tensor(tla.allocate(N_BINS, tla.Int16, tla.AddressSpace.ub, 256), layout_bins)
    cdf_t = tla.make_tensor(tla.allocate(N_BINS, tla.Int32, tla.AddressSpace.ub, 256), layout_bins)
    val_t = tla.make_tensor(tla.allocate(topk, tla.Int16, tla.AddressSpace.ub, 256), layout_topk)

    # With enough independent queries to occupy the AIVs, each long row
    # can use the larger scan blocks at shorter key lengths as well.
    filter_min_keys = SHORT_PREFILL_FILTER_MIN_KEYS if short_prefill else PREFILL_FILTER_MIN_KEYS
    if tla.const_expr(cache_16k):
        use_candidate_filter = False
    elif tla.const_expr(key_length is None):
        use_candidate_filter = max_k >= filter_min_keys
    else:
        use_candidate_filter = True
    filter_size = filter_elems if use_candidate_filter else 1
    filter_layout = tla.make_layout(tla.make_shape(filter_size), tla.make_stride(1))
    # The 8-row FP32 variant needs another 64 KiB of raw QK per AIV.
    # Prefiltering finishes before emission, so reuse its temporary space
    # for two i16 lane lists followed by two i32 output index arrays.
    emit_size = 2 * BLOCK_ELEMS
    if tla.const_expr(split_m):
        emit_size = 2 * BLOCK_ELEMS + 4 * topk
    scratch = tla.allocate(max(2 * filter_size, emit_size), tla.Int16, tla.AddressSpace.ub, 256)
    filter_load = tla.make_tensor(tla.recast_ptr(scratch, dtype=tla.BFloat16), filter_layout)
    filter_lanes = tla.make_tensor(scratch + filter_size, filter_layout)
    gt_lane_t = tla.make_tensor(scratch, layout_block)
    eq_lane_t = tla.make_tensor(scratch + BLOCK_ELEMS, layout_block)
    if tla.const_expr(split_m):
        output_ids = tla.recast_ptr(scratch + 2 * BLOCK_ELEMS, dtype=tla.Int32)
        idx_t = tla.make_tensor(output_ids, layout_topk)
        eq_idx_t = tla.make_tensor(output_ids + topk, layout_topk)
    else:
        idx_t = tla.make_tensor(tla.allocate(topk, tla.Int32, tla.AddressSpace.ub, 256), layout_topk)
        eq_idx_t = tla.make_tensor(tla.allocate(topk, tla.Int32, tla.AddressSpace.ub, 256), layout_topk)
    filter_capacity = SHORT_FILTER_CAPACITY if short_prefill else FILTER_CAPACITY
    compact_size = filter_capacity if use_candidate_filter else 1
    # CDF and emission read a whole block and mask the tail.
    compact_score_size = (compact_size + BLOCK_ELEMS - 1) // BLOCK_ELEMS * BLOCK_ELEMS if use_candidate_filter else 1
    if tla.const_expr(split_m):
        compact_score_size = max(BLOCK_ELEMS, compact_score_size)
    compact_score_layout = tla.make_layout(tla.make_shape(compact_score_size), tla.make_stride(1))
    compact_idx_layout = tla.make_layout(tla.make_shape(compact_size), tla.make_stride(1))
    compact_scores = tla.make_tensor(
        tla.allocate(compact_score_size, tla.BFloat16, tla.AddressSpace.ub, 256), compact_score_layout
    )
    if tla.const_expr(split_m):
        # The 8-row variant reuses the compact score storage. The first
        # block holds samples before compaction, or full-scan data after
        # the compact result was discarded. It is never live with both.
        load_t = tla.make_tensor(compact_scores.ptr, layout_block)
    else:
        load_t = tla.make_tensor(tla.allocate(BLOCK_ELEMS, tla.BFloat16, tla.AddressSpace.ub, 256), layout_block)
    compact_idx = tla.make_tensor(tla.allocate(compact_size, tla.Int32, tla.AddressSpace.ub, 256), compact_idx_layout)

    if tla.const_expr(key_length is None):
        prefix_cols = max_k
    else:
        prefix_cols = topk
    if tla.const_expr(cache_16k):
        cache_layout = tla.make_layout(tla.make_shape(16384), tla.make_stride(1))
        cache = tla.make_tensor(tla.allocate(16384, tla.BFloat16, tla.AddressSpace.ub, 256), cache_layout)
    for local_row in tla.range(0, tile_rows, 1):
        row = query_row + local_row
        if tla.const_expr(key_length is None):
            vis = visible[row]
        else:
            vis = key_length + query_offset + local_row + 1 - query_length
        offset = tla.Int32(0)
        scores_row = tla.make_tensor(scores.ptr + (ring_row + local_row).to(tla.Int64) * tla.Int64(max_k), layout_row)
        want = tla.Int32(topk)
        if want > vis:
            want = vis
        if vis <= topk:
            _write_visible_prefix(scores_row, out_idx, out_val, idx_t, val_t, row, vis, offset, prefix_cols, topk)
        else:
            use_filter = tla.Int32(0)
            filled = tla.Int32(0)
            used_gt = tla.Int32(0)
            used_eq = tla.Int32(0)
            if tla.const_expr(use_candidate_filter):
                if vis >= filter_min_keys:
                    if tla.const_expr(key_length is None):
                        sample_twice = max_k >= 524288
                    else:
                        sample_twice = False
                    if tla.const_expr(sample_twice):
                        cut = _sample_cutoff(scores_row, filter_load, hist_t, cdf_t, vis, topk, sample_blocks=2)
                    else:
                        cut = _sample_cutoff(scores_row, load_t, hist_t, cdf_t, vis, topk, short_prefill=short_prefill)
                    filter_blocks = (vis + filter_elems - 1) // filter_elems
                    filled = _filter_scores(
                        scores_row,
                        filter_load,
                        filter_lanes,
                        compact_scores,
                        compact_idx,
                        tla.Int32(0),
                        filter_blocks,
                        vis,
                        offset,
                        cut,
                        max_k,
                        filter_capacity,
                        filter_chunks,
                    )
                    if filled >= topk and filled <= filter_capacity:
                        use_filter = tla.Int32(1)
            if tla.const_expr(cache_16k):
                tla.copy(cache, tla.make_tensor(scores_row.ptr, cache_layout))
                tla.pipe_barrier(tla.pipes.ALL)
                radix_row = cache
            else:
                radix_row = scores_row
            first = tla.Int32(0)
            last = (vis + BLOCK_ELEMS - 1) // BLOCK_ELEMS
            high_bin = tla.Int32(0)
            quota = want
            for digit in (0, 1):
                if use_candidate_filter and use_filter != 0:
                    _compact_cdf(compact_scores, hist_t, cdf_t, filled, high_bin, digit)
                else:
                    _radix_cdf(load_t, hist_t, cdf_t, radix_row, first, last, vis, high_bin, digit, max_k, cache_16k)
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
                    if tla.const_expr(cache_16k):
                        emit_load = tla.make_tensor(cache.ptr + emit_block * BLOCK_ELEMS, layout_block)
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


@tla.jit
def _query_tile_batch(q_prefix, tile, batch_count, tile_rows):
    row = tile * tile_rows
    lo = tla.Int32(0)
    hi = batch_count
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if q_prefix[mid] <= row:
            lo = mid
        else:
            hi = mid
    start = q_prefix[lo]
    end = q_prefix[lo + 1]
    return lo, (row - start) // tile_rows, end - start


@tla.jit
def _prefill_body(
    q: tla.Tensor,  # fp4 packed [rows*32, 128]
    k: tla.Tensor,  # fp4 packed, column-major (128, pages*page)
    sq: tla.Tensor,  # e8m0 [rows*32, 4]
    sk: tla.Tensor,  # e8m0 column-major (4, pages*page)
    w: tla.Tensor,  # f32 [rows, 32]
    block_table: tla.Tensor,  # i32 [batch, pages]
    key_lengths: tla.Tensor,  # i32 [batch]
    scores: tla.Tensor,  # bf16 [cores * tile_rows, score_cols]
    visible_rows: tla.Tensor,
    out_idx: tla.Tensor,
    out_val: tla.Tensor,
    page_size: tla.Constexpr[int],
    rows,
    query_heads: tla.Constexpr[int],
    head_dim: tla.Constexpr[int],
    tile_rows: tla.Constexpr[int],
    batch_count,
    score_cols,
    dynamic_lengths: tla.Constexpr[bool],
    q_prefix=None,
    cache_16k: tla.Constexpr[bool] = False,
    fp32_qk: tla.Constexpr[bool] = False,
    split_m: tla.Constexpr[bool] = False,
) -> None:
    dtype_a = q.ptr.dtype
    dtype_b = k.ptr.dtype

    tile_m = tile_rows * query_heads
    raw_pitch = 2 * page_size
    pages = block_table.origin_shape[1]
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
    # FIXP and Vector use separate halves of each UB row for adjacent pages.
    qk_dtype = tla.Float32 if fp32_qk else tla.BFloat16
    raw_ub = tla.allocate(tile_m // 2 * raw_pitch + page_size, qk_dtype, tla.AddressSpace.ub, 512)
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
    if tla.const_expr(not fp32_qk):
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

    # Stride query tiles across AICs as soon as they outnumber the cores.
    tiles_per_batch = rows // tile_rows
    if tla.const_expr(dynamic_lengths):
        tiles_q = w.origin_shape[0] // tile_rows
    else:
        tiles_q = batch_count * tiles_per_batch
    blocks = tla.arch.block_num()
    if tla.const_expr(dynamic_lengths):
        # Each worker's score ring is private. An exact row TopK requires all
        # visible pages for the tile to be produced by the same worker.
        page_groups = 1
    else:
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
            if tla.const_expr(dynamic_lengths):
                batch, local_tile, batch_rows = _query_tile_batch(q_prefix, cube_qt, batch_count, tile_rows)
            else:
                batch = cube_qt // tiles_per_batch
                local_tile = cube_qt % tiles_per_batch
                batch_rows = rows
            page_group = cube_task % page_groups
            visible = key_lengths[batch] + (local_tile + 1) * tile_rows - batch_rows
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

                    # A split transfer owns both destinations until FIX finishes.
                    mutex_l0c.lock(pipe=tla.pipes.FIX)
                    tla.cross_core_wait_flag(free_flags[slot], tla.pipes.FIX, aiv_id=0)
                    if tla.const_expr(split_m):
                        tla.cross_core_wait_flag(free_flags[slot], tla.pipes.FIX, aiv_id=1)
                        _fix_split_m_pf(raw_slots[slot], l0_cs[slot], page_size, raw_pitch, tile_m)
                        tla.cross_core_set_flag(ready_flags[slot], tla.pipes.FIX, aiv_id=0)
                    else:
                        if tla.const_expr(fp32_qk):
                            _fix_to_aivs_fp32_pf(
                                raw_slots[slot], l0_cs[slot], page_size, raw_pitch, 0, first_m, tile_m, 0
                            )
                        else:
                            _fix_to_aivs(raw_slots[slot], l0_cs[slot], page_size, raw_pitch, 0, first_m, tile_m, 0)
                        tla.cross_core_set_flag(ready_flags[slot], tla.pipes.FIX, aiv_id=0)
                        tla.cross_core_wait_flag(free_flags[slot], tla.pipes.FIX, aiv_id=1)
                        if tla.const_expr(fp32_qk):
                            _fix_to_aivs_fp32_pf(
                                raw_slots[slot], l0_cs[slot], page_size, raw_pitch, first_m, second_m, tile_m, 1
                            )
                        else:
                            _fix_to_aivs(
                                raw_slots[slot], l0_cs[slot], page_size, raw_pitch, first_m, second_m, tile_m, 1
                            )
                    mutex_l0c.unlock(pipe=tla.pipes.FIX)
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
            if tla.const_expr(dynamic_lengths):
                batch, local_tile, batch_rows = _query_tile_batch(q_prefix, vector_qt, batch_count, tile_rows)
            else:
                batch = vector_qt // tiles_per_batch
                local_tile = vector_qt % tiles_per_batch
                batch_rows = rows
            page_group = vector_task % page_groups
            visible = key_lengths[batch] + (local_tile + 1) * tile_rows - batch_rows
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
            ring_row_start = tla.arch.block_idx() * tile_rows + sub * first_rows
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
            mutex_w.lock(pipe=tla.pipes.VECTOR)
            if tla.const_expr(not fp32_qk):
                w_flat = tla.make_tensor(
                    w_ub,
                    tla.make_layout(tla.make_shape(tile_rows * query_heads), tla.make_stride(1)),
                )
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
                    if tla.const_expr(fp32_qk):
                        _reduce_score_page_fp32(
                            raw_slots[slot], w_ub, score_full, raw_pitch, query_heads, tile_rows, split_m
                        )
                    else:
                        _reduce_score_page(raw_slots[slot], w_bf16_ub, score_full, raw_pitch, query_heads, tile_rows)
                    mutex_score.unlock(pipe=tla.pipes.VECTOR)
                    tla.cross_core_set_flag(free_flags[slot], tla.pipes.VECTOR, aiv_id=0)
                    tla.cross_core_set_flag(free_flags[slot], tla.pipes.VECTOR, aiv_id=1)
                    score_gm = tla.make_tensor(
                        scores.ptr
                        + ring_row_start.to(tla.Int64) * tla.Int64(score_cols)
                        + (vector_page * page_size).to(tla.Int64),
                        tla.make_layout(
                            tla.make_shape(aiv_m, page_size),
                            tla.make_stride(score_cols, 1),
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
            tla.pipe_barrier(tla.pipes.ALL)
            if tla.const_expr(dynamic_lengths):
                _tile_topk(
                    scores,
                    visible_rows,
                    out_idx,
                    out_val,
                    aiv_row_start,
                    ring_row_start,
                    tile_rows // 2,
                    score_cols,
                    True,
                    key_lengths[batch],
                    batch_rows,
                    local_tile * tile_rows + sub * first_rows,
                    cache_16k,
                    split_m,
                )
            else:
                _tile_topk(
                    scores,
                    visible_rows,
                    out_idx,
                    out_val,
                    aiv_row_start,
                    ring_row_start,
                    tile_rows // 2,
                    score_cols,
                    score_cols <= 65536,
                )
        tla.pipe_barrier(tla.pipes.ALL)


@tla.kernel(core_ratio=tla.arch.C1V2)
def qli_v2_prefill_main(
    q: tla.Tensor,
    k: tla.Tensor,
    sq: tla.Tensor,
    sk: tla.Tensor,
    w: tla.Tensor,
    block_table: tla.Tensor,
    key_lengths: tla.Tensor,
    scores: tla.Tensor,
    out_idx: tla.Tensor,
    out_val: tla.Tensor,
    q_prefix: tla.Tensor,
    cache_16k: tla.Constexpr[bool] = False,
    fp32_qk: tla.Constexpr[bool] = False,
    split_m: tla.Constexpr[bool] = False,
):
    batches = block_table.origin_shape[0]
    # With half as many query rows the FP32 ping-pong QK buffer has the
    # same UB footprint as the BF16 specialization.
    tile_rows = FP32_PREFILL_TILE_ROWS if fp32_qk else PREFILL_TILE_ROWS
    if tla.const_expr(split_m):
        tile_rows = FP32_SPLIT_M_ROWS
    _prefill_body(
        q,
        k,
        sq,
        sk,
        w,
        block_table,
        key_lengths,
        scores,
        key_lengths,
        out_idx,
        out_val,
        128,
        tile_rows,
        32,
        128,
        tile_rows,
        batches,
        scores.origin_shape[1],
        True,
        q_prefix,
        cache_16k,
        fp32_qk,
        split_m,
    )
