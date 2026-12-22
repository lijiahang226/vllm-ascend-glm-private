"""Catlass DSL topk radix for GLM QLI on Ascend 950."""

from __future__ import annotations

import catlass.tla as tla

from .decode_plan import ROW_HEADER

# ---- TopK 常量（全部与 max_k 无关） ---------------------------------------
CHUNK = 128  # 一次向量处理的元素数
N_BINS = 256  # 8-bit 直方图 bin 数
SIMT_THREADS = 256
MAX_SHARE = 8
# Ascend 950: the additional cross-AIV reductions only pay off for long
# rows. In B8/B12/B60 replay sweeps the crossover was 32K to 48K keys.
COMPACT_SPLIT_MIN_KEYS = 56 * 1024


# =========================================================================
# S2: exact streaming radix TopK
# =========================================================================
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
def _write_shard_indices(
    out_idx,
    idx_t,
    eq_idx_t,
    prefix,
    high_part,
    low_part,
    row,
    shard,
    high,
    low,
    quota,
    used_gt,
    used_eq,
    want,
    topk,
    group_ties,
):
    # Both CDFs are already globally visible. Every earlier shard has
    # count(hi > high) + count(hi == high and lo > low) strict winners.
    # Clamp the prefix of equal keys once to match the serial merge.
    dst = tla.make_tensor(out_idx.ptr + row * topk, tla.make_layout(tla.make_shape(topk), tla.make_stride(1)))
    with tla.vec.func(mode="simt", thread_block_dim=SIMT_THREADS):
        tid, _, _ = tla.arch.thread_idx()
        if tid == 0:
            gt = tla.Int32(0)
            eq = tla.Int32(0)
            for prev in tla.range(0, shard, 1):
                base = prev * N_BINS
                gt = gt + high_part[base + N_BINS - 1] - high_part[base + high]
                upto = low_part[base + low]
                gt = gt + low_part[base + N_BINS - 1] - upto
                eq = eq + upto
                if low > 0:
                    eq = eq - low_part[base + low - 1]
            if eq > quota:
                eq = quota
            count = used_eq
            if count > quota - eq:
                count = quota - eq
            tie_start = want - quota + eq
            if not group_ties:
                gt = gt + eq
                tie_start = gt + used_gt
            prefix[0] = gt
            prefix[1] = tie_start
            prefix[2] = count
        tla.arch.sync_threads()
        for i in tla.range(tid, used_gt, SIMT_THREADS):
            dst[prefix[0] + i] = idx_t[i]
        for j in tla.range(tid, prefix[2], SIMT_THREADS):
            dst[prefix[1] + j] = eq_idx_t[j]
        if shard == 0:
            for k in tla.range(want + tid, topk, SIMT_THREADS):
                dst[k] = tla.Int32(-1)
    tla.pipe_barrier(tla.pipes.ALL)


@tla.jit
def _merge_candidates(work, idx_t, val_t, counts_t, share, quota, threshold, want, topk, group_ties):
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
                # If padding used to force a single AIV per row, keep
                # that order: all greater scores, then ties in key order.
                eq_dst = pos + ng
                pos = eq_dst
                if group_ties:
                    eq_dst = want - eq_left
                else:
                    pos = pos + ne
                counts_t[4 * slot + 3] = eq_dst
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
                tie_start = counts_t[4 * part + 3]
                idx_t[tie_start + eq_i] = work[part_base + 2 * topk + eq_i]
                val_t[tie_start + eq_i] = eq_bits
        for pad_i in tla.range(want + tid_merge, topk, SIMT_THREADS):
            idx_t[pad_i] = tla.Int32(-1)
            val_t[pad_i] = tla.Int16(-128)
    tla.pipe_barrier(tla.pipes.ALL)


# Pick a score cutoff from spaced samples, then retain every score at
# or above it. The cutoff only affects performance: the radix selection is
# exact when the candidates fit and number at least K, otherwise scan all.
FILTER_CAPACITY = 8192
FILTER_MIN_KEYS = 262144
# One AIV scans a whole row in compact graph decode. Below this length,
# the sampling and compaction passes can outweigh the two radix scans.
UNSHARDED_FILTER_MIN_KEYS = 48 * 1024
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
def _clear_padding(out_idx, idx_t, row_map, live, rows, block, blocks, topk):
    # Graph decode returns only indices. Write each padding row once, even
    # after a replay that filled it with valid indices. Never read scores.
    if block + live < rows:
        with tla.vec.func(mode="simd"):
            invalid = tla.full(-1, tla.Int32)
            for chunk in tla.range(0, topk // 64, 1):
                tla.tile_view(idx_t, tla.make_shape(64), tla.make_coord(chunk)).store(invalid)
        tla.pipe_barrier(tla.pipes.ALL)
        layout = tla.make_layout(tla.make_shape(topk), tla.make_stride(1))
        for pad in tla.range(live + block, rows, blocks):
            row = row_map[ROW_HEADER + pad]
            tla.copy(tla.make_tensor(out_idx.ptr + row * topk, layout), idx_t)
        tla.pipe_barrier(tla.pipes.ALL)


@tla.kernel
def qli_topk(
    scores: tla.Tensor,  # bf16 [rows, max_k], max_k is page-aligned
    visible: tla.Tensor,  # i32 [rows], valid prefix length
    offsets: tla.Tensor,  # i32 [rows] score offsets, or decode row map with implicit zero offsets
    rpart: tla.Tensor,  # i32 [rows, 2 * MAX_SHARE * N_BINS]
    candidates: tla.Tensor,  # i32 [rows, MAX_SHARE * (3 * topk + 8)] for split rows
    out_idx: tla.Tensor,  # i32 [rows, topk]
    out_val: tla.Tensor,  # bf16 [rows, topk]
    rows: tla.Constexpr[int],
    max_k: tla.Constexpr[int],
    topk: tla.Constexpr[int],
    filter_min_keys: tla.Constexpr[int] = FILTER_MIN_KEYS,
    enable_candidate_filter: tla.Constexpr[bool] = True,
    dense_decode: tla.Constexpr[bool] = False,
    compact_decode: tla.Constexpr[bool] = False,
    indices_only: tla.Constexpr[bool] = False,
    prefill_order: tla.Constexpr[bool] = False,
) -> None:
    """Select exact TopK. The indices-only graph specialization may leave values unwritten."""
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

    if tla.const_expr(rows is None):
        query_rows = visible.origin_shape[0]
        dense = dense_decode
        large_prefill = False
    else:
        query_rows = rows
        dense = rows >= 64
        large_prefill = rows >= 4096
    filter_threshold = PREFILL_FILTER_MIN_KEYS if dense else filter_min_keys
    if tla.const_expr(indices_only and compact_decode):
        filter_threshold = min(filter_threshold, UNSHARDED_FILTER_MIN_KEYS)
    cache_row = dense and topk < max_k <= 32768
    cache_size = ((max_k + BLOCK_ELEMS - 1) // BLOCK_ELEMS * BLOCK_ELEMS) if cache_row else 1
    cache_ptr = tla.allocate(cache_size, tla.BFloat16, tla.AddressSpace.ub, 256)
    use_candidate_filter = enable_candidate_filter and not cache_row and max_k >= filter_threshold and topk == 2048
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

    with tla.vector():
        blocks = tla.arch.block_num()
        block = tla.arch.block_idx()
        live = query_rows
        share = blocks // query_rows
        if tla.const_expr(compact_decode):
            live = offsets[0]
            _clear_padding(out_idx, idx_t, offsets, live, query_rows, block, blocks, topk)
            # Keep the original split for already-sharded rows. The prefix
            # path for short rows must also retain its sequential order.
            if live == 0:
                share = tla.Int32(1)
            elif share < 2 and offsets[1] > topk and offsets[2] >= COMPACT_SPLIT_MIN_KEYS:
                share = blocks // live
        if share < 1:
            share = 1
        if share > MAX_SHARE:
            share = MAX_SHARE
        if max_k <= topk:
            share = 1
        # Changing the filter partition for sharded rows would change tie
        # ordering. Only lower the cutoff for an unsharded live row. A
        # collective can be skipped only on a uniform decision across AIVs.
        row_min_keys = tla.Int32(filter_min_keys)
        try_filter = tla.Int32(1)
        if tla.const_expr(indices_only and compact_decode):
            if share == 1:
                row_min_keys = tla.Int32(min(filter_min_keys, UNSHARDED_FILTER_MIN_KEYS))
            elif offsets[2] < filter_min_keys:
                try_filter = tla.Int32(0)
        shard = block % share
        start = block // share
        end = live
        if share > 1:
            # Spare AIVs have one empty task and join both cross-core barriers.
            end = start + 1
        for task in tla.range(start, end, blocks // share):
            work_row = task
            active = task < live
            if not active:
                work_row = 0
            if tla.const_expr(compact_decode):
                row = offsets[ROW_HEADER + work_row]
                offset = tla.Int32(0)
                # Scratch is indexed by active work, never the padded row ID.
                candidate_base = work_row * share * (3 * topk + 8)
            else:
                row = work_row
                offset = offsets[row]
                candidate_base = work_row * MAX_SHARE * (3 * topk + 8)
            vis = visible[row]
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
                part_ptr = rpart.ptr + work_row * 2 * MAX_SHARE * N_BINS
                high_part = tla.make_tensor(part_ptr, layout_parts)
                low_part = tla.make_tensor(part_ptr + MAX_SHARE * N_BINS, layout_parts)
                use_filter = tla.Int32(0)
                filled = tla.Int32(0)
                used_gt = tla.Int32(0)
                used_eq = tla.Int32(0)
                if tla.const_expr(use_candidate_filter):
                    if active and vis >= row_min_keys:
                        # A larger sample reduces full-scan fallback on long prefill rows.
                        if tla.const_expr(large_prefill and max_k >= 524288):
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
                    cand_ptr_filter = candidates.ptr + candidate_base
                    if try_filter != 0:
                        if _filter_is_exact(filled, active, shard, share, cand_ptr_filter, topk, cdf_t):
                            use_filter = tla.Int32(1)

                if tla.const_expr(cache_row):
                    cache_layout = tla.make_layout(tla.make_shape(max_k), tla.make_stride(1))
                    cache = tla.make_tensor(cache_ptr, cache_layout)
                    tla.copy(cache, scores_row)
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
                            emit_load = tla.make_tensor(cache_ptr + emit_block * BLOCK_ELEMS, layout_block)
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

                if share > 1 and indices_only:
                    if active:
                        # All shards have completed both histogram barriers. A
                        # short row must keep its original token order, including
                        # when other rows in the same wave need a radix pass.
                        if prefill_order and vis <= topk:
                            if shard == 0:
                                _write_visible_prefix(
                                    scores_row, out_idx, out_val, idx_t, val_t, row, vis, offset, max_k, topk
                                )
                        else:
                            _write_shard_indices(
                                out_idx,
                                idx_t,
                                eq_idx_t,
                                cdf_t,
                                high_part,
                                low_part,
                                row,
                                shard,
                                high_bin,
                                threshold - high_bin * 256,
                                quota,
                                used_gt,
                                used_eq,
                                want,
                                topk,
                                prefill_order or blocks < 2 * query_rows,
                            )
                elif share > 1:
                    stride = 3 * topk + 8
                    cand_ptr = candidates.ptr + candidate_base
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
                        tla.copy(
                            tla.make_tensor(tla.recast_ptr(slot_ptr + 8 + topk, dtype=tla.Int16), layout_topk), val_t
                        )
                        tla.copy(tla.make_tensor(slot_ptr + 8 + 2 * topk, layout_topk), eq_idx_t)
                    tla.sync_all_aiv()
                    if active and shard == 0:
                        work = tla.make_tensor(
                            cand_ptr, tla.make_layout(tla.make_shape(MAX_SHARE * stride), tla.make_stride(1))
                        )
                        _merge_candidates(
                            work, idx_t, val_t, cdf_t, share, quota, threshold, want, topk, blocks < 2 * query_rows
                        )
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
                    if tla.const_expr(indices_only):
                        tla.copy(tla.make_tensor(out_idx.ptr + row * topk, layout_topk), idx_t)
                        tla.pipe_barrier(tla.pipes.ALL)
                    else:
                        _write_topk(out_idx, out_val, idx_t, val_t, row, topk)
