"""Segment-driven per-row AIV radix TopK core for strict LI/LD scheduling.

This module is additive: the existing ``kernels.topk_sizing``
module, the public QLI v2 host entry and the legacy ``quant_lightning_indexer``
tree are untouched.

The selection semantics are exactly those of ``qli_v2_local_topk`` /
``QliRawTopKSelector``:

* BF16 values map to monotonic UINT16 keys;
* threshold rank is ascending ``valid_len - topk + 1``;
* a high-byte CDF picks the high bin, then a conditional low-byte CDF picks the
  low byte, so ``kth = (high << 8) | low``;
* emitted order is every ``key > kth`` in merge order followed by the first
  ``topk - count(gt)`` entries with ``key == kth`` in merge order.

Only the row *ownership* is different.  One hardware block no longer owns a
whole row: a block iterates over ``(segment, row)`` pairs

    pair = block_idx + k * block_num,   pair < seg_count * 6

so the launch grid stays a fixed small number (for example 64) no matter how
many segments the strict LI/LD scheduler produces.  ``max_segments`` is only a
static upper bound for the descriptor arrays.

For one pair the local key range is

    local_len = clamp(visible_row - seg_kbegin, 0, seg_klocal)

where ``visible_row`` comes from ``seg_row_visible[seg, row]`` (strict LI/LD
``mask_mode=3`` scheduling has a different valid S2 per Q row) and the kernel
scans ``scores[seg_qrow + row, seg_kbegin + pos]`` for ``pos in [0, local_len)``.
When ``use_row_visible=False`` the group-level ``seg_visible[seg]`` is used
instead.  Every emitted index is the global token index ``seg_kbegin + pos``,
never the local ``pos``.

Two output modes share the identical algorithm:

* ``seg_slot < 0``  writes ``out_idx`` / ``out_val`` at row
  ``seg_qrow + row``; a valid index additionally gets
  ``out_offset[seg_qrow + row]``.
* ``seg_slot >= 0`` writes ``part_idx`` / ``part_bits`` at row
  ``seg_slot * 6 + row``; partial indices never get ``out_offset`` because the
  LD merge applies the offset once, at the end.  ``part_bits`` stores raw BF16
  bits as UINT16 so they can be fed to the LD merge unchanged.

Invalid slots are ``idx = -1`` and value ``-inf`` (raw bits ``0xFF80``).

Rows with ``row >= seg_active`` are skipped completely: a direct group only
owns rows ``seg_qrow .. seg_qrow + seg_active - 1`` and the remaining rows may
already belong to the next (packed) group.  A row with ``row < seg_active``
but ``local_len == 0`` is written as all-invalid, which is the correct
initialisation for that owned row.

Trunking, the history arrays, the two histograms and the fixed-slot compaction
are byte-for-byte the same algorithm as ``qli_v2_local_topk``; ``trunk`` must
be chosen with the same UB estimator (re-exported here).  All external and
history indices are Int64 and every GM offset is built from Int64, so
``T1 * max_k`` cannot overflow Int32.

Performance: the default ``SELECT_MODE_HW`` path replaces both thread-0
histogram scans with the vector histogram unit.  Two 128-key chunks are packed
into 256 lanes, ``ACCUMULATE BIN0`` yields ``CDF[0..127]`` and ``ACCUMULATE
BIN1`` yields the full ``CDF[128..255]``; the conditional low-byte pass uses
``high == target`` as a lane mask.  A 256-lane ``update_mask`` handles the
last, partially filled 256-key pair, so the CDF covers exactly ``merge_len``.
Thread 0 then runs only the unchanged 256-bin rank/target/prev/htotal and low
CDF arithmetic.  Compaction stays chunk-parallel: pass 1 counts gt/eq per
``SEL_CHUNK`` block, thread 0 builds exclusive prefixes, pass 2 lets each chunk
owner write its disjoint slice of ``selected_t``.  ``kth``, ``gt``, ``quota``
and the emitted order are bit-identical to the original path.

``SELECT_MODE_PAR`` keeps the previous ``PAR_H`` scalar-histogram variant
(topk <= 4096 only) and ``SELECT_MODE_SERIAL`` is the original thread-0
implementation; both are retained for fallback and differential tests.
"""

from __future__ import annotations

import catlass.tla as tla

from vllm_ascend.ops.cutlass.compiler import compile_with_cache_lock

from .topk_sizing import (
    DEFAULT_TRUNK,
    MAX_TOPK,
    UB_LIMIT_BYTES,
    choose_local_trunk,
    estimate_local_topk_ub,
)


CHUNK = 128
N_BINS = 256
SIMT_THREADS = 256
ROWS_PER_GROUP = 6
_COMPILE_OPTIONS = "--npu-arch 3510"


def _topk_pad(topk: int) -> int:
    return (topk + 255) // 256 * 256


def _align256(value: int) -> int:
    return (value + 255) // 256 * 256


# Analysis knobs.  ``PAR_H`` private histograms are used by the first
# ``PAR_H`` threads and merged by thread 0 (SELECT_MODE_PAR, topk<=4096 only);
# the compaction scan splits the merge array into ``SEL_CHUNK``-element chunks
# in every mode.  SELECT_MODE_HW replaces the histograms with vector
# ACCUMULATE CDF and works for every supported topk.
PAR_H = 16
SEL_CHUNK = 128
PARALLEL_SEL_MAX_TOPK = 4096
PAR_SCALARS = 8

# Selection implementation used by the compiled kernel.
SELECT_MODE_SERIAL = 0  # original thread-0 histogram + compaction
SELECT_MODE_PAR = 1  # PAR_H scalar histograms + chunked compaction (topk<=4096)
SELECT_MODE_HW = 2  # hardware ACCUMULATE CDF + chunked compaction

# ``par_scal_t`` slots (Int32).
PAR_TARGET = 0
PAR_RANK = 1
PAR_PREV = 2
PAR_HTOTAL = 3
PAR_TOTAL = 4
PAR_KTH = 5
PAR_GT = 6
PAR_QUOTA = 7


def estimate_local_topk_seg_ub(
    topk: int, trunk: int, select_mode: int = SELECT_MODE_HW
) -> int:
    """UB bytes for the segment kernel for the selected selection mode."""
    topk_pad = _topk_pad(topk)
    trunk_pad = (trunk + CHUNK - 1) // CHUNK * CHUNK
    merge_cap = topk_pad + trunk_pad
    # Hardware CDF reads one full 256-key pair past merge_len, so the merge
    # buffer is rounded up to a 256-element boundary.
    merge_alloc = (merge_cap + 255) // 256 * 256
    total = (
        _align256(merge_alloc * 2)
        + _align256(2 * topk_pad * 2)
        + _align256(2 * topk_pad * 8)
        + _align256(merge_cap * 2)
    )
    chunks = (topk_pad + trunk_pad + SEL_CHUNK - 1) // SEL_CHUNK
    if select_mode == SELECT_MODE_HW:
        # High- and low-byte CDFs live in separate halves of the Int16 buffer.
        # Sharing one 256-bin buffer lets the scalar ``total`` load be
        # re-materialised after the low-byte CDF store (the compiler does not
        # order scalar UB loads against vector stores), which corrupts rank.
        total += _align256(2 * N_BINS * 2)
        total += 2 * _align256(chunks * 4)
        total += _align256(PAR_SCALARS * 4)
    elif select_mode == SELECT_MODE_PAR:
        total += _align256(N_BINS * 4)
        total += _align256((N_BINS + 32) * 4)
        total += _align256(PAR_H * N_BINS * 4)
        total += 2 * _align256(chunks * 4)
        total += _align256(PAR_SCALARS * 4)
    else:
        total += _align256(N_BINS * 4)
        total += _align256((N_BINS + 32) * 4)
    return total


@tla.jit
def _serial_select(merge_t, hist_t, cdf_t, selected_t, merge_len, topk):
    """Original thread-0 radix selection, kept for topk > 4096."""
    with tla.vec.func(mode="simt", thread_block_dim=SIMT_THREADS):
        sel_tid, _, _ = tla.arch.thread_idx()
        if sel_tid == 0:
            for sel_bin in tla.range(0, N_BINS, 1):
                hist_t[sel_bin] = tla.Int32(0)
            for sel_scan in tla.range(0, merge_len, 1):
                sel_skey = tla.Int32(merge_t[sel_scan])
                sel_hi = sel_skey >> 8
                hist_t[sel_hi] = hist_t[sel_hi] + tla.Int32(1)
            sel_running = tla.Int32(0)
            for sel_bin2 in tla.range(0, N_BINS, 1):
                sel_running = sel_running + hist_t[sel_bin2]
                cdf_t[sel_bin2] = sel_running
            sel_total = sel_running
            sel_rank = sel_total - tla.Int32(topk) + 1
            sel_target = tla.Int32(-1)
            sel_prev = tla.Int32(0)
            for sel_bin3 in tla.range(0, N_BINS, 1):
                if sel_target < 0 and cdf_t[sel_bin3] >= sel_rank:
                    sel_target = sel_bin3
                    if sel_bin3 > 0:
                        sel_prev = cdf_t[sel_bin3 - 1]
            sel_htotal = sel_total - sel_prev
            for sel_bin4 in tla.range(0, N_BINS, 1):
                hist_t[sel_bin4] = tla.Int32(0)
            for sel_scan2 in tla.range(0, merge_len, 1):
                sel_skey2 = tla.Int32(merge_t[sel_scan2])
                if (sel_skey2 >> 8) == sel_target:
                    sel_lo = sel_skey2 & tla.Int32(255)
                    hist_t[sel_lo] = hist_t[sel_lo] + tla.Int32(1)
            sel_lorun = tla.Int32(0)
            sel_lorank = sel_rank - sel_prev
            sel_low = tla.Int32(-1)
            sel_loprev = tla.Int32(0)
            sel_locdf = tla.Int32(0)
            for sel_bin5 in tla.range(0, N_BINS, 1):
                sel_lorun = sel_lorun + hist_t[sel_bin5]
                if sel_low < 0 and sel_lorun >= sel_lorank:
                    sel_low = sel_bin5
                    sel_loprev = sel_lorun - hist_t[sel_bin5]
                    sel_locdf = sel_lorun
            sel_gt = (
                sel_total
                - (sel_prev + sel_htotal)
                + (sel_htotal - sel_locdf)
            )
            sel_kth = (sel_target << 8) | sel_low
            sel_quota = tla.Int32(topk) - sel_gt
            sel_gtw = tla.Int32(0)
            sel_eqw = tla.Int32(0)
            for sel_scan3 in tla.range(0, merge_len, 1):
                sel_ckey = tla.Int32(merge_t[sel_scan3])
                if sel_ckey > sel_kth:
                    selected_t[sel_gtw] = tla.Int16(sel_scan3)
                    sel_gtw = sel_gtw + tla.Int32(1)
                else:
                    if sel_ckey == sel_kth and sel_eqw < sel_quota:
                        selected_t[sel_gt + sel_eqw] = tla.Int16(sel_scan3)
                        sel_eqw = sel_eqw + tla.Int32(1)
    tla.pipe_barrier(tla.pipes.ALL)


@tla.jit
def _par_select(
    merge_t,
    hist_t,
    cdf_t,
    selected_t,
    par_hist_t,
    cnt_gt_t,
    cnt_eq_t,
    par_scal_t,
    merge_len,
    topk,
):
    """Parallel radix histograms + chunked gt-first/eq-first compaction.

    Semantics are identical to ``_serial_select``: the high/low CDFs, ``kth``,
    ``gt`` and ``quota`` are computed with the same arithmetic, and the output
    order stays every gt entry in merge order followed by the first ``quota``
    eq entries in merge order.
    """
    # High-byte histogram, PAR_H private copies.
    with tla.vec.func(mode="simt", thread_block_dim=SIMT_THREADS):
        hi_tid, _, _ = tla.arch.thread_idx()
        if hi_tid < PAR_H:
            hi_base = hi_tid * N_BINS
            for hi_bin in tla.range(0, N_BINS, 1):
                par_hist_t[hi_base + hi_bin] = tla.Int32(0)
            for hi_pos in tla.range(hi_tid, merge_len, PAR_H):
                hi_key = tla.Int32(merge_t[hi_pos])
                hi_bin2 = hi_key >> 8
                hi_slot = hi_base + hi_bin2
                par_hist_t[hi_slot] = par_hist_t[hi_slot] + tla.Int32(1)
    tla.pipe_barrier(tla.pipes.ALL)

    # Reduce PAR_H histograms and run the unchanged high-byte CDF.
    with tla.vec.func(mode="simt", thread_block_dim=SIMT_THREADS):
        hi_red_tid, _, _ = tla.arch.thread_idx()
        if hi_red_tid == 0:
            for hi_bin3 in tla.range(0, N_BINS, 1):
                hi_sum = tla.Int32(0)
                for hi_h in tla.range(0, PAR_H, 1):
                    hi_sum = hi_sum + par_hist_t[hi_h * N_BINS + hi_bin3]
                hist_t[hi_bin3] = hi_sum
            hi_running = tla.Int32(0)
            for hi_bin4 in tla.range(0, N_BINS, 1):
                hi_running = hi_running + hist_t[hi_bin4]
                cdf_t[hi_bin4] = hi_running
            hi_total = hi_running
            hi_rank = hi_total - tla.Int32(topk) + 1
            hi_target = tla.Int32(-1)
            hi_prev = tla.Int32(0)
            for hi_bin5 in tla.range(0, N_BINS, 1):
                if hi_target < 0 and cdf_t[hi_bin5] >= hi_rank:
                    hi_target = hi_bin5
                    if hi_bin5 > 0:
                        hi_prev = cdf_t[hi_bin5 - 1]
            hi_htotal = hi_total - hi_prev
            par_scal_t[PAR_TARGET] = hi_target
            par_scal_t[PAR_RANK] = hi_rank
            par_scal_t[PAR_PREV] = hi_prev
            par_scal_t[PAR_HTOTAL] = hi_htotal
            par_scal_t[PAR_TOTAL] = hi_total
    tla.pipe_barrier(tla.pipes.ALL)

    # Conditional low-byte histogram, PAR_H private copies.
    with tla.vec.func(mode="simt", thread_block_dim=SIMT_THREADS):
        lo_tid, _, _ = tla.arch.thread_idx()
        if lo_tid < PAR_H:
            lo_base = lo_tid * N_BINS
            lo_target = par_scal_t[PAR_TARGET]
            for lo_bin in tla.range(0, N_BINS, 1):
                par_hist_t[lo_base + lo_bin] = tla.Int32(0)
            for lo_pos in tla.range(lo_tid, merge_len, PAR_H):
                lo_key = tla.Int32(merge_t[lo_pos])
                if (lo_key >> 8) == lo_target:
                    lo_slot = lo_base + (lo_key & tla.Int32(255))
                    par_hist_t[lo_slot] = par_hist_t[lo_slot] + tla.Int32(1)
    tla.pipe_barrier(tla.pipes.ALL)

    # Reduce and run the unchanged conditional low-byte CDF.
    with tla.vec.func(mode="simt", thread_block_dim=SIMT_THREADS):
        lo_red_tid, _, _ = tla.arch.thread_idx()
        if lo_red_tid == 0:
            for lo_bin2 in tla.range(0, N_BINS, 1):
                lo_sum = tla.Int32(0)
                for lo_h in tla.range(0, PAR_H, 1):
                    lo_sum = lo_sum + par_hist_t[lo_h * N_BINS + lo_bin2]
                hist_t[lo_bin2] = lo_sum
            lo_rank = par_scal_t[PAR_RANK] - par_scal_t[PAR_PREV]
            lo_running = tla.Int32(0)
            lo_low = tla.Int32(-1)
            lo_locdf = tla.Int32(0)
            for lo_bin3 in tla.range(0, N_BINS, 1):
                lo_running = lo_running + hist_t[lo_bin3]
                if lo_low < 0 and lo_running >= lo_rank:
                    lo_low = lo_bin3
                    lo_locdf = lo_running
            lo_gt = (
                par_scal_t[PAR_TOTAL]
                - (par_scal_t[PAR_PREV] + par_scal_t[PAR_HTOTAL])
                + (par_scal_t[PAR_HTOTAL] - lo_locdf)
            )
            lo_kth = (par_scal_t[PAR_TARGET] << 8) | lo_low
            par_scal_t[PAR_KTH] = lo_kth
            par_scal_t[PAR_GT] = lo_gt
            par_scal_t[PAR_QUOTA] = tla.Int32(topk) - lo_gt
    tla.pipe_barrier(tla.pipes.ALL)

    _chunk_compact(
        merge_t, selected_t, cnt_gt_t, cnt_eq_t, par_scal_t, merge_len
    )


@tla.jit
def _chunk_compact(merge_t, selected_t, cnt_gt_t, cnt_eq_t, par_scal_t, merge_len):
    """Chunked gt-first/eq-first compaction over one ordered merge array.

    Reads the already computed ``kth`` / ``gt`` / ``quota`` from ``par_scal_t``;
    thread ownership covers disjoint ``SEL_CHUNK`` ranges, so no atomics are
    needed and the emit order stays merge order.
    """
    # Pass 1: per-chunk gt/eq counts.
    chunk_count = (merge_len + (SEL_CHUNK - 1)) // SEL_CHUNK
    with tla.vec.func(mode="simt", thread_block_dim=SIMT_THREADS):
        p1_tid, _, _ = tla.arch.thread_idx()
        if p1_tid < chunk_count:
            p1_lo = p1_tid * SEL_CHUNK
            p1_hi = p1_lo + SEL_CHUNK
            if p1_hi > merge_len:
                p1_hi = merge_len
            p1_kth = par_scal_t[PAR_KTH]
            p1_gt = tla.Int32(0)
            p1_eq = tla.Int32(0)
            for p1_pos in tla.range(p1_lo, p1_hi, 1):
                p1_key = tla.Int32(merge_t[p1_pos])
                if p1_key > p1_kth:
                    p1_gt = p1_gt + tla.Int32(1)
                else:
                    if p1_key == p1_kth:
                        p1_eq = p1_eq + tla.Int32(1)
            cnt_gt_t[p1_tid] = p1_gt
            cnt_eq_t[p1_tid] = p1_eq
    tla.pipe_barrier(tla.pipes.ALL)

    # Exclusive prefixes; counts are replaced by write bases.
    with tla.vec.func(mode="simt", thread_block_dim=SIMT_THREADS):
        pf_tid, _, _ = tla.arch.thread_idx()
        if pf_tid == 0:
            pf_gt = tla.Int32(0)
            pf_eq = tla.Int32(0)
            for pf_chunk in tla.range(0, chunk_count, 1):
                pf_cg = cnt_gt_t[pf_chunk]
                pf_ce = cnt_eq_t[pf_chunk]
                cnt_gt_t[pf_chunk] = pf_gt
                cnt_eq_t[pf_chunk] = pf_eq
                pf_gt = pf_gt + pf_cg
                pf_eq = pf_eq + pf_ce
    tla.pipe_barrier(tla.pipes.ALL)

    # Pass 2: disjoint chunk ranges, no atomics needed.  gt entries fill
    # selected_t from 0 in merge order; eq entries fill from gt_total in merge
    # order and only the first quota are kept.
    with tla.vec.func(mode="simt", thread_block_dim=SIMT_THREADS):
        p2_tid, _, _ = tla.arch.thread_idx()
        if p2_tid < chunk_count:
            p2_lo = p2_tid * SEL_CHUNK
            p2_hi = p2_lo + SEL_CHUNK
            if p2_hi > merge_len:
                p2_hi = merge_len
            p2_kth = par_scal_t[PAR_KTH]
            p2_gt_total = par_scal_t[PAR_GT]
            p2_quota = par_scal_t[PAR_QUOTA]
            p2_gt_base = cnt_gt_t[p2_tid]
            p2_eq_base = cnt_eq_t[p2_tid]
            p2_gt_local = tla.Int32(0)
            p2_eq_local = tla.Int32(0)
            for p2_pos in tla.range(p2_lo, p2_hi, 1):
                p2_key = tla.Int32(merge_t[p2_pos])
                if p2_key > p2_kth:
                    selected_t[p2_gt_base + p2_gt_local] = tla.Int16(p2_pos)
                    p2_gt_local = p2_gt_local + tla.Int32(1)
                else:
                    if p2_key == p2_kth:
                        p2_rank = p2_eq_base + p2_eq_local
                        if p2_rank < p2_quota:
                            selected_t[p2_gt_total + p2_rank] = tla.Int16(p2_pos)
                        p2_eq_local = p2_eq_local + tla.Int32(1)
    tla.pipe_barrier(tla.pipes.ALL)



@tla.jit
def _hw_select_legacy(
    merge_t,
    cdf16_t,
    selected_t,
    cnt_gt_t,
    cnt_eq_t,
    par_scal_t,
    merge_len,
    topk,
):
    """Hardware ACCUMULATE CDF radix selection.

    The high-byte CDF and the conditional low-byte CDF are produced by the
    vector histogram unit (``ACCUMULATE BIN0`` gives ``CDF[0..127]`` and
    ``ACCUMULATE BIN1`` gives the full ``CDF[128..255]``).  The rank/target/
    prev/htotal/gt/quota arithmetic and the chunked compaction are identical to
    ``_par_select``; only the histogram source changes.
    """
    # High-byte CDF, 256 keys (two 128-key chunks) per histogram pair.
    with tla.vec.func(mode="simd"):
        hw_low_half = tla.create_mask(pattern=tla.mask.H, dtype=tla.UInt8)
        hw_acc_lo = tla.params.HistogramsParams(
            mode=tla.params.HistogramsBinType.BIN0,
            type=tla.params.HistogramsType.ACCUMULATE,
        )
        hw_acc_hi = tla.params.HistogramsParams(
            mode=tla.params.HistogramsBinType.BIN1,
            type=tla.params.HistogramsType.ACCUMULATE,
        )
        hw_hist_lo = tla.full(0, tla.Int16)
        hw_hist_hi = tla.full(0, tla.Int16)
        hw_pairs = (merge_len + tla.Int32(255)) // tla.Int32(256)
        for hw_pair in tla.range(0, hw_pairs, 1):
            hw_k0 = tla.tile_view(
                merge_t, tla.make_shape(CHUNK), tla.make_coord(hw_pair * 2)
            ).load()
            hw_k1 = tla.tile_view(
                merge_t, tla.make_shape(CHUNK), tla.make_coord(hw_pair * 2 + 1)
            ).load()
            hw_hb0 = tla.pack(
                tla.shift_right(hw_k0.bitcast(tla.Int16), 8),
                part=tla.RegPart.LOW,
            )
            hw_hb1 = tla.pack(
                tla.shift_right(hw_k1.bitcast(tla.Int16), 8),
                part=tla.RegPart.HIGH,
            )
            hw_high = tla.where(hw_low_half, hw_hb0, hw_hb1)
            hw_width = merge_len - hw_pair * tla.Int32(256)
            if hw_width > tla.Int32(256):
                hw_width = tla.Int32(256)
            hw_valid, _ = tla.update_mask(hw_width, dtype=tla.UInt8)
            hw_hist_lo = tla.histograms(
                hw_high, hw_hist_lo, hw_acc_lo, mask=hw_valid
            )
            hw_hist_hi = tla.histograms(
                hw_high, hw_hist_hi, hw_acc_hi, mask=hw_valid
            )
        tla.tile_view(cdf16_t, tla.make_shape(CHUNK), tla.make_coord(0)).store(
            hw_hist_lo
        )
        tla.tile_view(cdf16_t, tla.make_shape(CHUNK), tla.make_coord(1)).store(
            hw_hist_hi
        )
    tla.pipe_barrier(tla.pipes.ALL)

    # Unchanged high-byte rank/target/prev/htotal arithmetic.
    with tla.vec.func(mode="simt", thread_block_dim=SIMT_THREADS):
        hw_hi_tid, _, _ = tla.arch.thread_idx()
        if hw_hi_tid == 0:
            hw_total = tla.Int32(cdf16_t[N_BINS - 1])
            hw_rank = hw_total - tla.Int32(topk) + 1
            hw_target = tla.Int32(-1)
            hw_prev = tla.Int32(0)
            for hw_bin in tla.range(0, N_BINS, 1):
                hw_cdf = tla.Int32(cdf16_t[hw_bin])
                if hw_target < 0 and hw_cdf >= hw_rank:
                    hw_target = hw_bin
                    if hw_bin > 0:
                        hw_prev = tla.Int32(cdf16_t[hw_bin - 1])
            hw_htotal = hw_total - hw_prev
            par_scal_t[PAR_TARGET] = hw_target
            par_scal_t[PAR_RANK] = hw_rank
            par_scal_t[PAR_PREV] = hw_prev
            par_scal_t[PAR_HTOTAL] = hw_htotal
            par_scal_t[PAR_TOTAL] = hw_total
    tla.pipe_barrier(tla.pipes.ALL)

    # Conditional low-byte CDF: the matching high byte is a lane mask.
    hw_target_i8 = par_scal_t[PAR_TARGET].to(tla.Int8)
    with tla.vec.func(mode="simd"):
        hw_low_half2 = tla.create_mask(pattern=tla.mask.H, dtype=tla.UInt8)
        hw_target8 = tla.full(hw_target_i8, tla.UInt8)
        hw_acc_lo2 = tla.params.HistogramsParams(
            mode=tla.params.HistogramsBinType.BIN0,
            type=tla.params.HistogramsType.ACCUMULATE,
        )
        hw_acc_hi2 = tla.params.HistogramsParams(
            mode=tla.params.HistogramsBinType.BIN1,
            type=tla.params.HistogramsType.ACCUMULATE,
        )
        hw_hist_lo2 = tla.full(0, tla.Int16)
        hw_hist_hi2 = tla.full(0, tla.Int16)
        hw_pairs2 = (merge_len + tla.Int32(255)) // tla.Int32(256)
        for hw_pair2 in tla.range(0, hw_pairs2, 1):
            hw_k0b = tla.tile_view(
                merge_t, tla.make_shape(CHUNK), tla.make_coord(hw_pair2 * 2)
            ).load()
            hw_k1b = tla.tile_view(
                merge_t, tla.make_shape(CHUNK), tla.make_coord(hw_pair2 * 2 + 1)
            ).load()
            hw_hb0b = tla.pack(
                tla.shift_right(hw_k0b.bitcast(tla.Int16), 8),
                part=tla.RegPart.LOW,
            )
            hw_hb1b = tla.pack(
                tla.shift_right(hw_k1b.bitcast(tla.Int16), 8),
                part=tla.RegPart.HIGH,
            )
            hw_highb = tla.where(hw_low_half2, hw_hb0b, hw_hb1b)
            hw_lb0 = tla.pack(hw_k0b.bitcast(tla.Int16), part=tla.RegPart.LOW)
            hw_lb1 = tla.pack(hw_k1b.bitcast(tla.Int16), part=tla.RegPart.HIGH)
            hw_low = tla.where(hw_low_half2, hw_lb0, hw_lb1)
            hw_match = tla.cmp(hw_highb, hw_target8, "eq")
            hw_width2 = merge_len - hw_pair2 * tla.Int32(256)
            if hw_width2 > tla.Int32(256):
                hw_width2 = tla.Int32(256)
            hw_valid2, _ = tla.update_mask(hw_width2, dtype=tla.UInt8)
            hw_sel = tla.bitwise_and(hw_match, hw_valid2)
            hw_hist_lo2 = tla.histograms(
                hw_low, hw_hist_lo2, hw_acc_lo2, mask=hw_sel
            )
            hw_hist_hi2 = tla.histograms(
                hw_low, hw_hist_hi2, hw_acc_hi2, mask=hw_sel
            )
        tla.tile_view(cdf16_t, tla.make_shape(CHUNK), tla.make_coord(0)).store(
            hw_hist_lo2
        )
        tla.tile_view(cdf16_t, tla.make_shape(CHUNK), tla.make_coord(1)).store(
            hw_hist_hi2
        )
    tla.pipe_barrier(tla.pipes.ALL)

    # Unchanged conditional low-byte arithmetic (CDF is already cumulative).
    with tla.vec.func(mode="simt", thread_block_dim=SIMT_THREADS):
        hw_lo_tid, _, _ = tla.arch.thread_idx()
        if hw_lo_tid == 0:
            hw_lorank = par_scal_t[PAR_RANK] - par_scal_t[PAR_PREV]
            hw_low_v = tla.Int32(-1)
            hw_locdf = tla.Int32(0)
            for hw_bin2 in tla.range(0, N_BINS, 1):
                hw_cdf2 = tla.Int32(cdf16_t[hw_bin2])
                if hw_low_v < 0 and hw_cdf2 >= hw_lorank:
                    hw_low_v = hw_bin2
                    hw_locdf = hw_cdf2
            hw_gt = (
                par_scal_t[PAR_TOTAL]
                - (par_scal_t[PAR_PREV] + par_scal_t[PAR_HTOTAL])
                + (par_scal_t[PAR_HTOTAL] - hw_locdf)
            )
            hw_kth = (par_scal_t[PAR_TARGET] << 8) | hw_low_v
            par_scal_t[PAR_KTH] = hw_kth
            par_scal_t[PAR_GT] = hw_gt
            par_scal_t[PAR_QUOTA] = tla.Int32(topk) - hw_gt
    tla.pipe_barrier(tla.pipes.ALL)

    _chunk_compact(
        merge_t, selected_t, cnt_gt_t, cnt_eq_t, par_scal_t, merge_len
    )



@tla.jit
def _hw_radix_select(
    merge_t,
    cdf16_t,
    selected_t,
    merge_len,
    topk,
):
    """Vectorized hardware-CDF radix selection.

    ``merge_t`` holds ``merge_len`` monotonic UInt16 keys, ``cdf16_t`` is a
    ``2 * N_BINS`` Int16 scratch buffer (high CDF in ``[0..255]``, low CDF in
    ``[256..511]``) and ``selected_t`` must hold at least ``merge_len`` Int16
    positions.  ``selected_t[0:topk]`` receives the cannBot gt-first/eq-first
    selection; both callers take the first ``topk`` entries.

    The 256-lane vector histogram unit produces the high-byte CDF and the
    conditional low-byte CDF 1024 keys at a time (four 256-key groups per loop
    body).  The CDF target/prev/quota arithmetic uses the vector
    ``arange/cmp/where/reduce`` primitives instead of a per-bin scalar scan,
    and compaction uses ``tla.squeeze`` with the unaligned-store byte cursor.
    """
    with tla.vec.func(mode="simd"):
        half_u8 = tla.create_mask(pattern=tla.mask.H, dtype=tla.UInt8)
        acc_lo = tla.params.HistogramsParams(
            mode=tla.params.HistogramsBinType.BIN0,
            type=tla.params.HistogramsType.ACCUMULATE,
        )
        acc_hi = tla.params.HistogramsParams(
            mode=tla.params.HistogramsBinType.BIN1,
            type=tla.params.HistogramsType.ACCUMULATE,
        )
        hist_lo = tla.full(0, tla.Int16)
        hist_hi = tla.full(0, tla.Int16)
        full_blocks = merge_len // tla.Int32(1024)
        for blk in tla.range(0, full_blocks, 1):
            # group 0
            hp_pair = blk * tla.Int32(4)
            hp_k0 = tla.tile_view(
                merge_t, tla.make_shape(CHUNK), tla.make_coord(hp_pair * 2)
            ).load()
            hp_k1 = tla.tile_view(
                merge_t, tla.make_shape(CHUNK), tla.make_coord(hp_pair * 2 + 1)
            ).load()
            hp_hb0 = tla.pack(
                tla.shift_right(hp_k0.bitcast(tla.Int16), 8),
                part=tla.RegPart.LOW,
            )
            hp_hb1 = tla.pack(
                tla.shift_right(hp_k1.bitcast(tla.Int16), 8),
                part=tla.RegPart.HIGH,
            )
            hp_high = tla.where(half_u8, hp_hb0, hp_hb1)
            hist_lo = tla.histograms(hp_high, hist_lo, acc_lo)
            hist_hi = tla.histograms(hp_high, hist_hi, acc_hi)
            # group 1
            hp_pair = hp_pair + tla.Int32(1)
            hp_k0 = tla.tile_view(
                merge_t, tla.make_shape(CHUNK), tla.make_coord(hp_pair * 2)
            ).load()
            hp_k1 = tla.tile_view(
                merge_t, tla.make_shape(CHUNK), tla.make_coord(hp_pair * 2 + 1)
            ).load()
            hp_hb0 = tla.pack(
                tla.shift_right(hp_k0.bitcast(tla.Int16), 8),
                part=tla.RegPart.LOW,
            )
            hp_hb1 = tla.pack(
                tla.shift_right(hp_k1.bitcast(tla.Int16), 8),
                part=tla.RegPart.HIGH,
            )
            hp_high = tla.where(half_u8, hp_hb0, hp_hb1)
            hist_lo = tla.histograms(hp_high, hist_lo, acc_lo)
            hist_hi = tla.histograms(hp_high, hist_hi, acc_hi)
            # group 2
            hp_pair = hp_pair + tla.Int32(1)
            hp_k0 = tla.tile_view(
                merge_t, tla.make_shape(CHUNK), tla.make_coord(hp_pair * 2)
            ).load()
            hp_k1 = tla.tile_view(
                merge_t, tla.make_shape(CHUNK), tla.make_coord(hp_pair * 2 + 1)
            ).load()
            hp_hb0 = tla.pack(
                tla.shift_right(hp_k0.bitcast(tla.Int16), 8),
                part=tla.RegPart.LOW,
            )
            hp_hb1 = tla.pack(
                tla.shift_right(hp_k1.bitcast(tla.Int16), 8),
                part=tla.RegPart.HIGH,
            )
            hp_high = tla.where(half_u8, hp_hb0, hp_hb1)
            hist_lo = tla.histograms(hp_high, hist_lo, acc_lo)
            hist_hi = tla.histograms(hp_high, hist_hi, acc_hi)
            # group 3
            hp_pair = hp_pair + tla.Int32(1)
            hp_k0 = tla.tile_view(
                merge_t, tla.make_shape(CHUNK), tla.make_coord(hp_pair * 2)
            ).load()
            hp_k1 = tla.tile_view(
                merge_t, tla.make_shape(CHUNK), tla.make_coord(hp_pair * 2 + 1)
            ).load()
            hp_hb0 = tla.pack(
                tla.shift_right(hp_k0.bitcast(tla.Int16), 8),
                part=tla.RegPart.LOW,
            )
            hp_hb1 = tla.pack(
                tla.shift_right(hp_k1.bitcast(tla.Int16), 8),
                part=tla.RegPart.HIGH,
            )
            hp_high = tla.where(half_u8, hp_hb0, hp_hb1)
            hist_lo = tla.histograms(hp_high, hist_lo, acc_lo)
            hist_hi = tla.histograms(hp_high, hist_hi, acc_hi)
        tail_start = full_blocks * tla.Int32(4)
        tail_end = (merge_len + tla.Int32(255)) // tla.Int32(256)
        for ht_pair in tla.range(tail_start, tail_end, 1):
            ht_k0 = tla.tile_view(
                merge_t, tla.make_shape(CHUNK), tla.make_coord(ht_pair * 2)
            ).load()
            ht_k1 = tla.tile_view(
                merge_t, tla.make_shape(CHUNK), tla.make_coord(ht_pair * 2 + 1)
            ).load()
            ht_hb0 = tla.pack(
                tla.shift_right(ht_k0.bitcast(tla.Int16), 8),
                part=tla.RegPart.LOW,
            )
            ht_hb1 = tla.pack(
                tla.shift_right(ht_k1.bitcast(tla.Int16), 8),
                part=tla.RegPart.HIGH,
            )
            ht_high = tla.where(half_u8, ht_hb0, ht_hb1)
            ht_width = merge_len - ht_pair * tla.Int32(256)
            if ht_width > tla.Int32(256):
                ht_width = tla.Int32(256)
            ht_valid, _ = tla.update_mask(ht_width, tla.UInt8)
            hist_lo = tla.histograms(ht_high, hist_lo, acc_lo, mask=ht_valid)
            hist_hi = tla.histograms(ht_high, hist_hi, acc_hi, mask=ht_valid)
        tla.tile_view(cdf16_t, tla.make_shape(128), tla.make_coord(0)).store(
            hist_lo
        )
        tla.tile_view(cdf16_t, tla.make_shape(128), tla.make_coord(1)).store(
            hist_hi
        )
    tla.pipe_barrier(tla.pipes.ALL)

    with tla.vec.func(mode="simd"):
        cdf_lo = tla.tile_view(
            cdf16_t, tla.make_shape(128), tla.make_coord(0)
        ).load()
        cdf_hi = tla.tile_view(
            cdf16_t, tla.make_shape(128), tla.make_coord(1)
        ).load()
        lane = tla.arange(0, order="increase", dtype=tla.Int16)
        mask_i16, _ = tla.update_mask(128, tla.Int16)
        all_ones = tla.full(32767, tla.Int16)
        zero_i16 = tla.full(0, tla.Int16)
        # The high-byte CDF is nondecreasing, so its maximum is the total
        # count.  Use a vector reduction instead of a scalar UB read: this
        # body also runs on a pointer-backed arena (persistent kernel), where
        # scalar accesses inside ``tla.vec.func`` are not allowed.
        total_frag = cdf_hi.reduce(tla.ReductionOp.MAX, mask=mask_i16)
        total_v = tla.full(total_frag, tla.Int16)
        rank_v = tla.add(
            tla.sub(
                total_v, tla.full(tla.Int16(topk), tla.Int16), mask=mask_i16
            ),
            tla.full(1, tla.Int16),
            mask=mask_i16,
        )
        cand_lo = tla.where(
            tla.cmp(cdf_lo, rank_v, "ge"), lane, all_ones
        )
        cand_hi = tla.where(
            tla.cmp(cdf_hi, rank_v, "ge"),
            tla.add(lane, tla.full(128, tla.Int16), mask=mask_i16),
            all_ones,
        )
        target_frag = tla.min(cand_lo, cand_hi, mask=mask_i16).reduce(
            tla.ReductionOp.MIN, mask=mask_i16
        )
        target_v = tla.full(target_frag, tla.Int16)
        one_i16 = tla.full(1, tla.Int16)
        c128 = tla.full(128, tla.Int16)
        tm1 = tla.sub(target_v, one_i16, mask=mask_i16)
        prev_lo = tla.where(
            tla.cmp(lane, tm1, "eq"), cdf_lo, zero_i16
        ).reduce(tla.ReductionOp.ADD, mask=mask_i16)
        prev_hi = tla.where(
            tla.cmp(lane, tla.sub(tm1, c128, mask=mask_i16), "eq"),
            cdf_hi,
            zero_i16,
        ).reduce(tla.ReductionOp.ADD, mask=mask_i16)
        prev = tla.add(prev_lo, prev_hi)
        lorank_v = tla.sub(
            rank_v, tla.full(prev, tla.Int16), mask=mask_i16
        )
        target_i8_vec = tla.bitwise_or(
            target_v, tla.shift_left(target_v, 8)
        ).bitcast(tla.UInt8)
        half_u8b = tla.create_mask(pattern=tla.mask.H, dtype=tla.UInt8)
        acc_lo2 = tla.params.HistogramsParams(
            mode=tla.params.HistogramsBinType.BIN0,
            type=tla.params.HistogramsType.ACCUMULATE,
        )
        acc_hi2 = tla.params.HistogramsParams(
            mode=tla.params.HistogramsBinType.BIN1,
            type=tla.params.HistogramsType.ACCUMULATE,
        )
        low_hist_lo = tla.full(0, tla.Int16)
        low_hist_hi = tla.full(0, tla.Int16)
        full_blocks2 = merge_len // tla.Int32(1024)
        for blk in tla.range(0, full_blocks2, 1):
            lp_pair = blk * tla.Int32(4)
            # group 0
            lp_k0 = tla.tile_view(
                merge_t, tla.make_shape(CHUNK), tla.make_coord(lp_pair * 2)
            ).load()
            lp_k1 = tla.tile_view(
                merge_t, tla.make_shape(CHUNK), tla.make_coord(lp_pair * 2 + 1)
            ).load()
            lp_hb0 = tla.pack(
                tla.shift_right(lp_k0.bitcast(tla.Int16), 8),
                part=tla.RegPart.LOW,
            )
            lp_hb1 = tla.pack(
                tla.shift_right(lp_k1.bitcast(tla.Int16), 8),
                part=tla.RegPart.HIGH,
            )
            lp_high = tla.where(half_u8b, lp_hb0, lp_hb1)
            lp_lb0 = tla.pack(lp_k0.bitcast(tla.Int16), part=tla.RegPart.LOW)
            lp_lb1 = tla.pack(lp_k1.bitcast(tla.Int16), part=tla.RegPart.HIGH)
            lp_low = tla.where(half_u8b, lp_lb0, lp_lb1)
            lp_sel = tla.cmp(lp_high, target_i8_vec, "eq")
            low_hist_lo = tla.histograms(lp_low, low_hist_lo, acc_lo2, mask=lp_sel)
            low_hist_hi = tla.histograms(lp_low, low_hist_hi, acc_hi2, mask=lp_sel)
            # group 1
            lp_pair = lp_pair + tla.Int32(1)
            lp_k0 = tla.tile_view(
                merge_t, tla.make_shape(CHUNK), tla.make_coord(lp_pair * 2)
            ).load()
            lp_k1 = tla.tile_view(
                merge_t, tla.make_shape(CHUNK), tla.make_coord(lp_pair * 2 + 1)
            ).load()
            lp_hb0 = tla.pack(
                tla.shift_right(lp_k0.bitcast(tla.Int16), 8),
                part=tla.RegPart.LOW,
            )
            lp_hb1 = tla.pack(
                tla.shift_right(lp_k1.bitcast(tla.Int16), 8),
                part=tla.RegPart.HIGH,
            )
            lp_high = tla.where(half_u8b, lp_hb0, lp_hb1)
            lp_lb0 = tla.pack(lp_k0.bitcast(tla.Int16), part=tla.RegPart.LOW)
            lp_lb1 = tla.pack(lp_k1.bitcast(tla.Int16), part=tla.RegPart.HIGH)
            lp_low = tla.where(half_u8b, lp_lb0, lp_lb1)
            lp_sel = tla.cmp(lp_high, target_i8_vec, "eq")
            low_hist_lo = tla.histograms(lp_low, low_hist_lo, acc_lo2, mask=lp_sel)
            low_hist_hi = tla.histograms(lp_low, low_hist_hi, acc_hi2, mask=lp_sel)
            # group 2
            lp_pair = lp_pair + tla.Int32(1)
            lp_k0 = tla.tile_view(
                merge_t, tla.make_shape(CHUNK), tla.make_coord(lp_pair * 2)
            ).load()
            lp_k1 = tla.tile_view(
                merge_t, tla.make_shape(CHUNK), tla.make_coord(lp_pair * 2 + 1)
            ).load()
            lp_hb0 = tla.pack(
                tla.shift_right(lp_k0.bitcast(tla.Int16), 8),
                part=tla.RegPart.LOW,
            )
            lp_hb1 = tla.pack(
                tla.shift_right(lp_k1.bitcast(tla.Int16), 8),
                part=tla.RegPart.HIGH,
            )
            lp_high = tla.where(half_u8b, lp_hb0, lp_hb1)
            lp_lb0 = tla.pack(lp_k0.bitcast(tla.Int16), part=tla.RegPart.LOW)
            lp_lb1 = tla.pack(lp_k1.bitcast(tla.Int16), part=tla.RegPart.HIGH)
            lp_low = tla.where(half_u8b, lp_lb0, lp_lb1)
            lp_sel = tla.cmp(lp_high, target_i8_vec, "eq")
            low_hist_lo = tla.histograms(lp_low, low_hist_lo, acc_lo2, mask=lp_sel)
            low_hist_hi = tla.histograms(lp_low, low_hist_hi, acc_hi2, mask=lp_sel)
            # group 3
            lp_pair = lp_pair + tla.Int32(1)
            lp_k0 = tla.tile_view(
                merge_t, tla.make_shape(CHUNK), tla.make_coord(lp_pair * 2)
            ).load()
            lp_k1 = tla.tile_view(
                merge_t, tla.make_shape(CHUNK), tla.make_coord(lp_pair * 2 + 1)
            ).load()
            lp_hb0 = tla.pack(
                tla.shift_right(lp_k0.bitcast(tla.Int16), 8),
                part=tla.RegPart.LOW,
            )
            lp_hb1 = tla.pack(
                tla.shift_right(lp_k1.bitcast(tla.Int16), 8),
                part=tla.RegPart.HIGH,
            )
            lp_high = tla.where(half_u8b, lp_hb0, lp_hb1)
            lp_lb0 = tla.pack(lp_k0.bitcast(tla.Int16), part=tla.RegPart.LOW)
            lp_lb1 = tla.pack(lp_k1.bitcast(tla.Int16), part=tla.RegPart.HIGH)
            lp_low = tla.where(half_u8b, lp_lb0, lp_lb1)
            lp_sel = tla.cmp(lp_high, target_i8_vec, "eq")
            low_hist_lo = tla.histograms(lp_low, low_hist_lo, acc_lo2, mask=lp_sel)
            low_hist_hi = tla.histograms(lp_low, low_hist_hi, acc_hi2, mask=lp_sel)
        tail_start2 = full_blocks2 * tla.Int32(4)
        tail_end2 = (merge_len + tla.Int32(255)) // tla.Int32(256)
        for lt_pair in tla.range(tail_start2, tail_end2, 1):
            lt_k0 = tla.tile_view(
                merge_t, tla.make_shape(CHUNK), tla.make_coord(lt_pair * 2)
            ).load()
            lt_k1 = tla.tile_view(
                merge_t, tla.make_shape(CHUNK), tla.make_coord(lt_pair * 2 + 1)
            ).load()
            lt_hb0 = tla.pack(
                tla.shift_right(lt_k0.bitcast(tla.Int16), 8),
                part=tla.RegPart.LOW,
            )
            lt_hb1 = tla.pack(
                tla.shift_right(lt_k1.bitcast(tla.Int16), 8),
                part=tla.RegPart.HIGH,
            )
            lt_high = tla.where(half_u8b, lt_hb0, lt_hb1)
            lt_lb0 = tla.pack(lt_k0.bitcast(tla.Int16), part=tla.RegPart.LOW)
            lt_lb1 = tla.pack(lt_k1.bitcast(tla.Int16), part=tla.RegPart.HIGH)
            lt_low = tla.where(half_u8b, lt_lb0, lt_lb1)
            lt_width = merge_len - lt_pair * tla.Int32(256)
            if lt_width > tla.Int32(256):
                lt_width = tla.Int32(256)
            lt_valid, _ = tla.update_mask(lt_width, tla.UInt8)
            lt_sel = tla.bitwise_and(
                tla.cmp(lt_high, target_i8_vec, "eq"), lt_valid
            )
            low_hist_lo = tla.histograms(lt_low, low_hist_lo, acc_lo2, mask=lt_sel)
            low_hist_hi = tla.histograms(lt_low, low_hist_hi, acc_hi2, mask=lt_sel)
        tla.tile_view(cdf16_t, tla.make_shape(128), tla.make_coord(2)).store(
            low_hist_lo
        )
        tla.tile_view(cdf16_t, tla.make_shape(128), tla.make_coord(3)).store(
            low_hist_hi
        )
    tla.pipe_barrier(tla.pipes.ALL)

    with tla.vec.func(mode="simd"):
        cdf_lo = tla.tile_view(
            cdf16_t, tla.make_shape(128), tla.make_coord(0)
        ).load()
        cdf_hi = tla.tile_view(
            cdf16_t, tla.make_shape(128), tla.make_coord(1)
        ).load()
        lane = tla.arange(0, order="increase", dtype=tla.Int16)
        mask_i16, _ = tla.update_mask(128, tla.Int16)
        all_ones = tla.full(32767, tla.Int16)
        zero_i16 = tla.full(0, tla.Int16)
        # The high-byte CDF is nondecreasing, so its maximum is the total
        # count.  Use a vector reduction instead of a scalar UB read: this
        # body also runs on a pointer-backed arena (persistent kernel), where
        # scalar accesses inside ``tla.vec.func`` are not allowed.
        total_frag = cdf_hi.reduce(tla.ReductionOp.MAX, mask=mask_i16)
        total_v = tla.full(total_frag, tla.Int16)
        rank_v = tla.add(
            tla.sub(
                total_v, tla.full(tla.Int16(topk), tla.Int16), mask=mask_i16
            ),
            tla.full(1, tla.Int16),
            mask=mask_i16,
        )
        cand_lo = tla.where(
            tla.cmp(cdf_lo, rank_v, "ge"), lane, all_ones
        )
        cand_hi = tla.where(
            tla.cmp(cdf_hi, rank_v, "ge"),
            tla.add(lane, tla.full(128, tla.Int16), mask=mask_i16),
            all_ones,
        )
        target_frag = tla.min(cand_lo, cand_hi, mask=mask_i16).reduce(
            tla.ReductionOp.MIN, mask=mask_i16
        )
        target_v = tla.full(target_frag, tla.Int16)
        one_i16 = tla.full(1, tla.Int16)
        c128 = tla.full(128, tla.Int16)
        tm1 = tla.sub(target_v, one_i16, mask=mask_i16)
        prev_lo = tla.where(
            tla.cmp(lane, tm1, "eq"), cdf_lo, zero_i16
        ).reduce(tla.ReductionOp.ADD, mask=mask_i16)
        prev_hi = tla.where(
            tla.cmp(lane, tla.sub(tm1, c128, mask=mask_i16), "eq"),
            cdf_hi,
            zero_i16,
        ).reduce(tla.ReductionOp.ADD, mask=mask_i16)
        prev = tla.add(prev_lo, prev_hi)
        lorank_v = tla.sub(
            rank_v, tla.full(prev, tla.Int16), mask=mask_i16
        )
        cdf_l0 = tla.tile_view(
            cdf16_t, tla.make_shape(128), tla.make_coord(2)
        ).load()
        cdf_l1 = tla.tile_view(
            cdf16_t, tla.make_shape(128), tla.make_coord(3)
        ).load()
        lane2 = tla.arange(0, order="increase", dtype=tla.Int16)
        mask_i16b, _ = tla.update_mask(128, tla.Int16)
        all_ones2 = tla.full(32767, tla.Int16)
        zero_i16b = tla.full(0, tla.Int16)
        cand_l0 = tla.where(
            tla.cmp(cdf_l0, lorank_v, "ge"), lane2, all_ones2
        )
        cand_l1 = tla.where(
            tla.cmp(cdf_l1, lorank_v, "ge"),
            tla.add(lane2, tla.full(128, tla.Int16), mask=mask_i16b),
            all_ones2,
        )
        low_target_frag = tla.min(cand_l0, cand_l1, mask=mask_i16b).reduce(
            tla.ReductionOp.MIN, mask=mask_i16b
        )
        low_target_v = tla.full(low_target_frag, tla.Int16)
        c128b = tla.full(128, tla.Int16)
        locdf0 = tla.where(
            tla.cmp(lane2, low_target_v, "eq"), cdf_l0, zero_i16b
        ).reduce(tla.ReductionOp.ADD, mask=mask_i16b)
        locdf1 = tla.where(
            tla.cmp(lane2, tla.sub(low_target_v, c128b, mask=mask_i16b), "eq"),
            cdf_l1,
            zero_i16b,
        ).reduce(tla.ReductionOp.ADD, mask=mask_i16b)
        locdf = tla.add(locdf0, locdf1)
        kth_vec = tla.bitwise_or(
            tla.shift_left(target_v, 8),
            tla.full(low_target_frag, tla.Int16),
        ).bitcast(tla.UInt16)
        selected_store = tla.tile_view(
            selected_t, tla.make_shape(128), tla.make_coord(0)
        )
        tla.arch.clear_ar()
        chunk_count = (merge_len + tla.Int32(127)) // tla.Int32(128)
        for gt_chunk in tla.range(0, chunk_count, 1):
            gt_keys = tla.tile_view(
                merge_t, tla.make_shape(CHUNK), tla.make_coord(gt_chunk)
            ).load()
            gt_pos = tla.arange(
                gt_chunk * tla.Int32(128),
                order="increase",
                dtype=tla.Int16,
            )
            # The final chunk is only partially valid; stale merge-buffer
            # keys past merge_len must not enter the gt/eq masks.
            gt_width = merge_len - gt_chunk * tla.Int32(128)
            if gt_width > tla.Int32(128):
                gt_width = tla.Int32(128)
            gt_valid, _ = tla.update_mask(gt_width, tla.Int16)
            gt_mask = tla.bitwise_and(
                tla.cmp(gt_keys, kth_vec, "gt"), gt_valid
            )
            gt_packed = tla.squeeze(gt_pos, gt_mask, record_nbytes=True)
            selected_store.store(
                gt_packed,
                tla.params.UnalignStoreParams(
                    post_mode=tla.params.PostMode.POST_MODE_UPDATE_NBYTES
                ),
            )
        for eq_chunk in tla.range(0, chunk_count, 1):
            eq_keys = tla.tile_view(
                merge_t, tla.make_shape(CHUNK), tla.make_coord(eq_chunk)
            ).load()
            eq_pos = tla.arange(
                eq_chunk * tla.Int32(128),
                order="increase",
                dtype=tla.Int16,
            )
            eq_width = merge_len - eq_chunk * tla.Int32(128)
            if eq_width > tla.Int32(128):
                eq_width = tla.Int32(128)
            eq_valid, _ = tla.update_mask(eq_width, tla.Int16)
            eq_mask = tla.bitwise_and(
                tla.cmp(eq_keys, kth_vec, "eq"), eq_valid
            )
            eq_packed = tla.squeeze(eq_pos, eq_mask, record_nbytes=True)
            selected_store.store(
                eq_packed,
                tla.params.UnalignStoreParams(
                    post_mode=tla.params.PostMode.POST_MODE_UPDATE_NBYTES
                ),
            )
        tla.local_mem_bar(
            tla.params.MemType.VEC_ALL, tla.params.MemType.VEC_ALL
        )
    tla.pipe_barrier(tla.pipes.ALL)



@tla.kernel
def qli_v2_local_topk_seg(
    scores: tla.Tensor,  # bf16 [T1, max_k], GM
    seg_valid: tla.Tensor,  # int32 [max_segments], >0 = descriptor live
    seg_qrow: tla.Tensor,  # int32 [max_segments], first global row
    seg_visible: tla.Tensor,  # int32 [max_segments], visible K from token 0
    seg_row_visible: tla.Tensor,  # int32 [max_segments, 6], per-row visible
    seg_kbegin: tla.Tensor,  # int32 [max_segments], local range first token
    seg_klocal: tla.Tensor,  # int32 [max_segments], local range capacity
    seg_active: tla.Tensor,  # int32 [max_segments], live Q rows 0..6
    seg_slot: tla.Tensor,  # int32 [max_segments], >=0 partial slot, -1 direct
    seg_count: tla.Tensor,  # int32 [1], live descriptor count
    out_offset: tla.Tensor,  # int32/int64 [T1], added to direct valid indices
    out_idx: tla.Tensor,  # int64 [T1, topk], direct output
    out_val: tla.Tensor,  # bf16 [T1, topk], direct output
    part_idx: tla.Tensor,  # int64 [max_slots*6, topk], partial output
    part_bits: tla.Tensor,  # uint16 [max_slots*6, topk], partial BF16 bits
    max_segments: tla.Constexpr[int],
    max_slots: tla.Constexpr[int],
    topk: tla.Constexpr[int],
    trunk: tla.Constexpr[int],
    use_row_visible: tla.Constexpr[bool],
    select_mode: tla.Constexpr[int],
) -> None:
    topk_pad = _topk_pad(topk)
    trunk_pad = (trunk + CHUNK - 1) // CHUNK * CHUNK
    merge_cap = topk_pad + trunk_pad
    # Hardware CDF always reads a full 256-key pair.
    merge_alloc = (merge_cap + 255) // 256 * 256

    merge_ub = tla.allocate(merge_alloc, tla.UInt16, tla.AddressSpace.ub, 256)
    history_key_ub = tla.allocate(
        2 * topk_pad, tla.UInt16, tla.AddressSpace.ub, 256
    )
    history_idx_ub = tla.allocate(2 * topk_pad, tla.Int64, tla.AddressSpace.ub, 256)
    selected_pos_ub = tla.allocate(merge_cap, tla.Int16, tla.AddressSpace.ub, 256)

    merge_t = tla.make_tensor(
        merge_ub, tla.make_layout(tla.make_shape(merge_alloc), tla.make_stride(1))
    )
    history_key_t = tla.make_tensor(
        history_key_ub,
        tla.make_layout(tla.make_shape(2 * topk_pad), tla.make_stride(1)),
    )
    history_idx_t = tla.make_tensor(
        history_idx_ub,
        tla.make_layout(tla.make_shape(2 * topk_pad), tla.make_stride(1)),
    )
    selected_t = tla.make_tensor(
        selected_pos_ub,
        tla.make_layout(tla.make_shape(merge_cap), tla.make_stride(1)),
    )
    bf16_neg_inf = tla.Float32(float("-inf")).to(tla.BFloat16)
    neg_inf_bits = tla.UInt16(0xFF80)
    six = tla.Int64(ROWS_PER_GROUP)

    # Analysis buffers depend on the compiled selection mode.
    par_max_chunks = (topk_pad + trunk_pad + SEL_CHUNK - 1) // SEL_CHUNK
    if tla.const_expr(select_mode == SELECT_MODE_HW):
        cdf16_ub = tla.allocate(2 * N_BINS, tla.Int16, tla.AddressSpace.ub, 256)
        cdf16_t = tla.make_tensor(
            cdf16_ub,
            tla.make_layout(tla.make_shape(2 * N_BINS), tla.make_stride(1)),
        )
    else:
        hist_ub = tla.allocate(N_BINS, tla.Int32, tla.AddressSpace.ub, 256)
        cdf_ub = tla.allocate(N_BINS + 32, tla.Int32, tla.AddressSpace.ub, 256)
        hist_t = tla.make_tensor(
            hist_ub, tla.make_layout(tla.make_shape(N_BINS), tla.make_stride(1))
        )
        cdf_t = tla.make_tensor(
            cdf_ub,
            tla.make_layout(tla.make_shape(N_BINS + 32), tla.make_stride(1)),
        )
        if tla.const_expr(select_mode == SELECT_MODE_PAR):
            par_hist_ub = tla.allocate(
                PAR_H * N_BINS, tla.Int32, tla.AddressSpace.ub, 256
            )
            par_hist_t = tla.make_tensor(
                par_hist_ub,
                tla.make_layout(
                    tla.make_shape(PAR_H * N_BINS), tla.make_stride(1)
                ),
            )
    if tla.const_expr(select_mode != SELECT_MODE_SERIAL):
        cnt_gt_ub = tla.allocate(
            par_max_chunks, tla.Int32, tla.AddressSpace.ub, 256
        )
        cnt_eq_ub = tla.allocate(
            par_max_chunks, tla.Int32, tla.AddressSpace.ub, 256
        )
        par_scal_ub = tla.allocate(
            PAR_SCALARS, tla.Int32, tla.AddressSpace.ub, 256
        )
        cnt_gt_t = tla.make_tensor(
            cnt_gt_ub,
            tla.make_layout(tla.make_shape(par_max_chunks), tla.make_stride(1)),
        )
        cnt_eq_t = tla.make_tensor(
            cnt_eq_ub,
            tla.make_layout(tla.make_shape(par_max_chunks), tla.make_stride(1)),
        )
        par_scal_t = tla.make_tensor(
            par_scal_ub,
            tla.make_layout(tla.make_shape(PAR_SCALARS), tla.make_stride(1)),
        )

    with tla.vector():
        block_id = tla.arch.block_idx()
        grid_blocks = tla.arch.block_num()

        live_segments = seg_count[0]
        if live_segments > tla.Int32(max_segments):
            live_segments = tla.Int32(max_segments)
        if live_segments < tla.Int32(0):
            live_segments = tla.Int32(0)
        total_pairs = live_segments * tla.Int32(ROWS_PER_GROUP)

        for pair in tla.range(block_id, total_pairs, grid_blocks):
            seg = pair // tla.Int32(ROWS_PER_GROUP)
            row = pair - seg * tla.Int32(ROWS_PER_GROUP)
            seg64 = seg.to(tla.Int64)
            row64 = row.to(tla.Int64)
            if seg_valid[seg64] > tla.Int32(0):
                active = seg_active[seg64]
                # Rows outside the group are owned by a later packed group and
                # must not be written at all.
                if row < active:
                    grow = seg_qrow[seg64].to(tla.Int64) + row64
                    visible_row = seg_visible[seg64]
                    if tla.const_expr(use_row_visible):
                        visible_row = seg_row_visible[seg64, row64]
                    kbegin = seg_kbegin[seg64]
                    klocal = seg_klocal[seg64]
                    slot = seg_slot[seg64]
                    kbegin64 = kbegin.to(tla.Int64)
                    prow = slot.to(tla.Int64) * six + row64
                    row_offset = out_offset[grow].to(tla.Int64)

                    local_len = visible_row - kbegin
                    if local_len < tla.Int32(0):
                        local_len = tla.Int32(0)
                    if local_len > klocal:
                        local_len = klocal

                    if local_len <= tla.Int32(topk):
                        # Short local range: every local item is emitted, the
                        # rest of the row/slot is initialised to invalid.
                        with tla.vec.func(mode="simt", thread_block_dim=SIMT_THREADS):
                            short_tid, _, _ = tla.arch.thread_idx()
                            for short_pad in tla.range(short_tid, topk, SIMT_THREADS):
                                short_pad64 = short_pad.to(tla.Int64)
                                if slot < tla.Int32(0):
                                    out_idx[grow, short_pad64] = tla.Int64(-1)
                                    out_val[grow, short_pad64] = bf16_neg_inf
                                else:
                                    part_idx[prow, short_pad64] = tla.Int64(-1)
                                    part_bits[prow, short_pad64] = neg_inf_bits
                            for short_pos in tla.range(
                                short_tid, local_len, SIMT_THREADS
                            ):
                                short_pos64 = short_pos.to(tla.Int64)
                                short_src = kbegin64 + short_pos64
                                if slot < tla.Int32(0):
                                    out_idx[grow, short_pos64] = (
                                        short_src + row_offset
                                    )
                                    out_val[grow, short_pos64] = scores[
                                        grow, short_src
                                    ]
                                else:
                                    part_idx[prow, short_pos64] = short_src
                                    part_bits[prow, short_pos64] = scores[
                                        grow, short_src
                                    ].bitcast(tla.UInt16)
                        tla.pipe_barrier(tla.pipes.ALL)
                    else:
                        trunk_count = (local_len + trunk - 1) // trunk
                        first_len = local_len
                        if first_len > trunk:
                            first_len = trunk

                        # First trunk: encode scores to monotonic keys.
                        with tla.vec.func(mode="simt", thread_block_dim=SIMT_THREADS):
                            first_key_tid, _, _ = tla.arch.thread_idx()
                            for first_pos in tla.range(
                                first_key_tid, first_len, SIMT_THREADS
                            ):
                                first_raw = scores[
                                    grow, kbegin64 + first_pos.to(tla.Int64)
                                ].bitcast(tla.Int16)
                                first_bits = (
                                    tla.Int32(first_raw) & tla.Int32(65535)
                                )
                                first_key = tla.Int32(0)
                                if first_bits >= 32768:
                                    first_key = first_bits ^ tla.Int32(65535)
                                else:
                                    first_key = first_bits ^ tla.Int32(32768)
                                merge_t[first_pos] = tla.Int16(first_key).bitcast(
                                    tla.UInt16
                                )
                        tla.pipe_barrier(tla.pipes.ALL)

                        if tla.const_expr(select_mode == SELECT_MODE_HW):
                            _hw_radix_select(
                                merge_t,
                                cdf16_t,
                                selected_t,
                                first_len,
                                topk,
                            )
                        elif tla.const_expr(select_mode == SELECT_MODE_PAR):
                            _par_select(
                                merge_t,
                                hist_t,
                                cdf_t,
                                selected_t,
                                par_hist_t,
                                cnt_gt_t,
                                cnt_eq_t,
                                par_scal_t,
                                first_len,
                                topk,
                            )
                        else:
                            _serial_select(
                                merge_t,
                                hist_t,
                                cdf_t,
                                selected_t,
                                first_len,
                                topk,
                            )

                        with tla.vec.func(mode="simt", thread_block_dim=SIMT_THREADS):
                            first_map_tid, _, _ = tla.arch.thread_idx()
                            for first_map in tla.range(
                                first_map_tid, topk, SIMT_THREADS
                            ):
                                first_mpos = selected_t[first_map].to(tla.Int32)
                                history_key_t[first_map] = merge_t[first_mpos]
                                history_idx_t[first_map] = (
                                    kbegin64 + first_mpos.to(tla.Int64)
                                )
                        tla.pipe_barrier(tla.pipes.ALL)

                        for trunk_idx in tla.range(1, trunk_count, 1):
                            parity = trunk_idx % 2
                            read_slot = 1 - parity
                            trunk_base = (
                                trunk_idx.to(tla.Int64) * tla.Int64(trunk)
                            )
                            trunk_len = local_len - trunk_idx * trunk
                            if trunk_len > trunk:
                                trunk_len = trunk
                            merge_len = topk_pad + trunk_len

                            # Merge order is history first, then this
                            # contiguous trunk.
                            with tla.vec.func(
                                mode="simt", thread_block_dim=SIMT_THREADS
                            ):
                                next_build_tid, _, _ = tla.arch.thread_idx()
                                for next_pad in tla.range(
                                    next_build_tid, topk_pad, SIMT_THREADS
                                ):
                                    merge_t[next_pad] = tla.Int16(0).bitcast(
                                        tla.UInt16
                                    )
                                for next_hist in tla.range(
                                    next_build_tid, topk, SIMT_THREADS
                                ):
                                    merge_t[next_hist] = history_key_t[
                                        read_slot * topk_pad + next_hist
                                    ]
                                for next_pos in tla.range(
                                    next_build_tid, trunk_len, SIMT_THREADS
                                ):
                                    next_src = (
                                        kbegin64
                                        + trunk_base
                                        + next_pos.to(tla.Int64)
                                    )
                                    next_raw = scores[grow, next_src].bitcast(
                                        tla.Int16
                                    )
                                    next_bits = (
                                        tla.Int32(next_raw) & tla.Int32(65535)
                                    )
                                    next_key0 = tla.Int32(0)
                                    if next_bits >= 32768:
                                        next_key0 = next_bits ^ tla.Int32(65535)
                                    else:
                                        next_key0 = next_bits ^ tla.Int32(32768)
                                    merge_t[topk_pad + next_pos] = tla.Int16(
                                        next_key0
                                    ).bitcast(tla.UInt16)
                            tla.pipe_barrier(tla.pipes.ALL)

                            if tla.const_expr(select_mode == SELECT_MODE_HW):
                                _hw_radix_select(
                                    merge_t,
                                    cdf16_t,
                                    selected_t,
                                    merge_len,
                                    topk,
                                )
                            elif tla.const_expr(select_mode == SELECT_MODE_PAR):
                                _par_select(
                                    merge_t,
                                    hist_t,
                                    cdf_t,
                                    selected_t,
                                    par_hist_t,
                                    cnt_gt_t,
                                    cnt_eq_t,
                                    par_scal_t,
                                    merge_len,
                                    topk,
                                )
                            else:
                                _serial_select(
                                    merge_t,
                                    hist_t,
                                    cdf_t,
                                    selected_t,
                                    merge_len,
                                    topk,
                                )

                            with tla.vec.func(
                                mode="simt", thread_block_dim=SIMT_THREADS
                            ):
                                next_map_tid, _, _ = tla.arch.thread_idx()
                                for next_map in tla.range(
                                    next_map_tid, topk, SIMT_THREADS
                                ):
                                    next_pos2 = selected_t[next_map].to(tla.Int32)
                                    history_key_t[
                                        parity * topk_pad + next_map
                                    ] = merge_t[next_pos2]
                                    if next_pos2 < topk_pad:
                                        history_idx_t[
                                            parity * topk_pad + next_map
                                        ] = history_idx_t[
                                            read_slot * topk_pad + next_pos2
                                        ]
                                    else:
                                        history_idx_t[
                                            parity * topk_pad + next_map
                                        ] = (
                                            kbegin64
                                            + trunk_base
                                            + (next_pos2 - topk_pad).to(
                                                tla.Int64
                                            )
                                        )
                            tla.pipe_barrier(tla.pipes.ALL)

                        final_slot = (trunk_count - 1) % 2
                        with tla.vec.func(mode="simt", thread_block_dim=SIMT_THREADS):
                            final_tid, _, _ = tla.arch.thread_idx()
                            for final_j in tla.range(final_tid, topk, SIMT_THREADS):
                                final_j64 = final_j.to(tla.Int64)
                                final_idx = history_idx_t[
                                    final_slot * topk_pad + final_j
                                ]
                                final_key = tla.Int32(
                                    history_key_t[final_slot * topk_pad + final_j]
                                )
                                final_bits = tla.Int32(0)
                                if final_key >= 32768:
                                    final_bits = final_key - 32768
                                else:
                                    final_bits = 65535 - final_key
                                if slot < tla.Int32(0):
                                    out_idx[grow, final_j64] = (
                                        final_idx + row_offset
                                    )
                                    out_val[grow, final_j64] = tla.Int16(
                                        final_bits
                                    ).bitcast(tla.BFloat16)
                                else:
                                    part_idx[prow, final_j64] = final_idx
                                    part_bits[prow, final_j64] = tla.Int16(
                                        final_bits
                                    ).bitcast(tla.UInt16)
                        tla.pipe_barrier(tla.pipes.ALL)


def _validate(
    max_segments: int,
    max_slots: int,
    topk: int,
    trunk: int,
    select_mode: int,
) -> None:
    if max_segments < 1:
        raise ValueError("max_segments must be positive")
    if max_slots < 1:
        raise ValueError("max_slots must be positive")
    if not 1 <= topk <= MAX_TOPK:
        raise ValueError(f"topk must be in [1,{MAX_TOPK}]")
    if trunk < CHUNK or trunk % CHUNK or trunk > DEFAULT_TRUNK:
        raise ValueError("trunk must be a multiple of 128 in [128,16384]")
    # The first trunk must already contain at least topk real keys, otherwise
    # the history slots would not be fully populated.
    if trunk < topk:
        raise ValueError("trunk must be >= topk")
    if select_mode not in (
        SELECT_MODE_SERIAL,
        SELECT_MODE_PAR,
        SELECT_MODE_HW,
    ):
        raise ValueError(f"unknown select_mode={select_mode}")
    if select_mode == SELECT_MODE_PAR and topk > PARALLEL_SEL_MAX_TOPK:
        raise ValueError(
            "select_mode=PAR only supports topk <= "
            f"{PARALLEL_SEL_MAX_TOPK}; use HW or SERIAL"
        )
    estimate = estimate_local_topk_seg_ub(topk, trunk, select_mode)
    if estimate > UB_LIMIT_BYTES:
        raise ValueError(
            f"UB estimate {estimate} exceeds {UB_LIMIT_BYTES} for "
            f"topk={topk}, trunk={trunk}, select_mode={select_mode}"
        )
    if _topk_pad(topk) + trunk > 32767:
        raise ValueError("merge positions exceed Int16; reduce trunk")


def _require_dtype(tensor, allowed: tuple[str, ...], name: str) -> None:
    dtype = getattr(tensor, "dtype", None)
    if dtype is None:
        return
    if str(dtype) not in allowed:
        raise ValueError(f"{name} must have dtype {'/'.join(allowed)}, got {dtype}")


def compile_qli_v2_local_topk_seg(
    scores_t,
    seg_valid_t,
    seg_qrow_t,
    seg_visible_t,
    seg_row_visible_t,
    seg_kbegin_t,
    seg_klocal_t,
    seg_active_t,
    seg_slot_t,
    seg_count_t,
    out_offset_t,
    out_idx_t,
    out_val_t,
    part_idx_t,
    part_bits_t,
    max_segments,
    max_slots,
    topk,
    *,
    trunk=None,
    use_row_visible=True,
    select_mode=SELECT_MODE_HW,
):
    """Compile the segment-driven local TopK kernel.

    ``max_segments`` / ``max_slots`` are static descriptor bounds only; the
    number of live segments is read from ``seg_count[0]`` on device and the
    launch grid is a fixed host choice (``block_num``).  ``out_offset`` may be
    Int32 or Int64.  ``part_bits`` is raw BF16 storage viewed as UINT16 and can
    be passed to the LD merge modules without conversion.

    ``seg_row_visible`` is int32 ``[max_segments, 6]`` and is consumed when
    ``use_row_visible`` is true (strict ``mask_mode=3`` scheduling).  With
    ``use_row_visible=False`` the group-level ``seg_visible`` is used and the
    per-row tensor may be a dummy allocation.

    ``select_mode`` chooses the analysis path: ``SELECT_MODE_HW`` (default,
    hardware ACCUMULATE CDF), ``SELECT_MODE_PAR`` (PAR_H scalar histograms,
    topk <= 4096 only) or ``SELECT_MODE_SERIAL`` (original thread-0 path, used
    as the differential reference).
    """
    max_segments, max_slots, topk = int(max_segments), int(max_slots), int(topk)
    if trunk is None:
        trunk = choose_local_trunk(topk)
    trunk = int(trunk)
    select_mode = int(select_mode)
    _validate(max_segments, max_slots, topk, trunk, select_mode)

    _require_dtype(seg_valid_t, ("i32",), "seg_valid")
    _require_dtype(seg_qrow_t, ("i32",), "seg_qrow")
    _require_dtype(seg_visible_t, ("i32",), "seg_visible")
    _require_dtype(seg_row_visible_t, ("i32",), "seg_row_visible")
    _require_dtype(seg_kbegin_t, ("i32",), "seg_kbegin")
    _require_dtype(seg_klocal_t, ("i32",), "seg_klocal")
    _require_dtype(seg_active_t, ("i32",), "seg_active")
    _require_dtype(seg_slot_t, ("i32",), "seg_slot")
    _require_dtype(seg_count_t, ("i32",), "seg_count")
    _require_dtype(out_offset_t, ("i32", "i64"), "out_offset")
    _require_dtype(out_idx_t, ("i64",), "out_idx")
    _require_dtype(part_idx_t, ("i64",), "part_idx")
    _require_dtype(part_bits_t, ("u16",), "part_bits")

    artifact = compile_with_cache_lock(
        qli_v2_local_topk_seg,
        scores_t,
        seg_valid_t,
        seg_qrow_t,
        seg_visible_t,
        seg_row_visible_t,
        seg_kbegin_t,
        seg_klocal_t,
        seg_active_t,
        seg_slot_t,
        seg_count_t,
        out_offset_t,
        out_idx_t,
        out_val_t,
        part_idx_t,
        part_bits_t,
        max_segments,
        max_slots,
        topk,
        trunk,
        bool(use_row_visible),
        select_mode,
        options=_COMPILE_OPTIONS,
    )
    ub = artifact.get_kernel_ub_size()
    if ub > UB_LIMIT_BYTES:
        raise RuntimeError(f"compiled UB {ub} exceeds {UB_LIMIT_BYTES}")
    return artifact


__all__ = [
    "MAX_TOPK",
    "DEFAULT_TRUNK",
    "UB_LIMIT_BYTES",
    "ROWS_PER_GROUP",
    "PAR_H",
    "SEL_CHUNK",
    "PARALLEL_SEL_MAX_TOPK",
    "SELECT_MODE_SERIAL",
    "SELECT_MODE_PAR",
    "SELECT_MODE_HW",
    "choose_local_trunk",
    "estimate_local_topk_ub",
    "estimate_local_topk_seg_ub",
    "qli_v2_local_topk_seg",
    "compile_qli_v2_local_topk_seg",
]
