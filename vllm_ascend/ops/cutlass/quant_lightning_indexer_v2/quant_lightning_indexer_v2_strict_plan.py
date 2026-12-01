"""Device-side strict plan expansion for the QLI v2 LI/LD scheduler.

This module is additive: it does not alter the existing QLI v2 entry points,
the existing metadata modules, or the legacy quant_lightning_indexer.

It consumes the cannBot-compatible LI/LD metadata produced by
``quant_lightning_indexer_v2_metadata_li_ld`` (int32[1024], eight words per
record) plus the live sequence tensors, and expands them on device (one block,
serial scalar loops; no D2H and no host per-batch sequence reads) into the flat
arrays consumed by the later S1 score stage, the segmented local TopK stage and
the LD merge stage:

* ``s1_tasks``      int32[max_tasks, 8]   six-row S1 score tasks
* ``s1_control``    int32[1 + 2*workers]  per-worker task intervals
* ``seg_valid``     int32[max_segments]   1 for an emitted segment
* ``seg_qrow``      int32[max_segments]   global first Q row of the group
* ``seg_visible``   int32[max_segments]   group-level visible length
* ``seg_kbegin``    int32[max_segments]   first 256-token tile offset
* ``seg_klocal``    int32[max_segments]   local visible length in this slice
* ``seg_active``    int32[max_segments]   active rows (1..query_rows)
* ``seg_slot``      int32[max_segments]   partial slot, -1 = direct final write
* ``seg_span``      int32[max_segments]   physical rows of the group (0..6)
* ``seg_row_visible`` int32[max_segments, query_rows]  exact per-row visible
* ``ld_base``       int32[total_q]        LD workspace base per output row
* ``ld_parts``      int32[total_q]        LD part count per output row (0 = no LD)
* ``ld_m``          int32[total_q]        row offset inside the six-row group
* ``control``       int32[8]              aggregate plan values and error flag

The task/segment expansion is a faithful port of the ordinary path of the
cannBot reference ``Quant_lightning_indexer.__call__``:

* worker ``w`` is enabled iff ``LI[w, 0] != 0``;
* batches run from ``LI[w, 1]`` through ``min(LI[w, 4], batch_size - 1)``
  (an end batch equal to ``batch_size`` simply means "past the end");
* ``first_m = LI[w, 2]`` only for the first batch and
  ``last_m = LI[w, 5] + (LI[w, 6] > 0 ? 1 : 0)`` only for the last batch;
* ``tile_begin = LI[w, 3]`` only for the first group, ``tile_end`` is clamped
  to ``LI[w, 6]`` only for group ``(last_b, LI[w, 5])``;
* ``row_ld = tile_begin > 0 or tile_end < ceil(visible / 256)`` and the partial
  cursor starts at ``LI[w, 7]`` and increments once per ``row_ld`` group, even
  when that group emits no task (empty local tile range);
* a task/segment is emitted iff ``visible > tile_begin * 256`` and
  ``tile_end > tile_begin``.

The LD records are expanded exactly like ``LdMergeStage`` row addressing:
``out_row = query_begin(b) + M * 6 + j`` and ``ld_base = workspace_base``,
``ld_parts = part_count``, ``ld_m = j``.

Static capacities (tight, not groups*workers):

* ``total_groups_upper = ceil(total_q / 6) + batch_size``;
* ``max_tasks = max_segments = total_groups_upper + 2 * workers + 4``;
* ``max_slots = 4 * workers + 4``.

Every dynamic write is guarded.  A guard failure (or a final cursor larger than
``max_slots``) sets ``control[3] = 1`` instead of writing out of bounds.

``topk`` is carried for downstream buffer sizing only; it does not influence
the plan contents.  ``total_q`` must be at least one row.

``seg_span`` and ``seg_row_visible`` are additive extensions: the segmented
TopK needs the physical row count of the group (to fill ``[active, span)`` rows
with empty results without touching the next batch) and the exact per-row
visible length (cannBot computes ``valid_s2`` per row, which differs from the
group visible when ``mask_mode == 3`` and ``cmp_ratio > 1``).

The caller must build the LI/LD metadata with the same ``batch_size``,
``total_q``, ``capacity`` and ``workers``; the metadata tensor carries no
readable provenance on the host and therefore cannot be cross-checked here.
"""

from __future__ import annotations

from dataclasses import dataclass

import catlass.tla as tla
import torch

METADATA_ELEMENTS = 1024
METADATA_FIELDS = 8
LI_RECORD_START = 0
LI_RECORD_COUNT = 36
LD_RECORD_START = 36
# Record 127 holds the all_groups_scheduled marker, not an LD descriptor.
LD_RECORD_COUNT = METADATA_ELEMENTS // METADATA_FIELDS - LD_RECORD_START - 1
S2_TILE_TOKENS = 256
QUERY_ROWS = 6
S1_TASK_FIELDS = 8
CONTROL_SLOTS = 8
MAX_TOPK = 8192

# s1_tasks columns.
TASK_Q_START = 0
TASK_Q_ROWS = 1
TASK_K_BASE = 2
TASK_K_LEN = 3
TASK_BATCH = 4
TASK_WORKER = 5
TASK_TILE_BEGIN = 6
TASK_TILE_END = 7

# control words.
CONTROL_SEG_COUNT = 0
CONTROL_TASK_COUNT = 1
CONTROL_SLOT_COUNT = 2
CONTROL_OVERFLOW = 3

_COMPILE_OPTIONS = "--npu-arch 3510"
_PLAN_CACHE: dict[tuple, object] = {}


@tla.jit
def _qli_plan_visible(
    actual: tla.Int64,
    residual: tla.Int64,
    used_q: tla.Int64,
    query_offset: tla.Int64,
    active: tla.Int64,
    mask_mode: tla.Constexpr[int],
    cmp_ratio: tla.Constexpr[int],
):
    """Group-level visible length, identical to cannBot ``__call__``."""
    if tla.const_expr(mask_mode == 3):
        numerator = actual * tla.Int64(cmp_ratio) + residual - used_q + query_offset + active
        visible = tla.Int64(0)
        if numerator > tla.Int64(0):
            visible = numerator // tla.Int64(cmp_ratio)
        if visible > actual:
            visible = actual
        if active == tla.Int64(0):
            visible = tla.Int64(0)
    else:
        visible = actual
        if active == tla.Int64(0):
            visible = tla.Int64(0)
    return visible


@tla.jit
def _qli_plan_row_visible(
    actual: tla.Int64,
    residual: tla.Int64,
    used_q: tla.Int64,
    query_offset: tla.Int64,
    row: tla.Int64,
    mask_mode: tla.Constexpr[int],
    cmp_ratio: tla.Constexpr[int],
):
    """Per-row visible length, identical to ``_compute_nonempty_task``."""
    if tla.const_expr(mask_mode == 3):
        numerator = actual * tla.Int64(cmp_ratio) + residual - used_q + query_offset + row + tla.Int64(1)
        value = tla.Int64(0)
        if numerator > tla.Int64(0):
            value = numerator // tla.Int64(cmp_ratio)
        if value > actual:
            value = actual
    else:
        value = actual
    return value


@tla.jit
def _qli_plan_sequence(
    cu_seqlens_q: tla.Tensor,
    cu_seqlens_k: tla.Tensor,
    seqused_q: tla.Tensor,
    seqused_k: tla.Tensor,
    cmp_residual_k: tla.Tensor,
    b: tla.Int64,
    total_q: tla.Constexpr[int],
    capacity: tla.Constexpr[int],
    has_cuq: tla.Constexpr[bool],
    has_cuk: tla.Constexpr[bool],
    has_squ: tla.Constexpr[bool],
    has_sku: tla.Constexpr[bool],
    has_residual: tla.Constexpr[bool],
):
    """Read one batch's Q/K extents exactly like the cannBot task loop."""
    q_begin = tla.Int64(0)
    q_end = tla.Int64(total_q)
    if tla.const_expr(has_cuq):
        q_begin = cu_seqlens_q[b].to(tla.Int64)
        q_end = cu_seqlens_q[b + tla.Int64(1)].to(tla.Int64)
    used_q = q_end - q_begin
    if tla.const_expr(has_squ):
        used_q = seqused_q[b].to(tla.Int64)
    actual_s2 = tla.Int64(capacity)
    if tla.const_expr(has_sku):
        actual_s2 = seqused_k[b].to(tla.Int64)
    else:
        if tla.const_expr(has_cuk):
            actual_s2 = cu_seqlens_k[b + tla.Int64(1)].to(tla.Int64) - cu_seqlens_k[b].to(tla.Int64)
    residual = tla.Int64(0)
    if tla.const_expr(has_residual):
        residual = cmp_residual_k[b].to(tla.Int64)
    return q_begin, q_end, used_q, actual_s2, residual


@tla.jit
def _qli_plan_offset(
    cu_seqlens_q: tla.Tensor,
    b: tla.Int64,
    has_cuq: tla.Constexpr[bool],
):
    """Query row begin of one batch (0 when no cu_seqlens_q is supplied)."""
    value = tla.Int64(0)
    if tla.const_expr(has_cuq):
        value = cu_seqlens_q[b].to(tla.Int64)
    return value


@tla.jit
def _qli_plan_k_base(
    cu_seqlens_k: tla.Tensor,
    b: tla.Int64,
    has_cuk: tla.Constexpr[bool],
):
    """TND token base of one batch; PA always uses 0."""
    value = tla.Int64(0)
    if tla.const_expr(has_cuk):
        value = cu_seqlens_k[b].to(tla.Int64)
    return value


def _total_groups_upper(total_q: int, batch_size: int, query_rows: int) -> int:
    """Static upper bound on the scheduler group count."""
    return (total_q + query_rows - 1) // query_rows + batch_size


def _plan_capacities(total_q: int, batch_size: int, workers: int, query_rows: int):
    """Return ``(total_groups_upper, max_tasks, max_segments, max_slots)``.

    Each worker touches at most ``groups_touched + 2`` groups (one partial
    first group, one partial last group and any number of complete groups),
    so all (worker, group) pairs fit in ``groups + 2 * workers``.  Each split
    group gets one partial slot per writer and every worker writes at most two
    partial slots, so ``4 * workers + 4`` is a comfortable slot bound.
    """
    groups_upper = _total_groups_upper(total_q, batch_size, query_rows)
    max_entries = groups_upper + 2 * workers + 4
    max_slots = 4 * workers + 4
    return groups_upper, max_entries, max_entries, max_slots


@tla.kernel
def qli_v2_strict_plan(
    cu_seqlens_q: tla.Tensor,  # i32 [B+1] or placeholder
    cu_seqlens_k: tla.Tensor,  # i32 [B+1] or placeholder
    seqused_q: tla.Tensor,  # i32 [B] or placeholder
    seqused_k: tla.Tensor,  # i32 [B] or placeholder
    cmp_residual_k: tla.Tensor,  # i32 [B] or placeholder
    metadata: tla.Tensor,  # i32 [1024] LI/LD records
    s1_tasks: tla.Tensor,  # i32 [max_tasks * 8]
    s1_control: tla.Tensor,  # i32 [1 + 2*workers]
    seg_valid: tla.Tensor,  # i32 [max_segments]
    seg_qrow: tla.Tensor,  # i32 [max_segments]
    seg_visible: tla.Tensor,  # i32 [max_segments]
    seg_kbegin: tla.Tensor,  # i32 [max_segments]
    seg_klocal: tla.Tensor,  # i32 [max_segments]
    seg_active: tla.Tensor,  # i32 [max_segments]
    seg_slot: tla.Tensor,  # i32 [max_segments]
    seg_span: tla.Tensor,  # i32 [max_segments]
    seg_row_visible: tla.Tensor,  # i32 [max_segments * query_rows]
    ld_base: tla.Tensor,  # i32 [total_q]
    ld_parts: tla.Tensor,  # i32 [total_q]
    ld_m: tla.Tensor,  # i32 [total_q]
    control: tla.Tensor,  # i32 [8]
    batch_size: tla.Constexpr[int],
    total_q: tla.Constexpr[int],
    capacity: tla.Constexpr[int],
    workers: tla.Constexpr[int],
    query_rows: tla.Constexpr[int],
    s2_tile: tla.Constexpr[int],
    mask_mode: tla.Constexpr[int],
    cmp_ratio: tla.Constexpr[int],
    has_cuq: tla.Constexpr[bool],
    has_cuk: tla.Constexpr[bool],
    has_squ: tla.Constexpr[bool],
    has_sku: tla.Constexpr[bool],
    has_residual: tla.Constexpr[bool],
    max_tasks: tla.Constexpr[int],
    max_segments: tla.Constexpr[int],
    max_slots: tla.Constexpr[int],
) -> None:
    """Expand LI/LD records and sequence tensors into flat plan arrays."""
    with tla.vector():
        # TLA scalar SSA requires every name reassigned by a dynamic loop/if
        # to exist before that region.  Predeclare all planner scalars once.
        zero = tla.Int64(0)
        one = tla.Int64(1)
        two = tla.Int64(2)
        three = tla.Int64(3)
        four = tla.Int64(4)
        five = tla.Int64(5)
        six = tla.Int64(6)
        seven = tla.Int64(7)
        eight = tla.Int64(8)
        workers_wide = tla.Int64(workers)
        rows_wide = tla.Int64(query_rows)
        tile_wide = tla.Int64(s2_tile)
        _ratio_wide = tla.Int64(cmp_ratio)
        max_tasks_wide = tla.Int64(max_tasks)
        max_segments_wide = tla.Int64(max_segments)
        max_slots_wide = tla.Int64(max_slots)
        total_q_wide = tla.Int64(total_q)
        batch_wide = tla.Int64(batch_size)

        index = tla.Int64(0)
        index2 = tla.Int64(0)
        base = tla.Int64(0)

        w = tla.Int64(0)
        task_count = tla.Int64(0)
        seg_count = tla.Int64(0)
        max_cursor = tla.Int64(0)
        task_start = tla.Int64(0)
        cursor = tla.Int64(0)
        wbase = tla.Int64(0)
        first_b = tla.Int64(0)
        last_b = tla.Int64(0)
        first_m_li = tla.Int64(0)
        last_m_li = tla.Int64(0)
        end_s2 = tla.Int64(0)
        first_tile = tla.Int64(0)
        b = tla.Int64(0)
        q_begin = tla.Int64(0)
        q_end = tla.Int64(0)
        used_q = tla.Int64(0)
        actual = tla.Int64(0)
        residual = tla.Int64(0)
        m_first = tla.Int64(0)
        m_last = tla.Int64(0)
        m = tla.Int64(0)
        query_offset = tla.Int64(0)
        public_row = tla.Int64(0)
        span = tla.Int64(0)
        active = tla.Int64(0)
        visible = tla.Int64(0)
        tiles = tla.Int64(0)
        tile_begin = tla.Int64(0)
        tile_end = tla.Int64(0)
        row_ld = tla.Int64(0)
        task_base = tla.Int64(0)
        k_base = tla.Int64(0)
        klocal = tla.Int64(0)
        slot = tla.Int64(0)
        seg_base = tla.Int64(0)
        r = tla.Int64(0)
        row_vis = tla.Int64(0)
        f = tla.Int64(0)
        ld_batch = tla.Int64(0)
        ld_mrec = tla.Int64(0)
        ld_ws = tla.Int64(0)
        ld_parts_rec = tla.Int64(0)
        ld_ms = tla.Int64(0)
        ld_rows = tla.Int64(0)
        ld_qb = tla.Int64(0)
        row_base = tla.Int64(0)
        out_row = tla.Int64(0)
        j = tla.Int64(0)

        # Clear every output so unused entries have a defined value.
        index = zero
        while index < total_q_wide:
            ld_base[index] = 0
            ld_parts[index] = 0
            ld_m[index] = 0
            index = index + one
        index = zero
        while index < max_tasks_wide:
            base = index * tla.Int64(S1_TASK_FIELDS)
            index2 = zero
            while index2 < tla.Int64(S1_TASK_FIELDS):
                s1_tasks[base + index2] = 0
                index2 = index2 + one
            index = index + one
        index = zero
        while index < max_segments_wide:
            seg_valid[index] = 0
            seg_qrow[index] = 0
            seg_visible[index] = 0
            seg_kbegin[index] = 0
            seg_klocal[index] = 0
            seg_active[index] = 0
            seg_slot[index] = -1
            seg_span[index] = 0
            index2 = zero
            while index2 < rows_wide:
                seg_row_visible[index * rows_wide + index2] = 0
                index2 = index2 + one
            index = index + one
        index = zero
        while index < tla.Int64(1 + 2 * workers):
            s1_control[index] = 0
            index = index + one
        index = zero
        while index < tla.Int64(CONTROL_SLOTS):
            control[index] = 0
            index = index + one

        # ------------------------------------------------------------------
        # LI consumption: rebind every row_ld group of every worker.
        # ------------------------------------------------------------------
        w = zero
        while w < workers_wide:
            wbase = w * eight
            task_start = task_count
            cursor = zero
            if metadata[wbase] != 0:
                first_b = metadata[wbase + one].to(tla.Int64)
                last_b = metadata[wbase + four].to(tla.Int64)
                first_m_li = metadata[wbase + two].to(tla.Int64)
                last_m_li = metadata[wbase + five].to(tla.Int64)
                end_s2 = metadata[wbase + six].to(tla.Int64)
                first_tile = metadata[wbase + three].to(tla.Int64)
                cursor = metadata[wbase + seven].to(tla.Int64)
                b = first_b
                while b <= last_b and b < batch_wide:
                    q_begin, q_end, used_q, actual, residual = _qli_plan_sequence(
                        cu_seqlens_q,
                        cu_seqlens_k,
                        seqused_q,
                        seqused_k,
                        cmp_residual_k,
                        b,
                        total_q,
                        capacity,
                        has_cuq,
                        has_cuk,
                        has_squ,
                        has_sku,
                        has_residual,
                    )

                    m_first = zero
                    m_last = (q_end - q_begin + rows_wide - one) // rows_wide
                    if b == first_b:
                        m_first = first_m_li
                    if b == last_b:
                        m_last = last_m_li
                        if end_s2 > zero:
                            m_last = last_m_li + one

                    m = m_first
                    while m < m_last:
                        query_offset = m * rows_wide
                        public_row = q_begin + query_offset
                        span = q_end - public_row
                        if span > rows_wide:
                            span = rows_wide
                        if span < zero:
                            span = zero
                        active = used_q - query_offset
                        if active < zero:
                            active = zero
                        if active > span:
                            active = span
                        visible = _qli_plan_visible(
                            actual,
                            residual,
                            used_q,
                            query_offset,
                            active,
                            mask_mode,
                            cmp_ratio,
                        )
                        tiles = (visible + tile_wide - one) // tile_wide
                        tile_begin = zero
                        tile_end = tiles
                        if b == first_b and m == m_first:
                            tile_begin = first_tile
                        if b == last_b and m == last_m_li:
                            tile_end = tiles
                            if end_s2 < tile_end:
                                tile_end = end_s2
                        row_ld = zero
                        if tile_begin > zero:
                            row_ld = one
                        if tile_end < tiles:
                            row_ld = one

                        # cannBot gate: nonempty local tile window only.  Groups
                        # that are empty after the LI clamps emit no task.
                        if visible > tile_begin * tile_wide and tile_end > tile_begin:
                            if task_count < max_tasks_wide:
                                task_base = task_count * tla.Int64(S1_TASK_FIELDS)
                                s1_tasks[task_base + tla.Int64(TASK_Q_START)] = public_row.to(tla.Int32)
                                s1_tasks[task_base + tla.Int64(TASK_Q_ROWS)] = span.to(tla.Int32)
                                k_base = _qli_plan_k_base(cu_seqlens_k, b, has_cuk)
                                s1_tasks[task_base + tla.Int64(TASK_K_BASE)] = k_base.to(tla.Int32)
                                s1_tasks[task_base + tla.Int64(TASK_K_LEN)] = visible.to(tla.Int32)
                                s1_tasks[task_base + tla.Int64(TASK_BATCH)] = b.to(tla.Int32)
                                s1_tasks[task_base + tla.Int64(TASK_WORKER)] = w.to(tla.Int32)
                                s1_tasks[task_base + tla.Int64(TASK_TILE_BEGIN)] = tile_begin.to(tla.Int32)
                                s1_tasks[task_base + tla.Int64(TASK_TILE_END)] = tile_end.to(tla.Int32)
                                task_count = task_count + one
                            else:
                                control[tla.Int64(CONTROL_OVERFLOW)] = 1

                            if seg_count < max_segments_wide:
                                seg_valid[seg_count] = 1
                                seg_qrow[seg_count] = public_row.to(tla.Int32)
                                seg_visible[seg_count] = visible.to(tla.Int32)
                                seg_kbegin[seg_count] = (tile_begin * tile_wide).to(tla.Int32)
                                klocal = visible
                                if tile_end * tile_wide < klocal:
                                    klocal = tile_end * tile_wide
                                klocal = klocal - tile_begin * tile_wide
                                if klocal < zero:
                                    klocal = zero
                                seg_klocal[seg_count] = klocal.to(tla.Int32)
                                seg_active[seg_count] = active.to(tla.Int32)
                                slot = tla.Int64(-1)
                                if row_ld != zero:
                                    slot = cursor
                                    if slot >= max_slots_wide:
                                        control[tla.Int64(CONTROL_OVERFLOW)] = 1
                                        slot = tla.Int64(-1)
                                seg_slot[seg_count] = slot.to(tla.Int32)
                                seg_span[seg_count] = span.to(tla.Int32)
                                seg_base = seg_count * rows_wide
                                r = zero
                                while r < rows_wide:
                                    row_vis = zero
                                    if r < active:
                                        row_vis = _qli_plan_row_visible(
                                            actual,
                                            residual,
                                            used_q,
                                            query_offset,
                                            r,
                                            mask_mode,
                                            cmp_ratio,
                                        )
                                    seg_row_visible[seg_base + r] = row_vis.to(tla.Int32)
                                    r = r + one
                                seg_count = seg_count + one
                            else:
                                control[tla.Int64(CONTROL_OVERFLOW)] = 1

                        if row_ld != zero:
                            cursor = cursor + one
                            if cursor > max_cursor:
                                max_cursor = cursor
                        m = m + one
                    b = b + one
            if cursor > max_cursor:
                max_cursor = cursor
            s1_control[one + two * w] = task_start.to(tla.Int32)
            s1_control[two + two * w] = task_count.to(tla.Int32)
            w = w + one

        # ------------------------------------------------------------------
        # LD expansion: one output row per (record, local row).
        # ------------------------------------------------------------------
        f = zero
        while f < tla.Int64(LD_RECORD_COUNT):
            base = tla.Int64(LD_RECORD_START * METADATA_FIELDS) + f * eight
            if metadata[base] != 0:
                ld_batch = metadata[base + one].to(tla.Int64)
                ld_mrec = metadata[base + two].to(tla.Int64)
                ld_ws = metadata[base + three].to(tla.Int64)
                ld_parts_rec = metadata[base + four].to(tla.Int64)
                ld_ms = metadata[base + five].to(tla.Int64)
                ld_rows = metadata[base + six].to(tla.Int64)
                if ld_batch >= zero and ld_batch < batch_wide:
                    ld_qb = _qli_plan_offset(cu_seqlens_q, ld_batch, has_cuq)
                    row_base = ld_qb + ld_mrec * rows_wide + ld_ms
                    j = zero
                    while j < ld_rows:
                        out_row = row_base + j
                        if out_row >= zero and out_row < total_q_wide:
                            ld_base[out_row] = ld_ws.to(tla.Int32)
                            ld_parts[out_row] = ld_parts_rec.to(tla.Int32)
                            ld_m[out_row] = (ld_ms + j).to(tla.Int32)
                        j = j + one
            f = f + one

        control[tla.Int64(CONTROL_SEG_COUNT)] = seg_count.to(tla.Int32)
        control[tla.Int64(CONTROL_TASK_COUNT)] = task_count.to(tla.Int32)
        control[tla.Int64(CONTROL_SLOT_COUNT)] = max_cursor.to(tla.Int32)
        s1_control[zero] = task_count.to(tla.Int32)
        if max_cursor > max_slots_wide:
            control[tla.Int64(CONTROL_OVERFLOW)] = 1
        tla.pipe_barrier(tla.pipes.ALL)


@dataclass(frozen=True)
class QliV2StrictPlan:
    """Static device buffers for the LI/LD strict plan."""

    s1_tasks: torch.Tensor
    s1_control: torch.Tensor
    seg_valid: torch.Tensor
    seg_qrow: torch.Tensor
    seg_visible: torch.Tensor
    seg_kbegin: torch.Tensor
    seg_klocal: torch.Tensor
    seg_active: torch.Tensor
    seg_slot: torch.Tensor
    seg_span: torch.Tensor
    seg_row_visible: torch.Tensor
    ld_base: torch.Tensor
    ld_parts: torch.Tensor
    ld_m: torch.Tensor
    control: torch.Tensor
    batch_size: int
    total_q: int
    capacity: int
    workers: int
    topk: int
    query_rows: int
    s2_tile: int
    max_tasks: int
    max_segments: int
    max_slots: int
    groups_upper: int
    device: torch.device

    @property
    def batch(self) -> int:
        return self.batch_size

    def prepare(self, li_ld_metadata, **kwargs) -> QliV2StrictPlan:
        return prepare_qli_v2_strict_plan(self, li_ld_metadata, **kwargs)


def alloc_qli_v2_strict_plan(
    batch_size: int,
    total_q: int,
    capacity: int,
    *,
    workers: int = 28,
    topk: int = 2048,
    query_rows: int = QUERY_ROWS,
    s2_tile: int = S2_TILE_TOKENS,
    device=None,
) -> QliV2StrictPlan:
    """Allocate static plan buffers; no sequence value is inspected."""
    batch_size = int(batch_size)
    total_q = int(total_q)
    capacity = int(capacity)
    workers = int(workers)
    topk = int(topk)
    query_rows = int(query_rows)
    s2_tile = int(s2_tile)
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if total_q < 1:
        raise ValueError("total_q must be positive")
    if capacity < 0:
        raise ValueError("capacity must be nonnegative")
    if not 1 <= workers <= LI_RECORD_COUNT:
        raise ValueError(f"workers must be in [1,{LI_RECORD_COUNT}]")
    if not 1 <= topk <= MAX_TOPK:
        raise ValueError(f"topk must be in [1,{MAX_TOPK}]")
    if query_rows != QUERY_ROWS:
        raise ValueError(f"this strict plan requires query_rows={QUERY_ROWS}")
    if s2_tile != S2_TILE_TOKENS:
        raise ValueError(f"this strict plan requires s2_tile={S2_TILE_TOKENS}")
    if device is None:
        raise ValueError("device is required")

    groups_upper, max_tasks, max_segments, max_slots = _plan_capacities(total_q, batch_size, workers, query_rows)

    def _i32(shape):
        return torch.empty(shape, dtype=torch.int32, device=device)

    return QliV2StrictPlan(
        s1_tasks=_i32((max_tasks, S1_TASK_FIELDS)),
        s1_control=_i32((1 + 2 * workers,)),
        seg_valid=_i32((max_segments,)),
        seg_qrow=_i32((max_segments,)),
        seg_visible=_i32((max_segments,)),
        seg_kbegin=_i32((max_segments,)),
        seg_klocal=_i32((max_segments,)),
        seg_active=_i32((max_segments,)),
        seg_slot=_i32((max_segments,)),
        seg_span=_i32((max_segments,)),
        seg_row_visible=_i32((max_segments, query_rows)),
        ld_base=_i32((total_q,)),
        ld_parts=_i32((total_q,)),
        ld_m=_i32((total_q,)),
        control=_i32((CONTROL_SLOTS,)),
        batch_size=batch_size,
        total_q=total_q,
        capacity=capacity,
        workers=workers,
        topk=topk,
        query_rows=query_rows,
        s2_tile=s2_tile,
        max_tasks=max_tasks,
        max_segments=max_segments,
        max_slots=max_slots,
        groups_upper=groups_upper,
        device=device,
    )


def _check_sequence(
    tensor: torch.Tensor | None,
    name: str,
    length: int,
    device: torch.device,
) -> bool:
    if tensor is None:
        return False
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor or None")
    if tensor.dtype != torch.int32 or tensor.ndim != 1 or tensor.shape[0] != length:
        raise ValueError(f"{name} must be int32[{length}], got {tensor.dtype}/{tensor.shape}")
    if tensor.device != device:
        raise ValueError(f"{name} must be on plan device {device}")
    if not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous")
    return True


def _view(tensor: torch.Tensor):
    return tla.from_dlpack(tensor, layout_tag=tla.arch.RowMajor)


def prepare_qli_v2_strict_plan(
    plan: QliV2StrictPlan,
    li_ld_metadata: torch.Tensor,
    *,
    cu_seqlens_q: torch.Tensor | None = None,
    cu_seqlens_k: torch.Tensor | None = None,
    seqused_q: torch.Tensor | None = None,
    seqused_k: torch.Tensor | None = None,
    cmp_residual_k: torch.Tensor | None = None,
    mask_mode: int = 0,
    cmp_ratio: int = 1,
    layout_k: str = "PA_BBND",
    total_k: int | None = None,
    stream=None,
    plan_cache: dict | None = None,
) -> QliV2StrictPlan:
    """Enqueue one device plan launch and return the same plan object.

    Every sequence pointer/value and every LI/LD word is consumed on device.
    The LI/LD tensor must come from the same ``batch_size``/``total_q``/
    ``capacity``/``workers`` configuration used to allocate ``plan``.
    """
    if not isinstance(plan, QliV2StrictPlan):
        raise TypeError("plan must come from alloc_qli_v2_strict_plan")
    if layout_k == "PA":
        layout_k = "PA_BBND"
    if layout_k not in ("TND", "PA_BBND"):
        raise ValueError("layout_k must be TND or PA_BBND")
    mask_mode = int(mask_mode)
    cmp_ratio = int(cmp_ratio)
    if mask_mode not in (0, 3):
        raise ValueError("mask_mode must be 0 or 3")
    if not 1 <= cmp_ratio <= 128:
        raise ValueError("cmp_ratio must be in [1,128]")
    if not isinstance(li_ld_metadata, torch.Tensor):
        raise TypeError("li_ld_metadata must be a torch.Tensor")
    if li_ld_metadata.dtype != torch.int32 or li_ld_metadata.ndim != 1 or li_ld_metadata.shape[0] != METADATA_ELEMENTS:
        raise ValueError(
            f"li_ld_metadata must be int32[{METADATA_ELEMENTS}], got {li_ld_metadata.dtype}/{li_ld_metadata.shape}"
        )
    if li_ld_metadata.device != plan.device:
        raise ValueError("li_ld_metadata must be on the plan device")
    if not li_ld_metadata.is_contiguous():
        raise ValueError("li_ld_metadata must be contiguous")

    batch = plan.batch_size
    device = plan.device
    has_cuq = _check_sequence(cu_seqlens_q, "cu_seqlens_q", batch + 1, device)
    has_squ = _check_sequence(seqused_q, "seqused_q", batch, device)
    has_sku = _check_sequence(seqused_k, "seqused_k", batch, device)
    has_residual = _check_sequence(cmp_residual_k, "cmp_residual_k", batch, device)
    if batch > 1 and not has_cuq:
        raise ValueError("multi-batch TND Q requires cu_seqlens_q")

    has_cuk = False
    if layout_k == "PA_BBND":
        if cu_seqlens_k is not None:
            raise ValueError("PA K does not accept cu_seqlens_k")
        if not has_sku:
            raise ValueError("PA K requires seqused_k")
    else:
        has_cuk = _check_sequence(cu_seqlens_k, "cu_seqlens_k", batch + 1, device)
        if batch > 1 and not has_cuk:
            raise ValueError("multi-batch TND K requires cu_seqlens_k")

    if mask_mode == 3 and cmp_ratio != 1:
        if not has_residual:
            raise ValueError("cmp_residual_k is required for mask_mode=3 and cmp_ratio!=1")
    elif has_residual:
        raise ValueError("cmp_residual_k is only valid for mask_mode=3 and cmp_ratio!=1")
    if mask_mode != 3 or cmp_ratio == 1:
        has_residual = False

    if total_k is not None:
        total_k = int(total_k)
        if total_k < 0:
            raise ValueError("total_k must be nonnegative")
        if not has_cuk and not has_sku and total_k != plan.capacity:
            raise ValueError(
                "total_k must equal capacity when neither cu_seqlens_k nor "
                "seqused_k is supplied: the LI/LD metadata was scheduled with "
                "capacity as the K extent"
            )

    dummy = li_ld_metadata

    def _flat(tensor: torch.Tensor) -> torch.Tensor:
        return tensor if tensor.ndim == 1 else tensor.reshape(-1)

    tensors = (
        cu_seqlens_q if has_cuq else dummy,
        cu_seqlens_k if has_cuk else dummy,
        seqused_q if has_squ else dummy,
        seqused_k if has_sku else dummy,
        cmp_residual_k if has_residual else dummy,
        li_ld_metadata,
        _flat(plan.s1_tasks),
        plan.s1_control,
        plan.seg_valid,
        plan.seg_qrow,
        plan.seg_visible,
        plan.seg_kbegin,
        plan.seg_klocal,
        plan.seg_active,
        plan.seg_slot,
        plan.seg_span,
        _flat(plan.seg_row_visible),
        plan.ld_base,
        plan.ld_parts,
        plan.ld_m,
        plan.control,
    )
    views = tuple(_view(tensor) for tensor in tensors)
    constexpr = (
        batch,
        plan.total_q,
        plan.capacity,
        plan.workers,
        plan.query_rows,
        plan.s2_tile,
        mask_mode,
        cmp_ratio,
        has_cuq,
        has_cuk,
        has_squ,
        has_sku,
        has_residual,
        plan.max_tasks,
        plan.max_segments,
        plan.max_slots,
    )
    key = constexpr + (str(device),)
    cache = _PLAN_CACHE if plan_cache is None else plan_cache
    artifact = cache.get(key)
    if artifact is None:
        artifact = tla.compile(
            qli_v2_strict_plan,
            *views,
            *constexpr,
            options=_COMPILE_OPTIONS,
        )
        cache[key] = artifact
    launch_kwargs = {"block_num": 1}
    if stream is not None:
        launch_kwargs["stream"] = stream
    artifact(*views, **launch_kwargs)
    return plan


def build_qli_v2_strict_plan(
    batch_size: int,
    total_q: int,
    capacity: int,
    li_ld_metadata: torch.Tensor,
    *,
    cu_seqlens_q: torch.Tensor | None = None,
    cu_seqlens_k: torch.Tensor | None = None,
    seqused_q: torch.Tensor | None = None,
    seqused_k: torch.Tensor | None = None,
    cmp_residual_k: torch.Tensor | None = None,
    workers: int = 28,
    topk: int = 2048,
    query_rows: int = QUERY_ROWS,
    s2_tile: int = S2_TILE_TOKENS,
    mask_mode: int = 0,
    cmp_ratio: int = 1,
    layout_k: str = "PA_BBND",
    total_k: int | None = None,
    device=None,
    stream=None,
    plan_cache: dict | None = None,
) -> QliV2StrictPlan:
    """Allocate and immediately prepare the strict plan."""
    if device is None:
        device = li_ld_metadata.device
    plan = alloc_qli_v2_strict_plan(
        batch_size,
        total_q,
        capacity,
        workers=workers,
        topk=topk,
        query_rows=query_rows,
        s2_tile=s2_tile,
        device=device,
    )
    return prepare_qli_v2_strict_plan(
        plan,
        li_ld_metadata,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        seqused_q=seqused_q,
        seqused_k=seqused_k,
        cmp_residual_k=cmp_residual_k,
        mask_mode=mask_mode,
        cmp_ratio=cmp_ratio,
        layout_k=layout_k,
        total_k=total_k,
        stream=stream,
        plan_cache=plan_cache,
    )


quant_lightning_indexer_v2_strict_plan = build_qli_v2_strict_plan


def clear_qli_v2_strict_plan_cache() -> None:
    _PLAN_CACHE.clear()


__all__ = [
    "METADATA_ELEMENTS",
    "METADATA_FIELDS",
    "LI_RECORD_START",
    "LI_RECORD_COUNT",
    "LD_RECORD_START",
    "LD_RECORD_COUNT",
    "S2_TILE_TOKENS",
    "QUERY_ROWS",
    "S1_TASK_FIELDS",
    "CONTROL_SLOTS",
    "MAX_TOPK",
    "TASK_Q_START",
    "TASK_Q_ROWS",
    "TASK_K_BASE",
    "TASK_K_LEN",
    "TASK_BATCH",
    "TASK_WORKER",
    "TASK_TILE_BEGIN",
    "TASK_TILE_END",
    "CONTROL_SEG_COUNT",
    "CONTROL_TASK_COUNT",
    "CONTROL_SLOT_COUNT",
    "CONTROL_OVERFLOW",
    "QliV2StrictPlan",
    "qli_v2_strict_plan",
    "alloc_qli_v2_strict_plan",
    "prepare_qli_v2_strict_plan",
    "build_qli_v2_strict_plan",
    "quant_lightning_indexer_v2_strict_plan",
    "clear_qli_v2_strict_plan_cache",
]
