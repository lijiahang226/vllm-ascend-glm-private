"""Device-side cannBot-compatible LI/LD scheduler for QLI v2 metadata.

This module is additive: it does not alter the existing QLI v2 public entry,
the existing device metadata module, or the legacy quant_lightning_indexer.

The scheduler is a faithful port of the ordinary (non sparse, non owner-tile)
path of ``ops-transformer/attention/quant_lightning_indexer_v2/op_dsl/
quant_lightning_indexer_metadata.py``:

* six query rows per group and 256-token S2 tiles;
* group cost ``6 * ceil(active * heads / 16) + 20``;
* AssignByBatch -> AssignByRow -> AssignByBlock, with the same half-block
  tolerances and partial-cursor rules;
* the same cost-aware contiguous LD binary repartition;
* the same FD grouping, LI ``first_ld_slot`` cursor and SplitFD records.

All dynamic sequence reads and every batch/group/worker loop run in one TLA
kernel.  Python only validates shapes and allocates static buffers.

Flat metadata ABI (int32[1024], eight int32 per record):
    LI records 0..35:
        enable, start_B, start_M, start_S2,
        end_B, end_M, end_S2, first_ld_slot
    LD records 36..:
        enable, B, M, workspace_base, part_count, m_start, rows, reserved

``start_M``/``end_M`` are local six-row group indices within a batch and
``start_S2``/``end_S2`` are 256-token tile indices, matching the reference ABI.
The fixed int64 scratch is ``[B+1+6]``: ``B+1`` group-prefix entries followed by
six reserved zero words.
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
S2_TILE_TOKENS = 256
QUERY_ROWS = 6
LD_FIXED_COST = 6
ROW_BASE_COST = 20
_SCRATCH_RESERVED = 6
_COMPILE_OPTIONS = "--npu-arch 3510"
_PLAN_CACHE: dict[tuple, object] = {}


@tla.jit
def _qli_check_cu(cu: tla.Tensor, batch: tla.Constexpr[int]):
    """Validate cu prefix contents only."""
    ok = tla.Int64(1)
    if cu[0] != 0:
        ok = tla.Int64(0)
    b = tla.Int64(0)
    while b < tla.Int64(batch):
        if cu[b].to(tla.Int64) > cu[b + tla.Int64(1)].to(tla.Int64):
            ok = tla.Int64(0)
        b = b + tla.Int64(1)
    return ok


@tla.jit
def _qli_check_cu_used(
    cu: tla.Tensor,
    used: tla.Tensor,
    batch: tla.Constexpr[int],
):
    """Validate nondecreasing cu plus used inside each physical interval."""
    ok = _qli_check_cu(cu, batch)
    b = tla.Int64(0)
    while b < tla.Int64(batch):
        current = used[b].to(tla.Int64)
        if current < tla.Int64(0):
            ok = tla.Int64(0)
        if current > cu[b + tla.Int64(1)].to(tla.Int64) - cu[b].to(tla.Int64):
            ok = tla.Int64(0)
        b = b + tla.Int64(1)
    return ok


@tla.jit
def _qli_check_nonnegative(used: tla.Tensor, batch: tla.Constexpr[int]):
    """Validate a seqused vector without cu boundaries."""
    ok = tla.Int64(1)
    b = tla.Int64(0)
    while b < tla.Int64(batch):
        if used[b].to(tla.Int64) < tla.Int64(0):
            ok = tla.Int64(0)
        b = b + tla.Int64(1)
    return ok


@tla.jit
def _qli_group_info(
    cu_q: tla.Tensor,
    cu_k: tla.Tensor,
    used_q: tla.Tensor,
    used_k: tla.Tensor,
    residual: tla.Tensor,
    scratch: tla.Tensor,
    group: tla.Int64,
    batch: tla.Constexpr[int],
    total_q: tla.Constexpr[int],
    capacity: tla.Constexpr[int],
    num_heads: tla.Constexpr[int],
    query_rows: tla.Constexpr[int],
    s2_tile: tla.Constexpr[int],
    mask_mode: tla.Constexpr[int],
    cmp_ratio: tla.Constexpr[int],
    has_cuq: tla.Constexpr[bool],
    has_cuk: tla.Constexpr[bool],
    has_squ: tla.Constexpr[bool],
    has_sku: tla.Constexpr[bool],
    has_residual: tla.Constexpr[bool],
):
    """Recompute one reference group's (B, M offset, active, tiles, cost)."""
    lo = tla.Int64(0)
    hi = tla.Int64(batch)
    while lo + tla.Int64(1) < hi:
        mid = (lo + hi) // tla.Int64(2)
        if scratch[mid] <= group:
            lo = mid
        else:
            hi = mid
    batch_index = lo
    begin = tla.Int64(0)
    end = tla.Int64(total_q)
    if tla.const_expr(has_cuq):
        begin = cu_q[batch_index].to(tla.Int64)
        end = cu_q[batch_index + tla.Int64(1)].to(tla.Int64)
    physical = end - begin
    used = physical
    if tla.const_expr(has_squ):
        used = used_q[batch_index].to(tla.Int64)
    qoff = (group - scratch[batch_index]) * tla.Int64(query_rows)
    span = physical - qoff
    if span < tla.Int64(0):
        span = tla.Int64(0)
    if span > tla.Int64(query_rows):
        span = tla.Int64(query_rows)
    active = used - qoff
    if active < tla.Int64(0):
        active = tla.Int64(0)
    if active > span:
        active = span

    actual = tla.Int64(capacity)
    if tla.const_expr(has_sku):
        actual = used_k[batch_index].to(tla.Int64)
    elif tla.const_expr(has_cuk):
        actual = cu_k[batch_index + tla.Int64(1)].to(tla.Int64) - cu_k[batch_index].to(tla.Int64)
    rem = tla.Int64(0)
    if tla.const_expr(has_residual):
        rem = residual[batch_index].to(tla.Int64)
    if tla.const_expr(mask_mode == 3):
        numerator = actual * tla.Int64(cmp_ratio) + rem - used + qoff + active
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
    tiles = (visible + tla.Int64(s2_tile) - tla.Int64(1)) // tla.Int64(s2_tile)
    cost = tla.Int64(LD_FIXED_COST) * ((active * tla.Int64(num_heads) + tla.Int64(15)) // tla.Int64(16)) + tla.Int64(
        ROW_BASE_COST
    )
    return batch_index, qoff, active, visible, tiles, cost


@tla.kernel
def qli_v2_metadata_li_ld(
    cu_seqlens_q: tla.Tensor,  # i32 [B+1] or placeholder
    cu_seqlens_k: tla.Tensor,  # i32 [B+1] or placeholder
    seqused_q: tla.Tensor,  # i32 [B] or placeholder
    seqused_k: tla.Tensor,  # i32 [B] or placeholder
    cmp_residual_k: tla.Tensor,  # i32 [B] or placeholder
    metadata: tla.Tensor,  # i32 [1024]
    scratch: tla.Tensor,  # i64 [B+1+6]
    batch_size: tla.Constexpr[int],
    total_q: tla.Constexpr[int],
    capacity: tla.Constexpr[int],
    num_heads: tla.Constexpr[int],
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
) -> None:
    """Build LI/LD records entirely from dynamic GM values."""
    # Worker state is deliberately a fixed UB tensor, never a Python list.
    # Slots 0..3 per worker hold group/tile ranges.  FD descriptors live in a
    # separate trailing area so they cannot alias worker slots.
    state_entries = workers * (METADATA_FIELDS + 4)
    state_ptr = tla.allocate(state_entries, tla.Int64, tla.AddressSpace.ub, 256)
    state = tla.make_tensor(
        state_ptr,
        tla.make_layout(tla.make_shape(state_entries), tla.make_stride(1)),
    )
    fd_offset = tla.Int64(workers * METADATA_FIELDS)

    with tla.vector():
        i = 0
        while i < METADATA_ELEMENTS:
            metadata[i] = 0
            i = i + 1
        s = 0
        while s < batch_size + 1 + _SCRATCH_RESERVED:
            scratch[s] = tla.Int64(0)
            s = s + 1
        w = 0
        while w < state_entries:
            state[w] = tla.Int64(0)
            w = w + 1

        # TLA scalar SSA requires every name that is reassigned by a dynamic
        # loop/if to exist before that region.  Predeclare the planner scalars
        # once; this is a frontend requirement, not extra scheduling state.
        zero_wide = tla.Int64(0)
        one_wide = tla.Int64(1)
        two_wide = tla.Int64(2)
        three_wide = tla.Int64(3)
        four_wide = tla.Int64(4)
        five_wide = tla.Int64(5)
        six_wide = tla.Int64(6)
        seven_wide = tla.Int64(7)
        eight_wide = tla.Int64(8)
        workers_wide = tla.Int64(workers)
        ratio_wide = tla.Int64(cmp_ratio)
        valid = tla.Int64(1)
        b = tla.Int64(0)
        rb = tla.Int64(0)
        rem = tla.Int64(0)
        groups = tla.Int64(0)
        all_groups_scheduled = tla.Int64(0)
        count = tla.Int64(0)
        physical = tla.Int64(0)
        used = tla.Int64(0)
        total_cost = tla.Int64(0)
        max_row_cost = tla.Int64(0)
        g = tla.Int64(0)
        at = tla.Int64(0)
        remaining = tla.Int64(0)
        used_cores = tla.Int64(0)
        c = tla.Int64(0)
        limit = tla.Int64(0)
        blocks = tla.Int64(0)
        batch_stop = tla.Int64(0)
        batch_idx = tla.Int64(0)
        group = tla.Int64(0)
        end = tla.Int64(0)
        batch_cost = tla.Int64(0)
        batch_blocks = tla.Int64(0)
        batch_last = tla.Int64(0)
        same_batch = tla.Int64(0)
        start = tla.Int64(0)
        row_stop = tla.Int64(0)
        row_cost = tla.Int64(0)
        room = tla.Int64(0)
        take = tla.Int64(0)
        n = tla.Int64(0)
        weight = tla.Int64(0)
        split_groups = tla.Int64(0)
        upper = tla.Int64(0)
        lower = tla.Int64(0)
        candidate = tla.Int64(0)
        left = tla.Int64(0)
        stop = tla.Int64(0)
        fd_num = tla.Int64(0)
        workspace = tla.Int64(0)
        total_fd_load = tla.Int64(0)
        first = tla.Int64(0)
        parts = tla.Int64(0)
        extend = tla.Int64(0)
        fd_base = tla.Int64(0)
        active = tla.Int64(0)
        owner = tla.Int64(0)
        cursor = tla.Int64(0)
        f = tla.Int64(0)
        found = tla.Int64(0)
        fg = tla.Int64(0)
        previous = tla.Int64(0)
        vectors = tla.Int64(0)
        average = tla.Int64(0)
        spare = tla.Int64(0)
        vector = tla.Int64(0)
        v = tla.Int64(0)
        dst = tla.Int64(0)
        rows = tla.Int64(0)
        row_chunk = tla.Int64(0)
        max_count = tla.Int64(0)
        out_rows = tla.Int64(0)
        sb = tla.Int64(0)
        sm = tla.Int64(0)
        eb = tla.Int64(0)
        em = tla.Int64(0)
        fb = tla.Int64(0)
        qoff = tla.Int64(0)
        start_group = tla.Int64(0)
        end_group = tla.Int64(0)

        # Validate Q and K with statically specialized helpers.  Keeping the
        # constexpr branches outside dynamic loops avoids TLA SSA origin issues.
        valid = one_wide
        if tla.const_expr(has_cuq):
            if tla.const_expr(has_squ):
                valid = _qli_check_cu_used(cu_seqlens_q, seqused_q, batch_size)
            else:
                valid = _qli_check_cu(cu_seqlens_q, batch_size)
        else:
            if tla.const_expr(has_squ):
                valid = _qli_check_nonnegative(seqused_q, batch_size)
        if tla.const_expr(has_cuk):
            if tla.const_expr(has_sku):
                if valid != zero_wide:
                    valid = _qli_check_cu_used(cu_seqlens_k, seqused_k, batch_size)
            else:
                if valid != zero_wide:
                    valid = _qli_check_cu(cu_seqlens_k, batch_size)
        else:
            if tla.const_expr(has_sku):
                if valid != zero_wide:
                    valid = _qli_check_nonnegative(seqused_k, batch_size)
        if tla.const_expr(has_residual):
            rb = tla.Int64(0)
            while rb < tla.Int64(batch_size):
                rem = cmp_residual_k[rb].to(tla.Int64)
                if rem < zero_wide or rem >= ratio_wide:
                    valid = tla.Int64(0)
                rb = rb + one_wide

        if valid != zero_wide:
            # Group-prefix scratch[0..B].  The final six words stay reserved.
            groups = tla.Int64(0)
            all_groups_scheduled = one_wide
            b = tla.Int64(0)
            while b < tla.Int64(batch_size):
                physical = tla.Int64(total_q)
                used = physical
                if tla.const_expr(has_cuq):
                    physical = cu_seqlens_q[b + one_wide].to(tla.Int64) - cu_seqlens_q[b].to(tla.Int64)
                    used = physical
                if tla.const_expr(has_squ):
                    used = seqused_q[b].to(tla.Int64)
                count = (used + tla.Int64(query_rows) - one_wide) // tla.Int64(query_rows)
                if count * tla.Int64(query_rows) < physical:
                    all_groups_scheduled = tla.Int64(0)
                groups = groups + count
                scratch[b + one_wide] = groups
                b = b + one_wide

            total_cost = tla.Int64(0)
            max_row_cost = tla.Int64(0)
            g = tla.Int64(0)
            while g < groups:
                _, _, _, _, n, weight = _qli_group_info(
                    cu_seqlens_q,
                    cu_seqlens_k,
                    seqused_q,
                    seqused_k,
                    cmp_residual_k,
                    scratch,
                    g,
                    batch_size,
                    total_q,
                    capacity,
                    num_heads,
                    query_rows,
                    s2_tile,
                    mask_mode,
                    cmp_ratio,
                    has_cuq,
                    has_cuk,
                    has_squ,
                    has_sku,
                    has_residual,
                )
                row_cost = n * weight
                if n == zero_wide:
                    all_groups_scheduled = tla.Int64(0)
                total_cost = total_cost + row_cost
                if row_cost > max_row_cost:
                    max_row_cost = row_cost
                g = g + one_wide

            # AssignByBatch -> AssignByRow -> AssignByBlock.
            g = tla.Int64(0)
            at = tla.Int64(0)
            remaining = total_cost
            used_cores = tla.Int64(0)
            c = tla.Int64(0)
            while c < workers_wide and g < groups and remaining > zero_wide:
                state[c * eight_wide + tla.Int64(0)] = g
                state[c * eight_wide + two_wide] = at
                limit = remaining // (workers_wide - c)
                used = tla.Int64(0)
                blocks = tla.Int64(0)

                # Complete batches.  Stop flag replaces the reference break.
                batch_stop = tla.Int64(0)
                while g < groups and batch_stop == zero_wide:
                    batch_idx, _, _, _, _, _ = _qli_group_info(
                        cu_seqlens_q,
                        cu_seqlens_k,
                        seqused_q,
                        seqused_k,
                        cmp_residual_k,
                        scratch,
                        g,
                        batch_size,
                        total_q,
                        capacity,
                        num_heads,
                        query_rows,
                        s2_tile,
                        mask_mode,
                        cmp_ratio,
                        has_cuq,
                        has_cuk,
                        has_squ,
                        has_sku,
                        has_residual,
                    )
                    end = g
                    batch_cost = tla.Int64(0)
                    batch_blocks = tla.Int64(0)
                    batch_last = tla.Int64(0)
                    same_batch = one_wide
                    while end < groups and same_batch != zero_wide:
                        end_batch, _, _, _, n, weight = _qli_group_info(
                            cu_seqlens_q,
                            cu_seqlens_k,
                            seqused_q,
                            seqused_k,
                            cmp_residual_k,
                            scratch,
                            end,
                            batch_size,
                            total_q,
                            capacity,
                            num_heads,
                            query_rows,
                            s2_tile,
                            mask_mode,
                            cmp_ratio,
                            has_cuq,
                            has_cuk,
                            has_squ,
                            has_sku,
                            has_residual,
                        )
                        if end_batch != batch_idx:
                            same_batch = tla.Int64(0)
                        else:
                            start = tla.Int64(0)
                            if end == g:
                                start = at
                            if n > start:
                                batch_cost = batch_cost + (n - start) * weight
                                batch_blocks = batch_blocks + n - start
                                batch_last = weight
                            end = end + one_wide
                    if batch_cost != zero_wide and used + batch_cost > limit + batch_last // two_wide:
                        batch_stop = one_wide
                    else:
                        used = used + batch_cost
                        blocks = blocks + batch_blocks
                        g = end
                        at = tla.Int64(0)

                # Complete M rows.
                row_stop = tla.Int64(0)
                while g < groups and row_stop == zero_wide:
                    _, _, _, _, n, weight = _qli_group_info(
                        cu_seqlens_q,
                        cu_seqlens_k,
                        seqused_q,
                        seqused_k,
                        cmp_residual_k,
                        scratch,
                        g,
                        batch_size,
                        total_q,
                        capacity,
                        num_heads,
                        query_rows,
                        s2_tile,
                        mask_mode,
                        cmp_ratio,
                        has_cuq,
                        has_cuk,
                        has_squ,
                        has_sku,
                        has_residual,
                    )
                    row_cost = tla.Int64(0)
                    if n > at:
                        row_cost = (n - at) * weight
                    if used + row_cost > limit + weight // two_wide:
                        row_stop = one_wide
                    else:
                        used = used + row_cost
                        blocks = blocks + n - at
                        g = g + one_wide
                        at = tla.Int64(0)

                # S2 tiles from a partial M row (LD is always enabled here).
                if g < groups:
                    _, _, _, _, n, weight = _qli_group_info(
                        cu_seqlens_q,
                        cu_seqlens_k,
                        seqused_q,
                        seqused_k,
                        cmp_residual_k,
                        scratch,
                        g,
                        batch_size,
                        total_q,
                        capacity,
                        num_heads,
                        query_rows,
                        s2_tile,
                        mask_mode,
                        cmp_ratio,
                        has_cuq,
                        has_cuk,
                        has_squ,
                        has_sku,
                        has_residual,
                    )
                    room = (limit + weight // two_wide - used) // weight
                    if room < zero_wide:
                        room = tla.Int64(0)
                    take = n - at
                    if take > room:
                        take = room
                    used = used + take * weight
                    blocks = blocks + take
                    at = at + take
                    if blocks == zero_wide and at < n:
                        used = used + weight
                        at = at + one_wide
                    if at >= n:
                        g = g + one_wide
                        at = tla.Int64(0)

                remaining = remaining - used
                if remaining <= zero_wide:
                    g = groups
                    at = tla.Int64(0)
                state[c * eight_wide + one_wide] = g
                state[c * eight_wide + three_wide] = at
                used_cores = c + one_wide
                c = c + one_wide

            split_groups = tla.Int64(0)
            c = tla.Int64(0)
            while c < used_cores:
                if state[c * eight_wide + two_wide] != zero_wide or state[c * eight_wide + three_wide] != zero_wide:
                    split_groups = one_wide
                c = c + one_wide

            # Cost-aware LD contiguous repartition (binary-search feasibility).
            if split_groups != zero_wide:
                upper = total_cost
                lower = (total_cost + workers_wide - one_wide) // workers_wide
                if lower < one_wide:
                    lower = one_wide
                g = tla.Int64(0)
                while g < groups:
                    _, _, _, _, n, weight = _qli_group_info(
                        cu_seqlens_q,
                        cu_seqlens_k,
                        seqused_q,
                        seqused_k,
                        cmp_residual_k,
                        scratch,
                        g,
                        batch_size,
                        total_q,
                        capacity,
                        num_heads,
                        query_rows,
                        s2_tile,
                        mask_mode,
                        cmp_ratio,
                        has_cuq,
                        has_cuk,
                        has_squ,
                        has_sku,
                        has_residual,
                    )
                    if n > zero_wide:
                        upper = upper + tla.Int64(LD_FIXED_COST) * weight
                        candidate = tla.Int64(LD_FIXED_COST + 1) * weight
                        if lower < candidate:
                            lower = candidate
                    g = g + one_wide

                while lower < upper:
                    limit = (lower + upper) // two_wide
                    g = tla.Int64(0)
                    at = tla.Int64(0)
                    c = tla.Int64(0)
                    while c < workers_wide and g < groups:
                        left = limit
                        stop = tla.Int64(0)
                        while g < groups and stop == zero_wide:
                            _, _, _, _, n, weight = _qli_group_info(
                                cu_seqlens_q,
                                cu_seqlens_k,
                                seqused_q,
                                seqused_k,
                                cmp_residual_k,
                                scratch,
                                g,
                                batch_size,
                                total_q,
                                capacity,
                                num_heads,
                                query_rows,
                                s2_tile,
                                mask_mode,
                                cmp_ratio,
                                has_cuq,
                                has_cuk,
                                has_squ,
                                has_sku,
                                has_residual,
                            )
                            if n <= at:
                                g = g + one_wide
                                at = tla.Int64(0)
                            else:
                                room = left // weight - tla.Int64(LD_FIXED_COST)
                                if room < zero_wide:
                                    room = tla.Int64(0)
                                take = n - at
                                if take > room:
                                    take = room
                                if take == zero_wide:
                                    stop = one_wide
                                else:
                                    left = left - (take + tla.Int64(LD_FIXED_COST)) * weight
                                    at = at + take
                                    if at == n:
                                        g = g + one_wide
                                        at = tla.Int64(0)
                        c = c + one_wide
                    if g >= groups:
                        upper = limit
                    else:
                        lower = limit + one_wide

                # Greedy partition at the minimal feasible cost.
                g = tla.Int64(0)
                at = tla.Int64(0)
                used_cores = tla.Int64(0)
                c = tla.Int64(0)
                while c < workers_wide and g < groups:
                    state[c * eight_wide + tla.Int64(0)] = g
                    state[c * eight_wide + two_wide] = at
                    left = upper
                    stop = tla.Int64(0)
                    while g < groups and stop == zero_wide:
                        _, _, _, _, n, weight = _qli_group_info(
                            cu_seqlens_q,
                            cu_seqlens_k,
                            seqused_q,
                            seqused_k,
                            cmp_residual_k,
                            scratch,
                            g,
                            batch_size,
                            total_q,
                            capacity,
                            num_heads,
                            query_rows,
                            s2_tile,
                            mask_mode,
                            cmp_ratio,
                            has_cuq,
                            has_cuk,
                            has_squ,
                            has_sku,
                            has_residual,
                        )
                        if n <= at:
                            g = g + one_wide
                            at = tla.Int64(0)
                        else:
                            room = left // weight - tla.Int64(LD_FIXED_COST)
                            if room < zero_wide:
                                room = tla.Int64(0)
                            take = n - at
                            if take > room:
                                take = room
                            if take == zero_wide:
                                stop = one_wide
                            else:
                                left = left - (take + tla.Int64(LD_FIXED_COST)) * weight
                                at = at + take
                                if at == n:
                                    g = g + one_wide
                                    at = tla.Int64(0)
                    state[c * eight_wide + one_wide] = g
                    state[c * eight_wide + three_wide] = at
                    used_cores = c + one_wide
                    c = c + one_wide

            if used_cores == zero_wide:
                used_cores = one_wide
                state[0] = tla.Int64(0)
                state[one_wide] = groups

            # LI records.
            c = tla.Int64(0)
            while c < used_cores:
                base = c * tla.Int64(METADATA_FIELDS)
                metadata[base] = 1
                start_group = state[c * eight_wide]
                end_group = state[c * eight_wide + one_wide]
                if start_group < groups:
                    sb, sm, _, _, _, _ = _qli_group_info(
                        cu_seqlens_q,
                        cu_seqlens_k,
                        seqused_q,
                        seqused_k,
                        cmp_residual_k,
                        scratch,
                        start_group,
                        batch_size,
                        total_q,
                        capacity,
                        num_heads,
                        query_rows,
                        s2_tile,
                        mask_mode,
                        cmp_ratio,
                        has_cuq,
                        has_cuk,
                        has_squ,
                        has_sku,
                        has_residual,
                    )
                    metadata[base + one_wide] = sb.to(tla.Int32)
                    metadata[base + two_wide] = (sm // tla.Int64(query_rows)).to(tla.Int32)
                    metadata[base + three_wide] = state[c * eight_wide + two_wide].to(tla.Int32)
                if end_group < groups:
                    eb, em, _, _, _, _ = _qli_group_info(
                        cu_seqlens_q,
                        cu_seqlens_k,
                        seqused_q,
                        seqused_k,
                        cmp_residual_k,
                        scratch,
                        end_group,
                        batch_size,
                        total_q,
                        capacity,
                        num_heads,
                        query_rows,
                        s2_tile,
                        mask_mode,
                        cmp_ratio,
                        has_cuq,
                        has_cuk,
                        has_squ,
                        has_sku,
                        has_residual,
                    )
                    metadata[base + four_wide] = eb.to(tla.Int32)
                    metadata[base + five_wide] = (em // tla.Int64(query_rows)).to(tla.Int32)
                    metadata[base + six_wide] = state[c * eight_wide + three_wide].to(tla.Int32)
                else:
                    metadata[base + four_wide] = batch_size
                c = c + one_wide

            # Compact FD descriptors in owner order.
            fd_num = tla.Int64(0)
            workspace = tla.Int64(0)
            total_fd_load = tla.Int64(0)
            c = tla.Int64(0)
            while c < used_cores - one_wide:
                if state[c * eight_wide + three_wide] > zero_wide:
                    group = state[c * eight_wide + one_wide]
                    first = c
                    end = c + one_wide
                    extend = one_wide
                    while end < used_cores - one_wide and extend != zero_wide:
                        if (
                            state[end * eight_wide + one_wide] == group
                            and state[end * eight_wide + three_wide] > zero_wide
                        ):
                            end = end + one_wide
                        else:
                            extend = tla.Int64(0)
                    parts = end - first + one_wide
                    _, _, active, _, _, _ = _qli_group_info(
                        cu_seqlens_q,
                        cu_seqlens_k,
                        seqused_q,
                        seqused_k,
                        cmp_residual_k,
                        scratch,
                        group,
                        batch_size,
                        total_q,
                        capacity,
                        num_heads,
                        query_rows,
                        s2_tile,
                        mask_mode,
                        cmp_ratio,
                        has_cuq,
                        has_cuk,
                        has_squ,
                        has_sku,
                        has_residual,
                    )
                    fd_base = fd_offset + fd_num * four_wide
                    state[fd_base] = group
                    state[fd_base + one_wide] = parts
                    state[fd_base + two_wide] = workspace
                    state[fd_base + three_wide] = active
                    total_fd_load = total_fd_load + parts * active
                    workspace = workspace + parts
                    fd_num = fd_num + one_wide
                    c = end
                else:
                    c = c + one_wide

            # LI first_ld_slot running cursor, including unsplit owners.
            owner = tla.Int64(0)
            while owner < used_cores:
                cursor = workspace
                f = tla.Int64(0)
                found = tla.Int64(0)
                while f < fd_num and found == zero_wide:
                    fg = state[fd_offset + f * four_wide]
                    if state[owner * eight_wide] <= fg:
                        cursor = state[fd_offset + f * four_wide + two_wide]
                        if state[owner * eight_wide] == fg:
                            previous = tla.Int64(0)
                            while previous < owner:
                                if (
                                    state[previous * eight_wide + one_wide] == fg
                                    and state[previous * eight_wide + three_wide] > zero_wide
                                ):
                                    cursor = cursor + one_wide
                                previous = previous + one_wide
                        found = one_wide
                    else:
                        f = f + one_wide
                metadata[owner * tla.Int64(METADATA_FIELDS) + seven_wide] = cursor.to(tla.Int32)
                owner = owner + one_wide

            # SplitFD: balance parts*rows over 2*workers vectors.
            vectors = tla.Int64(workers * 2)
            average = (total_fd_load + vectors - one_wide) // vectors
            spare = vectors - fd_num
            vector = tla.Int64(0)
            f = tla.Int64(0)
            while f < fd_num:
                count = one_wide
                rows = state[fd_offset + f * four_wide + three_wide]
                row_chunk = rows
                if spare > zero_wide:
                    count = state[fd_offset + f * four_wide + one_wide] * rows // average
                    if count < one_wide:
                        count = one_wide
                    row_chunk = (rows + count - one_wide) // count
                    count = (rows + row_chunk - one_wide) // row_chunk
                    max_count = spare + one_wide
                    if count > max_count:
                        count = max_count
                group = state[fd_offset + f * four_wide]
                _, qoff, _, _, _, _ = _qli_group_info(
                    cu_seqlens_q,
                    cu_seqlens_k,
                    seqused_q,
                    seqused_k,
                    cmp_residual_k,
                    scratch,
                    group,
                    batch_size,
                    total_q,
                    capacity,
                    num_heads,
                    query_rows,
                    s2_tile,
                    mask_mode,
                    cmp_ratio,
                    has_cuq,
                    has_cuk,
                    has_squ,
                    has_sku,
                    has_residual,
                )
                v = tla.Int64(0)
                while v < count:
                    dst = tla.Int64(LD_RECORD_START * METADATA_FIELDS) + vector * tla.Int64(METADATA_FIELDS)
                    metadata[dst] = 1
                    fb, _, _, _, _, _ = _qli_group_info(
                        cu_seqlens_q,
                        cu_seqlens_k,
                        seqused_q,
                        seqused_k,
                        cmp_residual_k,
                        scratch,
                        group,
                        batch_size,
                        total_q,
                        capacity,
                        num_heads,
                        query_rows,
                        s2_tile,
                        mask_mode,
                        cmp_ratio,
                        has_cuq,
                        has_cuk,
                        has_squ,
                        has_sku,
                        has_residual,
                    )
                    metadata[dst + one_wide] = fb.to(tla.Int32)
                    metadata[dst + two_wide] = (qoff // tla.Int64(query_rows)).to(tla.Int32)
                    metadata[dst + three_wide] = state[fd_offset + f * four_wide + two_wide].to(tla.Int32)
                    metadata[dst + four_wide] = state[fd_offset + f * four_wide + one_wide].to(tla.Int32)
                    metadata[dst + five_wide] = (v * row_chunk).to(tla.Int32)
                    out_rows = row_chunk
                    if v + one_wide == count:
                        out_rows = rows - v * row_chunk
                    metadata[dst + six_wide] = out_rows.to(tla.Int32)
                    vector = vector + one_wide
                    v = v + one_wide
                spare = spare - (count - one_wide)
                f = f + one_wide

            metadata[METADATA_ELEMENTS - 2] = all_groups_scheduled.to(tla.Int32)
        tla.pipe_barrier(tla.pipes.ALL)


@dataclass(frozen=True)
class QliV2LiLdMetadata:
    """Static device buffers and dimensions for the LI/LD scheduler."""

    output: torch.Tensor
    scratch: torch.Tensor
    batch_size: int
    total_q: int
    capacity: int
    num_heads: int
    workers: int
    query_rows: int
    s2_tile: int

    @property
    def metadata(self) -> torch.Tensor:
        return self.output

    @property
    def batch(self) -> int:
        return self.batch_size

    @property
    def device(self) -> torch.device:
        return self.output.device

    def prepare(self, **kwargs) -> QliV2LiLdMetadata:
        return prepare_qli_v2_metadata_li_ld(self, **kwargs)


def alloc_qli_v2_metadata_li_ld(
    batch_size: int,
    total_q: int,
    capacity: int,
    *,
    workers: int = 28,
    num_heads: int = 32,
    query_rows: int = QUERY_ROWS,
    s2_tile: int = S2_TILE_TOKENS,
    device=None,
) -> QliV2LiLdMetadata:
    """Allocate fixed ABI buffers; no sequence value is inspected."""
    batch_size = int(batch_size)
    total_q = int(total_q)
    capacity = int(capacity)
    workers = int(workers)
    num_heads = int(num_heads)
    query_rows = int(query_rows)
    s2_tile = int(s2_tile)
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if total_q < 0 or capacity < 0:
        raise ValueError("total_q and capacity must be nonnegative")
    if not 1 <= workers <= LI_RECORD_COUNT:
        raise ValueError(f"workers must be in [1,{LI_RECORD_COUNT}]")
    if not 1 <= num_heads <= 64:
        raise ValueError("num_heads must be in [1,64]")
    if query_rows != QUERY_ROWS:
        raise ValueError(f"this strict scheduler requires query_rows={QUERY_ROWS}")
    if s2_tile != S2_TILE_TOKENS:
        raise ValueError(f"this strict scheduler requires s2_tile={S2_TILE_TOKENS}")
    if device is None:
        raise ValueError("device is required")
    return QliV2LiLdMetadata(
        output=torch.empty((METADATA_ELEMENTS,), dtype=torch.int32, device=device),
        scratch=torch.empty((batch_size + 1 + _SCRATCH_RESERVED,), dtype=torch.int64, device=device),
        batch_size=batch_size,
        total_q=total_q,
        capacity=capacity,
        num_heads=num_heads,
        workers=workers,
        query_rows=query_rows,
        s2_tile=s2_tile,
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
        raise ValueError(f"{name} must be on metadata device {device}")
    if not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous")
    return True


def _view(tensor: torch.Tensor):
    return tla.from_dlpack(tensor, layout_tag=tla.arch.RowMajor)


def prepare_qli_v2_metadata_li_ld(
    metadata: QliV2LiLdMetadata,
    *,
    cu_seqlens_q: torch.Tensor | None = None,
    cu_seqlens_k: torch.Tensor | None = None,
    seqused_q: torch.Tensor | None = None,
    seqused_k: torch.Tensor | None = None,
    cmp_residual_k: torch.Tensor | None = None,
    mask_mode: int = 0,
    cmp_ratio: int = 1,
    layout_k: str = "PA_BBND",
    stream=None,
    plan_cache: dict | None = None,
) -> QliV2LiLdMetadata:
    """Enqueue one device scheduler launch and return the same metadata object.

    Every sequence pointer/value is consumed on-device.  Reuse is safe after
    modifying seqused tensors in place; pointers may also be rebound provided
    their static shapes match the allocation plan.
    """
    if not isinstance(metadata, QliV2LiLdMetadata):
        raise TypeError("metadata must come from alloc_qli_v2_metadata_li_ld")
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

    batch = metadata.batch_size
    device = metadata.device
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

    dummy = metadata.scratch
    tensors = (
        cu_seqlens_q if has_cuq else dummy,
        cu_seqlens_k if has_cuk else dummy,
        seqused_q if has_squ else dummy,
        seqused_k if has_sku else dummy,
        cmp_residual_k if has_residual else dummy,
        metadata.output,
        metadata.scratch,
    )
    views = tuple(_view(tensor) for tensor in tensors)
    constexpr = (
        batch,
        metadata.total_q,
        metadata.capacity,
        metadata.num_heads,
        metadata.workers,
        metadata.query_rows,
        metadata.s2_tile,
        mask_mode,
        cmp_ratio,
        has_cuq,
        has_cuk,
        has_squ,
        has_sku,
        has_residual,
    )
    key = constexpr + (str(device),)
    cache = _PLAN_CACHE if plan_cache is None else plan_cache
    plan = cache.get(key)
    if plan is None:
        plan = tla.compile(
            qli_v2_metadata_li_ld,
            *views,
            *constexpr,
            options=_COMPILE_OPTIONS,
        )
        cache[key] = plan
    launch_kwargs = {"block_num": 1}
    if stream is not None:
        launch_kwargs["stream"] = stream
    plan(*views, **launch_kwargs)
    return metadata


def build_qli_v2_metadata_li_ld(
    batch_size: int,
    total_q: int,
    capacity: int,
    *,
    cu_seqlens_q: torch.Tensor | None = None,
    cu_seqlens_k: torch.Tensor | None = None,
    seqused_q: torch.Tensor | None = None,
    seqused_k: torch.Tensor | None = None,
    cmp_residual_k: torch.Tensor | None = None,
    workers: int = 28,
    num_heads: int = 32,
    query_rows: int = QUERY_ROWS,
    s2_tile: int = S2_TILE_TOKENS,
    mask_mode: int = 0,
    cmp_ratio: int = 1,
    layout_k: str = "PA_BBND",
    device=None,
    stream=None,
    plan_cache: dict | None = None,
) -> QliV2LiLdMetadata:
    """Allocate and immediately prepare the device scheduler."""
    if device is None:
        for tensor in (
            cu_seqlens_q,
            cu_seqlens_k,
            seqused_q,
            seqused_k,
            cmp_residual_k,
        ):
            if tensor is not None:
                device = tensor.device
                break
    if device is None:
        raise ValueError("device is required when no sequence tensor is supplied")
    metadata = alloc_qli_v2_metadata_li_ld(
        batch_size,
        total_q,
        capacity,
        workers=workers,
        num_heads=num_heads,
        query_rows=query_rows,
        s2_tile=s2_tile,
        device=device,
    )
    return prepare_qli_v2_metadata_li_ld(
        metadata,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        seqused_q=seqused_q,
        seqused_k=seqused_k,
        cmp_residual_k=cmp_residual_k,
        mask_mode=mask_mode,
        cmp_ratio=cmp_ratio,
        layout_k=layout_k,
        stream=stream,
        plan_cache=plan_cache,
    )


quant_lightning_indexer_v2_metadata_li_ld = build_qli_v2_metadata_li_ld


def clear_qli_v2_metadata_li_ld_cache() -> None:
    _PLAN_CACHE.clear()


__all__ = [
    "METADATA_ELEMENTS",
    "METADATA_FIELDS",
    "LI_RECORD_START",
    "LI_RECORD_COUNT",
    "LD_RECORD_START",
    "S2_TILE_TOKENS",
    "QUERY_ROWS",
    "QliV2LiLdMetadata",
    "qli_v2_metadata_li_ld",
    "alloc_qli_v2_metadata_li_ld",
    "prepare_qli_v2_metadata_li_ld",
    "build_qli_v2_metadata_li_ld",
    "quant_lightning_indexer_v2_metadata_li_ld",
    "clear_qli_v2_metadata_li_ld_cache",
]
