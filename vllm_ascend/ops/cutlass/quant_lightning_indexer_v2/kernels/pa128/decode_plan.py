# SPDX-License-Identifier: Apache-2.0
"""Build causal lengths and a ragged page schedule for PA128 graph decode."""

from __future__ import annotations

import catlass.tla as tla

# One SIMT thread per query tile. The variable-size GM copies use only
# the active prefix of these static UB buffers.
MAX_TILES = 256
MAX_TASKS = 384
MAX_TILE_ROWS = 6
TASK_FIELDS = 3
# [live row count, shortest and longest visible spans, live IDs..., padding IDs...]
ROW_HEADER = 3


@tla.kernel
def qli_decode_plan(
    key_lengths: tla.Tensor,
    visible: tla.Tensor,
    tasks: tla.Tensor,
    row_map: tla.Tensor,
    page_size: tla.Constexpr[int],
):
    batch = key_lengths.origin_shape[0]
    tiles = visible.origin_shape[0]
    tile_rows = visible.origin_shape[1]
    slots = tasks.origin_shape[0]
    tiles_per_request = tiles // batch
    lengths_layout = tla.make_layout(tla.make_shape(batch), tla.make_stride(1))
    rows_layout = tla.make_layout(tla.make_shape(tiles * tile_rows), tla.make_stride(1))
    tasks_layout = tla.make_layout(tla.make_shape(slots * TASK_FIELDS), tla.make_stride(1))
    tile_buffer = tla.make_layout(tla.make_shape(MAX_TILES), tla.make_stride(1))
    lengths = tla.make_tensor(tla.allocate(MAX_TILES, tla.Int32, tla.AddressSpace.ub, 256), tile_buffer)
    pages = tla.make_tensor(tla.allocate(MAX_TILES, tla.Int32, tla.AddressSpace.ub, 256), tile_buffer)
    rows = tla.make_tensor(
        tla.allocate(MAX_TILES * MAX_TILE_ROWS, tla.Int32, tla.AddressSpace.ub, 256),
        tla.make_layout(tla.make_shape(MAX_TILES * MAX_TILE_ROWS), tla.make_stride(1)),
    )
    map_size = ROW_HEADER + MAX_TILES * MAX_TILE_ROWS
    row_ids = tla.make_tensor(
        tla.allocate(map_size, tla.Int32, tla.AddressSpace.ub, 256),
        tla.make_layout(tla.make_shape(map_size), tla.make_stride(1)),
    )
    map_layout = tla.make_layout(tla.make_shape(ROW_HEADER + tiles * tile_rows), tla.make_stride(1))
    plan = tla.make_tensor(
        tla.allocate(MAX_TASKS * TASK_FIELDS, tla.Int32, tla.AddressSpace.ub, 256),
        tla.make_layout(tla.make_shape(MAX_TASKS * TASK_FIELDS), tla.make_stride(1)),
    )
    with tla.vector():
        tla.copy(tla.make_tensor(lengths.ptr, lengths_layout), tla.make_tensor(key_lengths.ptr, lengths_layout))
        tla.pipe_barrier(tla.pipes.ALL)
        with tla.vec.func(mode="simt", thread_block_dim=MAX_TILES):
            idx, _, _ = tla.arch.thread_idx()
            if idx < tiles:
                # The last row sees all pages needed by this tile. Counting
                # backwards keeps the causal boundary for odd, padded queries.
                request = idx // tiles_per_request
                remaining = (request + 1) * tiles_per_request - idx - 1
                last = lengths[request] - remaining * tile_rows
                if last < 0:
                    last = tla.Int32(0)
                pages[idx] = (last + page_size - 1) // page_size
                for r in tla.range(0, tile_rows, 1):
                    length = last - tile_rows + 1 + r
                    if length < 0:
                        length = tla.Int32(0)
                    rows[idx * tile_rows + r] = length
        tla.pipe_barrier(tla.pipes.ALL)
        with tla.vec.func(mode="simt", thread_block_dim=MAX_TILES):
            tid, _, _ = tla.arch.thread_idx()
            if tid < tiles:
                minimum = tla.Int32(2147483647)
                maximum = tla.Int32(0)
                total = tla.Int32(0)
                active = tla.Int32(0)
                prefix = tla.Int32(0)
                before = tla.Int32(0)
                for j in tla.range(0, tiles, 1):
                    count = pages[j]
                    if tid == j:
                        prefix = total
                        before = active
                    total = total + count
                    if count > 0:
                        active = active + 1
                        first = rows[j * tile_rows]
                        if first < minimum:
                            minimum = first
                        last_visible = rows[(j + 1) * tile_rows - 1]
                        if last_visible > maximum:
                            maximum = last_visible
                # Compact only the schedule. Keep the original score and output
                # addresses, including non-contiguous holes in a replay batch.
                if tid == 0:
                    row_ids[0] = active * tile_rows
                    row_ids[1] = minimum
                    row_ids[2] = maximum
                dest = before
                if pages[tid] == 0:
                    dest = active + tid - before
                for r in tla.range(0, tile_rows, 1):
                    row_ids[ROW_HEADER + dest * tile_rows + r] = tid * tile_rows + r
                # Each nonempty tile gets one slot. Distribute the rest by
                # cumulative pages so adjacent partitions share a boundary.
                size = pages[tid]
                if size > 0:
                    spare = slots - active
                    lo = before + prefix * spare // total
                    hi = before + 1 + (prefix + size) * spare // total
                    for task in tla.range(lo, hi, 1):
                        plan[task * TASK_FIELDS] = tid
                        plan[task * TASK_FIELDS + 1] = (task - lo) * size // (hi - lo)
                        plan[task * TASK_FIELDS + 2] = (task + 1 - lo) * size // (hi - lo)
                # A fully padded DP rank must overwrite every previous task.
                if total == 0:
                    for empty in tla.range(tid, slots, tiles):
                        plan[empty * TASK_FIELDS] = tla.Int32(-1)
                        plan[empty * TASK_FIELDS + 1] = tla.Int32(0)
                        plan[empty * TASK_FIELDS + 2] = tla.Int32(0)
        tla.pipe_barrier(tla.pipes.ALL)
        tla.copy(tla.make_tensor(row_map.ptr, map_layout), tla.make_tensor(row_ids.ptr, map_layout))
        tla.copy(tla.make_tensor(visible.ptr, rows_layout), tla.make_tensor(rows.ptr, rows_layout))
        tla.copy(tla.make_tensor(tasks.ptr, tasks_layout), tla.make_tensor(plan.ptr, tasks_layout))
        tla.pipe_barrier(tla.pipes.ALL)
