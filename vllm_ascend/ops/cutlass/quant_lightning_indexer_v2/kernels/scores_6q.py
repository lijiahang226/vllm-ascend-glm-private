"""6-query-row MXFP4 QLI V2 S1 score kernels on CATLASS TLA, Ascend 950.

This is a standalone experimental algorithm-port module.  It does not replace
or import the public 4Q dispatcher.  Two kernels are provided:

* ``qli_v2_scores_6q128``: six Q rows (M=192), K tile 128.  It reuses the proven
  4Q double-slot pipeline and splits AIV work at the fixed 3-row boundary.
* ``qli_v2_scores_6q256``: six Q rows, K tile 256, built from two 96x256 L0C
  micro-MMADs.  Fixpipe copies each 96-row half to its own AIV with
  ``NO_SPLIT_VEC_0/1`` and performs F32->BF16+ReLU, so the UB hand-off is one
  96x256 BF16 tile per AIV.

Both kernels consume raw TND/PA K, use the same int32[N,8] task metadata layout
as the public path, and honour an optional ``control[0]`` task count.

Both kernels additionally support strict LI worker scheduling
(``strict_tasks=True``).  The launch grid is then one block per LI worker and
``control`` is ``[task_count, begin, end] * worker_count``.  Task rows carry
``[q_start, q_rows, k_base, k_len, batch, worker, tile_begin, tile_end]`` where
``tile_begin``/``tile_end`` are absolute 256-token S2 tile indices (the LI
scheduler ABI) and ``worker`` is the owning ``tla.arch.block_idx()``.  A block
walks only its own contiguous device-side task range; no tile group is derived
from the launch geometry.  The 6Qx256 kernel consumes one local K tile per
scheduled S2 tile; the 6Qx128 kernel expands each S2 tile into its two 128-token
local K tiles.
"""

from __future__ import annotations

import catlass.tla as tla
import torch

from vllm_ascend.ops.cutlass.compiler import compile_with_cache_lock

MX_SCALE_GROUP_NUM = 32
# Strict LI task rows address 256-token S2 tiles (the
# ``quant_lightning_indexer_v2_metadata_li_ld`` ABI).  A kernel with a smaller
# local K tile covers several local tiles per scheduled tile.
STRICT_S2_TILE_TOKENS = 256


@tla.kernel
def qli_v2_scores_6q128(
    q: tla.Tensor,  # fp4 packed [T1*32, 128], underlying uint8 [T1,32,64]
    k: tla.Tensor,  # raw TND [T2,1,64] or PA [P,page,1,64]
    sq: tla.Tensor,  # e8m0 [T1*32,4] row-major MX scale
    sk: tla.Tensor,  # e8m0, same token prefix as K
    w: tla.Tensor,  # f32 [T1,32]
    task_metadata: tla.Tensor,  # i32 [N,8]: q_start,q_rows,k_base,k_len,batch,0...
    scores: tla.Tensor,  # bf16 [T1,max_k]
    block_table: tla.Tensor,  # i32 [B,max_pages], unused for TND
    control: tla.Tensor,  # i32 [1], optional valid-task count
    layout_k: tla.Constexpr[str],
    has_control: tla.Constexpr[bool],
    strict_tasks: tla.Constexpr[bool],
    worker_count: tla.Constexpr[int],
    page_size: tla.Constexpr[int],
    max_k: tla.Constexpr[int],
    query_heads: tla.Constexpr[int],
    head_dim: tla.Constexpr[int],
    tile_rows: tla.Constexpr[int],
) -> None:
    dtype_a = q.ptr.dtype
    dtype_b = k.ptr.dtype

    tile_m = tile_rows * query_heads  # 6 * 32 = 192
    metadata_tasks = task_metadata.origin_shape[0]
    tile_k = 128
    strict_scale = STRICT_S2_TILE_TOKENS // tile_k
    max_tiles = (max_k + tile_k - 1) // tile_k
    sk_cols = (head_dim // MX_SCALE_GROUP_NUM + 1) // 2 * 2

    # --- On-chip buffers ---------------------------------------------------
    # L1/L0 tiles are single buffered: one MMAD is in flight at a time and the
    # L0C->UB (FIX) copy is the only consumer of L0C. Cross-core double
    # buffering lives in UB (raw/score slots) where it buys cube/vector overlap.
    l1_q = tla.allocate(tile_m * head_dim, dtype_a, tla.AddressSpace.l1, 512)
    l1_k = tla.allocate(head_dim * tile_k, dtype_b, tla.AddressSpace.l1, 512)
    l1_sq = tla.allocate(tile_m * sk_cols, tla.Float8E8M0, tla.AddressSpace.l1, 512)
    l1_sk = tla.allocate(sk_cols * tile_k, tla.Float8E8M0, tla.AddressSpace.l1, 512)
    l0_q = tla.allocate(tile_m * head_dim, dtype_a, tla.AddressSpace.l0a, 1024)
    l0_k = tla.allocate(head_dim * tile_k, dtype_b, tla.AddressSpace.l0b, 1024)
    l0_c = tla.allocate(tile_m * tile_k, tla.Float32, tla.AddressSpace.l0c, 1024)
    raw_ub0 = tla.allocate(tile_m * tile_k, tla.Float32, tla.AddressSpace.ub, 256)
    raw_ub1 = tla.allocate(tile_m * tile_k, tla.Float32, tla.AddressSpace.ub, 256)
    raw_slots = (raw_ub0, raw_ub1)
    score_slots = (
        tla.allocate(
            (tile_m // 2) // query_heads * tile_k,
            tla.BFloat16,
            tla.AddressSpace.ub,
            256,
        ),
        tla.allocate(
            (tile_m // 2) // query_heads * tile_k,
            tla.BFloat16,
            tla.AddressSpace.ub,
            256,
        ),
    )
    w_ub = tla.allocate(tile_rows * query_heads, tla.Float32, tla.AddressSpace.ub, 256)

    # --- Intra-core buffer ownership (mutex) --------------------------------
    # One mutex per buffer, locked on each pipe that touches it: MTE2/MTE1 for
    # the GM->L1->L0 loads, CUBE/FIX for L0C, VECTOR/MTE3 for the score slots,
    # MTE2/VECTOR for the weight tile. Ids are explicit (0..31 is mandatory).
    mutex_l1q = tla.mutex(resource="qli_l1q", id=0)
    mutex_l1sq = tla.mutex(resource="qli_l1sq", id=1)
    mutex_l1k = tla.mutex(resource="qli_l1k", id=2)
    mutex_l1sk = tla.mutex(resource="qli_l1sk", id=3)
    mutex_l0q = tla.mutex(resource="qli_l0q", id=4)
    mutex_l0k = tla.mutex(resource="qli_l0k", id=5)
    mutex_l0c = tla.mutex(resource="qli_l0c", id=6)
    mutex_w = tla.mutex(resource="qli_w", id=7)
    score_mutexes = (
        tla.mutex(resource="qli_score0", id=8),
        tla.mutex(resource="qli_score1", id=9),
    )

    # --- Cross-core page hand-off (event, not lock) -------------------------
    # mutex cannot cross AIC/AIV, and it has no initially-held state, so the
    # page token stays a cross flag: AIC raises ``ready`` after the FIX copy,
    # each AIV lowers ``free`` after the last read of that slot.
    ready_flags = (
        tla.cross_flag("qli_ready_0", mode=4),
        tla.cross_flag("qli_ready_1", mode=4),
    )
    free_flags = (
        tla.cross_flag("qli_free_0", mode=4),
        tla.cross_flag("qli_free_1", mode=4),
    )
    # The grid is static (all metadata slots times K-tile groups).  Runtime
    # control and per-task lengths only remove work; AIC and AIV evaluate the
    # same predicates so their cross-core flags stay paired.
    active_tasks = metadata_tasks
    if tla.const_expr(has_control):
        active_tasks = control[0]
        if active_tasks < 0:
            active_tasks = 0
        if active_tasks > metadata_tasks:
            active_tasks = metadata_tasks
    if tla.const_expr(strict_tasks):
        # One block is one LI worker: the device control interval selects the
        # tasks, so there is no per-group tile split.  groups/per_group stay in
        # the shared body only to keep one tile-range expression for both paths.
        groups = 1
        per_group = max_tiles
        task_count = active_tasks
    else:
        groups = tla.arch.block_num() // metadata_tasks
        if groups < 1:
            groups = 1
        if groups > max_tiles:
            groups = max_tiles
        per_group = (max_tiles + groups - 1) // groups
        task_count = metadata_tasks * groups
    max_segments = 1
    if tla.const_expr(layout_k == "PA_BBND"):
        max_segments = (tile_k + page_size - 1) // page_size + 1

    # Unified task-loop bounds.  The flat schedule walks the launch grid with a
    # block_num stride; the strict schedule gives every block one contiguous
    # device-side task interval, and blocks at or past worker_count stay idle
    # without ever indexing control.
    with tla.cube():
        if tla.const_expr(strict_tasks):
            cube_begin = tla.Int32(0)
            cube_end = tla.Int32(0)
            cube_step = tla.Int32(1)
            if tla.arch.block_idx() < worker_count:
                cube_begin = control[1 + 2 * tla.arch.block_idx()]
                cube_end = control[2 + 2 * tla.arch.block_idx()]
            if cube_begin < 0:
                cube_begin = 0
            if cube_end > task_count:
                cube_end = task_count
            if cube_end < cube_begin:
                cube_end = cube_begin
            cube_loops = cube_end - cube_begin
        else:
            cube_begin = tla.arch.block_idx()
            cube_end = task_count
            cube_step = tla.arch.block_num()
            cube_loops = (cube_end - cube_begin + cube_step - 1) // cube_step
            if cube_loops < 0:
                cube_loops = 0
        for cube_loop in tla.range(0, cube_loops, 1):
            cube_task = cube_begin + cube_loop * cube_step
            cube_qt = cube_task // groups
            cube_pg = cube_task % groups
            q_start = task_metadata[cube_qt, 0]
            q_rows = task_metadata[cube_qt, 1]
            k_base = task_metadata[cube_qt, 2]
            k_len = task_metadata[cube_qt, 3]
            batch_index = task_metadata[cube_qt, 4]
            if cube_qt < active_tasks and q_rows > 0 and k_len > 0:
                if tla.const_expr(strict_tasks):
                    # Absolute 256-token S2 tile indices from the LI scheduler.
                    # This kernel's K tile is 128 tokens, so each scheduled
                    # tile covers strict_scale local tiles.  The visible-token
                    # bound (k_tiles) still applies: the last scheduled S2 tile
                    # often expands to one local tile past ceil(k_len/128).
                    k_tiles = (k_len + tile_k - 1) // tile_k
                    tile_begin = task_metadata[cube_qt, 6] * strict_scale
                    tile_end = task_metadata[cube_qt, 7] * strict_scale
                    if tile_begin < 0:
                        tile_begin = 0
                    if tile_end < tile_begin:
                        tile_end = tile_begin
                    if tile_end > k_tiles:
                        tile_end = k_tiles
                    if tile_begin > tile_end:
                        tile_begin = tile_end
                    if tile_end > max_tiles:
                        tile_end = max_tiles
                    if tile_begin > tile_end:
                        tile_begin = tile_end
                else:
                    k_tiles = (k_len + tile_k - 1) // tile_k
                    tile_begin = cube_pg * per_group
                    tile_end = tile_begin + per_group
                    if tile_end > k_tiles:
                        tile_end = k_tiles
                    if tile_end < tile_begin:
                        tile_end = tile_begin
                # get_tile uses element coordinates (unlike tile_view's tile
                # coordinates), so q_start need not be aligned to four rows.
                gm_q = tla.get_tile(
                    q,
                    tla.make_coord(q_start * query_heads, 0),
                    tla.make_shape(q_rows * query_heads, head_dim),
                )
                gm_sq = tla.get_tile(
                    sq,
                    tla.make_coord(q_start * query_heads, 0),
                    tla.make_shape(q_rows * query_heads, sk_cols),
                )
                l1_q_t = tla.make_tensor_like(l1_q, gm_q, tla.arch.zN)
                l1_sq_t = tla.make_tensor_like(l1_sq, gm_sq, tla.arch.zZMxScale)
                mutex_l1q.lock(pipe=tla.pipes.MTE2)
                tla.copy(l1_q_t, gm_q)
                mutex_l1q.unlock(pipe=tla.pipes.MTE2)
                mutex_l1sq.lock(pipe=tla.pipes.MTE2)
                tla.copy(l1_sq_t, gm_sq)
                mutex_l1sq.unlock(pipe=tla.pipes.MTE2)
                l0_q_t = tla.make_tensor_like(l0_q, l1_q_t, tla.arch.zN)
                # Q and its E8M0 scale move L1->L0A once per task.
                mutex_l1q.lock(pipe=tla.pipes.MTE1)
                mutex_l1sq.lock(pipe=tla.pipes.MTE1)
                mutex_l0q.lock(pipe=tla.pipes.MTE1)
                tla.copy(l0_q_t, l1_q_t, scale=l1_sq_t)
                mutex_l0q.unlock(pipe=tla.pipes.MTE1)
                mutex_l1sq.unlock(pipe=tla.pipes.MTE1)
                mutex_l1q.unlock(pipe=tla.pipes.MTE1)
                # Keep the L0C shape reference on a 64-bit row base.  This
                # descriptor is shape metadata only, but Q row offsets can also
                # exceed 2^31 rather than just the K byte range.
                c_ref_row_base = q_start.to(tla.Int64) * tla.Int64(query_heads) * tla.Int64(max_k)
                c_ref = tla.make_tensor(
                    scores.ptr + c_ref_row_base,
                    tla.make_layout(
                        tla.make_shape(q_rows * query_heads, tile_k),
                        tla.make_stride(tile_k, 1),
                        origin_shape=tla.make_shape(q_rows * query_heads, tile_k),
                        layoutTag=tla.arch.RowMajor,
                    ),
                )
                l0_c_t = tla.make_tensor_like(l0_c, c_ref, tla.arch.L0Clayout)
                pair_n = (tile_end - tile_begin + 1) // 2
                for pair_i in tla.range(0, pair_n, 1):
                    for slot in (0, 1):
                        cube_tile = tile_begin + pair_i * 2 + slot
                        if cube_tile >= tile_end:
                            cube_tile = tile_end - 1
                        # Do not overwrite a raw slot until both AIVs release it.
                        tla.cross_core_wait_flag(free_flags[slot], tla.pipes.FIX, aiv_id=0)
                        tla.cross_core_wait_flag(free_flags[slot], tla.pipes.FIX, aiv_id=1)
                        logical_token = cube_tile * tile_k
                        tile_valid = k_len - logical_token
                        if tile_valid > tile_k:
                            tile_valid = tile_k
                        if tile_valid < 0:
                            tile_valid = 0
                        # Keep the MMAD tile static.  Only the valid tail is
                        # copied from GM; invalid N lanes are masked by the
                        # vector epilogue and never read back from scores.
                        l1_k_t = tla.make_tensor(
                            l1_k,
                            tla.make_layout_with_tag((head_dim, tile_k), dtype_b, tla.arch.nZ),
                        )
                        l1_sk_t = tla.make_tensor(
                            l1_sk,
                            tla.make_layout_with_tag(
                                (sk_cols, tile_k),
                                tla.Float8E8M0,
                                tla.arch.nNMxScale,
                            ),
                        )
                        mutex_l1k.lock(pipe=tla.pipes.MTE2)
                        mutex_l1sk.lock(pipe=tla.pipes.MTE2)
                        if tla.const_expr(layout_k == "TND"):
                            global_token = k_base.to(tla.Int64) + logical_token.to(tla.Int64)
                            gm_k = tla.make_tensor(
                                tla.recast_ptr(
                                    tla.recast_ptr(k.ptr, dtype=tla.UInt8) + global_token * tla.Int64(head_dim // 2),
                                    dtype=dtype_b,
                                ),
                                tla.make_layout(
                                    tla.make_shape(head_dim, tile_valid),
                                    tla.make_stride(1, head_dim),
                                    origin_shape=tla.make_shape(head_dim, tile_valid),
                                    layoutTag=tla.arch.ColumnMajor,
                                ),
                            )
                            gm_sk = tla.make_tensor(
                                tla.recast_ptr(
                                    tla.recast_ptr(sk.ptr, dtype=tla.UInt8) + global_token * tla.Int64(sk_cols),
                                    dtype=tla.Float8E8M0,
                                ),
                                tla.make_layout(
                                    tla.make_shape((2, sk_cols // 2), (1, tile_valid)),
                                    tla.make_stride((1, 2), (k_len - k_len, sk_cols)),
                                    origin_shape=tla.make_shape(sk_cols, tile_valid),
                                    layoutTag=tla.arch.ColMajorMxScaleB,
                                ),
                            )
                            tla.copy(
                                tla.get_tile(
                                    l1_k_t,
                                    tla.make_coord(0, 0),
                                    tla.make_shape(head_dim, tile_valid),
                                ),
                                gm_k,
                            )
                            tla.copy(
                                tla.get_tile(
                                    l1_sk_t,
                                    tla.make_coord(0, 0),
                                    tla.make_shape(sk_cols, tile_valid),
                                ),
                                gm_sk,
                            )
                        else:
                            # Assemble a full 128-token logical tile from all
                            # physical pages it intersects.  This keeps
                            # tile_k=128 even for page sizes 16 and 96.
                            seg_start = tla.Int32(0)
                            for seg in tla.range_constexpr(0, max_segments, 1):
                                if seg_start < tile_valid:
                                    logical = logical_token + seg_start
                                    logical_page = logical // page_size
                                    page_offset = logical % page_size
                                    physical_page = block_table[batch_index, logical_page]
                                    global_token = physical_page.to(tla.Int64) * tla.Int64(page_size) + page_offset.to(
                                        tla.Int64
                                    )
                                    chunk = tile_valid - seg_start
                                    page_left = page_size - page_offset
                                    if chunk > page_left:
                                        chunk = page_left
                                    gm_k = tla.make_tensor(
                                        tla.recast_ptr(
                                            tla.recast_ptr(k.ptr, dtype=tla.UInt8)
                                            + global_token * tla.Int64(head_dim // 2),
                                            dtype=dtype_b,
                                        ),
                                        tla.make_layout(
                                            tla.make_shape(head_dim, chunk),
                                            tla.make_stride(1, head_dim),
                                            origin_shape=tla.make_shape(head_dim, chunk),
                                            layoutTag=tla.arch.ColumnMajor,
                                        ),
                                    )
                                    gm_sk = tla.make_tensor(
                                        tla.recast_ptr(
                                            tla.recast_ptr(sk.ptr, dtype=tla.UInt8) + global_token * tla.Int64(sk_cols),
                                            dtype=tla.Float8E8M0,
                                        ),
                                        tla.make_layout(
                                            tla.make_shape((2, sk_cols // 2), (1, chunk)),
                                            tla.make_stride(
                                                (1, 2),
                                                (k_len - k_len, sk_cols),
                                            ),
                                            origin_shape=tla.make_shape(sk_cols, chunk),
                                            layoutTag=tla.arch.ColMajorMxScaleB,
                                        ),
                                    )
                                    tla.copy(
                                        tla.get_tile(
                                            l1_k_t,
                                            tla.make_coord(0, seg_start),
                                            tla.make_shape(head_dim, chunk),
                                        ),
                                        gm_k,
                                    )
                                    tla.copy(
                                        tla.get_tile(
                                            l1_sk_t,
                                            tla.make_coord(0, seg_start),
                                            tla.make_shape(sk_cols, chunk),
                                        ),
                                        gm_sk,
                                    )
                                    seg_start = seg_start + chunk
                        mutex_l1sk.unlock(pipe=tla.pipes.MTE2)
                        mutex_l1k.unlock(pipe=tla.pipes.MTE2)

                        l0_k_t = tla.make_tensor_like(l0_k, l1_k_t, tla.arch.nZ)
                        mutex_l1k.lock(pipe=tla.pipes.MTE1)
                        mutex_l1sk.lock(pipe=tla.pipes.MTE1)
                        mutex_l0k.lock(pipe=tla.pipes.MTE1)
                        tla.copy(l0_k_t, l1_k_t, scale=l1_sk_t)
                        mutex_l0k.unlock(pipe=tla.pipes.MTE1)
                        mutex_l1sk.unlock(pipe=tla.pipes.MTE1)
                        mutex_l1k.unlock(pipe=tla.pipes.MTE1)

                        # mmad_mx is not recognised by mutex_guard, so lock the
                        # three L0 tiles explicitly on the CUBE pipe.
                        mutex_l0q.lock(pipe=tla.pipes.CUBE)
                        mutex_l0k.lock(pipe=tla.pipes.CUBE)
                        mutex_l0c.lock(pipe=tla.pipes.CUBE)
                        tla.mmad_mx(l0_c_t, l0_q_t, l0_k_t, init_c=True)
                        mutex_l0c.unlock(pipe=tla.pipes.CUBE)
                        mutex_l0k.unlock(pipe=tla.pipes.CUBE)
                        mutex_l0q.unlock(pipe=tla.pipes.CUBE)

                        # L0C -> UB on FIX; the mutex makes the next MMAD wait for
                        # this fixpipe read before it overwrites L0C.
                        raw_ub_t = tla.make_tensor(
                            raw_slots[slot],
                            tla.make_layout(
                                tla.make_shape(tile_m, tile_k),
                                tla.make_stride(tile_k, 1),
                                layoutTag=tla.arch.RowMajor,
                            ),
                        )
                        mutex_l0c.lock(pipe=tla.pipes.FIX)
                        tla.copy(
                            raw_ub_t,
                            l0_c_t,
                            tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.SPLIT_M),
                        )
                        mutex_l0c.unlock(pipe=tla.pipes.FIX)
                        tla.cross_core_set_flag(ready_flags[slot], tla.pipes.FIX, aiv_id=0)
                        tla.cross_core_set_flag(ready_flags[slot], tla.pipes.FIX, aiv_id=1)
        tla.pipe_barrier(tla.pipes.ALL)

    with tla.vector():
        sub = tla.arch.sub_block_idx()
        # Both slots start free, matching the first two AIC waits.
        for prime_slot in (0, 1):
            tla.cross_core_set_flag(free_flags[prime_slot], tla.pipes.VECTOR, aiv_id=0)
            tla.cross_core_set_flag(free_flags[prime_slot], tla.pipes.VECTOR, aiv_id=1)
        # Same normalisation as the AIC loop so both cores visit exactly the
        # same (task, tile) pairs: strict uses the worker's device interval,
        # flat keeps the legacy block_num stride.
        if tla.const_expr(strict_tasks):
            vector_begin = tla.Int32(0)
            vector_end = tla.Int32(0)
            vector_step = tla.Int32(1)
            if tla.arch.block_idx() < worker_count:
                vector_begin = control[1 + 2 * tla.arch.block_idx()]
                vector_end = control[2 + 2 * tla.arch.block_idx()]
            if vector_begin < 0:
                vector_begin = 0
            if vector_end > task_count:
                vector_end = task_count
            if vector_end < vector_begin:
                vector_end = vector_begin
            vector_loops = vector_end - vector_begin
        else:
            vector_begin = tla.arch.block_idx()
            vector_end = task_count
            vector_step = tla.arch.block_num()
            vector_loops = (vector_end - vector_begin + vector_step - 1) // vector_step
            if vector_loops < 0:
                vector_loops = 0
        for vector_loop in tla.range(0, vector_loops, 1):
            vector_task = vector_begin + vector_loop * vector_step
            vector_qt = vector_task // groups
            vector_pg = vector_task % groups
            q_start = task_metadata[vector_qt, 0]
            aiv_rows = task_metadata[vector_qt, 1]
            k_len = task_metadata[vector_qt, 3]
            # Zero-row tasks already occur on AIV1 for one-row tails, so the
            # zero-sized weight copy below is a supported no-op.  Clamping all
            # fields also keeps truncated tasks from forming arbitrary pointers.
            if vector_qt >= active_tasks:
                q_start = 0
                aiv_rows = 0
                k_len = 0
            if aiv_rows <= 0:
                q_start = 0
                aiv_rows = 0
                k_len = 0
            if k_len <= 0:
                q_start = 0
                aiv_rows = 0
                k_len = 0
            if tla.const_expr(strict_tasks):
                # Must match the AIC range exactly.  k_len is already clamped
                # to zero for inactive task rows (and for rows past the active
                # count), so k_tiles collapses the range on this side too.
                k_tiles = (k_len + tile_k - 1) // tile_k
                tile_begin = task_metadata[vector_qt, 6] * strict_scale
                tile_end = task_metadata[vector_qt, 7] * strict_scale
                if tile_begin < 0:
                    tile_begin = 0
                if tile_end < tile_begin:
                    tile_end = tile_begin
                if tile_end > k_tiles:
                    tile_end = k_tiles
                if tile_begin > tile_end:
                    tile_begin = tile_end
                if tile_end > max_tiles:
                    tile_end = max_tiles
                if tile_begin > tile_end:
                    tile_begin = tile_end
            else:
                k_tiles = (k_len + tile_k - 1) // tile_k
                tile_begin = vector_pg * per_group
                tile_end = tile_begin + per_group
                if tile_end > k_tiles:
                    tile_end = k_tiles
                if tile_end < tile_begin:
                    tile_end = tile_begin
            # Fixed 6Q boundary: AIV0 owns rows 0..2, AIV1 owns rows 3..5.
            # The same split is expressed by SPLIT_M on the 192-row L0C tile.
            aiv_row_start = q_start + sub * 3
            aiv_m = aiv_rows - sub * 3
            if aiv_m > 3:
                aiv_m = 3
            if aiv_m < 0:
                aiv_m = 0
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
            # Hold the weight tile on VECTOR for the whole task: it is read
            # (broadcast) by every page of this task, so MTE2 must not reload
            # it until the last page is done.
            mutex_w.lock(pipe=tla.pipes.VECTOR)
            with tla.vec.func(mode="simd"):
                w_cast_rint = tla.params.CastParams(
                    reg_slot=tla.params.RegSlot.ZERO,
                    sat_mode=tla.params.SatMode.SAT,
                    round_mode=tla.params.RoundMode.CAST_RINT,
                )
                w_cast_wide = tla.params.CastParams(
                    reg_slot=tla.params.RegSlot.ZERO,
                    round_mode=tla.params.RoundMode.CAST_NONE,
                )
                w_mask_f, _ = tla.update_mask(64, tla.Float32)
                w_mask_b, _ = tla.update_mask(128, tla.BFloat16)
                for w_chunk in tla.range_constexpr(0, (tile_rows * query_heads + 63) // 64, 1):
                    wv_t = tla.tile_view(w_flat, tla.make_shape(64), tla.make_coord(w_chunk))
                    wv = wv_t.load()
                    wv_bf = wv.to(tla.BFloat16, w_cast_rint, w_mask_f)
                    wv = wv_bf.to(tla.Float32, w_cast_wide, w_mask_b)
                    wv_t.store(wv, mask=w_mask_f)
            pair_n = (tile_end - tile_begin + 1) // 2
            for pair_i in tla.range(0, pair_n, 1):
                for slot in (0, 1):
                    vector_tile = tile_begin + pair_i * 2 + slot
                    if vector_tile >= tile_end:
                        vector_tile = tile_end - 1
                    tla.cross_core_wait_flag(ready_flags[slot], tla.pipes.VECTOR, aiv_id=0)
                    tla.cross_core_wait_flag(ready_flags[slot], tla.pipes.VECTOR, aiv_id=1)
                    raw_aiv = tla.make_tensor(
                        raw_slots[slot],
                        tla.make_layout(
                            tla.make_shape(tile_m // 2, tile_k),
                            tla.make_stride(tile_k, 1),
                            origin_shape=tla.make_shape(aiv_m * query_heads, tile_k),
                        ),
                    )
                    score_ub_view = tla.make_tensor(
                        score_slots[slot],
                        tla.make_layout(
                            tla.make_shape(tile_m // 2 // query_heads, tile_k),
                            tla.make_stride(tile_k, 1),
                            origin_shape=tla.make_shape(aiv_m, tile_k),
                        ),
                    )
                    # Vector owns score_ub[slot] until the stores retire; the
                    # same mutex on MTE3 orders the DMA read after them.
                    mutex_score = score_mutexes[slot]
                    mutex_score.lock(pipe=tla.pipes.VECTOR)
                    with tla.vec.func(mode="simd"):
                        zero_f = tla.full(0.0, tla.Float32)
                        cast_rint = tla.params.CastParams(
                            reg_slot=tla.params.RegSlot.ZERO,
                            sat_mode=tla.params.SatMode.SAT,
                            round_mode=tla.params.RoundMode.CAST_RINT,
                        )
                        cast_wide = tla.params.CastParams(
                            reg_slot=tla.params.RegSlot.ZERO,
                            round_mode=tla.params.RoundMode.CAST_NONE,
                        )
                        pack_store = tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_PACK_B32)
                        for score_row in tla.range(0, aiv_m, 1):
                            for score_chunk in tla.range_constexpr(0, (tile_k + 63) // 64, 1):
                                chunk_width = tile_k - score_chunk * 64
                                if chunk_width > 64:
                                    chunk_width = 64
                                logical_base = vector_tile * tile_k + score_chunk * 64
                                valid_width = k_len - logical_base
                                if valid_width > chunk_width:
                                    valid_width = chunk_width
                                if valid_width < 0:
                                    valid_width = 0
                                mask_f, _ = tla.update_mask(valid_width, tla.Float32)
                                mask_b, _ = tla.update_mask(valid_width * 2, tla.BFloat16)
                                full_f, _ = tla.update_mask(chunk_width, tla.Float32)
                                full_b, _ = tla.update_mask(chunk_width * 2, tla.BFloat16)
                                acc = tla.full(0.0, tla.Float32)
                                for head in tla.range_constexpr(0, query_heads, 1):
                                    w_reg = tla.tile_view(
                                        w_flat,
                                        tla.make_shape(1),
                                        tla.make_coord(score_row * query_heads + head),
                                    ).load(
                                        params=tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32)
                                    )
                                    raw_head = tla.tile_view(
                                        raw_aiv,
                                        tla.make_shape(1, chunk_width),
                                        tla.make_coord(
                                            score_row * query_heads + head,
                                            score_chunk,
                                        ),
                                    )
                                    qk = raw_head.load()
                                    qk_bf = qk.to(tla.BFloat16, cast_rint, mask_f)
                                    qk = qk_bf.to(tla.Float32, cast_wide, mask_b)
                                    qk = tla.max(qk, zero_f, mask=mask_f)
                                    acc = tla.add(
                                        acc,
                                        tla.mul(qk, w_reg, mask=mask_f),
                                        mask=mask_f,
                                    )
                                    # Preserve the original per-head BF16
                                    # reduction, including weight rounding.
                                    acc_bf = acc.to(tla.BFloat16, cast_rint, mask_f)
                                    acc = acc_bf.to(tla.Float32, cast_wide, mask_b)
                                # A raw TND tile has no host padding.  Explicitly
                                # zero invalid columns so its scores still match
                                # the zero-padded per-batch reference.
                                acc = tla.where(mask_f, acc, zero_f)
                                tla.tile_view(
                                    score_ub_view,
                                    tla.make_shape(1, chunk_width),
                                    tla.make_coord(score_row, score_chunk),
                                ).store(
                                    acc.to(tla.BFloat16, cast_rint, full_f),
                                    pack_store,
                                    mask=full_b,
                                )
                    mutex_score.unlock(pipe=tla.pipes.VECTOR)
                    # raw_ub[slot] is no longer read past this point: release
                    # the slot before the slower UB->GM copy of score_ub.
                    tla.cross_core_set_flag(free_flags[slot], tla.pipes.VECTOR, aiv_id=0)
                    tla.cross_core_set_flag(free_flags[slot], tla.pipes.VECTOR, aiv_id=1)
                    # T1*max_k reaches 4.3e9 at the 4K/1M case.  Do the row
                    # base multiply and tile addition in i64 before ptr_add.
                    score_offset = aiv_row_start.to(tla.Int64) * tla.Int64(max_k) + tla.Int64(vector_tile * tile_k)
                    score_gm = tla.make_tensor(
                        scores.ptr + score_offset,
                        tla.make_layout(
                            tla.make_shape(aiv_m, tile_k),
                            tla.make_stride(max_k, 1),
                            origin_shape=tla.make_shape(aiv_m, tile_k),
                            layoutTag=tla.arch.RowMajor,
                        ),
                    )
                    score_ub_t = tla.make_tensor(
                        score_slots[slot],
                        tla.make_layout(
                            tla.make_shape(tile_m // 2 // query_heads, tile_k),
                            tla.make_stride(tile_k, 1),
                            origin_shape=tla.make_shape(aiv_m, tile_k),
                        ),
                    )
                    mutex_score.lock(pipe=tla.pipes.MTE3)
                    tla.copy(score_gm, score_ub_t)
                    mutex_score.unlock(pipe=tla.pipes.MTE3)
            mutex_w.unlock(pipe=tla.pipes.VECTOR)
        tla.pipe_barrier(tla.pipes.ALL)


_SIXQ256_TILE_K = 256
_SIXQ256_MICRO_M = 96
_SIXQ256_UB_LIMIT = 248 * 1024
_SIXQ256_L1_LIMIT = 512 * 1024
_SIXQ256_L0_LIMIT = 64 * 1024
_SIXQ256_L0C_LIMIT = 256 * 1024
# The strict target uses tla.arch.mul_inplace_add.  The CANN 9.2 wheel in the
# supplied venv predates that frontend op; keep an explicit, clearly reported
# non-fused fallback so the tile/dataflow work remains testable there.
_SIXQ256_HAS_BF16_FMA = hasattr(tla.arch, "mul_inplace_add")


def _sixq256_resource_bytes():
    """Static byte accounting for the 6Qx256 micro-tiled pipeline.

    Each AIV sees its own UB address space.  One 96x256 BF16 handoff and one
    96x256 BF16 score tile are live per AIV, alongside the small weight tile.
    Sizes include the same alignment rounding as ``tla.allocate``.
    """

    def aligned(size, alignment):
        return (size + alignment - 1) // alignment * alignment

    ub = (
        aligned(_SIXQ256_MICRO_M * _SIXQ256_TILE_K * 2, 256)  # BF16 handoff
        + aligned(_SIXQ256_MICRO_M * _SIXQ256_TILE_K * 2, 256)  # score staging
        + aligned(6 * 32 * 4, 256)  # F32 weights
        + aligned(6 * 32 * 2, 256)  # BF16 weights
    )
    l1 = (
        aligned(4 * 128 * _SIXQ256_TILE_K // 2, 512)  # K depth 4
        + 2 * aligned(_SIXQ256_MICRO_M * 128 // 2, 512)  # Q depth 2
        + 2 * aligned(_SIXQ256_MICRO_M * 4, 512)  # Q scales depth 2
        + aligned(4 * 4 * _SIXQ256_TILE_K, 512)  # K scales depth 4
    )
    l0a = 2 * aligned(_SIXQ256_MICRO_M * 128 // 2, 1024)
    l0b = aligned(2 * 128 * _SIXQ256_TILE_K // 2, 1024)
    l0c = aligned(2 * _SIXQ256_MICRO_M * _SIXQ256_TILE_K * 4, 1024)
    return ub, l1, l0a, l0b, l0c


def _assert_sixq256_resources() -> None:
    ub, l1, l0a, l0b, l0c = _sixq256_resource_bytes()
    assert ub <= _SIXQ256_UB_LIMIT, (ub, _SIXQ256_UB_LIMIT)
    assert l1 <= _SIXQ256_L1_LIMIT, (l1, _SIXQ256_L1_LIMIT)
    assert l0a <= _SIXQ256_L0_LIMIT, (l0a, _SIXQ256_L0_LIMIT)
    assert l0b <= _SIXQ256_L0_LIMIT, (l0b, _SIXQ256_L0_LIMIT)
    assert l0c <= _SIXQ256_L0C_LIMIT, (l0c, _SIXQ256_L0C_LIMIT)


@tla.kernel
def qli_v2_scores_6q256(
    q: tla.Tensor,
    k: tla.Tensor,
    sq: tla.Tensor,
    sk: tla.Tensor,
    w: tla.Tensor,
    task_metadata: tla.Tensor,
    scores: tla.Tensor,
    block_table: tla.Tensor,
    control: tla.Tensor,
    layout_k: tla.Constexpr[str],
    has_control: tla.Constexpr[bool],
    strict_tasks: tla.Constexpr[bool],
    worker_count: tla.Constexpr[int],
    page_size: tla.Constexpr[int],
    max_k: tla.Constexpr[int],
    query_heads: tla.Constexpr[int],
    head_dim: tla.Constexpr[int],
    tile_rows: tla.Constexpr[int],
) -> None:
    dtype_a = q.ptr.dtype
    dtype_b = k.ptr.dtype

    tile_rows * query_heads  # 192
    micro_m = _SIXQ256_MICRO_M  # 96 = three query rows
    tile_k = _SIXQ256_TILE_K  # 256
    strict_scale = STRICT_S2_TILE_TOKENS // tile_k
    max_tiles = (max_k + tile_k - 1) // tile_k
    sk_cols = (head_dim // MX_SCALE_GROUP_NUM + 1) // 2 * 2
    metadata_tasks = task_metadata.origin_shape[0]

    # --- On-chip buffers ---------------------------------------------------
    # K depth 4 / Q depth 2 / L0B depth 2 / two 96x256 L0C micro accumulators.
    l1_q_slots = (
        tla.allocate(micro_m * head_dim, dtype_a, tla.AddressSpace.l1, 512),
        tla.allocate(micro_m * head_dim, dtype_a, tla.AddressSpace.l1, 512),
    )
    l1_sq_slots = (
        tla.allocate(micro_m * sk_cols, tla.Float8E8M0, tla.AddressSpace.l1, 512),
        tla.allocate(micro_m * sk_cols, tla.Float8E8M0, tla.AddressSpace.l1, 512),
    )
    l1_k_all = tla.allocate(4 * head_dim * tile_k, dtype_b, tla.AddressSpace.l1, 512)
    l1_sk_all = tla.allocate(4 * sk_cols * tile_k, tla.Float8E8M0, tla.AddressSpace.l1, 512)
    l0_q_slots = (
        tla.allocate(micro_m * head_dim, dtype_a, tla.AddressSpace.l0a, 1024),
        tla.allocate(micro_m * head_dim, dtype_a, tla.AddressSpace.l0a, 1024),
    )
    l0_b_all = tla.allocate(2 * head_dim * tile_k, dtype_b, tla.AddressSpace.l0b, 1024)
    l0_c_slots = (
        tla.allocate(micro_m * tile_k, tla.Float32, tla.AddressSpace.l0c, 1024),
        tla.allocate(micro_m * tile_k, tla.Float32, tla.AddressSpace.l0c, 1024),
    )
    # One allocation address per AIV: the fixpipe nosplit mode selects which
    # AIV's private UB receives the 96x256 tile.
    raw_bf = tla.allocate(micro_m * tile_k, tla.BFloat16, tla.AddressSpace.ub, 256)
    score_ub_ptr = tla.allocate(micro_m * tile_k, tla.BFloat16, tla.AddressSpace.ub, 256)
    w_f32_ub = tla.allocate(tile_rows * query_heads, tla.Float32, tla.AddressSpace.ub, 256)
    w_bf_ub = tla.allocate(tile_rows * query_heads, tla.BFloat16, tla.AddressSpace.ub, 256)

    mutex_l1q = (
        tla.mutex(resource="qli6_l1q0", id=0),
        tla.mutex(resource="qli6_l1q1", id=1),
    )
    mutex_l1sq = (
        tla.mutex(resource="qli6_l1sq0", id=2),
        tla.mutex(resource="qli6_l1sq1", id=3),
    )
    mutex_l1k = tla.mutex(resource="qli6_l1k", id=4)
    mutex_l1sk = tla.mutex(resource="qli6_l1sk", id=5)
    mutex_l0q = (
        tla.mutex(resource="qli6_l0q0", id=6),
        tla.mutex(resource="qli6_l0q1", id=7),
    )
    mutex_l0b = tla.mutex(resource="qli6_l0b", id=8)
    mutex_l0c = (
        tla.mutex(resource="qli6_l0c0", id=9),
        tla.mutex(resource="qli6_l0c1", id=10),
    )
    mutex_w = tla.mutex(resource="qli6_w", id=11)
    mutex_score = tla.mutex(resource="qli6_score", id=12)

    ready0 = tla.cross_flag("qli6_ready0", mode=4)
    ready1 = tla.cross_flag("qli6_ready1", mode=4)
    free0 = tla.cross_flag("qli6_free0", mode=4)
    free1 = tla.cross_flag("qli6_free1", mode=4)

    active_tasks = metadata_tasks
    if tla.const_expr(has_control):
        active_tasks = control[0]
        if active_tasks < 0:
            active_tasks = 0
        if active_tasks > metadata_tasks:
            active_tasks = metadata_tasks
    if tla.const_expr(strict_tasks):
        # Strict LI worker mode: control owns the task interval and each task
        # owns its absolute tile range, so no launch-grid group split exists.
        groups = 1
        per_group = max_tiles
        task_count = active_tasks
    else:
        groups = tla.arch.block_num() // metadata_tasks
        if groups < 1:
            groups = 1
        if groups > max_tiles:
            groups = max_tiles
        per_group = (max_tiles + groups - 1) // groups
        task_count = metadata_tasks * groups

    # Worst case: a 256-token tile starts up to page_size-1 tokens into a page.
    max_segments = 1
    if tla.const_expr(layout_k == "PA_BBND"):
        max_segments = (tile_k + page_size - 1) // page_size + 1

    # Unified task-loop bounds.  The flat schedule walks the launch grid with a
    # block_num stride; the strict schedule gives every block one contiguous
    # device-side task interval, and blocks at or past worker_count stay idle
    # without ever indexing control.
    with tla.cube():
        if tla.const_expr(strict_tasks):
            cube_begin = tla.Int32(0)
            cube_end = tla.Int32(0)
            cube_step = tla.Int32(1)
            if tla.arch.block_idx() < worker_count:
                cube_begin = control[1 + 2 * tla.arch.block_idx()]
                cube_end = control[2 + 2 * tla.arch.block_idx()]
            if cube_begin < 0:
                cube_begin = 0
            if cube_end > task_count:
                cube_end = task_count
            if cube_end < cube_begin:
                cube_end = cube_begin
            cube_loops = cube_end - cube_begin
        else:
            cube_begin = tla.arch.block_idx()
            cube_end = task_count
            cube_step = tla.arch.block_num()
            cube_loops = (cube_end - cube_begin + cube_step - 1) // cube_step
            if cube_loops < 0:
                cube_loops = 0
        for cube_loop in tla.range(0, cube_loops, 1):
            cube_task = cube_begin + cube_loop * cube_step
            cube_qt = cube_task // groups
            cube_pg = cube_task % groups
            q_start = task_metadata[cube_qt, 0]
            q_rows = task_metadata[cube_qt, 1]
            k_base = task_metadata[cube_qt, 2]
            k_len = task_metadata[cube_qt, 3]
            batch_index = task_metadata[cube_qt, 4]
            if cube_qt < active_tasks and q_rows > 0 and k_len > 0:
                if tla.const_expr(strict_tasks):
                    # Absolute 256-token S2 tile indices from the LI scheduler;
                    # this kernel's K tile is exactly one S2 tile.  Clamp to
                    # the visible tile count as well as the scores stride.
                    k_tiles = (k_len + tile_k - 1) // tile_k
                    tile_begin = task_metadata[cube_qt, 6] * strict_scale
                    tile_end = task_metadata[cube_qt, 7] * strict_scale
                    if tile_begin < 0:
                        tile_begin = 0
                    if tile_end < tile_begin:
                        tile_end = tile_begin
                    if tile_end > k_tiles:
                        tile_end = k_tiles
                    if tile_begin > tile_end:
                        tile_begin = tile_end
                    if tile_end > max_tiles:
                        tile_end = max_tiles
                    if tile_begin > tile_end:
                        tile_begin = tile_end
                else:
                    k_tiles = (k_len + tile_k - 1) // tile_k
                    tile_begin = cube_pg * per_group
                    tile_end = tile_begin + per_group
                    if tile_end > k_tiles:
                        tile_end = k_tiles
                    if tile_end < tile_begin:
                        tile_end = tile_begin

                # Persistent descriptors preserve the MX-scale provenance of
                # the one-time Q loads across the later per-tile MMADs.
                l1_q_t_descs = (
                    tla.make_tensor(
                        l1_q_slots[0],
                        tla.make_layout_with_tag((micro_m, head_dim), dtype_a, tla.arch.zN),
                    ),
                    tla.make_tensor(
                        l1_q_slots[1],
                        tla.make_layout_with_tag((micro_m, head_dim), dtype_a, tla.arch.zN),
                    ),
                )
                l1_sq_t_descs = (
                    tla.make_tensor(
                        l1_sq_slots[0],
                        tla.make_layout_with_tag(
                            (micro_m, sk_cols),
                            tla.Float8E8M0,
                            tla.arch.zZMxScale,
                        ),
                    ),
                    tla.make_tensor(
                        l1_sq_slots[1],
                        tla.make_layout_with_tag(
                            (micro_m, sk_cols),
                            tla.Float8E8M0,
                            tla.arch.zZMxScale,
                        ),
                    ),
                )
                l0_q_t_descs = (
                    tla.make_tensor(
                        l0_q_slots[0],
                        tla.make_layout_with_tag((micro_m, head_dim), dtype_a, tla.arch.zN),
                    ),
                    tla.make_tensor(
                        l0_q_slots[1],
                        tla.make_layout_with_tag((micro_m, head_dim), dtype_a, tla.arch.zN),
                    ),
                )

                # Q and Q scales: two fixed three-row halves, loaded once.
                for micro in tla.range_constexpr(0, 2, 1):
                    if q_rows > micro * 3:
                        micro_rows = q_rows - micro * 3
                        if micro_rows > 3:
                            micro_rows = 3
                        q_row_start = q_start + micro * 3
                        gm_q = tla.get_tile(
                            q,
                            tla.make_coord(q_row_start * query_heads, 0),
                            tla.make_shape(micro_rows * query_heads, head_dim),
                        )
                        gm_sq = tla.get_tile(
                            sq,
                            tla.make_coord(q_row_start * query_heads, 0),
                            tla.make_shape(micro_rows * query_heads, sk_cols),
                        )
                        l1_q_t = l1_q_t_descs[micro]
                        l1_sq_t = l1_sq_t_descs[micro]
                        mutex_l1q[micro].lock(pipe=tla.pipes.MTE2)
                        tla.copy(
                            tla.get_tile(
                                l1_q_t,
                                tla.make_coord(0, 0),
                                tla.make_shape(micro_rows * query_heads, head_dim),
                            ),
                            gm_q,
                        )
                        mutex_l1q[micro].unlock(pipe=tla.pipes.MTE2)
                        mutex_l1sq[micro].lock(pipe=tla.pipes.MTE2)
                        tla.copy(
                            tla.get_tile(
                                l1_sq_t,
                                tla.make_coord(0, 0),
                                tla.make_shape(micro_rows * query_heads, sk_cols),
                            ),
                            gm_sq,
                        )
                        mutex_l1sq[micro].unlock(pipe=tla.pipes.MTE2)
                        l0_q_t = l0_q_t_descs[micro]
                        mutex_l1q[micro].lock(pipe=tla.pipes.MTE1)
                        mutex_l1sq[micro].lock(pipe=tla.pipes.MTE1)
                        mutex_l0q[micro].lock(pipe=tla.pipes.MTE1)
                        tla.copy(l0_q_t, l1_q_t, scale=l1_sq_t)
                        mutex_l0q[micro].unlock(pipe=tla.pipes.MTE1)
                        mutex_l1sq[micro].unlock(pipe=tla.pipes.MTE1)
                        mutex_l1q[micro].unlock(pipe=tla.pipes.MTE1)

                for tile in tla.range(tile_begin, tile_end, 1):
                    logical_token = tile * tile_k
                    tile_valid = k_len - logical_token
                    if tile_valid > tile_k:
                        tile_valid = tile_k
                    if tile_valid < 0:
                        tile_valid = 0

                    k_slot = tile % 4
                    l1_k_ptr = tla.recast_ptr(
                        tla.recast_ptr(l1_k_all, dtype=tla.UInt8)
                        + k_slot.to(tla.Int64) * tla.Int64(head_dim * tile_k // 2),
                        dtype=dtype_b,
                    )
                    l1_k_t = tla.make_tensor(
                        l1_k_ptr,
                        tla.make_layout_with_tag((head_dim, tile_k), dtype_b, tla.arch.nZ),
                    )
                    l1_sk_ptr = tla.recast_ptr(
                        tla.recast_ptr(l1_sk_all, dtype=tla.UInt8) + k_slot.to(tla.Int64) * tla.Int64(sk_cols * tile_k),
                        dtype=tla.Float8E8M0,
                    )
                    l1_sk_t = tla.make_tensor(
                        l1_sk_ptr,
                        tla.make_layout_with_tag(
                            (sk_cols, tile_k),
                            tla.Float8E8M0,
                            tla.arch.nNMxScale,
                        ),
                    )

                    mutex_l1k.lock(pipe=tla.pipes.MTE2)
                    mutex_l1sk.lock(pipe=tla.pipes.MTE2)
                    if tla.const_expr(layout_k == "TND"):
                        global_token = k_base.to(tla.Int64) + logical_token.to(tla.Int64)
                        gm_k = tla.make_tensor(
                            tla.recast_ptr(
                                tla.recast_ptr(k.ptr, dtype=tla.UInt8) + global_token * tla.Int64(head_dim // 2),
                                dtype=dtype_b,
                            ),
                            tla.make_layout(
                                tla.make_shape(head_dim, tile_valid),
                                tla.make_stride(1, head_dim),
                                origin_shape=tla.make_shape(head_dim, tile_valid),
                                layoutTag=tla.arch.ColumnMajor,
                            ),
                        )
                        gm_sk = tla.make_tensor(
                            tla.recast_ptr(
                                tla.recast_ptr(sk.ptr, dtype=tla.UInt8) + global_token * tla.Int64(sk_cols),
                                dtype=tla.Float8E8M0,
                            ),
                            tla.make_layout(
                                tla.make_shape((2, sk_cols // 2), (1, tile_valid)),
                                tla.make_stride((1, 2), (k_len - k_len, sk_cols)),
                                origin_shape=tla.make_shape(sk_cols, tile_valid),
                                layoutTag=tla.arch.ColMajorMxScaleB,
                            ),
                        )
                        tla.copy(
                            tla.get_tile(
                                l1_k_t,
                                tla.make_coord(0, 0),
                                tla.make_shape(head_dim, tile_valid),
                            ),
                            gm_k,
                        )
                        tla.copy(
                            tla.get_tile(
                                l1_sk_t,
                                tla.make_coord(0, 0),
                                tla.make_shape(sk_cols, tile_valid),
                            ),
                            gm_sk,
                        )
                    else:
                        # A 256-token logical tile can cover several physical
                        # pages.  Copy page-bounded segments into the
                        # contiguous L1 tile; addresses stay Int64.
                        seg_start = tla.Int32(0)
                        for seg in tla.range_constexpr(0, max_segments, 1):
                            if seg_start < tile_valid:
                                logical = logical_token + seg_start
                                logical_page = logical // page_size
                                page_offset = logical % page_size
                                physical_page = block_table[batch_index, logical_page]
                                global_token = physical_page.to(tla.Int64) * tla.Int64(page_size) + page_offset.to(
                                    tla.Int64
                                )
                                chunk = tile_valid - seg_start
                                page_left = page_size - page_offset
                                if chunk > page_left:
                                    chunk = page_left
                                gm_k = tla.make_tensor(
                                    tla.recast_ptr(
                                        tla.recast_ptr(k.ptr, dtype=tla.UInt8)
                                        + global_token * tla.Int64(head_dim // 2),
                                        dtype=dtype_b,
                                    ),
                                    tla.make_layout(
                                        tla.make_shape(head_dim, chunk),
                                        tla.make_stride(1, head_dim),
                                        origin_shape=tla.make_shape(head_dim, chunk),
                                        layoutTag=tla.arch.ColumnMajor,
                                    ),
                                )
                                gm_sk = tla.make_tensor(
                                    tla.recast_ptr(
                                        tla.recast_ptr(sk.ptr, dtype=tla.UInt8) + global_token * tla.Int64(sk_cols),
                                        dtype=tla.Float8E8M0,
                                    ),
                                    tla.make_layout(
                                        tla.make_shape((2, sk_cols // 2), (1, chunk)),
                                        tla.make_stride((1, 2), (k_len - k_len, sk_cols)),
                                        origin_shape=tla.make_shape(sk_cols, chunk),
                                        layoutTag=tla.arch.ColMajorMxScaleB,
                                    ),
                                )
                                tla.copy(
                                    tla.get_tile(
                                        l1_k_t,
                                        tla.make_coord(0, seg_start),
                                        tla.make_shape(head_dim, chunk),
                                    ),
                                    gm_k,
                                )
                                tla.copy(
                                    tla.get_tile(
                                        l1_sk_t,
                                        tla.make_coord(0, seg_start),
                                        tla.make_shape(sk_cols, chunk),
                                    ),
                                    gm_sk,
                                )
                                seg_start = seg_start + chunk
                    mutex_l1sk.unlock(pipe=tla.pipes.MTE2)
                    mutex_l1k.unlock(pipe=tla.pipes.MTE2)

                    b_slot = tile % 2
                    l0_b_ptr = tla.recast_ptr(
                        tla.recast_ptr(l0_b_all, dtype=tla.UInt8)
                        + b_slot.to(tla.Int64) * tla.Int64(head_dim * tile_k // 2),
                        dtype=dtype_b,
                    )
                    l0_b_t = tla.make_tensor(
                        l0_b_ptr,
                        tla.make_layout_with_tag((head_dim, tile_k), dtype_b, tla.arch.nZ),
                    )
                    mutex_l1k.lock(pipe=tla.pipes.MTE1)
                    mutex_l0b.lock(pipe=tla.pipes.MTE1)
                    tla.copy(l0_b_t, l1_k_t, scale=l1_sk_t)
                    mutex_l0b.unlock(pipe=tla.pipes.MTE1)
                    mutex_l1k.unlock(pipe=tla.pipes.MTE1)

                    for micro in tla.range_constexpr(0, 2, 1):
                        if q_rows > micro * 3:
                            c_ref = tla.make_tensor(
                                scores.ptr,
                                tla.make_layout(
                                    tla.make_shape(micro_m, tile_k),
                                    tla.make_stride(tile_k, 1),
                                    origin_shape=tla.make_shape(micro_m, tile_k),
                                    layoutTag=tla.arch.RowMajor,
                                ),
                            )
                            l0_c_t = tla.make_tensor_like(l0_c_slots[micro], c_ref, tla.arch.L0Clayout)
                            l0_q_t = l0_q_t_descs[micro]
                            mutex_l0q[micro].lock(pipe=tla.pipes.CUBE)
                            mutex_l0b.lock(pipe=tla.pipes.CUBE)
                            mutex_l0c[micro].lock(pipe=tla.pipes.CUBE)
                            tla.mmad_mx(l0_c_t, l0_q_t, l0_b_t, init_c=True)
                            mutex_l0c[micro].unlock(pipe=tla.pipes.CUBE)
                            mutex_l0b.unlock(pipe=tla.pipes.CUBE)
                            mutex_l0q[micro].unlock(pipe=tla.pipes.CUBE)

                            raw_t = tla.make_tensor(
                                raw_bf,
                                tla.make_layout(
                                    tla.make_shape(micro_m, tile_k),
                                    tla.make_stride(tile_k, 1),
                                    layoutTag=tla.arch.RowMajor,
                                ),
                            )
                            mutex_l0c[micro].lock(pipe=tla.pipes.FIX)
                            if micro == 0:
                                tla.cross_core_wait_flag(free0, tla.pipes.FIX, aiv_id=0)
                                tla.copy(
                                    raw_t,
                                    l0_c_t,
                                    tla.params.CopyL0C2DstParams(
                                        l0c2ub_mode=tla.params.L0C2UBMode.NO_SPLIT_VEC_0,
                                        relu_enable=True,
                                    ),
                                )
                            else:
                                tla.cross_core_wait_flag(free1, tla.pipes.FIX, aiv_id=1)
                                tla.copy(
                                    raw_t,
                                    l0_c_t,
                                    tla.params.CopyL0C2DstParams(
                                        l0c2ub_mode=tla.params.L0C2UBMode.NO_SPLIT_VEC_1,
                                        relu_enable=True,
                                    ),
                                )
                            mutex_l0c[micro].unlock(pipe=tla.pipes.FIX)
                            if micro == 0:
                                tla.cross_core_set_flag(ready0, tla.pipes.FIX, aiv_id=0)
                            else:
                                tla.cross_core_set_flag(ready1, tla.pipes.FIX, aiv_id=1)
        tla.pipe_barrier(tla.pipes.ALL)

    with tla.vector():
        sub = tla.arch.sub_block_idx()
        tla.cross_core_set_flag(free0, tla.pipes.VECTOR, aiv_id=0)
        tla.cross_core_set_flag(free1, tla.pipes.VECTOR, aiv_id=1)
        # Same normalisation as the AIC loop so both cores visit exactly the
        # same (task, tile) pairs: strict uses the worker's device interval,
        # flat keeps the legacy block_num stride.
        if tla.const_expr(strict_tasks):
            vector_begin = tla.Int32(0)
            vector_end = tla.Int32(0)
            vector_step = tla.Int32(1)
            if tla.arch.block_idx() < worker_count:
                vector_begin = control[1 + 2 * tla.arch.block_idx()]
                vector_end = control[2 + 2 * tla.arch.block_idx()]
            if vector_begin < 0:
                vector_begin = 0
            if vector_end > task_count:
                vector_end = task_count
            if vector_end < vector_begin:
                vector_end = vector_begin
            vector_loops = vector_end - vector_begin
        else:
            vector_begin = tla.arch.block_idx()
            vector_end = task_count
            vector_step = tla.arch.block_num()
            vector_loops = (vector_end - vector_begin + vector_step - 1) // vector_step
            if vector_loops < 0:
                vector_loops = 0
        for vector_loop in tla.range(0, vector_loops, 1):
            vector_task = vector_begin + vector_loop * vector_step
            vector_qt = vector_task // groups
            vector_pg = vector_task % groups
            q_start = task_metadata[vector_qt, 0]
            q_rows = task_metadata[vector_qt, 1]
            k_len = task_metadata[vector_qt, 3]
            aiv_row_start = q_start + sub * 3
            aiv_m = q_rows - sub * 3
            if aiv_m > 3:
                aiv_m = 3
            if aiv_m < 0:
                aiv_m = 0
            if vector_qt >= active_tasks:
                q_start = 0
                aiv_row_start = 0
                q_rows = 0
                aiv_m = 0
                k_len = 0
            if aiv_m > 0 and k_len > 0:
                if tla.const_expr(strict_tasks):
                    # Same absolute S2 tile range as the AIC micro loop; only
                    # active sub-blocks reach this body, so the flags stay
                    # paired per micro.  Clamp to the visible tile count too.
                    k_tiles = (k_len + tile_k - 1) // tile_k
                    tile_begin = task_metadata[vector_qt, 6] * strict_scale
                    tile_end = task_metadata[vector_qt, 7] * strict_scale
                    if tile_begin < 0:
                        tile_begin = 0
                    if tile_end < tile_begin:
                        tile_end = tile_begin
                    if tile_end > k_tiles:
                        tile_end = k_tiles
                    if tile_begin > tile_end:
                        tile_begin = tile_end
                    if tile_end > max_tiles:
                        tile_end = max_tiles
                    if tile_begin > tile_end:
                        tile_begin = tile_end
                else:
                    k_tiles = (k_len + tile_k - 1) // tile_k
                    tile_begin = vector_pg * per_group
                    tile_end = tile_begin + per_group
                    if tile_end > k_tiles:
                        tile_end = k_tiles
                    if tile_end < tile_begin:
                        tile_end = tile_begin

                gm_w = tla.make_tensor(
                    w.ptr + aiv_row_start.to(tla.Int64) * tla.Int64(query_heads),
                    tla.make_layout(
                        tla.make_shape(tile_rows, query_heads),
                        tla.make_stride(query_heads, 1),
                        origin_shape=tla.make_shape(aiv_m, query_heads),
                        layoutTag=tla.arch.RowMajor,
                    ),
                )
                w_f32_t = tla.make_tensor(
                    w_f32_ub,
                    tla.make_layout(
                        tla.make_shape(tile_rows, query_heads),
                        tla.make_stride(query_heads, 1),
                        origin_shape=tla.make_shape(aiv_m, query_heads),
                    ),
                )
                mutex_w.lock(pipe=tla.pipes.MTE2)
                tla.copy(w_f32_t, gm_w)
                mutex_w.unlock(pipe=tla.pipes.MTE2)
                w_f32_flat = tla.make_tensor(
                    w_f32_ub,
                    tla.make_layout(
                        tla.make_shape(tile_rows * query_heads),
                        tla.make_stride(1),
                    ),
                )
                w_bf_flat_store = tla.make_tensor(
                    w_bf_ub,
                    tla.make_layout(
                        tla.make_shape(tile_rows * query_heads),
                        tla.make_stride(1),
                    ),
                )
                # Hold the BF16 weights on VECTOR for the entire task.
                mutex_w.lock(pipe=tla.pipes.VECTOR)
                with tla.vec.func(mode="simd"):
                    w_cast_rint = tla.params.CastParams(
                        reg_slot=tla.params.RegSlot.ZERO,
                        sat_mode=tla.params.SatMode.SAT,
                        round_mode=tla.params.RoundMode.CAST_RINT,
                    )
                    w_cast_wide = tla.params.CastParams(
                        reg_slot=tla.params.RegSlot.ZERO,
                        round_mode=tla.params.RoundMode.CAST_NONE,
                    )
                    pack_store = tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_PACK_B32)
                    for w_chunk in tla.range_constexpr(0, 2, 1):
                        active = tile_rows * query_heads - w_chunk * 64
                        if active > 64:
                            active = 64
                        w_mask_f, _ = tla.update_mask(active, tla.Float32)
                        w_mask_b, _ = tla.update_mask(active * 2, tla.BFloat16)
                        wv_t = tla.tile_view(
                            w_f32_flat,
                            tla.make_shape(64),
                            tla.make_coord(w_chunk),
                        )
                        wv = wv_t.load()
                        wv_bf = wv.to(tla.BFloat16, w_cast_rint, w_mask_f)
                        tla.tile_view(
                            w_bf_flat_store,
                            tla.make_shape(64),
                            tla.make_coord(w_chunk),
                        ).store(wv_bf, pack_store, mask=w_mask_b)
                        # One FP32->BF16 rounding; the rounded value is kept in
                        # F32 so the current-path comparison uses the same weight
                        # precision while the FMA branch can read BF16 directly.
                        wv_round = wv_bf.to(tla.Float32, w_cast_wide, w_mask_b)
                        wv_t.store(wv_round, mask=w_mask_f)
                # BF16 broadcast view used by the per-head FMA chain.
                w_bf_flat = tla.make_tensor(
                    w_bf_ub,
                    tla.make_layout(
                        tla.make_shape(tile_rows * query_heads),
                        tla.make_stride(1),
                    ),
                )
                tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B16)

                for tile in tla.range(tile_begin, tile_end, 1):
                    if sub == 0:
                        tla.cross_core_wait_flag(ready0, tla.pipes.VECTOR, aiv_id=0)
                    else:
                        tla.cross_core_wait_flag(ready1, tla.pipes.VECTOR, aiv_id=1)
                    raw_aiv = tla.make_tensor(
                        raw_bf,
                        tla.make_layout(
                            tla.make_shape(micro_m, tile_k),
                            tla.make_stride(tile_k, 1),
                            origin_shape=tla.make_shape(aiv_m * query_heads, tile_k),
                        ),
                    )
                    # The strict FMA path needs static 128-lane vector extents.
                    # A dynamic origin row makes every tile_view load dynamic,
                    # which cannot be mixed with a static BRC_B16 broadcast.
                    raw_fma = tla.make_tensor(
                        raw_bf,
                        tla.make_layout(
                            tla.make_shape(micro_m, tile_k),
                            tla.make_stride(tile_k, 1),
                            origin_shape=tla.make_shape(micro_m, tile_k),
                        ),
                    )
                    score_ub = tla.make_tensor(
                        score_ub_ptr,
                        tla.make_layout(
                            tla.make_shape(micro_m, tile_k),
                            tla.make_stride(tile_k, 1),
                            origin_shape=tla.make_shape(aiv_m, tile_k),
                        ),
                    )
                    mutex_score.lock(pipe=tla.pipes.VECTOR)
                    with tla.vec.func(mode="simd"):
                        zero_bf = tla.full(0.0, tla.BFloat16)
                        full_bf_mask, _ = tla.update_mask(128, tla.BFloat16)
                        pack_store = tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_PACK_B32)
                        cast_rint = tla.params.CastParams(
                            reg_slot=tla.params.RegSlot.ZERO,
                            sat_mode=tla.params.SatMode.SAT,
                            round_mode=tla.params.RoundMode.CAST_RINT,
                        )
                        cast_wide = tla.params.CastParams(
                            reg_slot=tla.params.RegSlot.ZERO,
                            round_mode=tla.params.RoundMode.CAST_NONE,
                        )
                        zero_f = tla.full(0.0, tla.Float32)
                        unpack16 = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_UNPACK_B16)
                        w_brc32 = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32)
                        w_brc16 = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B16)
                        if tla.const_expr(_SIXQ256_HAS_BF16_FMA):
                            # Native path: fixpipe already produced BF16 QK
                            # with ReLU, so 128 tokens are consumed per step and
                            # every head is one BF16 fused multiply-add.
                            # Static row coordinates keep the hand-off loads
                            # at a static 128-lane extent; a dynamic row
                            # coordinate makes the vector extent dynamic and
                            # the BF16 FMA lane check would reject it.
                            for score_row in tla.range_constexpr(0, 3, 1):
                                for score_chunk in tla.range_constexpr(0, 2, 1):
                                    logical_base = tile * tile_k + score_chunk * 128
                                    valid_width = k_len - logical_base
                                    if valid_width > 128:
                                        valid_width = 128
                                    if valid_width < 0:
                                        valid_width = 0
                                    active_bf, _ = tla.update_mask(valid_width, tla.BFloat16)
                                    acc_bf = tla.mul(
                                        tla.tile_view(
                                            raw_fma,
                                            tla.make_shape(1, 128),
                                            tla.make_coord(
                                                score_row * query_heads,
                                                score_chunk,
                                            ),
                                        ).load(),
                                        tla.tile_view(
                                            w_bf_flat,
                                            tla.make_shape(1),
                                            tla.make_coord(score_row * query_heads),
                                        ).load(params=w_brc16),
                                    )
                                    for head in tla.range_constexpr(1, query_heads, 1):
                                        acc_bf = tla.arch.mul_inplace_add(
                                            acc_bf,
                                            tla.tile_view(
                                                raw_fma,
                                                tla.make_shape(1, 128),
                                                tla.make_coord(
                                                    score_row * query_heads + head,
                                                    score_chunk,
                                                ),
                                            ).load(),
                                            tla.tile_view(
                                                w_bf_flat,
                                                tla.make_shape(1),
                                                tla.make_coord(score_row * query_heads + head),
                                            ).load(params=w_brc16),
                                        )
                                    # Canonical BF16 +0.0 before key encoding.
                                    acc_bf = tla.add(acc_bf, zero_bf, mask=full_bf_mask)
                                    tla.tile_view(
                                        score_ub,
                                        tla.make_shape(1, 128),
                                        tla.make_coord(score_row, score_chunk),
                                    ).store(acc_bf, mask=active_bf)
                        else:
                            for score_row in tla.range(0, aiv_m, 1):
                                for score_chunk in tla.range_constexpr(0, 4, 1):
                                    logical_base = tile * tile_k + score_chunk * 64
                                    valid_width = k_len - logical_base
                                    if valid_width > 64:
                                        valid_width = 64
                                    if valid_width < 0:
                                        valid_width = 0
                                    active_bf, _ = tla.update_mask(valid_width * 2, tla.BFloat16)
                                    active_f, _ = tla.update_mask(valid_width, tla.Float32)
                                    acc_bf = tla.full(0.0, tla.BFloat16)
                                    acc_f = tla.full(0.0, tla.Float32)
                                    for head in tla.range_constexpr(0, query_heads, 1):
                                        raw_head = tla.tile_view(
                                            raw_aiv,
                                            tla.make_shape(1, 64),
                                            tla.make_coord(
                                                score_row * query_heads + head,
                                                score_chunk,
                                            ),
                                        )
                                        # UNPACK_B16 preserves logical token
                                        # order and widens to F32.
                                        qk_f = raw_head.load(params=unpack16).to(tla.Float32, cast_wide)
                                        qk_f = tla.max(qk_f, zero_f, mask=active_f)
                                        # BF16*BF16 is exact in F32, so a
                                        # single F32 add followed by one BF16
                                        # round equals the rounded FMA.
                                        w_f = tla.tile_view(
                                            w_f32_flat,
                                            tla.make_shape(1),
                                            tla.make_coord(score_row * query_heads + head),
                                        ).load(params=w_brc32)
                                        acc_f = tla.add(
                                            acc_f,
                                            tla.mul(qk_f, w_f, mask=active_f),
                                            mask=active_f,
                                        )
                                        acc_bf = acc_f.to(
                                            tla.BFloat16,
                                            cast_rint,
                                            active_f,
                                        )
                                        # Match the per-head BF16 reduction:
                                        # the next head starts from the rounded
                                        # accumulator.
                                        acc_f = acc_bf.to(
                                            tla.Float32,
                                            cast_wide,
                                            active_bf,
                                        )
                                    # Canonical BF16 +0.0 before key encoding.
                                    acc_bf = tla.add(acc_bf, zero_bf, mask=full_bf_mask)
                                    tla.tile_view(
                                        score_ub,
                                        tla.make_shape(1, 64),
                                        tla.make_coord(score_row, score_chunk),
                                    ).store(acc_bf, pack_store, mask=full_bf_mask)
                    mutex_score.unlock(pipe=tla.pipes.VECTOR)
                    if sub == 0:
                        tla.cross_core_set_flag(free0, tla.pipes.VECTOR, aiv_id=0)
                    else:
                        tla.cross_core_set_flag(free1, tla.pipes.VECTOR, aiv_id=1)

                    out_cols = max_k - tile * tile_k
                    if out_cols > tile_k:
                        out_cols = tile_k
                    score_offset = aiv_row_start.to(tla.Int64) * tla.Int64(max_k) + tla.Int64(tile * tile_k)
                    score_gm = tla.make_tensor(
                        scores.ptr + score_offset,
                        tla.make_layout(
                            tla.make_shape(aiv_m, out_cols),
                            tla.make_stride(max_k, 1),
                            origin_shape=tla.make_shape(aiv_m, out_cols),
                            layoutTag=tla.arch.RowMajor,
                        ),
                    )
                    score_ub_out = tla.get_tile(
                        score_ub,
                        tla.make_coord(0, 0),
                        tla.make_shape(aiv_m, out_cols),
                    )
                    mutex_score.lock(pipe=tla.pipes.MTE3)
                    tla.copy(score_gm, score_ub_out)
                    mutex_score.unlock(pipe=tla.pipes.MTE3)
                mutex_w.unlock(pipe=tla.pipes.VECTOR)
        tla.pipe_barrier(tla.pipes.ALL)


def build_qli_v2_6q_task_metadata(batches, device) -> torch.Tensor:
    """Build int32[N,8] tasks from Python batch descriptions.

    Each item is ``(q_start, q_rows, k_base, k_len[, batch_index])``.  Q rows
    are split into chunks of at most six without realigning later chunks.
    ``k_base`` is an unmodified TND token offset and is normally zero for PA.
    Zero ``q_rows`` or ``k_len`` produces one explicit empty task.  This helper
    only converts caller-provided Python values; it never reads device sequence
    tensors.
    """
    import torch

    rows = []
    for default_batch, batch in enumerate(batches):
        if len(batch) not in (4, 5):
            raise ValueError("each batch must be (q_start,q_rows,k_base,k_len[,batch_index])")
        q_start, q_rows, k_base, k_len = (int(value) for value in batch[:4])
        batch_index = int(batch[4]) if len(batch) == 5 else default_batch
        if min(q_start, k_base, batch_index) < 0 or q_rows < 0 or k_len < 0:
            raise ValueError("task fields must be nonnegative")
        if q_rows == 0 or k_len == 0:
            rows.append([q_start, q_rows, k_base, k_len, batch_index, 0, 0, 0])
            continue
        for row_offset in range(0, q_rows, 6):
            rows.append(
                [
                    q_start + row_offset,
                    min(6, q_rows - row_offset),
                    k_base,
                    k_len,
                    batch_index,
                    0,
                    0,
                    0,
                ]
            )
    if not rows:
        raise ValueError("at least one task or explicit empty batch is required")
    return torch.tensor(rows, dtype=torch.int32, device=device)


def _as_uint8(tensor: torch.Tensor) -> torch.Tensor:
    import torch

    return tensor if tensor.dtype == torch.uint8 else tensor.view(torch.uint8)


def _tensor(tensor: torch.Tensor, tag, shape=None, element_type=None):
    if shape is None:
        desc = tla.from_dlpack(tensor, layout_tag=tag)
    else:
        desc = tla.from_dlpack(tensor, layout_tag=tag, origin_shape=shape, element_type=element_type)
    return desc.mark_layout_dynamic()


def _layout_and_page(k, layout_k, page_size):
    """Resolve static layout/page parameters without inspecting device values."""
    if layout_k is None:
        layout_k = "PA_BBND" if k.ndim == 4 else "TND"
    aliases = {"PA": "PA_BBND", "PA_BBND": "PA_BBND", "TND": "TND"}
    try:
        layout_k = aliases[str(layout_k).upper()]
    except KeyError as exc:
        raise ValueError("layout_k must be 'TND', 'PA' or 'PA_BBND'") from exc
    if layout_k == "PA_BBND":
        if k.ndim != 4:
            raise ValueError("PA K must have shape [P,page_size,1,64]")
        physical_page = int(k.shape[1])
        if page_size is not None and int(page_size) != physical_page:
            raise ValueError("page_size must match K.shape[1]")
        page_size = physical_page
        if page_size < 16 or page_size % 16:
            raise ValueError("PA page_size must be a positive multiple of 16")
    else:
        page_size = 128 if page_size is None else int(page_size)
    return layout_k, page_size


def qli_v2_6q_views(
    q,
    k,
    sq,
    sk,
    w,
    task_metadata,
    scores,
    *,
    block_table=None,
    control=None,
    layout_k=None,
    page_size=None,
    quant_mode=None,
):
    """Statically validate raw tensors and return nine dynamic TLA descriptors.

    For TND/no-control launches the unused block-table/control descriptors alias
    ``task_metadata``; their reads are removed by constexpr branches.  No device
    tensor is copied or synchronized by this function.
    """
    import torch

    q = _as_uint8(q)
    k = _as_uint8(k)
    sq = _as_uint8(sq)
    sk = _as_uint8(sk)
    if quant_mode is None:
        quant_mode = 3 if q.shape[-1] == 128 else 5
    if int(quant_mode) == 3:
        data_dim = 128
        data_type = tla.Float8E4M3FN
    elif int(quant_mode) == 5:
        data_dim = 64
        data_type = tla.Float4E2M1
    else:
        raise ValueError("quant_mode must be 3 (MXFP8) or 5 (MXFP4)")
    layout_k, page_size = _layout_and_page(k, layout_k, page_size)
    tensors = [q, k, sq, sk, w, task_metadata, scores]
    if block_table is not None:
        tensors.append(block_table)
    if control is not None:
        tensors.append(control)
    if any(not tensor.is_contiguous() for tensor in tensors):
        raise ValueError("all batched S1 tensors must be contiguous")
    if q.ndim != 3 or tuple(q.shape[1:]) != (32, data_dim):
        raise ValueError(f"q must have packed shape [T1,32,{data_dim}]")
    total_q = q.shape[0]
    if layout_k == "TND":
        valid_tnd = (k.ndim == 3 and tuple(k.shape[1:]) == (1, data_dim)) or (k.ndim == 2 and k.shape[1] == data_dim)
        if not valid_tnd:
            raise ValueError(f"TND K must have packed shape [T2,1,{data_dim}]")
        total_k = k.shape[0]
    else:
        if k.ndim != 4 or tuple(k.shape[2:]) != (1, data_dim):
            raise ValueError(f"PA K must have packed shape [P,page_size,1,{data_dim}]")
        total_k = k.shape[0] * page_size
        if block_table is None:
            raise ValueError("PA K requires block_table[B,max_pages]")
        if (
            block_table.dtype != torch.int32
            or block_table.ndim != 2
            or block_table.shape[0] < 1
            or block_table.shape[1] < 1
        ):
            raise ValueError("block_table must be int32 [B,max_pages]")
        # Runtime k_len can be smaller than the 128-aligned scores stride, so
        # requiring ceil(max_k/page_size) entries would reject valid short PA
        # batches.  Device metadata owns the logical-page bound.
    if sq.numel() != total_q * 32 * 4:
        raise ValueError("sq must contain [T1*32,4] E8M0 values")
    if sk.numel() != total_k * 4:
        raise ValueError("sk must have the same raw token prefix as K")
    if w.dtype != torch.float32 or tuple(w.shape) != (total_q, 32):
        raise ValueError("w must be float32 [T1,32]")
    if task_metadata.dtype != torch.int32 or task_metadata.ndim != 2:
        raise ValueError("task_metadata must be int32 [N,8]")
    if task_metadata.shape[0] < 1 or task_metadata.shape[1] != 8:
        raise ValueError("task_metadata must be int32 [N,8], with N >= 1")
    if control is not None and control.dtype != torch.int32:
        raise ValueError("control must be an int32 tensor with control[0]")
    if control is not None and control.numel() < 1:
        raise ValueError("control must contain at least one int32 value")
    if scores.dtype != torch.bfloat16 or scores.ndim != 2:
        raise ValueError("scores must be bfloat16 [T1,max_k]")
    if scores.shape[0] != total_q or scores.shape[1] < 128 or scores.shape[1] % 128:
        raise ValueError("scores must be [T1,max_k], max_k a positive multiple of 128")

    sq = sq.reshape(total_q * 32, 4)
    sk = sk.reshape(total_k, 4)
    block_desc = _tensor(
        block_table if block_table is not None else task_metadata,
        tla.arch.RowMajor,
    )
    control_desc = _tensor(
        control.reshape(-1) if control is not None else task_metadata.reshape(-1),
        tla.arch.RowMajor,
    )
    return (
        _tensor(q, tla.arch.RowMajor, (total_q * 32, 128), data_type),
        _tensor(k, tla.arch.ColumnMajor, (128, total_k), data_type),
        _tensor(
            sq,
            tla.arch.RowMajorMxScaleA,
            (total_q * 32, 4),
            tla.Float8E8M0,
        ),
        _tensor(sk, tla.arch.ColMajorMxScaleB, (4, total_k), tla.Float8E8M0),
        _tensor(w, tla.arch.RowMajor),
        _tensor(task_metadata, tla.arch.RowMajor),
        _tensor(scores, tla.arch.RowMajor),
        block_desc,
        control_desc,
    )


def _strict_launch(control, worker_count, block_num):
    """Validate a strict LI launch and resolve its default grid.

    Strict scheduling is entirely device driven: the kernel reads the task
    table and the per-worker control intervals from NPU memory.  Only tensor
    shapes/capacities are inspected here.
    """
    if control is None:
        raise ValueError("strict_tasks requires a device control tensor")
    if control.ndim != 1:
        raise ValueError("strict control must be a flat int32 [1+2*workers]")
    worker_count = int(worker_count)
    if worker_count < 1:
        raise ValueError("worker_count must be >= 1 when strict_tasks is set")
    if block_num is None:
        block_num = worker_count
    block_num = int(block_num)
    if block_num < worker_count:
        raise ValueError("block_num must be >= worker_count")
    if control.numel() < 1 + 2 * worker_count:
        raise ValueError(
            "strict control must hold 1 + 2*worker_count int32 values "
            f"({1 + 2 * worker_count} required, {control.numel()} given)"
        )
    return worker_count, block_num


def _resolve_schedule(strict_tasks, worker_count, control, block_num, default_block):
    """Normalise schedule keywords for compile/run/wrapper entry points."""
    strict_tasks = bool(strict_tasks)
    if strict_tasks:
        worker_count, block_num = _strict_launch(control, worker_count, block_num)
    else:
        worker_count = 0
        if block_num is None:
            block_num = default_block
    return strict_tasks, worker_count, block_num


def compile_qli_v2_scores_6q128(
    q,
    k,
    sq,
    sk,
    w,
    task_metadata,
    scores,
    *,
    block_table=None,
    control=None,
    layout_k=None,
    page_size=None,
    strict_tasks=False,
    worker_count=0,
    query_heads=32,
    head_dim=128,
    tile_rows=6,
):
    """Compile one static raw-K batched S1 plan."""
    if query_heads != 32 or head_dim != 128 or tile_rows != 6:
        raise ValueError("this kernel requires heads=32, dim=128, tile_rows=6")
    strict_tasks, worker_count, _ = _resolve_schedule(strict_tasks, worker_count, control, None, 28)
    layout_k, page_size = _layout_and_page(_as_uint8(k), layout_k, page_size)
    views = qli_v2_6q_views(
        q,
        k,
        sq,
        sk,
        w,
        task_metadata,
        scores,
        block_table=block_table,
        control=control,
        layout_k=layout_k,
        page_size=page_size,
    )
    return compile_with_cache_lock(
        qli_v2_scores_6q128,
        *views,
        layout_k,
        control is not None,
        strict_tasks,
        worker_count,
        page_size,
        scores.shape[1],
        query_heads,
        head_dim,
        tile_rows,
        options="--npu-arch 3510",
    )


def run_qli_v2_scores_6q128(
    plan,
    q,
    k,
    sq,
    sk,
    w,
    task_metadata,
    scores,
    *,
    block_table=None,
    control=None,
    layout_k=None,
    page_size=None,
    block_num=None,
    strict_tasks=False,
    worker_count=0,
    stream=None,
) -> None:
    """Run a compiled plan; every tensor may have a new device pointer."""
    import torch

    strict_tasks, worker_count, block_num = _resolve_schedule(strict_tasks, worker_count, control, block_num, 28)
    views = qli_v2_6q_views(
        q,
        k,
        sq,
        sk,
        w,
        task_metadata,
        scores,
        block_table=block_table,
        control=control,
        layout_k=layout_k,
        page_size=page_size,
    )
    if stream is None:
        stream = torch.npu.current_stream(q.device).npu_stream
    plan(*views, block_num=block_num, stream=stream)


_PLAN_6Q128_CACHE = {}


def quant_lightning_indexer_v2_scores_6q128(
    q,
    k,
    sq,
    sk,
    w,
    task_metadata,
    scores,
    *,
    block_table=None,
    control=None,
    layout_k=None,
    page_size=None,
    block_num=None,
    strict_tasks=False,
    worker_count=0,
    stream=None,
    plan_cache=None,
):
    """Compile/cache and run raw-K batched S1, returning caller-owned scores.

    ``strict_tasks=True`` selects the strict LI worker schedule: the launch
    grid defaults to ``worker_count`` blocks, each block walks its own
    device-side control interval, and every task row carries an absolute
    256-token S2 tile range.
    """
    if plan_cache is None:
        plan_cache = _PLAN_6Q128_CACHE
    strict_tasks, worker_count, block_num = _resolve_schedule(strict_tasks, worker_count, control, block_num, 28)
    layout_k, page_size = _layout_and_page(_as_uint8(k), layout_k, page_size)
    key = (
        q.shape[0],
        tuple(k.shape),
        task_metadata.shape[0],
        scores.shape[1],
        layout_k,
        page_size,
        None if block_table is None else tuple(block_table.shape),
        control is not None,
        str(q.device),
        block_num,
        strict_tasks,
        worker_count,
        "6q128",
    )
    plan = plan_cache.get(key)
    if plan is None:
        plan = compile_qli_v2_scores_6q128(
            q,
            k,
            sq,
            sk,
            w,
            task_metadata,
            scores,
            block_table=block_table,
            control=control,
            layout_k=layout_k,
            page_size=page_size,
            strict_tasks=strict_tasks,
            worker_count=worker_count,
        )
        plan_cache[key] = plan
    run_qli_v2_scores_6q128(
        plan,
        q,
        k,
        sq,
        sk,
        w,
        task_metadata,
        scores,
        block_table=block_table,
        control=control,
        layout_k=layout_k,
        page_size=page_size,
        block_num=block_num,
        strict_tasks=strict_tasks,
        worker_count=worker_count,
        stream=stream,
    )
    return scores


def compile_qli_v2_scores_6q256(
    q,
    k,
    sq,
    sk,
    w,
    task_metadata,
    scores,
    *,
    block_table=None,
    control=None,
    layout_k=None,
    page_size=None,
    strict_tasks=False,
    worker_count=0,
    query_heads=32,
    head_dim=128,
    tile_rows=6,
):
    """Compile the resource-checked 96x256 micro-MMAD plan."""
    if query_heads != 32 or head_dim != 128 or tile_rows != 6:
        raise ValueError("this kernel requires heads=32, dim=128, tile_rows=6")
    strict_tasks, worker_count, _ = _resolve_schedule(strict_tasks, worker_count, control, None, 28)
    _assert_sixq256_resources()
    layout_k, page_size = _layout_and_page(_as_uint8(k), layout_k, page_size)
    views = qli_v2_6q_views(
        q,
        k,
        sq,
        sk,
        w,
        task_metadata,
        scores,
        block_table=block_table,
        control=control,
        layout_k=layout_k,
        page_size=page_size,
    )
    return compile_with_cache_lock(
        qli_v2_scores_6q256,
        *views,
        layout_k,
        control is not None,
        strict_tasks,
        worker_count,
        page_size,
        scores.shape[1],
        query_heads,
        head_dim,
        tile_rows,
        options="--npu-arch 3510",
    )


def run_qli_v2_scores_6q256(
    plan,
    q,
    k,
    sq,
    sk,
    w,
    task_metadata,
    scores,
    *,
    block_table=None,
    control=None,
    layout_k=None,
    page_size=None,
    block_num=None,
    strict_tasks=False,
    worker_count=0,
    stream=None,
) -> None:
    """Run a compiled 6Qx256 plan with fresh tensor pointers."""
    import torch

    strict_tasks, worker_count, block_num = _resolve_schedule(strict_tasks, worker_count, control, block_num, 28)
    views = qli_v2_6q_views(
        q,
        k,
        sq,
        sk,
        w,
        task_metadata,
        scores,
        block_table=block_table,
        control=control,
        layout_k=layout_k,
        page_size=page_size,
    )
    if stream is None:
        stream = torch.npu.current_stream(q.device).npu_stream
    plan(*views, block_num=block_num, stream=stream)


_PLAN_6Q256_CACHE = {}


def quant_lightning_indexer_v2_scores_6q256(
    q,
    k,
    sq,
    sk,
    w,
    task_metadata,
    scores,
    *,
    block_table=None,
    control=None,
    layout_k=None,
    page_size=None,
    block_num=None,
    strict_tasks=False,
    worker_count=0,
    stream=None,
    plan_cache=None,
):
    """Compile/cache and run the 6Qx256 strict-BF16-FMA S1 kernel.

    ``strict_tasks=True`` selects the strict LI worker schedule: the launch
    grid defaults to ``worker_count`` blocks, each block walks its own
    device-side control interval, and every task row carries an absolute
    256-token S2 tile range.
    """
    if plan_cache is None:
        plan_cache = _PLAN_6Q256_CACHE
    strict_tasks, worker_count, block_num = _resolve_schedule(strict_tasks, worker_count, control, block_num, 28)
    layout_k, page_size = _layout_and_page(_as_uint8(k), layout_k, page_size)
    key = (
        q.shape[0],
        tuple(k.shape),
        task_metadata.shape[0],
        scores.shape[1],
        layout_k,
        page_size,
        None if block_table is None else tuple(block_table.shape),
        control is not None,
        str(q.device),
        block_num,
        strict_tasks,
        worker_count,
        "6q256",
    )
    plan = plan_cache.get(key)
    if plan is None:
        plan = compile_qli_v2_scores_6q256(
            q,
            k,
            sq,
            sk,
            w,
            task_metadata,
            scores,
            block_table=block_table,
            control=control,
            layout_k=layout_k,
            page_size=page_size,
            strict_tasks=strict_tasks,
            worker_count=worker_count,
        )
        plan_cache[key] = plan
    run_qli_v2_scores_6q256(
        plan,
        q,
        k,
        sq,
        sk,
        w,
        task_metadata,
        scores,
        block_table=block_table,
        control=control,
        layout_k=layout_k,
        page_size=page_size,
        block_num=block_num,
        strict_tasks=strict_tasks,
        worker_count=worker_count,
        stream=stream,
    )
    return scores


def quant_lightning_indexer_v2_scores_6q128_strict(
    q,
    k,
    sq,
    sk,
    w,
    task_metadata,
    scores,
    *,
    block_table=None,
    control,
    worker_count,
    layout_k=None,
    page_size=None,
    block_num=None,
    stream=None,
    plan_cache=None,
):
    """Run the 6Qx128 S1 kernel with strict LI worker scheduling.

    ``task_metadata`` rows are
    ``[q_start, q_rows, k_base, k_len, batch, worker, tile_begin, tile_end]``;
    ``tile_begin``/``tile_end`` are absolute 256-token S2 tile indices and
    ``worker`` must equal the launching ``tla.arch.block_idx()``.  ``control``
    is ``[task_count, begin, end] * worker_count`` on the device.  The launch
    grid defaults to ``worker_count`` blocks (extra blocks are idle).
    """
    return quant_lightning_indexer_v2_scores_6q128(
        q,
        k,
        sq,
        sk,
        w,
        task_metadata,
        scores,
        block_table=block_table,
        control=control,
        layout_k=layout_k,
        page_size=page_size,
        block_num=block_num,
        strict_tasks=True,
        worker_count=worker_count,
        stream=stream,
        plan_cache=plan_cache,
    )


def quant_lightning_indexer_v2_scores_6q256_strict(
    q,
    k,
    sq,
    sk,
    w,
    task_metadata,
    scores,
    *,
    block_table=None,
    control,
    worker_count,
    layout_k=None,
    page_size=None,
    block_num=None,
    stream=None,
    plan_cache=None,
):
    """Run the 6Qx256 S1 kernel with strict LI worker scheduling.

    ``task_metadata`` rows are
    ``[q_start, q_rows, k_base, k_len, batch, worker, tile_begin, tile_end]``;
    each scheduled 256-token S2 tile is exactly one local K tile.  ``worker``
    must equal the launching ``tla.arch.block_idx()`` and ``control`` is
    ``[task_count, begin, end] * worker_count`` on the device.  The launch
    grid defaults to ``worker_count`` blocks (extra blocks are idle).
    """
    return quant_lightning_indexer_v2_scores_6q256(
        q,
        k,
        sq,
        sk,
        w,
        task_metadata,
        scores,
        block_table=block_table,
        control=control,
        layout_k=layout_k,
        page_size=page_size,
        block_num=block_num,
        strict_tasks=True,
        worker_count=worker_count,
        stream=stream,
        plan_cache=plan_cache,
    )


def clear_qli_v2_6q256_cache() -> None:
    _PLAN_6Q256_CACHE.clear()


def clear_qli_v2_6q128_cache() -> None:
    _PLAN_6Q128_CACHE.clear()


__all__ = [
    "qli_v2_scores_6q128",
    "qli_v2_scores_6q256",
    "build_qli_v2_6q_task_metadata",
    "qli_v2_6q_views",
    "compile_qli_v2_scores_6q128",
    "run_qli_v2_scores_6q128",
    "quant_lightning_indexer_v2_scores_6q128",
    "quant_lightning_indexer_v2_scores_6q128_strict",
    "clear_qli_v2_6q128_cache",
    "compile_qli_v2_scores_6q256",
    "run_qli_v2_scores_6q256",
    "quant_lightning_indexer_v2_scores_6q256",
    "quant_lightning_indexer_v2_scores_6q256_strict",
    "clear_qli_v2_6q256_cache",
    "STRICT_S2_TILE_TOKENS",
    "_sixq256_resource_bytes",
    "_assert_sixq256_resources",
]
