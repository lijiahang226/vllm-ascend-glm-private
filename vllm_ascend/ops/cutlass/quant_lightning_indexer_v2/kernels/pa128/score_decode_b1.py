"""Single-launch B=1 GLM QLI with independent query rows."""

from __future__ import annotations

import catlass.tla as tla

from .score_common import WEIGHT_ROW_OFFSETS, _fix_to_aivs, _init_fix, _reduce_score_page
from .score_decode import MX_SCALE_GROUP_NUM
from .topk_radix import (
    BLOCK_ELEMS,
    N_BINS,
    SIMT_THREADS,
    _emit_block,
    _find_radix_bin,
    _load_score_block,
    _radix_cdf,
    _write_topk,
    _write_visible_prefix,
)


@tla.jit
def _select_row(scores, out_idx, out_val, row, visible, max_k, topk):
    block_layout = tla.make_layout(tla.make_shape(BLOCK_ELEMS), tla.make_stride(1))
    bins_layout = tla.make_layout(tla.make_shape(N_BINS), tla.make_stride(1))
    output_layout = tla.make_layout(tla.make_shape(topk), tla.make_stride(1))
    row_layout = tla.make_layout(tla.make_shape(max_k), tla.make_stride(1))
    scores_row = tla.make_tensor(scores.ptr + row.to(tla.Int64) * tla.Int64(max_k), row_layout)
    idx = tla.make_tensor(tla.allocate(topk, tla.Int32, tla.AddressSpace.ub, 256), output_layout)
    val = tla.make_tensor(tla.allocate(topk, tla.Int16, tla.AddressSpace.ub, 256), output_layout)
    offset = tla.Int32(0)
    if visible <= topk:
        _write_visible_prefix(scores_row, out_idx, out_val, idx, val, row, visible, offset, max_k, topk)
    else:
        load = tla.make_tensor(tla.allocate(BLOCK_ELEMS, tla.BFloat16, tla.AddressSpace.ub, 256), block_layout)
        hist = tla.make_tensor(tla.allocate(N_BINS, tla.Int16, tla.AddressSpace.ub, 256), bins_layout)
        cdf = tla.make_tensor(tla.allocate(N_BINS, tla.Int32, tla.AddressSpace.ub, 256), bins_layout)
        gt_lanes = tla.make_tensor(tla.allocate(BLOCK_ELEMS, tla.Int16, tla.AddressSpace.ub, 256), block_layout)
        eq_lanes = tla.make_tensor(tla.allocate(BLOCK_ELEMS, tla.Int16, tla.AddressSpace.ub, 256), block_layout)
        eq_idx = tla.make_tensor(tla.allocate(topk, tla.Int32, tla.AddressSpace.ub, 256), output_layout)
        blocks = (visible + BLOCK_ELEMS - 1) // BLOCK_ELEMS
        _radix_cdf(load, hist, cdf, scores_row, 0, blocks, visible, tla.Int32(0), 0, max_k)
        _find_radix_bin(cdf, tla.Int32(topk))
        high_bin = cdf[0]
        quota = cdf[1]
        _radix_cdf(load, hist, cdf, scores_row, 0, blocks, visible, high_bin, 1, max_k)
        _find_radix_bin(cdf, quota)
        threshold = high_bin * 256 + cdf[0]
        quota = cdf[1]

        used_gt = tla.Int32(0)
        used_eq = tla.Int32(0)
        full_blocks = visible // BLOCK_ELEMS
        for block in tla.range(0, full_blocks, 1):
            _load_score_block(load, scores_row, block, max_k)
            used_gt, used_eq = _emit_block(
                load,
                gt_lanes,
                eq_lanes,
                idx,
                val,
                eq_idx,
                block * BLOCK_ELEMS,
                visible,
                offset,
                threshold,
                quota,
                used_gt,
                used_eq,
                True,
                idx,
                False,
            )
        if full_blocks < blocks:
            _load_score_block(load, scores_row, full_blocks, max_k)
            used_gt, used_eq = _emit_block(
                load,
                gt_lanes,
                eq_lanes,
                idx,
                val,
                eq_idx,
                full_blocks * BLOCK_ELEMS,
                visible,
                offset,
                threshold,
                quota,
                used_gt,
                used_eq,
                False,
                idx,
                False,
            )
        with tla.vec.func(mode="simt", thread_block_dim=SIMT_THREADS):
            tid, _, _ = tla.arch.thread_idx()
            eq_bits = (threshold ^ 32768).to(tla.Int16)
            if threshold < 32768:
                eq_bits = (65535 - threshold).to(tla.Int16)
            for index in tla.range(tid, used_eq, SIMT_THREADS):
                idx[used_gt + index] = eq_idx[index]
                val[used_gt + index] = eq_bits
        tla.pipe_barrier(tla.pipes.ALL)
        _write_topk(out_idx, out_val, idx, val, row, topk)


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
    out_idx: tla.Tensor,
    out_val: tla.Tensor,
    page_size: tla.Constexpr[int],
    rows: tla.Constexpr[int],
    query_heads: tla.Constexpr[int],
    head_dim: tla.Constexpr[int],
    tile_rows: tla.Constexpr[int],
    batch_count: tla.Constexpr[int],
    max_k: tla.Constexpr[int],
    fused_topk: tla.Constexpr[int],
    short_kv_max: tla.Constexpr[int] = 0,
    key_page_stride: tla.Constexpr[int] = 0,
    scale_page_stride: tla.Constexpr[int] = 0,
) -> None:
    dtype_a = q.ptr.dtype
    dtype_b = k.ptr.dtype

    tile_m = tile_rows * query_heads
    raw_pitch = 2 * page_size
    _pages = block_table.origin_shape[1]
    max_blocks = max_k
    sk_cols = (head_dim // MX_SCALE_GROUP_NUM + 1) // 2 * 2
    if tla.const_expr(key_page_stride != 0):
        k_page_layout = tla.make_layout(
            tla.make_shape(head_dim, page_size),
            tla.make_stride(1, head_dim),
            layoutTag=tla.arch.ColumnMajor,
        )
        sk_page_layout = tla.make_layout(
            tla.make_shape((2, sk_cols // 2), (1, page_size)),
            tla.make_stride((1, 2), (1, sk_cols)),
            origin_shape=tla.make_shape(sk_cols, page_size),
            layoutTag=tla.arch.ColMajorMxScaleB,
        )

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
    # A Cube/Vector group owns two complete rows. Each Vector core selects
    # from its own row after its score stores finish.
    page_groups = 1
    task_count = tiles_q * page_groups
    if tla.const_expr(short_kv_max > 0 and batch_count == 1):
        task_count = tla.Int32(task_count)
        if key_lengths[0] > short_kv_max:
            task_count = 0

    with tla.cube():
        _init_fix()
        for cube_task in tla.range(tla.arch.block_idx(), task_count, blocks):
            cube_qt = cube_task // page_groups
            batch = cube_qt // tiles_per_batch
            local_tile = cube_qt % tiles_per_batch
            page_group = cube_task % page_groups
            visible = key_lengths[batch] + (local_tile + 1) * tile_rows - rows
            if tla.const_expr(short_kv_max > 0 and batch_count > 1):
                if key_lengths[batch] > short_kv_max:
                    visible = 0
            if visible < 0:
                visible = 0
            if visible > max_blocks:
                visible = max_blocks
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
                    if tla.const_expr(key_page_stride != 0):
                        page = physical_page.to(tla.Int64)
                        gm_k = tla.make_tensor(k.ptr + page * tla.Int64(key_page_stride), k_page_layout)
                        gm_sk = tla.make_tensor(sk.ptr + page * tla.Int64(scale_page_stride), sk_page_layout)
                    else:
                        gm_k = tla.tile_view(k, tla.make_shape(head_dim, page_size), tla.make_coord(0, physical_page))
                        gm_sk = tla.tile_view(sk, tla.make_shape(sk_cols, page_size), tla.make_coord(0, physical_page))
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
            select_row = True
            if tla.const_expr(short_kv_max > 0 and batch_count > 1):
                select_row = key_lengths[batch] <= short_kv_max
                if not select_row:
                    visible = 0
            if visible < 0:
                visible = 0
            if visible > max_blocks:
                visible = max_blocks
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
            tla.pipe_barrier(tla.pipes.ALL)
            visible_row = visible - (tile_rows - 1 - sub)
            if visible_row < 0:
                visible_row = 0
            if select_row:
                _select_row(scores, out_idx, out_val, aiv_row_start, visible_row, max_k, fused_topk)
        tla.pipe_barrier(tla.pipes.ALL)
