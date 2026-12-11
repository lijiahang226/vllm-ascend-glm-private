# ---------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under
# the terms and conditions of CANN Open Software License Agreement Version 2.0.
# ---------------------------------------------------------------------------

"""950DT mode-2 prefill with a variable-length prefix and a streamed full-TopK tail."""

from itertools import accumulate

import catlass.tla as tla
import torch

from .long_output_store import _mode2_consume_output_halves
from .qsfa_launch import launch_args
from .qsfa_native_online import native_online_softmax
from .qsfa_online_pipeline import _online_tiles, _pipeline_buffers
from .qsfa_phys64 import (
    _EXECUTOR_CACHE,
    _EXECUTOR_CACHE_LIMIT,
    _MODE2_MAX_PAGES_PER_SEQ,
    _MODE2_PAGE_SIZE,
    _MODE2_QUERY_DIM,
    _MODE2_RECORD_BYTES,
    _MODE2_TOPK,
    _MODE2_UB_RECORD_BYTES,
    D_CHUNK,
    HEAD_DIM,
    KV_BLOCK,
    KV_SLOTS,
    NPU_ARCH,
    Q_ROWS,
    ROPE_DIM,
    V_SEGS,
    VL,
    _build_cu,
    _build_cu_impl,
    _check_tensor,
    _clamp_row_count,
    _csa_pv_update,
    _cube_cores,
    _dummy,
    _mode2_fetch_query,
    _mode2_install_query,
    _mode2_load_table,
    _mode2_pack_half,
    _mode2_pack_tile,
    _mode2_prefetch_tile,
    _mode2_prime_high_wave,
    _mode2_qk,
    _mode2_query_bounds,
    _mode2_query_prefix,
    _mode2_resolve_query,
    _mode2_softmax,
    _mode2_stage_tile,
    _mode2_tile_weights,
    _mode2_value_tiles,
    _set_both_aiv,
    _store_decode_guard,
    _vector_tensor,
    _wait_decode_guard,
    _zero_len,
    alloc_buffers,
    declare_sync,
    init_sync,
    iterate_bmm2_fixpipe,
    iterate_bmm2_seg,
    static_range,
    vec_init_from_sinks,
    wait_p_ready,
)


@tla.jit
def _resident_pv_tiles(
    sync,
    bufs,
    q,
    q_l1,
    kv,
    resolved,
    weights,
    out,
    lse,
    guard,
    scale,
    task,
    tiles,
    input_banks,
    want_lse: tla.Constexpr[bool],
    indices,
    table,
    block_table,
    cu_q,
    used_kv,
    batch,
    q_span,
    table_width,
    pages,
    carried,
    carry_next,
    next_task,
    slot_base,
    cache_mode,
    causal: tla.Constexpr[bool],
    right_locks,
    guard_data,
    guard_written,
    prob_l0_free,
    right_ready,
    right_free,
    early_guard: tla.Constexpr[bool],
    stream_tiles: tla.Constexpr[bool],
    column_sums: tla.Constexpr[bool],
    split_startup: tla.Constexpr[bool],
    masked_cast: tla.Constexpr[bool],
    split_output: tla.Constexpr[bool],
    pair_descriptors: tla.Constexpr[bool],
    depth_ready=None,
    descriptor_mask: tla.Constexpr[bool] = False,
):
    split_first = split_startup
    if tla.const_expr(stream_tiles and masked_cast):
        # Light two-wave grids can unpack the first half during the second DMA.
        split_first = not carried
    if tla.const_expr(depth_ready is None):
        if not carried and not split_first:
            _mode2_prefetch_tile(
                sync,
                kv,
                resolved,
                input_banks,
                0,
                right_locks,
                cache_mode,
                pair_descriptors,
            )
            if tiles > 1:
                _mode2_prefetch_tile(
                    sync,
                    kv,
                    resolved + KV_BLOCK,
                    input_banks,
                    1,
                    right_locks,
                    cache_mode,
                    pair_descriptors,
                )
    next_visible = tla.as_numeric(0)
    for step in tla.range(tiles + (1 if early_guard else 2)):
        bank = step % 2
        if (step < tiles and (step >= 2 or not carried)) or (step >= tiles and carry_next):
            tile = step if step < tiles else step - tiles
            descriptors = resolved + tile * KV_BLOCK
            if tla.const_expr(descriptor_mask):
                pack_weights = tla.recast_ptr(descriptors, dtype=tla.Float32)
            else:
                pack_weights = weights + bank * KV_BLOCK
                with tla.vector():
                    _mode2_tile_weights(descriptors, pack_weights)
            interleaved_cast = None
            if tla.const_expr(masked_cast):
                if tla.const_expr(stream_tiles):
                    interleaved_cast = tla.Int32(1 if split_first and step < 2 else 0)
                else:
                    interleaved_cast = tla.Int32(1 if (early_guard or split_first) and step < 2 else 0)
            if tla.const_expr(depth_ready is not None):
                if step == 0:
                    _mode2_prime_high_wave(
                        sync,
                        bufs,
                        kv,
                        input_banks,
                        right_locks,
                        resolved,
                        weights,
                        slot_base,
                        cache_mode,
                        depth_ready,
                        pair_descriptors,
                    )
                else:
                    _mode2_pack_tile(
                        sync,
                        bufs,
                        input_banks,
                        pack_weights,
                        bank,
                        (slot_base + step) % KV_SLOTS,
                        right_locks,
                        cache_mode,
                        interleaved_cast,
                        descriptor_mask,
                    )
            else:
                if split_first and step == 0:
                    # Queue the left half's unpacking before gathering the right half.
                    with tla.vector():
                        _mode2_pack_half(
                            sync,
                            bufs,
                            input_banks[0],
                            input_banks[1],
                            sync.m_dq_rec0,
                            right_locks[0],
                            weights,
                            slot_base,
                            cache_mode,
                            kv,
                            resolved,
                            interleaved_cast,
                            pair_descriptors,
                        )
                else:
                    _mode2_pack_tile(
                        sync,
                        bufs,
                        input_banks,
                        pack_weights,
                        bank,
                        (slot_base + step) % KV_SLOTS,
                        right_locks,
                        cache_mode,
                        interleaved_cast,
                        descriptor_mask,
                    )
        if tla.const_expr(depth_ready is None):
            if split_first:
                if step == 0 and tiles > 1:
                    _mode2_prefetch_tile(
                        sync,
                        kv,
                        resolved + KV_BLOCK,
                        input_banks,
                        1,
                        right_locks,
                        cache_mode,
                        pair_descriptors,
                    )
        if step + 2 < tiles:
            _mode2_prefetch_tile(
                sync,
                kv,
                resolved + (step + 2) * KV_BLOCK,
                input_banks,
                bank,
                right_locks,
                cache_mode,
                pair_descriptors,
            )
        if stream_tiles:
            if carry_next and step + 2 == tiles:
                # The last current raw tile is already queued. Prepare the first
                # two tiles of the next query before the current pipeline drains.
                nseq, next_visible = _mode2_query_bounds(
                    next_task,
                    cu_q,
                    used_kv,
                    batch,
                    q_span,
                    table_width,
                    causal,
                    split_output,
                )
                _mode2_load_table(table, block_table, nseq, table_width)
                _mode2_resolve_query(
                    sync,
                    input_banks,
                    indices,
                    table,
                    resolved,
                    next_task * _MODE2_TOPK,
                    None,
                    2,
                    next_visible,
                    pages,
                    pair_descriptors,
                )
                _mode2_prefetch_tile(
                    sync,
                    kv,
                    resolved,
                    input_banks,
                    0,
                    right_locks,
                    cache_mode,
                    pair_descriptors,
                )
            if carry_next and step + 1 == tiles:
                _mode2_prefetch_tile(
                    sync,
                    kv,
                    resolved + KV_BLOCK,
                    input_banks,
                    1,
                    right_locks,
                    cache_mode,
                    pair_descriptors,
                )
        if step >= 1 and step <= tiles:
            if tla.const_expr(descriptor_mask):
                score_weights = tla.recast_ptr(resolved + (step - 1) * KV_BLOCK, dtype=tla.Float32)
            else:
                score_weights = weights + ((step - 1) % 2) * KV_BLOCK
            key_slot = (slot_base + step - 1) % KV_SLOTS
            if not column_sums or not carried or step != 1:
                if step % 2 == 0:
                    _mode2_qk(sync, bufs, q_l1, key_slot, True, prob_l0_free, step >= 2)
                else:
                    if tla.const_expr(depth_ready is not None):
                        if step == 1:
                            _mode2_qk(
                                sync,
                                bufs,
                                q_l1,
                                key_slot,
                                first_depth_ready=depth_ready,
                            )
                        else:
                            _mode2_qk(
                                sync,
                                bufs,
                                q_l1,
                                key_slot,
                                False,
                                prob_l0_free,
                                step >= 2,
                            )
                    else:
                        _mode2_qk(sync, bufs, q_l1, key_slot, False, prob_l0_free, step >= 2)
            native_online_softmax(
                sync,
                bufs,
                score_weights,
                scale,
                step == tiles,
                guard,
                True,
                first=step == 1,
                column_sums=column_sums,
                descriptor_mask=descriptor_mask,
            )
            if early_guard:
                if step == tiles:
                    # With one query per core, the guard is final before the last PV.
                    _store_decode_guard(guard, guard_data, guard_written)
        if stream_tiles:
            if carry_next and step == tiles:
                # The last V tile leaves its RoPE panel free once QK has read it.
                # Stage the next query there while the final value tiles run.
                with tla.cube():
                    tla.set_flag(sync.q_l0a_free)
                prefix = _mode2_query_prefix(bufs, (slot_base + tiles - 1) % KV_SLOTS, True)
                _mode2_fetch_query(sync, q_l1, prefix, q, next_task)
                _mode2_resolve_query(
                    sync,
                    input_banks,
                    indices,
                    table,
                    resolved + 2 * KV_BLOCK,
                    next_task * _MODE2_TOPK + 2 * KV_BLOCK,
                    None,
                    _MODE2_TOPK // KV_BLOCK - 2,
                    next_visible,
                    pages,
                    pair_descriptors,
                )
        if step >= 2:
            value_key_slot = (slot_base + step - 2) % KV_SLOTS
            final_step = step == tiles + 1 if not early_guard else False
            if split_output and final_step:
                if tla.const_expr(stream_tiles):
                    _mode2_value_tiles(
                        sync,
                        bufs,
                        value_key_slot,
                        False,
                        False,
                        prob_l0_free,
                        True,
                        right_ready,
                        right_free,
                    )
                elif tiles % 2 != 0:
                    _mode2_value_tiles(
                        sync,
                        bufs,
                        value_key_slot,
                        tiles == 1,
                        True,
                        prob_l0_free,
                        True,
                        right_ready,
                        right_free,
                    )
                else:
                    _mode2_value_tiles(
                        sync,
                        bufs,
                        value_key_slot,
                        False,
                        False,
                        prob_l0_free,
                        True,
                        right_ready,
                        right_free,
                    )
            elif (step % 2 != 0) != final_step:
                _mode2_value_tiles(
                    sync,
                    bufs,
                    value_key_slot,
                    step == 2,
                    True,
                    prob_l0_free,
                    final_step,
                )
            else:
                _mode2_value_tiles(
                    sync,
                    bufs,
                    value_key_slot,
                    step == 2,
                    False,
                    prob_l0_free,
                    final_step,
                )
            with tla.cube():
                _set_both_aiv(sync.kv_l1_free, tla.pipes.MTE1)
            if not early_guard:
                if final_step:
                    if tla.const_expr(not split_output):
                        iterate_bmm2_fixpipe(sync, bufs, Q_ROWS, start_output=True)
                    if column_sums and carry_next:
                        next_score_prefix = _mode2_query_prefix(bufs, (slot_base + tiles - 1) % KV_SLOTS, True)
                        _mode2_install_query(sync, bufs, next_score_prefix)
                        _mode2_qk(sync, bufs, q_l1, (slot_base + tiles) % KV_SLOTS)
                    if tla.const_expr(split_output):
                        _mode2_consume_output_halves(
                            sync,
                            bufs,
                            out,
                            lse,
                            task,
                            right_ready,
                            right_free,
                            want_lse,
                        )
                    else:
                        _csa_pv_update(
                            sync,
                            bufs,
                            out,
                            lse,
                            task,
                            Q_ROWS,
                            Q_ROWS // 2,
                            0,
                            tla.BFloat16,
                            True,
                            True,
                            False,
                            emit_lse=want_lse,
                        )

    if early_guard:
        # Normalize and store the left half while Cube finishes the right half.
        last_slot = (slot_base + tiles - 1) % KV_SLOTS
        if tiles % 2 != 0:
            _mode2_value_tiles(
                sync,
                bufs,
                last_slot,
                tiles == 1,
                True,
                prob_l0_free,
                True,
                right_ready,
                right_free,
            )
        else:
            _mode2_value_tiles(
                sync,
                bufs,
                last_slot,
                tiles == 1,
                False,
                prob_l0_free,
                True,
                right_ready,
                right_free,
            )
        with tla.cube():
            _set_both_aiv(sync.kv_l1_free, tla.pipes.MTE1)
        _mode2_consume_output_halves(sync, bufs, out, lse, task, right_ready, right_free, want_lse)


@tla.jit
def _mode2_query_range(
    sync,
    bufs,
    table,
    ids,
    resolved,
    weights,
    q_l1,
    guard,
    right_locks,
    guard_data,
    guard_written,
    prob_l0_free,
    right_ready,
    right_free,
    q,
    kv,
    indices,
    block_table,
    cu_q,
    used_kv,
    topk,
    sinks,
    out,
    lse,
    softmax_scale,
    query_rows,
    batch,
    q_span,
    pages,
    table_width,
    causal: tla.Constexpr[bool],
    has_sinks: tla.Constexpr[bool],
    has_topk_length: tla.Constexpr[bool],
    want_lse: tla.Constexpr[bool],
    resident_pv: tla.Constexpr[bool],
    stream_queries: tla.Constexpr[bool],
    early_guard: tla.Constexpr[bool],
    bypass_kv_cache: tla.Constexpr[bool],
    column_sums: tla.Constexpr[bool],
    split_startup: tla.Constexpr[bool],
    masked_cast: tla.Constexpr[bool],
    mixed_kv_cache: tla.Constexpr[bool],
    pair_descriptors: tla.Constexpr[bool],
    depth_ready=None,
    descriptor_mask: tla.Constexpr[bool] = False,
    packed_lengths: tla.Constexpr[bool] = False,
    phase: tla.Constexpr[int] = 0,
    context_policy: tla.Constexpr[int] = False,
    pipelined: tla.Constexpr[bool] = False,
    decoded: tla.Constexpr[bool] = False,
):
    dt = tla.BFloat16
    m = Q_ROWS
    rows = m // 2
    # Mode 5 keeps the FP8 unpacking used by mode 4 and admits selected physical rows to L2.
    cache_mode = tla.Int32(6 if context_policy == 2 else 5 if context_policy else 4 if bypass_kv_cache else 0)
    if tla.const_expr(mixed_kv_cache):
        # Keep L2 available to one in four blocks and reduce cache pressure
        # from the others' sparse reads.
        if tla.arch.block_idx() % 4 < 3:
            cache_mode = tla.Int32(4)
    # Both the resident-PV pass and its guarded online-softmax replay must assign
    # each row to the same Cube core, even when a phase starts mid-wave.
    stop = query_rows
    start = tla.as_numeric(0)
    if tla.const_expr(phase != 0):
        cut = _clamp_row_count(query_rows - used_kv[0] + _MODE2_TOPK - 1, query_rows)
        if tla.const_expr(phase == 1):
            stop = cut
        else:
            start = cut
    if tla.const_expr(packed_lengths and not want_lse and not has_sinks):
        if batch == 1 and query_rows > table_width * _MODE2_PAGE_SIZE:
            start = query_rows - table_width * _MODE2_PAGE_SIZE
        if tla.const_expr(phase == 0):
            if batch > 1 and q_span > table_width * _MODE2_PAGE_SIZE:
                stop = batch * table_width * _MODE2_PAGE_SIZE
    cores = tla.arch.block_num()
    first = start + (tla.arch.block_idx() + cores - start % cores) % cores
    if tla.const_expr(packed_lengths or phase == 2):
        if batch == 1:
            _mode2_load_table(table, block_table, 0, table_width)
    for work in tla.range(first, stop, tla.arch.block_num()):
        task = work
        if tla.const_expr(packed_lengths and not want_lse and not has_sinks and phase == 0):
            capacity = table_width * _MODE2_PAGE_SIZE
            if batch > 1 and q_span > capacity:
                # Right-aligned causal masking makes this prefix empty in every sequence.
                task = (work // capacity) * q_span + (q_span - capacity) + work % capacity
        seq, visible = _mode2_query_bounds(
            task,
            cu_q,
            used_kv,
            batch,
            q_span,
            table_width,
            causal,
            split_startup or (stream_queries and not mixed_kv_cache),
        )
        stream_tiles = resident_pv and stream_queries
        first_task = first
        core_count = tla.arch.block_num()
        carried = task != first_task if stream_tiles else False
        carry_next = task + core_count < query_rows if stream_tiles else False
        slot_base = ((task - first_task) // core_count * (_MODE2_TOPK // KV_BLOCK)) % KV_SLOTS if stream_tiles else 0
        count = tla.as_numeric(_MODE2_TOPK)
        if packed_lengths:
            count = _clamp_row_count(visible, _MODE2_TOPK)
        elif has_topk_length:
            count = _clamp_row_count(topk[task], _MODE2_TOPK)
        tiles = (count + KV_BLOCK - 1) // KV_BLOCK
        tiles = tiles if tiles > 0 else tla.as_numeric(1)
        prefix = _mode2_query_prefix(bufs, (slot_base + 2) % KV_SLOTS, carried)
        if not carried:
            _mode2_fetch_query(sync, q_l1, prefix, q, task)
        if not column_sums or not carried:
            _mode2_install_query(sync, bufs, prefix)
        if not carried:
            if tla.const_expr(packed_lengths or phase == 2):
                if batch != 1:
                    _mode2_load_table(table, block_table, seq, table_width)
            else:
                _mode2_load_table(table, block_table, seq, table_width)
        if tla.const_expr(pipelined):
            raw = tla.recast_ptr(bufs.ub_kv0, dtype=tla.UInt8)
            _mode2_resolve_query(
                sync,
                (raw,),
                indices,
                table,
                resolved,
                task * _MODE2_TOPK,
                count if has_topk_length else None,
                tiles,
                visible,
                pages,
                pair_descriptors,
            )
            _online_tiles(
                sync,
                bufs,
                q_l1,
                kv,
                resolved,
                weights,
                out,
                lse,
                sinks,
                softmax_scale,
                task,
                tiles,
                cache_mode,
                prob_l0_free,
                pair_descriptors,
                has_sinks,
                want_lse,
                decoded,
            )
        elif resident_pv:
            # Replay uses this FP32 tile buffer only after all prefetch banks drain.
            raw = tla.recast_ptr(bufs.ub_otmp_full, dtype=tla.UInt8)
            stride = KV_BLOCK // 4 * _MODE2_UB_RECORD_BYTES
            banks = (
                raw,
                raw + stride,
                raw + 2 * stride,
                tla.recast_ptr(bufs.ub_kv0, dtype=tla.UInt8),
            )
            if not carried:
                _mode2_resolve_query(
                    sync,
                    banks,
                    indices,
                    table,
                    resolved,
                    task * _MODE2_TOPK,
                    count if has_topk_length else None,
                    tiles,
                    visible,
                    pages,
                    pair_descriptors,
                )

            _resident_pv_tiles(
                sync,
                bufs,
                q,
                q_l1,
                kv,
                resolved,
                weights,
                out,
                lse,
                guard,
                softmax_scale,
                task,
                tiles,
                banks,
                want_lse,
                indices,
                table,
                block_table,
                cu_q,
                used_kv,
                batch,
                q_span,
                table_width,
                pages,
                carried,
                carry_next,
                task + core_count,
                slot_base,
                cache_mode,
                causal,
                right_locks,
                guard_data,
                guard_written,
                prob_l0_free,
                right_ready,
                right_free,
                early_guard,
                stream_tiles,
                column_sums,
                split_startup,
                masked_cast,
                (stream_tiles and not mixed_kv_cache) or (resident_pv and packed_lengths),
                pair_descriptors,
                depth_ready,
                descriptor_mask,
            )
        else:
            vec_init_from_sinks(sync, bufs, sinks, task, m, rows, dt, has_sinks=int(has_sinks))
            _mode2_stage_tile(
                sync,
                bufs,
                kv,
                indices,
                ids,
                table,
                resolved,
                weights,
                task * _MODE2_TOPK,
                _clamp_row_count(count, KV_BLOCK) if has_topk_length else None,
                visible,
                pages,
                0,
                cache_mode,
            )
            for tile in tla.range(tiles):
                slot = tile % 2
                last = tile + 1 == tiles
                _mode2_qk(sync, bufs, q_l1, slot)
                if not last:
                    next_slot = 1 - slot
                    pos = (tile + 1) * KV_BLOCK
                    _mode2_stage_tile(
                        sync,
                        bufs,
                        kv,
                        indices,
                        ids,
                        table,
                        resolved,
                        weights + next_slot * KV_BLOCK,
                        task * _MODE2_TOPK + pos,
                        _clamp_row_count(count - pos, KV_BLOCK) if has_topk_length else None,
                        visible,
                        pages,
                        next_slot,
                        cache_mode,
                    )
                _mode2_softmax(
                    sync,
                    bufs,
                    weights + slot * KV_BLOCK,
                    softmax_scale,
                    last,
                    guard,
                    False,
                )
                wait_p_ready(sync)
                for seg in static_range(V_SEGS):
                    iterate_bmm2_seg(
                        sync,
                        bufs,
                        seg,
                        slot,
                        m,
                        dt,
                        single_p_l1=True,
                        key_columns=_MODE2_QUERY_DIM,
                    )
                iterate_bmm2_fixpipe(sync, bufs, m, start_output=tile == 0)
                _csa_pv_update(
                    sync,
                    bufs,
                    out,
                    lse,
                    task,
                    m,
                    rows,
                    0,
                    dt,
                    tile == 0,
                    last,
                    False,
                    emit_lse=want_lse,
                )
        if not carry_next:
            with tla.cube():
                tla.set_flag(sync.q_l0a_free)


@tla.kernel
def sparse_flash_mla_quant_mode2_kernel(
    q: tla.Tensor,
    kv: tla.Tensor,
    indices: tla.Tensor,
    block_table: tla.Tensor,
    cu_q: tla.Tensor,
    used_kv: tla.Tensor,
    topk: tla.Tensor,
    sinks: tla.Tensor,
    out: tla.Tensor,
    lse: tla.Tensor,
    guard_ws: tla.Tensor,
    softmax_scale: tla.Float32,
    query_rows: tla.Int32,
    batch: tla.Int32,
    q_span: tla.Int32,
    pages: tla.Int32,
    table_width: tla.Int32,
    causal: tla.Constexpr[bool],
    has_sinks: tla.Constexpr[bool],
    has_topk_length: tla.Constexpr[bool],
    want_lse: tla.Constexpr[bool],
    stream_queries: tla.Constexpr[bool] = False,
    early_guard: tla.Constexpr[bool] = False,
    bypass_kv_cache: tla.Constexpr[bool] = False,
    column_sums: tla.Constexpr[bool] = False,
    split_startup: tla.Constexpr[bool] = False,
    masked_cast: tla.Constexpr[bool] = False,
    mixed_kv_cache: tla.Constexpr[bool] = False,
    pair_descriptors: tla.Constexpr[bool] = False,
    descriptor_mask: tla.Constexpr[bool] = False,
    packed_lengths: tla.Constexpr[bool] = False,
    context_policy: tla.Constexpr[int] = False,
):
    dt = tla.BFloat16
    m = Q_ROWS
    bufs = alloc_buffers(
        dt,
        kv_pad=4,
        kv_raw_pad=5,
        stat_pad=VL,
        one_ub_score=True,
        keep_q=True,
        single_p_l1=True,
        query_columns=_MODE2_QUERY_DIM - D_CHUNK,
        key_columns=_MODE2_QUERY_DIM,
    )
    sync = declare_sync(need_fused_dequant=True, direct_kv=True)
    table = tla.allocate(_MODE2_MAX_PAGES_PER_SEQ, tla.Int32, tla.AddressSpace.ub, 256)
    ids = tla.allocate(KV_BLOCK, tla.Int32, tla.AddressSpace.ub, 256)
    resolved = tla.allocate(_MODE2_TOPK, tla.UInt32, tla.AddressSpace.ub, 256)
    weights = tla.allocate(2 * KV_BLOCK, tla.Float32, tla.AddressSpace.ub, 256)
    q_l1 = tla.make_tensor(
        bufs.l1_q,
        tla.make_layout_with_tag((m, _MODE2_QUERY_DIM - D_CHUNK), dt, tla.arch.zN),
    )
    prob_l0_free = tla.flag("mode2_prob_l0_free", tla.pipes.CUBE, tla.pipes.MTE1, id=6)
    init_sync(sync)
    with tla.cube():
        tla.set_flag(prob_l0_free)
        _set_both_aiv(sync.p_free, tla.pipes.MTE1)
        for _ in static_range(KV_SLOTS):
            _set_both_aiv(sync.kv_l1_free, tla.pipes.MTE1)

    guard = tla.allocate(64, tla.Int32, tla.AddressSpace.ub, 256)
    right_locks = (
        tla.mutex("mode2_raw_right_even", id=13),
        tla.mutex("mode2_raw_right_odd", id=14),
    )
    high_single_wave = early_guard and not split_startup and not has_topk_length
    depth_ready = tla.cross_flag("mode2_wide_initial", mode=4) if high_single_wave else None
    guard_written = tla.cross_flag("mode2_range_written", mode=4)
    guard_visible = tla.cross_flag("mode2_range_visible", mode=4)
    # The split stores interfere with the high-occupancy L2 policy.
    split_output = packed_lengths or early_guard or (stream_queries and not mixed_kv_cache)
    right_ready = tla.cross_flag("mode2_output_right_ready", mode=4) if split_output else None
    right_free = tla.cross_flag("mode2_output_right_free", mode=4) if split_output else None
    if right_free is not None:
        with tla.vector():
            _set_both_aiv(right_free, tla.pipes.VECTOR)
    with tla.vector():
        guard_view = _vector_tensor(guard, 64, 1)
        with tla.vec.func(mode="simd"):
            guard_view.store(tla.full(0, dtype=tla.Int32))
            tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)
    guard_data = guard_ws.ptr + tla.arch.block_idx() * 16
    if tla.const_expr(packed_lengths):
        if batch == 1 and used_kv[0] >= _MODE2_TOPK + 2 * tla.arch.block_num():
            _mode2_query_range(
                sync,
                bufs,
                table,
                ids,
                resolved,
                weights,
                q_l1,
                guard,
                right_locks,
                guard_data,
                guard_written,
                prob_l0_free,
                right_ready,
                right_free,
                q,
                kv,
                indices,
                block_table,
                cu_q,
                used_kv,
                topk,
                sinks,
                out,
                lse,
                softmax_scale,
                query_rows,
                batch,
                q_span,
                pages,
                table_width,
                causal,
                has_sinks,
                has_topk_length,
                want_lse,
                True,
                stream_queries,
                early_guard,
                bypass_kv_cache,
                column_sums,
                split_startup,
                masked_cast,
                mixed_kv_cache,
                pair_descriptors,
                depth_ready,
                descriptor_mask,
                packed_lengths,
                phase=1,
                context_policy=context_policy,
            )
            _mode2_query_range(
                sync,
                bufs,
                table,
                ids,
                resolved,
                weights,
                q_l1,
                guard,
                right_locks,
                guard_data,
                guard_written,
                prob_l0_free,
                right_ready,
                right_free,
                q,
                kv,
                indices,
                block_table,
                cu_q,
                used_kv,
                topk,
                sinks,
                out,
                lse,
                softmax_scale,
                query_rows,
                batch,
                q_span,
                pages,
                table_width,
                causal,
                has_sinks,
                False,
                want_lse,
                True,
                True,
                False,
                True,
                True,
                False,
                False,
                False,
                False,
                None,
                descriptor_mask,
                False,
                phase=2,
                context_policy=context_policy,
            )
        else:
            _mode2_query_range(
                sync,
                bufs,
                table,
                ids,
                resolved,
                weights,
                q_l1,
                guard,
                right_locks,
                guard_data,
                guard_written,
                prob_l0_free,
                right_ready,
                right_free,
                q,
                kv,
                indices,
                block_table,
                cu_q,
                used_kv,
                topk,
                sinks,
                out,
                lse,
                softmax_scale,
                query_rows,
                batch,
                q_span,
                pages,
                table_width,
                causal,
                has_sinks,
                has_topk_length,
                want_lse,
                True,
                stream_queries,
                early_guard,
                bypass_kv_cache,
                column_sums,
                split_startup,
                masked_cast,
                mixed_kv_cache,
                pair_descriptors,
                depth_ready,
                descriptor_mask,
                packed_lengths,
                context_policy=context_policy,
            )
    else:
        _mode2_query_range(
            sync,
            bufs,
            table,
            ids,
            resolved,
            weights,
            q_l1,
            guard,
            right_locks,
            guard_data,
            guard_written,
            prob_l0_free,
            right_ready,
            right_free,
            q,
            kv,
            indices,
            block_table,
            cu_q,
            used_kv,
            topk,
            sinks,
            out,
            lse,
            softmax_scale,
            query_rows,
            batch,
            q_span,
            pages,
            table_width,
            causal,
            has_sinks,
            has_topk_length,
            want_lse,
            True,
            stream_queries,
            early_guard,
            bypass_kv_cache,
            column_sums,
            split_startup,
            masked_cast,
            mixed_kv_cache,
            pair_descriptors,
            depth_ready,
            descriptor_mask,
            packed_lengths,
            context_policy=context_policy,
        )
    if not early_guard:
        _store_decode_guard(guard, guard_data, guard_written)
    _wait_decode_guard(guard_written, guard_visible)
    flags = _vector_tensor(tla.recast_ptr(guard_data, dtype=tla.Int32), 16, 1)
    if flags[0] | flags[8] != 0:
        # The online range guard covers large peak shifts and sparse holes. Replay the
        # affected core with direct per-tile BF16 weights.
        _mode2_query_range(
            sync,
            bufs,
            table,
            ids,
            resolved,
            weights,
            q_l1,
            guard,
            right_locks,
            guard_data,
            guard_written,
            prob_l0_free,
            right_ready,
            right_free,
            q,
            kv,
            indices,
            block_table,
            cu_q,
            used_kv,
            topk,
            sinks,
            out,
            lse,
            softmax_scale,
            query_rows,
            batch,
            q_span,
            pages,
            table_width,
            causal,
            has_sinks,
            has_topk_length,
            want_lse,
            False,
            stream_queries,
            False,
            bypass_kv_cache,
            False,
            False,
            False,
            False,
            False,
            packed_lengths=packed_lengths,
            context_policy=context_policy,
        )


@tla.kernel
def online_attention_kernel(
    q: tla.Tensor,
    kv: tla.Tensor,
    indices: tla.Tensor,
    block_table: tla.Tensor,
    cu_q: tla.Tensor,
    used_kv: tla.Tensor,
    topk: tla.Tensor,
    sinks: tla.Tensor,
    out: tla.Tensor,
    lse: tla.Tensor,
    guard_ws: tla.Tensor,
    softmax_scale: tla.Float32,
    query_rows: tla.Int32,
    batch: tla.Int32,
    q_span: tla.Int32,
    pages: tla.Int32,
    table_width: tla.Int32,
    causal: tla.Constexpr[bool],
    has_sinks: tla.Constexpr[bool],
    has_topk_length: tla.Constexpr[bool],
    want_lse: tla.Constexpr[bool],
    stream_queries: tla.Constexpr[bool] = False,
    early_guard: tla.Constexpr[bool] = False,
    bypass_kv_cache: tla.Constexpr[bool] = False,
    column_sums: tla.Constexpr[bool] = False,
    split_startup: tla.Constexpr[bool] = False,
    masked_cast: tla.Constexpr[bool] = False,
    mixed_kv_cache: tla.Constexpr[bool] = False,
    pair_descriptors: tla.Constexpr[bool] = False,
    descriptor_mask: tla.Constexpr[bool] = False,
    packed_lengths: tla.Constexpr[bool] = False,
    context_policy: tla.Constexpr[int] = False,
    decoded: tla.Constexpr[bool] = False,
):
    sync, bufs, table, resolved, weights, q_l1, prob_l0_free, table_right = _pipeline_buffers()
    _mode2_query_range(
        sync,
        bufs,
        table,
        None,
        resolved,
        weights,
        q_l1,
        None,
        (table_right,),
        None,
        None,
        prob_l0_free,
        None,
        None,
        q,
        kv,
        indices,
        block_table,
        cu_q,
        used_kv,
        topk,
        sinks,
        out,
        lse,
        softmax_scale,
        query_rows,
        batch,
        q_span,
        pages,
        table_width,
        causal,
        has_sinks,
        has_topk_length,
        want_lse,
        False,
        stream_queries,
        False,
        bypass_kv_cache,
        False,
        split_startup,
        False,
        mixed_kv_cache,
        pair_descriptors,
        packed_lengths=packed_lengths,
        pipelined=True,
        context_policy=context_policy,
        decoded=decoded,
    )


def _plan_mode2(
    rows,
    batch,
    q_span,
    width,
    pool_pages,
    addressable_pages,
    cores,
    *,
    causal=True,
    has_topk=False,
    has_sinks=False,
    want_lse=False,
    packed_causal_topk=False,
    has_destination=False,
    context_policy=False,
    resident_prefill=False,
):
    blocks = min(cores, rows)
    waves = (rows + blocks - 1) // blocks
    packed_lengths = (
        packed_causal_topk
        and causal
        and not has_topk
        and (rows >= 1024 or width * _MODE2_PAGE_SIZE < _MODE2_TOPK)
        and width * _MODE2_PAGE_SIZE < (q_span or rows) + _MODE2_TOPK
        and width <= 80
    )
    stream_queries = not has_topk and not packed_lengths and waves >= 2
    # Start dequantization sooner on lightly occupied single waves.
    split_startup = (waves == 1 and rows < cores) or (packed_lengths and batch == 1)
    # Two waves reuse cached KV. Longer streams bypass L2 for the sparse gathers.
    bypass_kv_cache = stream_queries and waves >= 3
    if stream_queries:
        # Use the fewest cores that can finish in the same number of waves.
        blocks = (rows + waves - 1) // waves
    # Shorten the initial decode for single waves with the full TOPK.
    # Two waves benefit from predicated casts while the Cube grid has spare capacity.
    full_topk_single_wave = not has_topk and waves == 1
    light_two_wave = stream_queries and waves == 2 and 4 * blocks <= 3 * cores
    masked_cast = full_topk_single_wave or light_two_wave or (packed_lengths and batch == 1)
    mixed_kv_cache = stream_queries and waves == 2 and not light_two_wave
    # Moving address arithmetic to Vector helps when the sparse read is
    # latency-bound. A fuller grid benefits more from the shorter resolver.
    pair_descriptors = (
        not has_topk
        and (packed_lengths or split_startup or (light_two_wave and 3 * blocks <= 2 * cores))
        and addressable_pages * _MODE2_PAGE_SIZE * (_MODE2_RECORD_BYTES // 16) <= (1 << 31)
    )
    # All bytes of the invalid descriptor are 0xff. The record pack can
    # test its highest byte directly when live physical rows stay below it.
    decoded = (
        width <= 16
        and batch <= 20
        and pool_pages <= batch * width
        and q_span > 0
        and packed_lengths
        and not resident_prefill
        and packed_causal_topk
        and causal
        and not has_topk
        and not has_sinks
        and not want_lse
    )
    if decoded:
        pair_descriptors = False
    descriptor_mask = (
        not pair_descriptors and (packed_lengths or mixed_kv_cache or bypass_kv_cache)
    ) and addressable_pages * _MODE2_PAGE_SIZE <= 0xFF000000
    resident_decode = (
        not has_destination
        and q_span == 6
        and (width - 1) * _MODE2_PAGE_SIZE + 1 >= _MODE2_TOPK + q_span - 1
        and packed_causal_topk
        and causal
        and not has_topk
        and not has_sinks
        and not want_lse
    )
    constants = (
        causal,
        has_sinks,
        has_topk or packed_lengths,
        want_lse,
        stream_queries,
        waves == 1,
        bypass_kv_cache,
        packed_lengths or (stream_queries and (waves <= 2 or (q_span or rows) >= 1024)),
        split_startup,
        masked_cast,
        mixed_kv_cache,
        pair_descriptors,
        descriptor_mask,
        packed_lengths,
        context_policy,
    )
    kernel = sparse_flash_mla_quant_mode2_kernel if resident_prefill or resident_decode else online_attention_kernel
    if decoded:
        constants += (True,)
    return blocks, packed_lengths, decoded, kernel, constants


def _prefill_warmup_plans(max_rows, max_spans, width, pages, cores):
    from .qsfa_page_group import uses_grouped_translation

    plans = {}

    def add(rows, spans, span):
        _, _, _, kernel, constants = _plan_mode2(rows, spans, span, width, pages, pages, cores)
        signature = (id(kernel), constants, uses_grouped_translation(rows, span))
        current = plans.get(signature)
        if current is None or rows < current[0]:
            plans[signature] = (rows, spans, span)

    # A regular batch has equal spans. An irregular batch sets q_span to zero
    # in the live planner, so one two-span layout covers each such row count.
    for spans in range(1, min(max_spans, max_rows) + 1):
        for span in range(1, max_rows // spans + 1):
            add(spans * span, spans, span)
    if max_spans >= 2:
        for rows in range(3, max_rows + 1):
            add(rows, 2, 0)
    return plans


def precompile_glm54_qsfa(kv, width, max_rows, max_spans, scale):
    """Prepare the resolver and attention executables reachable by GLM PCP prefill."""
    device = kv.device
    plans = _prefill_warmup_plans(max_rows, max_spans, width, kv.shape[0], _cube_cores(device))
    for rows, spans, span in plans.values():
        lengths = (span,) * spans if span else (1, rows - 1)
        query = torch.empty((rows, Q_ROWS, _MODE2_QUERY_DIM), dtype=torch.bfloat16, device=device)
        indices = torch.empty((rows, _MODE2_TOPK), dtype=torch.int32, device=device)
        table = torch.empty((spans, width), dtype=torch.int32, device=device)
        starts = torch.empty((spans + 1,), dtype=torch.int32, device=device)
        kv_lengths = torch.empty((spans,), dtype=torch.int32, device=device)
        _run_quant_mode2(
            query,
            kv,
            indices,
            table,
            starts,
            None,
            kv_lengths,
            None,
            None,
            scale,
            3,
            False,
            False,
            query_offsets_cpu=(0, *accumulate(lengths)),
            compile_only=True,
        )
    return len(plans)


def _run_quant_mode2(
    q,
    kv,
    indices,
    table,
    cu_q,
    q_lengths,
    kv_lengths,
    topk,
    sinks,
    scale,
    mask,
    want_lse,
    packed_causal_topk,
    *,
    destination=None,
    context_policy=False,
    resident_prefill=False,
    aligned=None,
    query_offsets_cpu=None,
    compile_only=False,
):
    if compile_only and packed_causal_topk:
        raise ValueError("compile_only supports the live GLM prefill path with packed_causal_topk=False")
    _check_tensor("q", q, torch.bfloat16, 3)
    if tuple(q.shape[1:]) != (Q_ROWS, _MODE2_QUERY_DIM):
        raise ValueError("quant_mode=2 requires BF16 q [T, 64, 576]")
    if (
        kv is None
        or kv.dtype not in (torch.uint8, torch.float8_e4m3fn)
        or kv.ndim != 4
        or tuple(kv.shape[1:]) != (_MODE2_PAGE_SIZE, 1, _MODE2_RECORD_BYTES)
        or not kv.is_contiguous()
        or not 0 < kv.shape[0] < (1 << 32) // _MODE2_PAGE_SIZE
    ):
        raise ValueError("quant_mode=2 requires contiguous FP8/uint8 ori_kv [pages, 128, 1, 656]")
    _check_tensor("ori_block_table", table, torch.int32, 2)
    batch, width = table.shape
    if not 0 < width <= 8192:
        raise ValueError("quant_mode=2 requires 1-8192 page-table columns")
    _check_tensor("seqused_ori_kv", kv_lengths, torch.int32, 1)
    if kv_lengths.numel() != batch:
        raise ValueError("seqused_ori_kv must have one length per sequence")
    rows = q.shape[0]
    _check_tensor("ori_sparse_indices", indices, torch.int32)
    if tuple(indices.shape) not in ((rows, _MODE2_TOPK), (rows, 1, _MODE2_TOPK)):
        raise ValueError("quant_mode=2 requires ori_sparse_indices [T, 2048] or [T, 1, 2048]")
    if topk is not None:
        _check_tensor("ori_topk_length", topk, torch.int32)
        if tuple(topk.shape) not in ((rows,), (rows, 1)):
            raise ValueError("ori_topk_length must have one length per query")
    if sinks is not None:
        _check_tensor("sinks", sinks, torch.float32, 1)
        if sinks.numel() != Q_ROWS:
            raise ValueError("sinks must have one value per query head")
    if cu_q is not None:
        _check_tensor("cu_seqlens_q", cu_q, torch.int32, 1)
        if cu_q.numel() != batch + 1:
            raise ValueError("cu_seqlens_q must have B+1 offsets, starting at zero")
    else:
        _check_tensor("seqused_q", q_lengths, torch.int32, 1)
        if q_lengths.numel() != batch:
            raise ValueError("seqused_q must have one length per sequence")
    device = q.device
    if device.type != "npu" or any(
        tensor is not None and tensor.device != device
        for tensor in (kv, indices, table, cu_q, q_lengths, kv_lengths, topk, sinks)
    ):
        raise ValueError("quant_mode=2 inputs must be on the same NPU device")
    if query_offsets_cpu is not None:
        if cu_q is None or len(query_offsets_cpu) != batch + 1:
            raise ValueError("host query offsets require matching B+1 device offsets")
        offsets = tuple(query_offsets_cpu)
    elif cu_q is None:
        cu_q, offsets = _build_cu_impl(None, q_lengths, batch, None, device)
    else:
        cu_q, offsets = _build_cu(cu_q, None, batch, None, device)
    if offsets[0] != 0 or offsets[-1] != rows or any(a > b for a, b in zip(offsets, offsets[1:])):
        raise ValueError("query offsets must be nondecreasing and span all T rows")
    q_span = offsets[1] if batch and all(offset == i * offsets[1] for i, offset in enumerate(offsets)) else 0
    # The page capacity admits a potential full-TopK stream. Resolution uses live KV lengths.
    if (
        destination is None
        and packed_causal_topk
        and mask == 3
        and topk is None
        and sinks is None
        and not want_lse
        and (q_span in (4096, 8192) or (batch <= 20 and 1024 <= q_span <= 8192))
        and width * _MODE2_PAGE_SIZE >= q_span + _MODE2_TOPK - 1
        and 0 < kv.shape[0] <= min(163840, batch * width)
    ):
        if batch <= 20:
            from .qsfa_online_prefill import run_prefill

            return run_prefill(q, kv, indices, table, kv_lengths, q_span, scale)
        from .long_attention import _run_quant_mode2 as run_predecoded

        return run_predecoded(q, kv, indices, table, cu_q, None, kv_lengths, None, None, scale, mask, False, True)
    if (
        destination is None
        and q_span == 6
        and 18 <= width <= 1024
        and packed_causal_topk
        and mask == 3
        and topk is None
        and sinks is None
        and not want_lse
    ):
        from .qsfa_tile_attention import _run_quant_mode2 as tile_attention

        return tile_attention(q, kv, indices, table, cu_q, None, kv_lengths, None, None, scale, 3, False, True)
    if destination is None:
        out = torch.empty((rows, Q_ROWS, HEAD_DIM), dtype=q.dtype, device=device)
    else:
        if (
            destination.shape != (rows, Q_ROWS, HEAD_DIM)
            or destination.dtype != q.dtype
            or destination.device != device
            or not destination.is_contiguous()
        ):
            raise ValueError("expected contiguous output slice matching query device and dtype")
        out = destination
    lse = torch.empty((1, rows, Q_ROWS), dtype=torch.float32, device=device) if want_lse else _zero_len(device)
    if rows == 0:
        return out, lse
    scale = HEAD_DIM**-0.5 if scale is None else float(scale)
    # The kernel uses flat pointers and receives the live extents at launch.
    # Changing batch size, KV pool size or page-table width reuses the executable.
    dummy = _dummy(device, torch.float32) if sinks is None or not want_lse else None
    addressable_pages = kv.shape[0] if aligned is None else aligned.shape[0]
    cores = _cube_cores(device)
    blocks, packed_lengths, decoded, kernel, constants = _plan_mode2(
        rows,
        batch,
        q_span,
        width,
        kv.shape[0],
        addressable_pages,
        cores,
        causal=mask == 3,
        has_topk=topk is not None,
        has_sinks=sinks is not None,
        want_lse=bool(want_lse),
        packed_causal_topk=packed_causal_topk,
        has_destination=destination is not None,
        context_policy=context_policy,
        resident_prefill=resident_prefill,
    )
    if decoded:
        from .qsfa_short_pool import prepare

        indices, native_kv = prepare(indices, table, kv_lengths, q_span, kv)
    else:
        from .qsfa_page_group import resolve

        indices = resolve(
            indices, table, cu_q, kv_lengths, q_span, addressable_pages, mask == 3, compile_only=compile_only
        )
        native_kv = kv.view(torch.uint8) if aligned is None else aligned
    guard_ws = torch.empty((blocks, 16), dtype=torch.float32, device=device)
    inputs = (
        q,
        native_kv,
        indices,
        table,
        cu_q,
        kv_lengths,
        topk if topk is not None else kv_lengths,
        sinks if sinks is not None else dummy,
        out,
        lse if want_lse else dummy,
        guard_ws,
    )
    scalars = (
        tla.Float32(scale),
        tla.Int32(rows),
        tla.Int32(batch),
        tla.Int32(q_span),
        tla.Int32(addressable_pages),
        tla.Int32(width),
    )
    key = (id(kernel), str(device), constants)
    executor, args = launch_args(
        _EXECUTOR_CACHE,
        key,
        kernel,
        inputs,
        scalars,
        constants,
        NPU_ARCH,
        _EXECUTOR_CACHE_LIMIT,
    )
    if not compile_only:
        executor(*args, block_num=blocks)
    if packed_lengths and batch > 1 and not want_lse and sinks is None and q_span > width * _MODE2_PAGE_SIZE:
        out.view(batch, q_span, Q_ROWS, HEAD_DIM)[:, : q_span - width * _MODE2_PAGE_SIZE].zero_()
    if packed_lengths and batch == 1 and not want_lse and sinks is None and rows > width * _MODE2_PAGE_SIZE:
        out[: rows - width * _MODE2_PAGE_SIZE].zero_()
    return out, lse


def run(
    q,
    quant_mode,
    ori_kv=None,
    cmp_kv=None,
    ori_sparse_indices=None,
    cmp_sparse_indices=None,
    ori_block_table=None,
    cmp_block_table=None,
    cu_seqlens_q=None,
    cu_seqlens_ori_kv=None,
    cu_seqlens_cmp_kv=None,
    seqused_q=None,
    seqused_ori_kv=None,
    seqused_cmp_kv=None,
    cmp_residual_kv=None,
    ori_topk_length=None,
    cmp_topk_length=None,
    sinks=None,
    metadata=None,
    rope_head_dim=None,
    softmax_scale=None,
    cmp_ratio=1,
    ori_mask_mode=0,
    cmp_mask_mode=0,
    ori_win_left=-1,
    ori_win_right=-1,
    layout_q="BSND",
    layout_kv="BSND",
    topk_value_mode=1,
    return_softmax_lse=False,
    packed_causal_topk=False,
    *,
    query_offsets_cpu=None,
):
    """Run quant_mode=2 on the current NPU stream.

    Mode 2 takes TND BF16 queries of width 576 and one paged FP8 KV head.
    Each 128-token page contains 656-byte records with 512 E4M3FN NoPE
    bytes, 64 BF16 RoPE values and four FP32 scales for 128 NoPE values each.
    Only the 512 NoPE values contribute to the output. The logical top-k
    indices may be padded with -1. Set packed_causal_topk only when valid
    entries occupy the first min(visible KV length, 2048) slots or fewer,
    with all remaining slots set to -1. TND query offsets include the initial zero.
    """
    if int(quant_mode) == 2:
        if layout_q != "TND" or layout_kv not in ("PA_BBND", "PA_BSND"):
            raise NotImplementedError("quant_mode=2 requires TND query and paged KV")
        if (
            any(
                tensor is not None
                for tensor in (
                    cmp_kv,
                    cmp_sparse_indices,
                    cmp_block_table,
                    cu_seqlens_cmp_kv,
                    seqused_cmp_kv,
                    cmp_residual_kv,
                    cmp_topk_length,
                )
            )
            or int(cmp_ratio) != 1
            or int(cmp_mask_mode) != 0
        ):
            raise NotImplementedError("quant_mode=2 supports one original sparse KV input")
        if int(ori_mask_mode) not in (0, 3) or int(topk_value_mode) != 1:
            raise NotImplementedError("quant_mode=2 requires logical top-k and mask mode 0 or 3")
        if rope_head_dim is not None and int(rope_head_dim) != ROPE_DIM:
            raise NotImplementedError("only rope_head_dim=64 is implemented")
        result = _run_quant_mode2(
            q,
            ori_kv,
            ori_sparse_indices,
            ori_block_table,
            cu_seqlens_q,
            seqused_q,
            seqused_ori_kv,
            ori_topk_length,
            sinks,
            softmax_scale,
            int(ori_mask_mode),
            bool(return_softmax_lse),
            bool(packed_causal_topk),
            query_offsets_cpu=query_offsets_cpu,
        )
        if return_softmax_lse:
            from .qsfa_empty_lse import mask_empty_spans

            mask_empty_spans(result[1], cu_seqlens_q, seqused_q, seqused_ori_kv, ori_block_table, ori_mask_mode)
        return result
    raise NotImplementedError("this kernel implements quant_mode=2")
