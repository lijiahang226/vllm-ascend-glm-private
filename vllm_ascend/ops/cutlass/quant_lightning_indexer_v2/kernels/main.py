"""Core main-kernel implementation for QLI V2."""

from __future__ import annotations

import catlass.tla as tla

from .metadata import CONTROL_SLOT_COUNT, QUERY_ROWS
from .s1 import qli_v2_s1_6q256_arena_body, s1_arena_bytes
from .s1_role import qli_v2_s1_role_body
from .topk import (
    LD_ARENA_BYTES,
    TOPK_ARENA_BYTES,
    qli_v2_ld_body,
    qli_v2_topk_body,
)

INIT_STAGE = 2048
INIT_IDX_OFFSET = 0
INIT_VAL_OFFSET = INIT_IDX_OFFSET + INIT_STAGE * 4
INIT_PIDX_OFFSET = INIT_VAL_OFFSET + INIT_STAGE * 2
INIT_PBITS_OFFSET = INIT_PIDX_OFFSET + INIT_STAGE * 4
INIT_ARENA_BYTES = INIT_PBITS_OFFSET + INIT_STAGE * 2


@tla.jit
def qli_v2_single_init(
    out_idx: tla.Tensor,  # i32 [rows, out_stride]
    out_val: tla.Tensor,  # bf16 [rows, out_stride]
    part_idx: tla.Tensor,  # i32 [slot_rows, part_stride]
    part_bits: tla.Tensor,  # u16 [slot_rows, part_stride]
    arena,  # UInt8 UB base
    rows: tla.Constexpr[int],
    out_stride: tla.Constexpr[int],
    part_stride: tla.Constexpr[int],
    live_slot_rows,
) -> None:
    """Fill all output/partial rows with the invalid pair through UB DMA."""
    idx_ptr = tla.recast_ptr(arena + INIT_IDX_OFFSET, dtype=tla.Int32)
    val_ptr = tla.recast_ptr(arena + INIT_VAL_OFFSET, dtype=tla.BFloat16)
    pidx_ptr = tla.recast_ptr(arena + INIT_PIDX_OFFSET, dtype=tla.Int32)
    pbits_ptr = tla.recast_ptr(arena + INIT_PBITS_OFFSET, dtype=tla.UInt16)

    idx_stage = tla.make_tensor(
        idx_ptr, tla.make_layout(tla.make_shape(INIT_STAGE), tla.make_stride(1))
    )
    val_stage = tla.make_tensor(
        val_ptr, tla.make_layout(tla.make_shape(INIT_STAGE), tla.make_stride(1))
    )
    pidx_stage = tla.make_tensor(
        pidx_ptr, tla.make_layout(tla.make_shape(INIT_STAGE), tla.make_stride(1))
    )
    pbits_stage = tla.make_tensor(
        pbits_ptr, tla.make_layout(tla.make_shape(INIT_STAGE), tla.make_stride(1))
    )

    with tla.vec.func(mode="simt", thread_block_dim=256):
        fill_tid, _, _ = tla.arch.thread_idx()
        for fill_pos in tla.range(fill_tid, INIT_STAGE, 256):
            idx_stage[fill_pos] = tla.Int32(-1)
            pidx_stage[fill_pos] = tla.Int32(-1)
            val_stage[fill_pos] = tla.Float32(float("-inf")).to(
                tla.BFloat16
            )
            pbits_stage[fill_pos] = tla.Int16(-128).bitcast(tla.UInt16)
    tla.pipe_barrier(tla.pipes.ALL)

    sub_num = tla.arch.sub_block_num().to(tla.Int32)
    aiv = tla.arch.block_idx() * sub_num + tla.arch.sub_block_idx()
    aiv_total = tla.arch.block_num() * sub_num
    aiv64 = aiv.to(tla.Int64)
    total64 = aiv_total.to(tla.Int64)

    for row in tla.range(aiv, rows, aiv_total):
        row64 = row.to(tla.Int64)
        for obase in tla.range(0, out_stride, INIT_STAGE):
            ocount = out_stride - obase
            if ocount > INIT_STAGE:
                ocount = INIT_STAGE
            gm_idx = tla.make_tensor(
                out_idx.ptr + row64 * tla.Int64(out_stride) + obase.to(tla.Int64),
                tla.make_layout(tla.make_shape(ocount), tla.make_stride(1)),
            )
            gm_val = tla.make_tensor(
                out_val.ptr + row64 * tla.Int64(out_stride) + obase.to(tla.Int64),
                tla.make_layout(tla.make_shape(ocount), tla.make_stride(1)),
            )
            tla.copy(
                gm_idx,
                tla.tile_view(
                    idx_stage, tla.make_shape(ocount), tla.make_coord(0)
                ),
            )
            tla.copy(
                gm_val,
                tla.tile_view(
                    val_stage, tla.make_shape(ocount), tla.make_coord(0)
                ),
            )
    for slot_row in tla.range(aiv, live_slot_rows, aiv_total):
        sr64 = slot_row.to(tla.Int64)
        for sbase in tla.range(0, part_stride, INIT_STAGE):
            scount = part_stride - sbase
            if scount > INIT_STAGE:
                scount = INIT_STAGE
            gm_pidx = tla.make_tensor(
                part_idx.ptr + sr64 * tla.Int64(part_stride) + sbase.to(tla.Int64),
                tla.make_layout(tla.make_shape(scount), tla.make_stride(1)),
            )
            gm_pbits = tla.make_tensor(
                part_bits.ptr + sr64 * tla.Int64(part_stride) + sbase.to(tla.Int64),
                tla.make_layout(tla.make_shape(scount), tla.make_stride(1)),
            )
            tla.copy(
                gm_pidx,
                tla.tile_view(
                    pidx_stage, tla.make_shape(scount), tla.make_coord(0)
                ),
            )
            tla.copy(
                gm_pbits,
                tla.tile_view(
                    pbits_stage, tla.make_shape(scount), tla.make_coord(0)
                ),
            )
    tla.pipe_barrier(tla.pipes.ALL)

FUSED = 0
INIT = 1
SCORE = 2
TOPK = 3
MERGE = 4
HAS_GRID_SYNC = callable(getattr(tla, "sync_all", None))


@tla.kernel(core_ratio=tla.arch.C1V2)
def qli_v2_single_main(
    q: tla.Tensor,
    k: tla.Tensor,
    sq: tla.Tensor,
    sk: tla.Tensor,
    w: tla.Tensor,
    s1_tasks: tla.Tensor,
    keys: tla.Tensor,  # u16 [T1,max_k]
    block_table: tla.Tensor,
    s1_control: tla.Tensor,
    seg_valid: tla.Tensor,
    seg_qrow: tla.Tensor,
    seg_visible: tla.Tensor,
    seg_row_visible: tla.Tensor,
    seg_kbegin: tla.Tensor,
    seg_klocal: tla.Tensor,
    seg_active: tla.Tensor,
    seg_slot: tla.Tensor,
    plan_control: tla.Tensor,
    ld_base: tla.Tensor,
    ld_parts: tla.Tensor,
    ld_m: tla.Tensor,
    out_idx: tla.Tensor,  # i32 [T1,out_stride]
    out_val: tla.Tensor,  # bf16 [T1,out_stride]
    part_idx: tla.Tensor,  # i32 [slot_rows,part_stride]
    part_bits: tla.Tensor,  # u16 [slot_rows,part_stride]
    offsets: tla.Tensor,  # i32 [T1] or dummy
    rows: tla.Constexpr[int],
    slot_rows: tla.Constexpr[int],
    arena_bytes: tla.Constexpr[int],
    topk: tla.Constexpr[int],
    out_stride: tla.Constexpr[int],
    part_stride: tla.Constexpr[int],
    max_segments: tla.Constexpr[int],
    max_slots: tla.Constexpr[int],
    trunk: tla.Constexpr[int],
    local_trunk: tla.Constexpr[int],
    parts_per_round: tla.Constexpr[int],
    layout_k: tla.Constexpr[str],
    page_size: tla.Constexpr[int],
    max_k: tla.Constexpr[int],
    worker_count: tla.Constexpr[int],
    has_offset: tla.Constexpr[bool],
    local_topk: tla.Constexpr[bool],
    ld_row_stride: tla.Constexpr[int],
    data_stride: tla.Constexpr[int],
    role_pipeline: tla.Constexpr[bool],
    k_prefetch: tla.Constexpr[bool],
    short_k: tla.Constexpr[bool],
    direct_single: tla.Constexpr[bool],
    key_prefetch: tla.Constexpr[bool],
    implicit_pa: tla.Constexpr[bool],
    quant_mode: tla.Constexpr[int],
    phase: tla.Constexpr[int],
    fp32_qk: tla.Constexpr[bool] = False,
) -> None:
    arena = tla.allocate(arena_bytes, tla.UInt8, tla.AddressSpace.ub, 256)

    # Keep two vector sub-blocks per worker in phases that have no cube work.
    if tla.const_expr(phase in (INIT, TOPK, MERGE)):
        with tla.cube():
            tla.pipe_barrier(tla.pipes.ALL)

    if tla.const_expr(phase in (INIT, FUSED)):
        # Phase 0: initialize every output/partial row (DMA), then barrier #1.
        if tla.const_expr(phase == FUSED):
            with tla.cube():
                tla.sync_all()
        with tla.vector():
            live_slot_rows = tla.Int32(slot_rows)
            if tla.const_expr(short_k):
                # The planner bounds every valid LD slot by its final cursor.
                planned_rows = plan_control[CONTROL_SLOT_COUNT] * QUERY_ROWS
                if planned_rows >= 0 and planned_rows < live_slot_rows:
                    live_slot_rows = planned_rows
            qli_v2_single_init(
                out_idx,
                out_val,
                part_idx,
                part_bits,
                arena,
                rows,
                out_stride,
                part_stride,
                live_slot_rows,
            )
            if tla.const_expr(phase == FUSED):
                tla.sync_all()

    if tla.const_expr(phase in (SCORE, FUSED)):
        # Phase 1: 6Qx256 S1 (own cube+vector regions) writes u16 keys.
        if tla.const_expr(role_pipeline):
            qli_v2_s1_role_body(
                q,
                k,
                sq,
                sk,
                w,
                s1_tasks,
                keys,
                block_table,
                s1_control,
                arena,
                seg_valid,
                seg_qrow,
                seg_visible,
                seg_row_visible,
                seg_kbegin,
                seg_klocal,
                seg_active,
                seg_slot,
                offsets,
                out_idx,
                out_val,
                part_idx,
                part_bits,
                layout_k,
                page_size,
                max_k,
                32,
                128,
                6,
                worker_count,
                topk,
                local_trunk,
                max_segments,
                max_slots,
                has_offset,
                data_stride,
                k_prefetch,
                implicit_pa,
                direct_single,
                key_prefetch,
                quant_mode,
            )
        else:
            qli_v2_s1_6q256_arena_body(
                q,
                k,
                sq,
                sk,
                w,
                s1_tasks,
                keys,
                block_table,
                s1_control,
                arena,
                seg_valid,
                seg_qrow,
                seg_visible,
                seg_row_visible,
                seg_kbegin,
                seg_klocal,
                seg_active,
                seg_slot,
                offsets,
                out_idx,
                out_val,
                part_idx,
                part_bits,
                layout_k,
                page_size,
                max_k,
                32,
                128,
                6,
                worker_count,
                topk,
                local_trunk,
                out_stride,
                out_stride,
                max_segments,
                max_slots,
                has_offset,
                local_topk,
                data_stride,
                implicit_pa,
                quant_mode,
                fp32_qk,
            )

    # Task-local TopK already consumed its keys; the pre-LD barrier suffices.
    if tla.const_expr(phase == FUSED and not short_k):
        with tla.cube():
            tla.sync_all()
        with tla.vector():
            tla.sync_all()

    if tla.const_expr(phase in (TOPK, FUSED)):
        # Phase 2: segmented local TopK over the global key matrix.  In local
        # mode the S1 body already consumed each task's keys.
        if tla.const_expr(not local_topk):
            with tla.vector():
                qli_v2_topk_body(
                    keys,
                    seg_valid,
                    seg_qrow,
                    seg_visible,
                    seg_row_visible,
                    seg_kbegin,
                    seg_klocal,
                    seg_active,
                    seg_slot,
                    plan_control,
                    offsets,
                    out_idx,
                    out_val,
                    part_idx,
                    part_bits,
                    arena,
                    max_k,
                    max_segments,
                    max_slots,
                    topk,
                    trunk,
                    True,
                    has_offset,
                    0,
                    False,
                    False,
                )

    if tla.const_expr(phase in (MERGE, FUSED)):
        # Barrier #3: all direct/partial writes are visible before LD.
        if tla.const_expr(phase == FUSED):
            with tla.cube():
                tla.sync_all()
        with tla.vector():
            if tla.const_expr(phase == FUSED):
                tla.sync_all()
            qli_v2_ld_body(
                part_idx,
                part_bits,
                ld_base,
                ld_parts,
                ld_m,
                offsets,
                out_idx,
                out_val,
                arena,
                rows,
                ld_row_stride,
                topk,
                worker_count,
                parts_per_round,
                slot_rows,
                has_offset,
            )


def single_arena_bytes(topk: int, trunk: int, parts_per_round: int, *, fp32_qk: bool = False) -> int:
    return max(
        INIT_ARENA_BYTES,
        s1_arena_bytes(fp32_qk),
        TOPK_ARENA_BYTES,
        LD_ARENA_BYTES,
    )
