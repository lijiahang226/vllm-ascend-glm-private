# ruff: noqa: F841
# SPDX-License-Identifier: Apache-2.0
# Adapted from maomaodedipan/flashinfer-ascend@d4c369e48b6a509c71031300c41d32f005201a0c
# See LICENSE.sfa-gather and qsfa_gather.md for provenance and the upstream ABI.
"""Paged FP8 (quant_mode=2) sparse attention fused with the HiSparse Hot refill.

This is the fused gather + QSFA operator: one launch consumes a compact miss
plan, gathers the missing 656-byte KV records from the registered Host pool
into the NPU Hot cache, and attends over the full ``topk`` selection.

Entry points
------------
``run``                       -- quant_mode=2 dispatcher (production shaped)
``run_full_miss_fused``       -- compact-plan fused entry (gather + attend)
``capture_full_miss_graph``   -- capture the fused entry into an ``NPUGraph``

Everything below the entry points is the CATLASS DSL kernel itself; it is
imported by ``kernels.py``/``eager.py`` and is not meant to be edited by callers.
"""

import builtins
from dataclasses import dataclass

import catlass.tla as tla
import torch
import torch_npu
from catlass.tla.runtime import from_dlpack

from vllm_ascend.ops.cutlass.compiler import compile_with_cache_lock
from vllm_ascend.ops.cutlass.qsfa.qsfa_online_pipeline import _publish_prob, _stream_value_tiles


def _vector_layout(count, stride):
    return tla.make_layout(tla.make_shape(count), tla.make_stride(stride))


def _matrix_layout(rows, cols, row_stride, col_stride, tag=None):
    shape = tla.make_shape(rows, cols)
    stride = tla.make_stride(row_stride, col_stride)
    if tag is None:
        return tla.make_layout(shape, stride)
    return tla.make_layout(shape, stride, layoutTag=tag)


def _vector_tensor(ptr, count, stride):
    return tla.make_tensor(ptr, _vector_layout(count, stride))


def _matrix_tensor(ptr, rows, cols, row_stride, col_stride, tag=None):
    return tla.make_tensor(ptr, _matrix_layout(rows, cols, row_stride, col_stride, tag))


def _vector_view(tensor, start, count):
    return tla.tile_view(tensor, tla.make_shape(count), tla.make_coord(start))


def _matrix_view(tensor, row, col, rows, cols):
    return tla.tile_view(tensor, tla.make_shape(rows, cols), tla.make_coord(row, col))


def _matrix_tile(tensor, row, col, rows, cols):
    return tla.get_tile(tensor, tla.make_coord(row, col), tla.make_shape(rows, cols))


@tla.jit
def _clamp_row_count(count, limit):
    if count < 0:
        count = tla.as_numeric(0)
    if count > limit:
        count = tla.as_numeric(limit)
    return count


@tla.jit
def _wait_both_aiv(flag, pipe):
    tla.cross_core_wait_flag(flag, pipe, aiv_id=0)
    tla.cross_core_wait_flag(flag, pipe, aiv_id=1)


@tla.jit
def _set_both_aiv(flag, pipe):
    tla.cross_core_set_flag(flag, pipe, aiv_id=0)
    tla.cross_core_set_flag(flag, pipe, aiv_id=1)


@tla.jit
def _signal_pipe(flag):
    tla.set_flag(flag)
    tla.wait_flag(flag)


@tla.jit
def _mode2_finish_values(
    previous,
    current,
    output,
    decay,
    sums,
    peaks,
    scratch,
    part,
    width: tla.Constexpr[int],
    add_previous: tla.Constexpr[bool],
    write_output: tla.Constexpr[bool],
    emit_lse: tla.Constexpr[bool],
    q_rows: tla.Constexpr[int] = 64,
):
    rows = q_rows // 2
    column = part * width
    tag = tla.arch.RowMajor
    previous_tile = _matrix_tensor(previous + column, rows, width, HEAD_DIM, 1, tag)
    pitch = width if add_previous else HEAD_DIM
    first_col = 0 if add_previous else column
    value_tile = _matrix_tensor(current + first_col, rows, width, pitch, 1, tag)
    out_tile = _matrix_tensor(output + column, rows, width, HEAD_DIM, 1, tag)
    decay_tile = _vector_tensor(decay, rows, 1)
    sum_tile = _vector_tensor(sums, rows, 1)
    peak_tile = _vector_tensor(peaks, rows, 1)
    inverse_tile = _vector_tensor(scratch, rows, 1)
    lse_tile = _vector_tensor(scratch + VL, rows, 1)
    with tla.vec.func(mode="simd"):
        full = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
        bf16 = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.BFloat16)
        active, _ = tla.update_mask(rows, dtype=tla.Float32)
        brc = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32)
        bf16_cast = tla.params.CastParams(
            reg_slot=tla.params.RegSlot.ZERO,
            sat_mode=tla.params.SatMode.SAT,
            round_mode=tla.params.RoundMode.CAST_RINT,
        )
        pack = tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_PACK_B32)
        if tla.const_expr(write_output and part == 0):
            denom = sum_tile.load()
            inverse = tla.div(tla.full(1.0, dtype=tla.Float32), denom, mask=active)
            inverse_tile.store(inverse, mask=active)
            if tla.const_expr(emit_lse):
                lse = tla.add(tla.log(denom, mask=active), peak_tile.load(), mask=active)
                lse_tile.store(lse, mask=active)
            tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)
        for row in tla.range(rows):
            if tla.const_expr(add_previous):
                factor = _vector_view(decay_tile, row, 1).load(params=brc)
            if tla.const_expr(write_output):
                inv = _vector_view(inverse_tile, row, 1).load(params=brc)
            for group in static_range(width // VL):
                col = group * VL
                src = _matrix_tile(value_tile, row, col, 1, VL)
                value = src.load()
                if tla.const_expr(add_previous):
                    prev = _matrix_tile(previous_tile, row, col, 1, VL).load()
                    value = tla.add(value, tla.mul(prev, factor))
                if tla.const_expr(write_output):
                    value = tla.mul(value, inv)
                    result = value.to(tla.BFloat16, bf16_cast, mask=full)
                    _matrix_tile(out_tile, row, col, 1, VL).store(result, params=pack, mask=bf16)
                else:
                    _matrix_tile(previous_tile, row, col, 1, VL).store(value)
        tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)


def static_range(start, stop=None):
    if stop is None:
        return tuple(builtins.range(int(start)))
    return tuple(builtins.range(int(start), int(stop)))


HEAD_DIM = 512
Q_ROWS = 64
KV_BLOCK = 128
D_CHUNK = 128
NUM_D_CHUNKS = 4
V_SEGS = 4
Q_HALF = 256
KV_SLOTS = 3
KV_UNIT = 16
IDX_RING_SLOTS = 2
IDX_RING_STRIDE = 72
MIN_F = -3.4028234663852886e38
INIT_POP_ELE = 512


@dataclass
class Sync:
    s_ready: object
    s_free: object
    p_ready: object
    o_ready: object
    o_free: object
    q_vector_ready: object
    q_vector_free: object
    kv_l1_free: object
    kv_stage_ready: object
    q_l1_ready: object
    q_second_free: object
    q_second_ready: object
    q_l0a_free: object
    k_l1_ready0: object
    k_l1_ready1: object
    k_l1_ready2: object
    k_l0b_free0: object
    k_l0b_free1: object
    k_l0b_free2: object
    s_mm_ready: object
    s_mm_ready1: object
    s_fix_done: object
    s_fix_done1: object
    o_mm_ready0: object
    o_mm_ready1: object
    o_fix_done0: object
    o_fix_done1: object
    p_data_ready: object
    lse_v_mte3: object
    lse_mte3_v: object
    kv_mte2_mte3_0: object
    kv_mte2_mte3_1: object
    kv_mte3_mte2_0: object
    kv_mte3_mte2_1: object
    init_mte3_v: object
    init_v_mte3: object
    phy_m2v: object
    phy_s2v: object
    phy_v_mte3: object
    phy_m3v: object
    phy_m3s: object
    phy_vs: object
    m_dq_rec0: object
    m_dq_rec1: object
    m_dq_out0: object
    m_dq_out1: object
    idx_m2s0: object
    idx_m2s1: object
    idx_s2m0: object
    idx_s2m1: object
    bc_m3m2: object
    bc_m3v: object
    bc_m2v: object
    bc_v2m: object
    bc_v3m: object
    p_free: object
    m_l0a0: object
    m_l0a1: object
    m_l0b0: object
    m_l0b1: object
    m_o16: object
    m_p: object
    m_sink: object
    m_l0c_o0: object
    m_l0c_o1: object
    ab_ready0: object
    ab_ready1: object
    ab_free0: object
    ab_free1: object
    s2_mte2: object
    s2_rendezvous: object


@dataclass
class Bufs:
    l1_p: object
    l1_q: object
    l1_k: object
    l1_ori: object
    l0a0: object
    l0a1: object
    l0b0: object
    l0b1: object
    l0c_s: object
    l0c_o: object
    ub_s: object
    ub_p: object
    ub_otmp_full: object
    ub_o: object
    ub_o16: object
    ub_sink: object
    ub_max: object
    ub_sum: object
    ub_dm: object
    ub_kv0: object
    ub_kv1: object
    ub_init: object
    ub_pv_stats: object
    ub_init_lse: object
    ub_phy_idx: object
    ub_phy_bt: object
    ub_phy_addr: object
    ub_idx_ring: object
    ub_bc_prev: object
    ub_bc_max: object
    ub_bc_sum: object
    ub_bc_w: object


@tla.jit
def declare_sync(
    need_rendezvous: bool = False,
    need_idx_ring: bool = False,
    need_lse_war: bool = False,
    need_fused_dequant: bool = False,
    two_q_slots: bool = False,
    direct_kv: bool = False,
    vector_query: bool = False,
) -> Sync:
    def cross(name, mode=4):
        return tla.cross_flag(name, mode=mode)

    return Sync(
        s_ready=cross("smla_s_ready"),
        s_free=cross("smla_s_free"),
        p_ready=cross("smla_p_ready"),
        o_ready=cross("smla_o_ready"),
        o_free=cross("smla_o_free"),
        kv_stage_ready=cross("smla_kv_stage_ready"),
        kv_l1_free=cross("smla_kv_l1_free") if direct_kv else None,
        q_vector_ready=cross("smla_q_vector_ready") if vector_query else None,
        q_vector_free=cross("smla_q_vector_free") if vector_query else None,
        s2_rendezvous=cross("smla_s2_rendezvous", mode=0) if need_rendezvous else None,
        q_second_free=tla.flag("q_second_free", tla.pipes.MTE1, tla.pipes.MTE2, id=4) if two_q_slots else None,
        q_second_ready=tla.flag("q_second_ready", tla.pipes.MTE2, tla.pipes.MTE1, id=6) if two_q_slots else None,
        q_l1_ready=tla.flag("smla_q_l1_ready", tla.pipes.MTE2, tla.pipes.MTE1, id=0),
        q_l0a_free=tla.flag("smla_q_l0a_free", tla.pipes.MTE1, tla.pipes.MTE2, id=0),
        k_l1_ready0=tla.flag("smla_k_l1_ready0", tla.pipes.MTE2, tla.pipes.MTE1, id=1),
        k_l1_ready1=tla.flag("smla_k_l1_ready1", tla.pipes.MTE2, tla.pipes.MTE1, id=2),
        k_l1_ready2=tla.flag("smla_k_l1_ready2", tla.pipes.MTE2, tla.pipes.MTE1, id=3),
        k_l0b_free0=tla.flag("smla_k_l0b_free0", tla.pipes.MTE1, tla.pipes.MTE2, id=1),
        k_l0b_free1=tla.flag("smla_k_l0b_free1", tla.pipes.MTE1, tla.pipes.MTE2, id=2),
        k_l0b_free2=tla.flag("smla_k_l0b_free2", tla.pipes.MTE1, tla.pipes.MTE2, id=3),
        s_mm_ready=tla.flag("smla_s_mm_ready", tla.pipes.CUBE, tla.pipes.FIX, id=0),
        s_mm_ready1=tla.flag("smla_s_mm_ready1", tla.pipes.CUBE, tla.pipes.FIX, id=3),
        s_fix_done=tla.flag("smla_s_fix_done", tla.pipes.FIX, tla.pipes.CUBE, id=0),
        s_fix_done1=tla.flag("smla_s_fix_done1", tla.pipes.FIX, tla.pipes.CUBE, id=3),
        o_mm_ready0=tla.flag("smla_o_mm_ready0", tla.pipes.CUBE, tla.pipes.FIX, id=1),
        o_mm_ready1=tla.flag("smla_o_mm_ready1", tla.pipes.CUBE, tla.pipes.FIX, id=2),
        o_fix_done0=tla.flag("smla_o_fix_done0", tla.pipes.FIX, tla.pipes.CUBE, id=1),
        o_fix_done1=tla.flag("smla_o_fix_done1", tla.pipes.FIX, tla.pipes.CUBE, id=2),
        p_data_ready=tla.flag("smla_p_data_ready", tla.pipes.VECTOR, tla.pipes.MTE3, id=2),
        lse_v_mte3=tla.flag("smla_lse_v_mte3", tla.pipes.VECTOR, tla.pipes.MTE3, id=3),
        lse_mte3_v=tla.flag("smla_lse_mte3_v", tla.pipes.MTE3, tla.pipes.VECTOR, id=6) if need_lse_war else None,
        kv_mte2_mte3_0=tla.flag("smla_kv_m2m3_0", tla.pipes.MTE2, tla.pipes.MTE3, id=0),
        kv_mte2_mte3_1=tla.flag("smla_kv_m2m3_1", tla.pipes.MTE2, tla.pipes.MTE3, id=1),
        kv_mte3_mte2_0=tla.flag("smla_kv_m3m2_0", tla.pipes.MTE3, tla.pipes.MTE2, id=4),
        kv_mte3_mte2_1=tla.flag("smla_kv_m3m2_1", tla.pipes.MTE3, tla.pipes.MTE2, id=5),
        init_mte3_v=tla.flag("smla_init_mte3_v", tla.pipes.MTE3, tla.pipes.VECTOR, id=0),
        init_v_mte3=tla.flag("smla_init_v_mte3", tla.pipes.VECTOR, tla.pipes.MTE3, id=4),
        phy_m2v=tla.flag("smla_phy_m2v", tla.pipes.MTE2, tla.pipes.VECTOR, id=1),
        phy_s2v=tla.flag("smla_phy_s2v", tla.pipes.SCALAR, tla.pipes.VECTOR, id=2),
        phy_v_mte3=tla.flag("smla_phy_v_mte3", tla.pipes.VECTOR, tla.pipes.MTE3, id=5),
        phy_m3v=tla.flag("smla_phy_m3v", tla.pipes.MTE3, tla.pipes.VECTOR, id=4),
        phy_m3s=tla.flag("smla_phy_m3s", tla.pipes.MTE3, tla.pipes.SCALAR, id=0),
        phy_vs=tla.flag("smla_phy_vs", tla.pipes.VECTOR, tla.pipes.SCALAR, id=1),
        idx_m2s0=tla.flag("smla_idx_m2s0", tla.pipes.MTE2, tla.pipes.SCALAR, id=2) if need_idx_ring else None,
        idx_m2s1=tla.flag("smla_idx_m2s1", tla.pipes.MTE2, tla.pipes.SCALAR, id=3) if need_idx_ring else None,
        idx_s2m0=tla.flag("smla_idx_s2m0", tla.pipes.SCALAR, tla.pipes.MTE2, id=6) if need_idx_ring else None,
        idx_s2m1=tla.flag("smla_idx_s2m1", tla.pipes.SCALAR, tla.pipes.MTE2, id=7) if need_idx_ring else None,
        bc_m3m2=tla.flag("smla_bc_m3m2", tla.pipes.MTE3, tla.pipes.MTE2, id=6),
        bc_m3v=tla.flag("smla_bc_m3v", tla.pipes.MTE3, tla.pipes.VECTOR, id=5),
        bc_m2v=tla.flag("smla_bc_m2v", tla.pipes.MTE2, tla.pipes.VECTOR, id=3),
        bc_v2m=tla.flag("smla_bc_v2m", tla.pipes.VECTOR, tla.pipes.MTE2, id=7),
        p_free=cross("smla_p_free"),
        bc_v3m=tla.flag("smla_bc_v3m", tla.pipes.VECTOR, tla.pipes.MTE3, id=6),
        ab_ready0=tla.flag("smla_ab_ready0", tla.pipes.MTE1, tla.pipes.CUBE, id=4),
        ab_ready1=tla.flag("smla_ab_ready1", tla.pipes.MTE1, tla.pipes.CUBE, id=5),
        ab_free0=tla.flag("smla_ab_free0", tla.pipes.CUBE, tla.pipes.MTE1, id=4),
        ab_free1=tla.flag("smla_ab_free1", tla.pipes.CUBE, tla.pipes.MTE1, id=5),
        s2_mte2=cross("smla_s2_mte2", mode=0),
        m_dq_rec0=tla.mutex("smla_dq_rec0", id=9) if need_fused_dequant else None,
        m_dq_rec1=tla.mutex("smla_dq_rec1", id=10) if need_fused_dequant else None,
        m_dq_out0=tla.mutex("smla_dq_out0", id=11) if need_fused_dequant else None,
        m_dq_out1=tla.mutex("smla_dq_out1", id=12) if need_fused_dequant else None,
        m_l0a0=tla.mutex("smla_l0a0", id=0),
        m_l0a1=tla.mutex("smla_l0a1", id=1),
        m_l0b0=tla.mutex("smla_l0b0", id=2),
        m_l0b1=tla.mutex("smla_l0b1", id=3),
        m_o16=tla.mutex("smla_o16", id=4),
        m_p=tla.mutex("smla_p", id=5),
        m_sink=tla.mutex("smla_sink", id=6),
        m_l0c_o0=tla.mutex("smla_l0c_o0", id=7),
        m_l0c_o1=tla.mutex("smla_l0c_o1", id=8),
    )


@tla.jit
def init_sync(
    sync: Sync,
    defer_ofree: bool = False,
    pre_phy_vs: bool = False,
    pre_bc: bool = False,
    pre_l0c2: bool = False,
    pre_idx_ring: bool = False,
) -> None:
    with tla.cube():
        tla.set_flag(sync.q_l0a_free)
        tla.set_flag(sync.k_l0b_free0)
        tla.set_flag(sync.k_l0b_free1)
        tla.set_flag(sync.k_l0b_free2)
        tla.set_flag(sync.ab_free0)
        tla.set_flag(sync.ab_free1)
        tla.set_flag(sync.s_fix_done)
        tla.set_flag(sync.s_fix_done1)
        tla.set_flag(sync.o_fix_done0)
        tla.set_flag(sync.o_fix_done1)
    with tla.vector():
        tla.set_flag(sync.kv_mte3_mte2_0)
        tla.set_flag(sync.kv_mte3_mte2_1)
        if pre_phy_vs:
            tla.set_flag(sync.phy_vs)
        if pre_idx_ring:
            tla.set_flag(sync.idx_s2m0)
            tla.set_flag(sync.idx_s2m1)
        _set_both_aiv(sync.s_free, tla.pipes.VECTOR)
        _set_both_aiv(sync.o_free, tla.pipes.VECTOR)


def _take_ub(arena, count, dtype, alignment):
    if arena is None:
        return tla.allocate(count, dtype, tla.AddressSpace.ub, alignment)
    return arena.take(count, dtype, alignment)


@tla.jit
def alloc_buffers(
    dtype_in,
    row_cap=None,
    sink_cap=None,
    phy=0,
    phy_bt=0,
    bc=0,
    preload=False,
    idx_ring=False,
    rolling=False,
    kv_pad=0,
    kv_raw_pad=0,
    stat_pad=0,
    keep_q=False,
    gather32=False,
    cache_ori: tla.Constexpr[bool] = False,
    ub_arena=None,
    reuse_initial_window: tla.Constexpr[bool] = False,
    one_ub_score: tla.Constexpr[bool] = False,
    split_decode_k: tla.Constexpr[bool] = False,
    single_p_l1: tla.Constexpr[bool] = False,
    cached_ori_columns: tla.Constexpr[int] = D_CHUNK,
    alias_query: tla.Constexpr[bool] = False,
    query_columns: tla.Constexpr[int] = 0,
    key_columns: tla.Constexpr[int] = HEAD_DIM,
    q_rows: tla.Constexpr[int] = 64,
) -> Bufs:
    l1_p = tla.allocate(q_rows * KV_BLOCK * (1 if single_p_l1 else 2), dtype_in, tla.AddressSpace.l1, 512)
    q_columns = query_columns or (D_CHUNK if alias_query else (2 if cache_ori else 4 if rolling else 3) * Q_HALF)
    l1_q = tla.allocate(q_rows * q_columns, dtype_in, tla.AddressSpace.l1, 512)
    l1_k = tla.allocate((2 if rolling else KV_SLOTS) * key_columns * KV_BLOCK, dtype_in, tla.AddressSpace.l1, 512)
    l1_ori = tla.allocate(cached_ori_columns * KV_BLOCK, dtype_in, tla.AddressSpace.l1, 512) if cache_ori else None
    l0a_size = q_rows * D_CHUNK * (2 if keep_q else 1)
    l0a0 = tla.allocate(l0a_size, dtype_in, tla.AddressSpace.l0a, 512)
    l0a1 = tla.allocate(l0a_size, dtype_in, tla.AddressSpace.l0a, 512)
    l0b0 = tla.allocate(D_CHUNK * KV_BLOCK, dtype_in, tla.AddressSpace.l0b, 512)
    l0b1 = tla.allocate(D_CHUNK * KV_BLOCK, dtype_in, tla.AddressSpace.l0b, 512)
    l0c_s = tla.allocate(q_rows * KV_BLOCK * 2, tla.Float32, tla.AddressSpace.l0c, 1024)
    l0c_o = tla.allocate(q_rows * HEAD_DIM, tla.Float32, tla.AddressSpace.l0c, 1024)
    half = q_rows // 2 if row_cap is None else row_cap
    ub_s = _take_ub(ub_arena, half * KV_BLOCK * (1 if one_ub_score else 2), tla.Float32, 256)
    ub_p = _take_ub(ub_arena, half * KV_BLOCK, dtype_in, 256)
    output_elements = half * HEAD_DIM
    if tla.const_expr(reuse_initial_window):
        # Retain one Vector subblock's padded half of the initial KV window.
        output_elements = (KV_BLOCK // 2 + 1) * HEAD_DIM // 2
    # The fixed pass stages three raw-record banks in this buffer
    # (``3 * 32 * 672 B``); its fourth bank aliases ``ub_kv0``.  The half-sized
    # PV staging area must never shrink below that, or a small ``q_rows`` would
    # let the banks overlap live output.
    raw_bank_elems = 3 * (KV_BLOCK // 4) * _MODE2_UB_RECORD_BYTES // 4
    output_elements = max(output_elements, raw_bank_elems)
    # The fixed pass holds raw KV across the whole allocation. Replay uses
    # the front for PV and the tail for one raw-record chunk.
    raw_tail_words = _DECODE_RAW_ROWS * HEAD_DIM // 2 if split_decode_k else 0
    ub_otmp_full = _take_ub(ub_arena, output_elements + raw_tail_words, tla.Float32, 256)
    ub_o = _take_ub(ub_arena, half * HEAD_DIM, tla.Float32, 256)
    # Adjacent packed buffers use odd row strides.
    pack_rows = 2 * half + 1 if split_decode_k else half
    ub_o16 = _take_ub(ub_arena, pack_rows * HEAD_DIM, dtype_in, 256)
    sink_len = half if sink_cap is None else sink_cap
    ub_sink = _take_ub(ub_arena, sink_len, tla.Float32, 256)
    ub_max = _take_ub(ub_arena, half * 2 + stat_pad, tla.Float32, 256)
    sum_pad = VL if cache_ori else stat_pad
    ub_sum = _take_ub(ub_arena, half * 2 + sum_pad, tla.Float32, 256)
    ub_dm = _take_ub(ub_arena, half * 2, tla.Float32, 256)
    raw_rows = 2 * KV_UNIT if gather32 else KV_UNIT + kv_raw_pad
    if tla.const_expr(split_decode_k):
        ub_kv0 = tla.recast_ptr(ub_otmp_full + output_elements, dtype=dtype_in)
        ub_kv1 = ub_o16 + half * HEAD_DIM
    else:
        ub_kv0 = _take_ub(ub_arena, raw_rows * HEAD_DIM, dtype_in, 256)
        ub_kv1 = ub_o16 if gather32 else _take_ub(ub_arena, (KV_UNIT + kv_pad) * HEAD_DIM, dtype_in, 256)
    ub_init = _take_ub(ub_arena, INIT_POP_ELE, dtype_in, 256)
    ub_init_lse = _take_ub(ub_arena, INIT_POP_ELE, tla.Float32, 256)
    ub_pv_stats = _take_ub(ub_arena, 128, tla.Float32, 256) if stat_pad else None
    phy_cap = phy if phy > 0 else 1
    bt_cap = phy_bt if phy_bt > 0 else 1
    bt_cap = (bt_cap + 63) // 64 * 64
    ub_phy_idx = _take_ub(ub_arena, phy_cap, tla.Int32, 256)
    ub_phy_bt = _take_ub(ub_arena, bt_cap, tla.Int32, 256)
    ub_phy_addr = _take_ub(ub_arena, phy_cap * 2, tla.Int32, 256)
    ub_idx_ring = _take_ub(ub_arena, IDX_RING_SLOTS * IDX_RING_STRIDE, tla.Int32, 32) if idx_ring else None
    bc_cap = 1
    bc_cap8 = 1
    ub_bc_prev = _take_ub(ub_arena, bc_cap * D_CHUNK, tla.Float32, 256)
    ub_bc_max = _take_ub(ub_arena, bc_cap8, tla.Float32, 256)
    ub_bc_sum = _take_ub(ub_arena, bc_cap8, tla.Float32, 256)
    ub_bc_w = _take_ub(ub_arena, bc_cap8 * 2, tla.Float32, 256)
    return Bufs(
        l1_p=l1_p,
        l1_q=l1_q,
        l1_k=l1_k,
        l1_ori=l1_ori,
        l0a0=l0a0,
        l0a1=l0a1,
        l0b0=l0b0,
        l0b1=l0b1,
        l0c_s=l0c_s,
        l0c_o=l0c_o,
        ub_s=ub_s,
        ub_p=ub_p,
        ub_otmp_full=ub_otmp_full,
        ub_o=ub_o,
        ub_o16=ub_o16,
        ub_sink=ub_sink,
        ub_max=ub_max,
        ub_sum=ub_sum,
        ub_dm=ub_dm,
        ub_kv0=ub_kv0,
        ub_kv1=ub_kv1,
        ub_init=ub_init,
        ub_init_lse=ub_init_lse,
        ub_pv_stats=ub_pv_stats,
        ub_phy_idx=ub_phy_idx,
        ub_phy_bt=ub_phy_bt,
        ub_phy_addr=ub_phy_addr,
        ub_idx_ring=ub_idx_ring,
        ub_bc_prev=ub_bc_prev,
        ub_bc_max=ub_bc_max,
        ub_bc_sum=ub_bc_sum,
        ub_bc_w=ub_bc_w,
    )


ROPE_DIM = 64


REC_BYTES = 608


@tla.jit
def l1_v_seg_tensor(ptr, dtype):
    return tla.make_tensor(ptr, tla.make_layout_with_tag((KV_BLOCK, D_CHUNK), dtype, tla.arch.zN))


@tla.jit
def l1_p_tensor(ptr, dtype, rows):
    return tla.make_tensor(ptr, tla.make_layout_with_tag((rows, KV_BLOCK), dtype, tla.arch.zN))


@tla.jit
def _k_slot_ptr(bufs, slot, columns: tla.Constexpr[int] = HEAD_DIM):
    return bufs.l1_k + slot * columns * KV_BLOCK


@tla.jit
def wait_p_ready(sync):
    with tla.cube():
        _wait_both_aiv(sync.p_ready, tla.pipes.MTE1)


@tla.jit
def _csa_copy_value_pieces(
    bufs, target, main, slot, segment, dtype, split_rows, columns: tla.Constexpr[int], q_rows: tla.Constexpr[int] = 64
):
    if split_rows:
        # The next original tile leaves this area of its slot free.
        private = _k_slot_ptr(bufs, (slot + 1) % KV_SLOTS) + 3 * q_rows * D_CHUNK
        address = private + segment * columns * 16
        extra = tla.make_tensor(address, tla.make_layout_with_tag((16, columns), dtype, tla.arch.zN))
        tla.copy(_matrix_tile(target, 0, 0, 112, columns), _matrix_tile(main, 0, 0, 112, columns))
        tla.copy(_matrix_tile(target, 112, 0, 16, columns), extra)
    else:
        tla.copy(target, main)


@tla.jit
def iterate_bmm2_seg(
    sync,
    bufs,
    seg,
    slot_k,
    m,
    dtype,
    slot_p=0,
    n_k=KV_BLOCK,
    compact=False,
    preload_v=False,
    cached_ori=False,
    ori_free=None,
    split_fix: tla.Constexpr[bool] = False,
    single_p_free=None,
    columns: tla.Constexpr[int] = D_CHUNK,
    first_v_loaded=False,
    wait_single_p=True,
    signal_single_p=True,
    single_p_l1: tla.Constexpr[bool] = False,
    cached_ori_columns: tla.Constexpr[int] = D_CHUNK,
    split_rows=False,
    key_columns: tla.Constexpr[int] = HEAD_DIM,
    q_rows: tla.Constexpr[int] = 64,
):
    c0 = 0
    with tla.cube():
        l1p = l1_p_tensor(bufs.l1_p + (0 if single_p_l1 else slot_p) * (q_rows * KV_BLOCK), dtype, m)
        head = _k_slot_ptr(bufs, slot_k, key_columns)
        if seg * columns < cached_ori_columns and cached_ori:
            head = bufs.l1_ori
        v_seg_full = tla.make_tensor(
            head + seg * (KV_BLOCK * columns), tla.make_layout_with_tag((KV_BLOCK, columns), dtype, tla.arch.zN)
        )
        p_tile = _matrix_view(l1p, c0, c0, m, n_k)
        v_seg = _matrix_view(v_seg_full, c0, c0, n_k, columns)
        slot = seg % 2
        l0a_ptr = bufs.l0a0 if slot == 0 else bufs.l0a1
        l0b_ptr = bufs.l0b0 if slot == 0 else bufs.l0b1
        l0_p = tla.make_tensor_like(bufs.l0a0 if single_p_free is not None else l0a_ptr, p_tile)
        l0_v = tla.make_tensor_like(l0b_ptr, v_seg)
        if compact or n_k != KV_BLOCK:
            l0_v = tla.make_tensor(l0b_ptr, tla.make_layout_with_tag((n_k, columns), dtype, tla.arch.nZ))
        m_f = (m + 15) // 16 * 16
        l0c_seg = tla.make_tensor(
            bufs.l0c_o + seg * (m_f * columns),
            tla.make_layout_with_tag((m, columns), tla.Float32, tla.arch.L0Clayout),
        )
        if seg == 0:
            tla.wait_flag(sync.o_fix_done0)
        elif seg == HEAD_DIM // (2 * columns) and split_fix:
            tla.wait_flag(sync.o_fix_done1)
        if seg < 2:
            if slot == 0:
                if not first_v_loaded:
                    tla.wait_flag(sync.ab_free0)
                if preload_v:
                    if not first_v_loaded:
                        _csa_copy_value_pieces(bufs, l0_v, v_seg, slot_k, seg, dtype, split_rows, columns)
                        if cached_ori and cached_ori_columns == columns:
                            tla.set_flag(ori_free)
                    _wait_both_aiv(sync.p_ready, tla.pipes.MTE1)
                    if single_p_free is not None and wait_single_p:
                        tla.wait_flag(single_p_free)
                    tla.copy(l0_p, p_tile)
                    if tla.const_expr(single_p_l1):
                        _set_both_aiv(sync.p_free, tla.pipes.MTE1)
                else:
                    tla.copy(l0_p, p_tile)
                    _csa_copy_value_pieces(bufs, l0_v, v_seg, slot_k, seg, dtype, split_rows, columns)
                tla.set_flag(sync.ab_ready0)
            else:
                tla.wait_flag(sync.ab_free1)
                if single_p_free is None:
                    tla.copy(l0_p, p_tile)
                _csa_copy_value_pieces(bufs, l0_v, v_seg, slot_k, seg, dtype, split_rows, columns)
                tla.set_flag(sync.ab_ready1)
        elif slot == 0:
            tla.wait_flag(sync.ab_free0)
            _csa_copy_value_pieces(bufs, l0_v, v_seg, slot_k, seg, dtype, split_rows, columns)
            tla.set_flag(sync.ab_ready0)
        else:
            tla.wait_flag(sync.ab_free1)
            _csa_copy_value_pieces(bufs, l0_v, v_seg, slot_k, seg, dtype, split_rows, columns)
            tla.set_flag(sync.ab_ready1)
        if tla.const_expr(seg > 0 and (seg + 1) * columns == cached_ori_columns):
            if cached_ori:
                tla.set_flag(ori_free)
        if slot == 0:
            tla.wait_flag(sync.ab_ready0)
        else:
            tla.wait_flag(sync.ab_ready1)
        tla.mmad(l0c_seg, l0_p, l0_v, init_c=True, unit_flag=3 if split_fix else 0)
        if slot == 0:
            tla.set_flag(sync.ab_free0)
        else:
            tla.set_flag(sync.ab_free1)
        if seg == HEAD_DIM // columns - 1 and single_p_free is not None and signal_single_p:
            tla.set_flag(single_p_free)


@tla.jit
def iterate_bmm2_fixpipe(sync, bufs, m, start_output=False):
    c0 = 0
    with tla.cube():
        ub_full = _matrix_tensor(
            bufs.ub_o if start_output else bufs.ub_otmp_full, m, HEAD_DIM, HEAD_DIM, 1, tla.arch.RowMajor
        )
        l0c_full = tla.make_tensor(bufs.l0c_o, tla.make_layout_with_tag((m, HEAD_DIM), tla.Float32, tla.arch.L0Clayout))
        _signal_pipe(sync.o_mm_ready0)
        _wait_both_aiv(sync.o_free, tla.pipes.FIX)
        tla.copy(ub_full, l0c_full, tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.SPLIT_M))
        tla.set_flag(sync.o_fix_done0)
        _set_both_aiv(sync.o_ready, tla.pipes.FIX)


VL = 64


@tla.jit
def _ub_p(bufs, rows):
    ub_rm = _matrix_tensor(bufs.ub_p, rows, KV_BLOCK, KV_BLOCK, 1)
    return tla.make_tensor_like(bufs.ub_p, ub_rm, tla.arch.zN)


@tla.jit
def _dm(bufs, rows, slot=0):
    return _vector_tensor(bufs.ub_dm + slot * _bc_rows8(rows), rows, 1)


@tla.jit
def _sum(bufs, rows, slot=0):
    return _vector_tensor(bufs.ub_sum + slot * _bc_rows8(rows), rows, 1)


@tla.jit
def _max(bufs, rows, slot=0):
    return _vector_tensor(bufs.ub_max + slot * _bc_rows8(rows), rows, 1)


@tla.jit
def _stats(ptr, rows):
    return _vector_tensor(ptr, rows, 1)


@tla.jit
def vec_init_from_sinks(
    sync,
    bufs,
    sinks,
    task,
    m,
    rows,
    dtype_in,
    sink_off=0,
    has_sinks=1,
    sink_cap=0,
    slot_sum=0,
    slot_max=0,
    clear_o: tla.Constexpr[int] = 1,
):
    c0 = 0
    with tla.vector():
        sub = tla.arch.sub_block_idx()
        sink_len = sink_cap if sink_cap > 0 else rows
        ub_sink = _stats(bufs.ub_sink, sink_len)
        gm_sink_all = _vector_tensor(sinks.ptr, sink_len, 1)
        if has_sinks == 1:
            sync.m_sink.lock(pipe=tla.pipes.MTE2)
            if sink_cap == 0:
                s_off = sink_off + sub * rows
                if sub * rows >= m:
                    s_off = sink_off
                gm_sink = _vector_tensor(sinks.ptr + s_off, rows, 1)
                tla.copy(ub_sink, gm_sink)
            else:
                tla.copy(ub_sink, gm_sink_all)
            sync.m_sink.unlock(pipe=tla.pipes.MTE2)
        sync.m_sink.lock(pipe=tla.pipes.VECTOR)
        ub_max = _max(bufs, rows, slot_max)
        ub_sum = _sum(bufs, rows, slot_sum)
        ub_o = _matrix_tensor(bufs.ub_o, rows, HEAD_DIM, HEAD_DIM, 1)
        with tla.vec.func(mode="simd"):
            preg = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
            one_mask, _ = tla.update_mask(1, dtype=tla.Float32)
            brc = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32)
            zero = tla.full(0.0, dtype=tla.Float32)
            one = tla.full(1.0, dtype=tla.Float32)
            minreg = tla.full(MIN_F, dtype=tla.Float32)
            for r in tla.range(rows):
                ub_max_r = _vector_view(ub_max, r, 1)
                ub_sum_r = _vector_view(ub_sum, r, 1)
                if has_sinks == 1:
                    sink_row = sink_off + sub * rows + r if sink_cap > 0 else r
                    ub_sink_r = _vector_view(ub_sink, sink_row, 1)
                    ub_max_r.store(ub_sink_r.load(params=brc), params=tla.params.UnalignStoreParams())
                    ub_sum_r.store(one, params=tla.params.UnalignStoreParams())
                else:
                    ub_max_r.store(minreg, params=tla.params.UnalignStoreParams())
                    ub_sum_r.store(zero, params=tla.params.UnalignStoreParams())
            tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)
        sync.m_sink.unlock(pipe=tla.pipes.VECTOR)


@tla.jit
def _mode2_online_softmax(
    scores, probs, max_read, sum_read, max_write, sum_write, decay, weights, scale, q_rows: tla.Constexpr[int] = 64
):
    rows = q_rows // 2
    scores = _matrix_tensor(scores, rows, KV_BLOCK, KV_BLOCK, 1, tla.arch.RowMajor)
    packed = _matrix_tensor(probs, rows, rows * KV_BLOCK, 16, 1, tla.arch.RowMajor)
    max_read = _vector_tensor(max_read, rows, 1)
    sum_read = _vector_tensor(sum_read, rows, 1)
    max_write = _vector_tensor(max_write, rows, 1)
    sum_write = _vector_tensor(sum_write, rows, 1)
    decay = _vector_tensor(decay, rows, 1)
    weights = _vector_tensor(weights, KV_BLOCK, 1)
    with tla.vec.func(mode="simd"):
        full = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
        first, _ = tla.update_mask(1, dtype=tla.Float32)
        other_lanes = tla.bitwise_not(first)
        zero = tla.full(0.0, dtype=tla.Float32)
        lane_zero = tla.full(0, dtype=tla.Int32)
        weight0 = _vector_view(weights, 0, VL).load()
        weight1 = _vector_view(weights, 1, VL).load()
        brc = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32)
        bf16_cast = tla.params.CastParams(
            reg_slot=tla.params.RegSlot.ZERO,
            sat_mode=tla.params.SatMode.SAT,
            round_mode=tla.params.RoundMode.CAST_RINT,
        )
        block_store = tla.params.BlockStoreParams(block_stride=rows)
        stat_store = tla.params.UnalignStoreParams(post_mode=tla.params.PostMode.POST_MODE_UPDATE)
        max_out = _vector_view(max_write, 0, 1)
        sum_out = _vector_view(sum_write, 0, 1)
        decay_out = _vector_view(decay, 0, 1)
        for row in tla.range(rows):
            prev_max = _vector_view(max_read, row, 1).load(params=brc)
            prev_sum = _vector_view(sum_read, row, 1).load(params=brc)
            logits0 = tla.add(tla.mul(_matrix_tile(scores, row, 0, 1, VL).load(), scale), weight0)
            logits1 = tla.add(tla.mul(_matrix_tile(scores, row, VL, 1, VL).load(), scale), weight1)
            peak = tla.max(logits0, logits1).reduce(tla.ReductionOp.MAX, mask=full)
            peak_lanes = tla.where(other_lanes, zero, peak)
            new_peak = tla.max(tla.gather(peak_lanes, lane_zero), prev_max)
            old_weight = tla.exp(tla.sub(prev_max, new_peak), mask=first)
            a = tla.exp(tla.sub(logits0, new_peak))
            b = tla.exp(tla.sub(logits1, new_peak))
            denom = (a + b).reduce(tla.ReductionOp.ADD, mask=full)
            denom = tla.add(denom, tla.mul(prev_sum, old_weight, mask=first), mask=first)
            pa = a.to(tla.BFloat16, bf16_cast, mask=full)
            pb = b.to(tla.BFloat16, bf16_cast, mask=full)
            probabilities, _ = tla.deinterleave(pa, pb)
            _matrix_tile(packed, row, 0, 1, KV_BLOCK).store(probabilities, params=block_store)
            max_out = max_out.store(new_peak, params=stat_store)
            sum_out = sum_out.store(denom, params=stat_store)
            decay_out = decay_out.store(old_weight, params=stat_store)
        tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)


@tla.jit
def _csa_pv_rows(
    bufs,
    source,
    rows,
    slot,
    dtype,
    add_previous: tla.Constexpr[bool],
    write_output: tla.Constexpr[bool],
    emit_lse: tla.Constexpr[bool] = False,
):
    _mode2_finish_values(
        bufs.ub_o,
        source,
        bufs.ub_o16,
        _dm(bufs, rows, slot).ptr,
        _sum(bufs, rows, slot).ptr,
        _max(bufs, rows, slot).ptr,
        bufs.ub_pv_stats,
        0,
        HEAD_DIM,
        add_previous,
        write_output,
        emit_lse,
        q_rows=rows * 2,
    )


@tla.jit
def _csa_pv_update(
    sync,
    bufs,
    out,
    lse,
    task,
    m,
    rows,
    slot,
    dtype,
    first_tile,
    write_output,
    bypass_cache,
    emit_lse: tla.Constexpr[bool],
):
    with tla.vector():
        output_lock = sync.m_o16
        _wait_both_aiv(sync.o_ready, tla.pipes.VECTOR)
        if write_output:
            output_lock.lock(pipe=tla.pipes.VECTOR)
            if first_tile:
                _csa_pv_rows(bufs, bufs.ub_o, rows, slot, dtype, False, True, emit_lse)
            else:
                _csa_pv_rows(bufs, bufs.ub_otmp_full, rows, slot, dtype, True, True, emit_lse)
            output_lock.unlock(pipe=tla.pipes.VECTOR)
        elif not first_tile:
            _csa_pv_rows(bufs, bufs.ub_otmp_full, rows, slot, dtype, True, False)
        _set_both_aiv(sync.o_free, tla.pipes.VECTOR)
        if write_output:
            sub = tla.arch.sub_block_idx()
            row = task * m + sub * rows
            layout = tla.make_layout_with_tag((rows, HEAD_DIM), dtype, tla.arch.RowMajor)
            gm = tla.make_tensor(out.ptr + row * HEAD_DIM, layout)
            ub = tla.make_tensor(bufs.ub_o16, layout)
            output_lock.lock(pipe=tla.pipes.MTE3)
            if bypass_cache:
                tla.copy(gm, ub, cache_policy=tla.params.CachePolicy.DISABLE)
            else:
                tla.copy(gm, ub)
            if emit_lse:
                ld = _vector_layout(rows, 1)
                gm_lse = tla.make_tensor(lse.ptr + row, ld)
                tla.copy(gm_lse, _stats(bufs.ub_pv_stats + VL, rows))
            output_lock.unlock(pipe=tla.pipes.MTE3)


@tla.jit
def _mode2_write_output_half(
    sync,
    bufs,
    out,
    lse,
    task,
    part,
    emit_lse: tla.Constexpr[bool],
    free_flag,
    ready_flag,
    q_rows: tla.Constexpr[int] = 64,
):
    rows = q_rows // 2
    with tla.vector():
        lock = sync.m_o16
        _wait_both_aiv(ready_flag, tla.pipes.VECTOR)
        if part == 0:
            lock.lock(pipe=tla.pipes.VECTOR)
        _mode2_finish_values(
            bufs.ub_o,
            bufs.ub_o,
            bufs.ub_o16,
            _dm(bufs, rows).ptr,
            _sum(bufs, rows).ptr,
            _max(bufs, rows).ptr,
            bufs.ub_pv_stats,
            part,
            HEAD_DIM // 2,
            False,
            True,
            emit_lse,
            q_rows=q_rows,
        )
        if part == 1:
            lock.unlock(pipe=tla.pipes.VECTOR)
        _set_both_aiv(free_flag, tla.pipes.VECTOR)
        row = task * q_rows + tla.arch.sub_block_idx() * rows
        width = HEAD_DIM // 2
        layout = _matrix_layout(rows, width, HEAD_DIM, 1)
        gm = tla.make_tensor(out.ptr + row * HEAD_DIM + part * width, layout)
        ub = tla.make_tensor(bufs.ub_o16 + part * width, layout)
        if part == 0:
            _signal_pipe(sync.lse_v_mte3)
            tla.copy(gm, ub, cache_policy=tla.params.CachePolicy.NORMAL)
        else:
            lock.lock(pipe=tla.pipes.MTE3)
            tla.copy(gm, ub, cache_policy=tla.params.CachePolicy.NORMAL)
            if emit_lse:
                ld = _vector_layout(rows, 1)
                tla.copy(tla.make_tensor(lse.ptr + row, ld), _stats(bufs.ub_pv_stats + VL, rows))
            lock.unlock(pipe=tla.pipes.MTE3)


def _bc_rows8(rows):
    return (rows + 7) // 8 * 8


@tla.jit
def _store_decode_guard(guard, shared, from_vector):
    with tla.vector():
        sub = tla.arch.sub_block_idx()
        view = _vector_layout(8, 1)
        out = tla.recast_ptr(shared + 8 * sub, dtype=tla.Int32)
        ready = tla.flag("decode_guard_stored", tla.pipes.VECTOR, tla.pipes.MTE3, id=7)
        _signal_pipe(ready)
        tla.copy(tla.make_tensor(out, view), tla.make_tensor(guard, view))
        _set_both_aiv(from_vector, tla.pipes.MTE3)


@tla.jit
def _wait_decode_guard(from_vector, to_vector):
    # Both Vector writes complete before either core reads the guard.
    # The generated kernel epilogue invalidates the scalar cache between launches.
    with tla.cube():
        _wait_both_aiv(from_vector, tla.pipes.SCALAR)
        _set_both_aiv(to_vector, tla.pipes.SCALAR)
    with tla.vector():
        _wait_both_aiv(to_vector, tla.pipes.SCALAR)


@tla.jit
def _csa_init_fixed_decode(sync, bufs, sinks, rows, slot, has_sinks, guard):
    with tla.vector():
        ub_sinks = _vector_tensor(bufs.ub_sink, rows, 1)
        if has_sinks:
            head = tla.arch.sub_block_idx() * rows
            tla.copy(ub_sinks, _vector_tensor(sinks.ptr + head, rows, 1))
            _signal_pipe(sync.phy_m2v)
        sums = _sum(bufs, rows, slot)
        maxima = _max(bufs, rows, slot)
        status = _vector_tensor(guard, VL, 1)
        with tla.vec.func(mode="simd"):
            active, _ = tla.update_mask(rows, dtype=tla.Float32)
            anchor = tla.full(_MODE2_SOFTMAX_ANCHOR, dtype=tla.Float32)
            zero = tla.full(0.0, dtype=tla.Float32)
            if has_sinks:
                values = ub_sinks.load()
                signless = tla.full(0x7FFFFFFF, dtype=tla.Int32)
                bits = tla.bitwise_and(values.bitcast(tla.Int32), signless)
                upper = bits.reduce(tla.ReductionOp.MAX, mask=active)
                one_lane, _ = tla.update_mask(1, dtype=tla.Int32)
                limit = tla.full(_MODE2_SOFTMAX_BOUND, dtype=tla.Int32)
                outside = tla.cmp(upper, limit, mode="gt", mask=one_lane)
                bad = tla.where(outside, tla.full(1, dtype=tla.Int32), tla.full(0, dtype=tla.Int32))
                status.store(tla.max(status.load(), bad, mask=one_lane), mask=one_lane)
                sums.store(tla.exp(tla.sub(values, anchor), mask=active), mask=active)
            else:
                sums.store(zero, mask=active)
            maxima.store(anchor, mask=active)
            tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)


@tla.jit
def _single_query_insert_nz(dst, src, rows, dst_rows, src_rows, cols):
    c0 = 16
    width = cols // c0
    origin = tla.make_shape(rows, cols)
    src_stride = src_rows * c0
    src_layout = tla.make_layout(
        tla.make_shape((src_rows, 1), (c0, width)),
        tla.make_stride((c0, src_stride), (1, src_stride)),
        origin_shape=origin,
        layoutTag=tla.arch.zNUnAlign,
    )
    dst_layout = tla.make_layout(
        tla.make_shape((c0, dst_rows // c0), (c0, width)),
        tla.make_stride((c0, c0 * c0), (1, dst_rows * c0)),
        origin_shape=origin,
        layoutTag=tla.arch.zN,
    )
    source = tla.make_tensor(tla.recast_ptr(src, dtype=tla.BFloat16), src_layout)
    target = tla.make_tensor(tla.recast_ptr(dst, dtype=tla.BFloat16), dst_layout)
    tla.copy(target, source)


_DECODE_CHUNK_ROWS = 16
_DECODE_RAW_ROWS = (2 * _DECODE_CHUNK_ROWS * REC_BYTES + 2 * HEAD_DIM - 1) // (2 * HEAD_DIM)
NPU_ARCH = "--npu-arch 3510"
_ZERO_LEN = {}
_EXECUTOR_CACHE = {}
_EXECUTOR_CACHE_LIMIT = 16
_HOT_RUN_CACHE = {}
_DUMMY_CACHE = {}
_DEV_PROP = {}


def _zero_len(device):
    key = str(device)
    cached = _ZERO_LEN.get(key)
    if cached is None:
        cached = torch.empty((0,), dtype=torch.float32, device=device)
        _ZERO_LEN[key] = cached
    return cached


def _cube_cores(device):
    key = str(device)
    cores = _DEV_PROP.get(key)
    if cores is None:
        cores = int(torch_npu.npu.get_device_properties(device).cube_core_num)
        if cores < 1:
            raise RuntimeError("NPU device reports no available Cube cores")
        _DEV_PROP[key] = cores
    return cores


def _dummy(device, dtype):
    key = (str(device), str(dtype))
    cached = _DUMMY_CACHE.get(key)
    if cached is None:
        cached = torch.zeros(1, dtype=dtype, device=device)
        _DUMMY_CACHE[key] = cached
    return cached


def _q_tile(heads):
    """Compile-time M tile for a query-head count.

    The fused fixed-exponent decode pass is written and validated for the
    reference kernel's 64-row cube tile: its L0C halves, packed probability
    buffer and vector row masks all assume ``Q_ROWS = 64``.  Smaller tiles
    compile but leave the last vector group of the second output half holding
    whatever the previous stage left in UB, so a handful of query rows come back
    as saturated garbage.  Until that path is re-derived for a partial tile,
    every head count is zero-padded up to 64 rows and the output is truncated
    back to the caller's head count.  Padded rows are all-zero, so their scores
    are exactly 0 and they never perturb a live row's softmax.
    """
    return Q_ROWS


_PAD_CACHE = {}


def _pad_query(q):
    """Zero-pad the head axis up to the fractal-aligned M tile.

    Returns ``(padded, heads)`` where ``heads`` is the live head count, or
    ``(q, None)`` when no padding is needed.  Padding rows are zero, so their
    scores are exactly 0 and they never disturb the softmax of live rows; the
    caller truncates the output back to ``heads``.

    The padded staging buffer is cached per ``(device, rows, tile, dtype)`` and
    only its live head slice is refreshed.  Rows past ``heads`` are zeroed once
    when the buffer is created and never written afterwards, so the per-call
    cost drops to one slice copy instead of a full ``ZerosLike`` of the padded
    extent plus the copy (that pair cost 4-7 us of isolated kernel time on the
    H=8/16/32 cases).
    """
    heads = int(q.shape[1])
    tile = _q_tile(heads)
    if heads == tile:
        return q, None
    key = (str(q.device), int(q.shape[0]), tile, q.dtype, int(q.shape[2]))
    padded = _PAD_CACHE.get(key)
    if padded is None:
        if len(_PAD_CACHE) >= _EXECUTOR_CACHE_LIMIT:
            _PAD_CACHE.clear()
        padded = torch.zeros((q.shape[0], tile, q.shape[2]), dtype=q.dtype, device=q.device)
        _PAD_CACHE[key] = padded
    padded[:, :heads] = q
    return padded, heads


def _truncate_heads(tensor, heads):
    """Trim the padded head axis back to the caller's head count.

    The trimmed tensor is a view, not a copy: the kernel already wrote only the
    live head rows, and forcing ``contiguous()`` here materialises a full
    ``[T, H, 512]`` copy that the caller immediately hands to the next stage.
    On the H=8/16/32 cases that extra copy was the single biggest aux kernel
    (3.0-5.5 us, versus 34-42 us of total device time at small T), and the
    returned view is contiguous per row anyway, which is what downstream
    consumers (attention output -> projection) need.
    """
    if heads is None:
        return tensor
    return tensor[:, :heads]


def _check_tensor(name, value, dtype, ndim=None):
    if value is None:
        raise ValueError(f"{name} is required")
    if value.dtype != dtype:
        raise ValueError(f"{name} must be {dtype}")
    if not value.is_contiguous():
        raise ValueError(f"{name} must be contiguous")
    if ndim is not None and value.ndim != ndim:
        raise ValueError(f"{name} must be {ndim}-D")


_CU_CACHE = {}


def _metadata_cache_key(value):
    version = value._version if isinstance(value, torch.Tensor) and (not value.is_inference()) else None
    return (id(value), version)


def _build_cu(cu, seqused, batch, per_batch, device):
    key = (_metadata_cache_key(cu), _metadata_cache_key(seqused), batch, per_batch, str(device))
    hit = _CU_CACHE.get(key)
    if hit is not None and hit[0] is cu and (hit[1] is seqused):
        return hit[2]
    result = _build_cu_impl(cu, seqused, batch, per_batch, device)
    if len(_CU_CACHE) >= 64:
        _CU_CACHE.clear()
    _CU_CACHE[key] = (cu, seqused, result)
    return result


def _build_cu_impl(cu, seqused, batch, per_batch, device):
    i32 = torch.int32
    if cu is not None:
        _check_tensor("cu_seqlens", cu, i32, 1)
        t = cu.to(i32).contiguous()
        return (t, [int(v) for v in t.reshape(-1).tolist()])
    if seqused is not None:
        _check_tensor("seqused", seqused, i32, 1)
        vals = [int(v) for v in seqused.reshape(-1).tolist()]
        acc = [0]
        for v in vals:
            acc.append(acc[-1] + v)
        return (torch.tensor(acc, dtype=i32, device=device), acc)
    if per_batch is not None:
        n, step = (int(per_batch[0]), int(per_batch[1]))
        acc = [i * step for i in range(n + 1)]
        return (torch.tensor(acc, dtype=i32, device=device), acc)
    if batch is None:
        raise ValueError("cannot derive cu_seqlens: pass cu_seqlens_* or seqused_*")
    acc = [0] * (int(batch) + 1)
    return (torch.tensor(acc, dtype=i32, device=device), acc)


_MODE2_QUERY_DIM = HEAD_DIM + ROPE_DIM
_MODE2_RECORD_BYTES = HEAD_DIM + 2 * ROPE_DIM + 4 * 4
_MODE2_TOPK = 2048
_MODE2_PAGE_SIZE = 128
# The paged path supports 2M logical tokens. A Host plan may also address the reserved page zero.
_MODE2_MAX_PAGES_PER_SEQ = 16384
_MODE2_MAX_HOST_PAGES = _MODE2_MAX_PAGES_PER_SEQ + 1
_MODE2_LOCAL_TABLE_PAGES = 1024
_MODE2_GATHER_ROWS = 16
_MODE2_FP8_GROUP = 128
_MODE2_SCALE_OFFSET = HEAD_DIM + 2 * ROPE_DIM
_MODE2_INVALID_ROW = -1
_MODE2_PAIR_TAG = 1 << 31
_MODE2_PAIR_MAX_DELTA = 1 << 27

# MTE2 pads each 656-byte GM record to a 32-byte boundary in UB.
_MODE2_UB_RECORD_BYTES = 672
# Diagnostic switch: force two single-record reads instead of one paired 2-row
# DMA.  Kept as a constant so the kernel stays branch-free under compilation.
# Paired reads halve the MTE2 command count on the tiny shapes: on
# ``b01-kv64k-h16-m100`` the speedup against Triton gather + vLLM QSFA goes from
# 0.948 to 1.288, and on ``b01-kv1m-h16-m100`` from 0.938 to 1.093.  The
# descending-pair guard in ``_mode2_gather`` keeps the pairing correct.
_MODE2_NO_PAIR = False


@tla.jit
def _mode2_resolve_records(
    ids,
    table,
    resolved,
    weights,
    count,
    visible,
    pages,
    width,
    pair_descriptors,
    physical_indices: tla.Constexpr[bool] = False,
):
    table_length = (visible + _MODE2_PAGE_SIZE - 1) // _MODE2_PAGE_SIZE
    # The staged page table is a fixed-width UB window.  A logical context wider
    # than that window (the 1M-token family) cannot be indexed through it, so
    # clamp the view to the advertised allocation; the physical-index path does
    # not read it at all, and this keeps the descriptor from reaching past the
    # buffer into the neighbouring allocations.
    if tla.const_expr(physical_indices):  # noqa: SIM114 - retain upstream DSL control flow
        table_length = tla.as_numeric(_MODE2_LOCAL_TABLE_PAGES)
    elif table_length > _MODE2_LOCAL_TABLE_PAGES:
        table_length = tla.as_numeric(_MODE2_LOCAL_TABLE_PAGES)
    block_table = _vector_tensor(table, table_length, 1)
    logical_ids = _vector_tensor(ids, width, 1)
    descriptors = _vector_tensor(resolved, width, 1)
    if tla.const_expr(weights is not None):
        tile_weights = _vector_tensor(weights, width, 1)
    with tla.vec.func(mode="simd"):
        limit = tla.full(visible, dtype=tla.Int32).bitcast(tla.UInt32)
        page_limit = tla.full(pages, dtype=tla.Int32).bitcast(tla.UInt32)
        invalid = tla.full(_MODE2_INVALID_ROW, dtype=tla.Int32)
        page_mask = tla.full(_MODE2_PAGE_SIZE - 1, dtype=tla.Int32)
        # A compact resolver plan already names physical rows, so its bound is the
        # registered pool's page extent, never ``visible``: the latter is a
        # *logical* token window (``used_kv`` minus the causal tail), and applying
        # it to physical rows drops live plan entries at random -- 66 of the
        # 65664 rows of the 64k pool, i.e. ~2 columns per T=12 plan.  A dropped
        # entry is then read by nobody (``_mode2_gather`` skips ``-1``), so the
        # raw bank keeps the previous same-bank tile's record and the refill
        # scatter writes those bytes into Hot, while the attention drops the same
        # column from the softmax.
        pool_limit = tla.shift_left(tla.full(pages, dtype=tla.Int32), 7).bitcast(tla.UInt32)
        if tla.const_expr(weights is not None):
            zero = tla.full(0.0, dtype=tla.Float32)
            masked = tla.full(float("-inf"), dtype=tla.Float32)
        if tla.const_expr(pair_descriptors):
            lanes = tla.arange(dtype=tla.Int32)
            one = tla.full(1, dtype=tla.Int32)
            zero_i = tla.full(0, dtype=tla.Int32)
            peer_lanes = tla.bitwise_xor(lanes, one)
            odd_lanes = tla.cmp(tla.bitwise_and(lanes, one), zero_i, mode="ne")
            pair_tag = tla.full(-_MODE2_PAIR_TAG, dtype=tla.Int32)
            max_delta = tla.full(_MODE2_PAIR_MAX_DELTA, dtype=tla.Int32).bitcast(tla.UInt32)
        lanes = tla.arange(dtype=tla.Int32)
        remaining = count if tla.const_expr(count is not None) else tla.as_numeric(0)
        requested = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.UInt32)
        # A full tile uses all lanes. A supplied TopK count bounds the final tile.
        for chunk in tla.range(width // VL):
            if tla.const_expr(count is not None):
                requested = tla.cmp(lanes, remaining, mode="lt")
                remaining = remaining - VL
            logical = _vector_view(logical_ids, chunk, VL).load()
            if tla.const_expr(physical_indices):
                # ``logical`` is already a pool row here: keep the unsigned test so
                # the plan's own ``-1`` stays invalid, but bound it by the pool.
                live = tla.cmp(logical.bitcast(tla.UInt32), pool_limit, mode="lt", mask=requested)
                valid = live
                row = logical
            else:
                live = tla.cmp(logical.bitcast(tla.UInt32), limit, mode="lt", mask=requested)
                logical_page = tla.shift_right(logical, 7)
                physical_page = tla.gather(block_table, logical_page, mask=live)
                valid = tla.cmp(physical_page.bitcast(tla.UInt32), page_limit, mode="lt", mask=live)
                in_page = tla.bitwise_and(logical, page_mask)
                row = in_page + tla.shift_left(physical_page, 7)
            if tla.const_expr(pair_descriptors):
                row = tla.mul(row, _MODE2_RECORD_BYTES // 16)
            row = tla.where(valid, row, invalid)
            if tla.const_expr(pair_descriptors):
                peer = tla.gather(row, peer_lanes)
                row_u = row.bitcast(tla.UInt32)
                peer_u = peer.bitcast(tla.UInt32)
                low = tla.min(row_u, peer_u).bitcast(tla.Int32)
                high = tla.max(row_u, peer_u).bitcast(tla.Int32)
                delta = high - low
                both = tla.cmp(high, zero_i, mode="ge")
                near = tla.cmp(delta.bitcast(tla.UInt32), max_delta, mode="lt", mask=both)
                pair = tla.cmp(delta, zero_i, mode="ne", mask=near)
                # Even lanes contain the lower address, odd lanes contain the tagged distance.
                pair_entry = tla.where(odd_lanes, tla.bitwise_or(delta, pair_tag), low)
                row = tla.where(pair, pair_entry, row)
            _vector_view(descriptors, chunk, VL).store(row.bitcast(tla.UInt32))
            if tla.const_expr(weights is not None):
                _vector_view(tile_weights, chunk, VL).store(tla.where(valid, zero, masked))


@tla.jit
def _mode2_tile_weights(resolved, weights):
    descriptors = _vector_tensor(resolved, KV_BLOCK, 1)
    tile_weights = _vector_tensor(weights, KV_BLOCK, 1)
    with tla.vec.func(mode="simd"):
        invalid = tla.full(_MODE2_INVALID_ROW, dtype=tla.Int32).bitcast(tla.UInt32)
        zero = tla.full(0.0, dtype=tla.Float32)
        masked = tla.full(float("-inf"), dtype=tla.Float32)
        for chunk in tla.range(KV_BLOCK // VL):
            descriptor = _vector_view(descriptors, chunk, VL).load()
            live = tla.cmp(descriptor, invalid, mode="ne")
            _vector_view(tile_weights, chunk, VL).store(tla.where(live, zero, masked))
        tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)


def _mode2_fp8_cast(slot):
    return tla.params.CastParams(
        reg_slot=slot,
        sat_mode=tla.params.SatMode.UNKNOWN,
        round_mode=tla.params.RoundMode.CAST_NONE,
    )


def _mode2_bf16_cast(slot):
    return tla.params.CastParams(
        reg_slot=slot,
        sat_mode=tla.params.SatMode.NOSAT,
        round_mode=tla.params.RoundMode.CAST_RINT,
    )


@tla.jit
def _mode2_unpack_group(fp8, row, column, scale, byte_mask, cast_mask, interleaved: tla.Constexpr[bool]):
    slot0 = tla.params.RegSlot.ZERO
    slot1 = tla.params.RegSlot.ONE
    expand0 = _mode2_fp8_cast(slot0)
    narrow0 = _mode2_bf16_cast(slot0)
    if tla.const_expr(interleaved):
        unpack = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_UNPACK_B16)
        values = _matrix_tile(fp8, row, column // 2, 1, 64).load(params=unpack).bitcast(tla.Float8E4M3FN)
        lo = values.to(tla.Float32, expand0, mask=byte_mask)
        hi = values.to(tla.Float32, _mode2_fp8_cast(slot1), mask=byte_mask)
        even = tla.mul(lo, scale).to(tla.BFloat16, narrow0, mask=cast_mask)
        odd = tla.mul(hi, scale).to(tla.BFloat16, _mode2_bf16_cast(slot1), mask=cast_mask)
        packed = tla.bitwise_or(even.bitcast(tla.UInt16), odd.bitcast(tla.UInt16)).bitcast(tla.BFloat16)
    else:
        unpack = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_UNPACK4_B8)
        src0 = _matrix_tile(fp8, row, column, 1, VL).load(params=unpack)
        src1 = _matrix_tile(fp8, row, column + VL, 1, VL).load(params=unpack)
        lo = src0.to(tla.Float32, expand0, mask=byte_mask)
        hi = src1.to(tla.Float32, expand0, mask=byte_mask)
        lo_bf = tla.mul(lo, scale).to(tla.BFloat16, narrow0, mask=cast_mask)
        hi_bf = tla.mul(hi, scale).to(tla.BFloat16, narrow0, mask=cast_mask)
        packed, _ = tla.deinterleave(lo_bf, hi_bf)
    return packed


@tla.jit
def _mode2_pack_records(
    raw,
    out,
    weights,
    interleaved: tla.Constexpr[bool],
    masked_cast: tla.Constexpr[bool] = False,
    descriptor_mask: tla.Constexpr[bool] = False,
    suffix=None,
):
    rows = _MODE2_GATHER_ROWS if suffix is None else KV_BLOCK // 2
    pitch = rows + 1
    tag = tla.arch.RowMajor
    if tla.const_expr(interleaved):
        fp8 = _matrix_tensor(
            tla.recast_ptr(raw, dtype=tla.UInt16), rows, HEAD_DIM // 2, _MODE2_UB_RECORD_BYTES // 2, 1, tag
        )
    else:
        fp8 = _matrix_tensor(
            tla.recast_ptr(raw, dtype=tla.Float8E4M3FN), rows, HEAD_DIM, _MODE2_UB_RECORD_BYTES, 1, tag
        )
    scales = _matrix_tensor(
        tla.recast_ptr(raw + _MODE2_SCALE_OFFSET, dtype=tla.Float32), rows, 4, _MODE2_UB_RECORD_BYTES // 4, 1, tag
    )
    rope = _matrix_tensor(
        tla.recast_ptr(raw + HEAD_DIM, dtype=tla.BFloat16), rows, ROPE_DIM, _MODE2_UB_RECORD_BYTES // 2, 1, tag
    )
    weights_i32 = _vector_tensor(tla.recast_ptr(weights, dtype=tla.Int32), rows, 1)
    weight_high = _matrix_tensor(tla.recast_ptr(weights, dtype=tla.UInt16), rows, 2, 2, 1, tag)
    # Each row starts inside one C0 block. The block store advances by pitch blocks.
    out_cols = _MODE2_QUERY_DIM if suffix is None else _MODE2_FP8_GROUP
    out_tile = _matrix_tensor(tla.recast_ptr(out, dtype=tla.BFloat16), rows, out_cols * pitch, 16, 1, tag)
    if tla.const_expr(suffix is not None):
        suffix_tile = _matrix_tensor(
            tla.recast_ptr(suffix, dtype=tla.BFloat16),
            rows,
            (_MODE2_QUERY_DIM - _MODE2_FP8_GROUP) * pitch,
            16,
            1,
            tag,
        )
    with tla.vec.func(mode="simd"):
        fp8_mask = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float8E4M3FN)
        bf16_mask = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.BFloat16)
        rope_mask, _ = tla.update_mask(ROPE_DIM, dtype=tla.BFloat16)
        zero = tla.full(0, dtype=tla.BFloat16)
        invalid = tla.full(_MODE2_INVALID_ROW if descriptor_mask else 0, dtype=tla.Int32)
        invalid16 = tla.full(_MODE2_INVALID_ROW if descriptor_mask else 0, dtype=tla.Int16).bitcast(tla.UInt16)
        cmp_mode = "ne" if descriptor_mask else "eq"
        brc32 = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32)
        brc16 = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B16)
        block_store = tla.params.BlockStoreParams(block_stride=pitch)
        for row in tla.range(rows):
            wt16 = _matrix_tile(weight_high, row, 1, 1, 1).load(params=brc16)
            live16 = tla.cmp(wt16, invalid16, mode=cmp_mode)
            if tla.const_expr(interleaved or masked_cast):
                wt = _vector_view(weights_i32, row, 1).load(params=brc32)
                live32 = tla.cmp(wt, invalid, mode=cmp_mode)
            else:
                live32 = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
            for group in static_range(HEAD_DIM // _MODE2_FP8_GROUP):
                scale = _matrix_tile(scales, row, group, 1, 1).load(params=brc32)
                values = _mode2_unpack_group(fp8, row, group * _MODE2_FP8_GROUP, scale, fp8_mask, live32, interleaved)
                if tla.const_expr(not interleaved and not masked_cast):
                    values = tla.where(live16, values, zero)
                if tla.const_expr(suffix is not None and group > 0):
                    start = (group - 1) * _MODE2_FP8_GROUP * pitch
                    output = _matrix_tile(suffix_tile, row, start, 1, _MODE2_FP8_GROUP)
                else:
                    start = group * _MODE2_FP8_GROUP * pitch
                    output = _matrix_tile(out_tile, row, start, 1, _MODE2_FP8_GROUP)
                output.store(values, params=block_store, mask=bf16_mask)
            rope_data = _matrix_tile(rope, row, 0, 1, ROPE_DIM).load()
            if tla.const_expr(suffix is not None):
                out_rope = _matrix_tile(suffix_tile, row, (HEAD_DIM - _MODE2_FP8_GROUP) * pitch, 1, ROPE_DIM)
            else:
                out_rope = _matrix_tile(out_tile, row, HEAD_DIM * pitch, 1, ROPE_DIM)
            out_rope.store(tla.where(live16, rope_data, zero), params=block_store, mask=rope_mask)


@tla.jit
def _mode2_pack_records_for_cache(raw, packed, weights, cache_mode, descriptor_mask: tla.Constexpr[bool]):
    if cache_mode == 4:
        _mode2_pack_records(raw, packed, weights, True, descriptor_mask=descriptor_mask)
    else:
        _mode2_pack_records(raw, packed, weights, False, descriptor_mask=descriptor_mask)


@tla.jit
def _mode2_pack_records_with_masked_cast(raw, packed, weights, interleaved):
    if interleaved != 0:
        _mode2_pack_records(raw, packed, weights, True)
    else:
        _mode2_pack_records(raw, packed, weights, False, masked_cast=True)


@tla.jit
def _mode2_pack_initial_tile(raw, prefix, suffix, weights):
    _mode2_pack_records(raw, prefix, weights, True, suffix=suffix)


@tla.jit
def _mode2_guard_empty_rows(sums, maxima, q_rows: tla.Constexpr[int] = 64):
    sum_tensor = _vector_tensor(sums, VL, 1)
    max_tensor = _vector_tensor(maxima, VL, 1)
    with tla.vec.func(mode="simd"):
        rows = q_rows // 2
        active, _ = tla.update_mask(rows, dtype=tla.Float32)
        total = sum_tensor.load()
        peak = max_tensor.load()
        nonempty = tla.cmp(total, 0.0, mode="gt", mask=active)
        one = tla.full(1.0, dtype=tla.Float32)
        masked = tla.full(float("-inf"), dtype=tla.Float32)
        sum_tensor.store(tla.where(nonempty, total, one), mask=active)
        max_tensor.store(tla.where(nonempty, peak, masked), mask=active)
        tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)


@tla.jit
def _mode2_stage_read(
    kv, resolved, row, raw, cache_mode, refill_hot, refill_base, contiguous_refill: tla.Constexpr[bool], refill_count
):
    """Read one group of records, splitting Host misses from Hot hits."""
    rows = tla.Int32(_MODE2_GATHER_ROWS)
    if tla.const_expr(refill_hot is not None):
        split = _clamp_row_count(refill_count - row, _MODE2_GATHER_ROWS)
        _mode2_read_mixed(raw, kv.ptr, refill_hot.ptr, resolved + row, refill_base + row, rows, split, cache_mode)
    else:
        _mode2_read_records(raw, kv.ptr, resolved + row, rows, cache_mode, False)


@tla.jit
def _mode2_stage_tile(
    sync,
    bufs,
    kv,
    indices,
    ids,
    table,
    resolved,
    weights,
    first,
    count,
    visible,
    pages,
    slot,
    cache_mode,
    physical_indices: tla.Constexpr[bool] = False,
    refill_hot=None,
    refill_base=None,
    contiguous_refill: tla.Constexpr[bool] = False,
    refill_count=None,
):
    """Load an online softmax tile using the resolver's physical row IDs."""
    with tla.vector():
        index_layout = _vector_layout(KV_BLOCK, 1)
        tla.copy(tla.make_tensor(ids, index_layout), tla.make_tensor(indices.ptr + first, index_layout))
        _signal_pipe(sync.phy_m2v)
        _mode2_resolve_records(ids, table, resolved, weights, count, visible, pages, KV_BLOCK, False, physical_indices)
        _signal_pipe(sync.phy_vs)
        start = tla.arch.sub_block_idx() * (KV_BLOCK // 2)
        raw_first = tla.recast_ptr(bufs.ub_kv0, dtype=tla.UInt8)
        raw_second = raw_first + _MODE2_GATHER_ROWS * _MODE2_UB_RECORD_BYTES
        packed_first = tla.recast_ptr(bufs.ub_kv1, dtype=tla.UInt16)
        packed_second = tla.recast_ptr(bufs.ub_o16, dtype=tla.UInt16)
        key_l1 = tla.recast_ptr(_k_slot_ptr(bufs, slot, _MODE2_QUERY_DIM), dtype=tla.UInt16)
        first_record = sync.m_dq_rec0
        second_record = sync.m_dq_rec1
        first_packed = sync.m_dq_out0
        second_packed = sync.m_o16
        first_record.lock(pipe=tla.pipes.MTE2)
        _mode2_stage_read(
            kv, resolved, start, raw_first, cache_mode, refill_hot, refill_base, contiguous_refill, refill_count
        )
        first_record.unlock(pipe=tla.pipes.MTE2)
        chunks = KV_BLOCK // (2 * _MODE2_GATHER_ROWS)
        for chunk in static_range(chunks):
            row = start + chunk * _MODE2_GATHER_ROWS
            first = chunk % 2 == 0
            record_lock = first_record if first else second_record
            packed_lock = first_packed if first else second_packed
            raw = raw_first if first else raw_second
            packed = packed_first if first else packed_second
            if chunk + 1 < chunks:
                next_lock = second_record if first else first_record
                next_raw = raw_second if first else raw_first
                next_lock.lock(pipe=tla.pipes.MTE2)
                _mode2_stage_read(
                    kv,
                    resolved,
                    row + _MODE2_GATHER_ROWS,
                    next_raw,
                    cache_mode,
                    refill_hot,
                    refill_base,
                    contiguous_refill,
                    refill_count,
                )
                next_lock.unlock(pipe=tla.pipes.MTE2)
            record_lock.lock(pipe=tla.pipes.VECTOR)
            packed_lock.lock(pipe=tla.pipes.VECTOR)
            _mode2_pack_records_for_cache(raw, packed, weights + row, cache_mode, False)
            record_lock.unlock(pipe=tla.pipes.VECTOR)
            packed_lock.unlock(pipe=tla.pipes.VECTOR)
            packed_lock.lock(pipe=tla.pipes.MTE3)
            pitch = _MODE2_GATHER_ROWS + 1
            _single_query_insert_nz(
                key_l1 + row * 16,
                packed,
                _MODE2_GATHER_ROWS,
                KV_BLOCK,
                pitch,
                _MODE2_QUERY_DIM,
            )
            packed_lock.unlock(pipe=tla.pipes.MTE3)
        _set_both_aiv(sync.kv_stage_ready, tla.pipes.MTE3)


@tla.jit
def _mode2_load_prob(sync, bufs, prob_l0_free, q_rows: tla.Constexpr[int] = 64):
    tla.wait_flag(prob_l0_free)
    _wait_both_aiv(sync.p_ready, tla.pipes.MTE1)
    probs = l1_p_tensor(bufs.l1_p, tla.BFloat16, q_rows)
    p_l0 = tla.make_tensor(
        bufs.l0a1 + q_rows * D_CHUNK,
        tla.make_layout_with_tag((q_rows, KV_BLOCK), tla.BFloat16, tla.arch.zN),
    )
    tla.copy(p_l0, probs)
    _set_both_aiv(sync.p_free, tla.pipes.MTE1)


@tla.jit
def _mode2_qk(
    sync,
    bufs,
    q_l1,
    slot,
    swap_l0: tla.Constexpr[bool] = False,
    prob_l0_free=None,
    has_value=False,
    first_depth_ready=None,
    q_rows: tla.Constexpr[int] = 64,
):
    with tla.cube():
        dt = tla.BFloat16
        m = q_rows
        scores = tla.make_tensor(
            bufs.l0c_s,
            tla.make_layout_with_tag((m, KV_BLOCK), tla.Float32, tla.arch.L0Clayout),
        )
        score_layout = _matrix_layout(m, KV_BLOCK, KV_BLOCK, 1, tla.arch.RowMajor)
        tla.wait_flag(sync.s_fix_done)
        for panel in static_range(NUM_D_CHUNKS + 1):
            depth = ROPE_DIM if panel == NUM_D_CHUNKS else D_CHUNK
            ptr = _k_slot_ptr(bufs, slot, _MODE2_QUERY_DIM) + panel * D_CHUNK * KV_BLOCK
            k_panel = tla.make_tensor(ptr, tla.make_layout_with_tag((depth, KV_BLOCK), dt, tla.arch.nZ))
            bank = (panel + int(swap_l0)) % 2
            free = sync.ab_free0 if bank == 0 else sync.ab_free1
            ready = sync.ab_ready0 if bank == 0 else sync.ab_ready1
            q_ptr = bufs.l0a0 if bank == 0 else bufs.l0a1
            if panel == 0:
                q_ptr = bufs.l0a0 + q_rows * D_CHUNK
            a = tla.make_tensor(q_ptr, tla.make_layout_with_tag((m, depth), dt, tla.arch.zN))
            b = tla.make_tensor_like(bufs.l0b0 if bank == 0 else bufs.l0b1, k_panel)
            tla.wait_flag(free)
            if panel != 0:
                tla.copy(a, _matrix_tile(q_l1, 0, (panel - 1) * D_CHUNK, m, depth))
            if panel == 0:
                _wait_both_aiv(
                    sync.kv_stage_ready if first_depth_ready is None else first_depth_ready,
                    tla.pipes.MTE1,
                )
            if tla.const_expr(panel == 1 and first_depth_ready is not None):
                _wait_both_aiv(sync.kv_stage_ready, tla.pipes.MTE1)
            tla.copy(b, k_panel)
            _signal_pipe(ready)
            tla.mmad(scores, a, b, init_c=panel == 0)
            tla.set_flag(free)
            if tla.const_expr(prob_l0_free is not None and panel == 3):
                if has_value:
                    _mode2_load_prob(sync, bufs, prob_l0_free)
        _signal_pipe(sync.s_mm_ready)
        _wait_both_aiv(sync.s_free, tla.pipes.FIX)
        tla.copy(
            tla.make_tensor(bufs.ub_s, score_layout),
            scores,
            tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.SPLIT_M),
        )
        tla.set_flag(sync.s_fix_done)
        _set_both_aiv(sync.s_ready, tla.pipes.FIX)


_MODE2_SOFTMAX_ANCHOR = 44.36141956
_MODE2_SOFTMAX_BOUND = 0x42000000  # FP32 bits for 32.0


@tla.jit
def _mode2_fixed_softmax(
    scores,
    probs,
    sums,
    peaks,
    weights,
    scale,
    guard,
    descriptor_mask: tla.Constexpr[bool],
    columns=None,
    first: tla.Constexpr[bool] = False,
    last: tla.Constexpr[bool] = True,
    q_rows: tla.Constexpr[int] = 64,
):
    rows = q_rows // 2
    tag = tla.arch.RowMajor
    cols = _matrix_tensor(scores, rows, KV_BLOCK, KV_BLOCK, 1, tag)
    packed = _matrix_tensor(probs, rows, rows * KV_BLOCK, 16, 1, tag)
    totals = _vector_tensor(sums, rows, 1)
    maxima = _vector_tensor(peaks, VL, 1)
    status = _vector_tensor(guard, VL, 1)
    weights = tla.recast_ptr(weights, dtype=tla.Int32)
    masks = _vector_tensor(weights, KV_BLOCK, 1)
    if tla.const_expr(columns is not None):
        columns = _matrix_tensor(columns, rows, VL, VL, 1, tag)
    with tla.vec.func(mode="simd"):
        f32 = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
        bf = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.BFloat16)
        one, _ = tla.update_mask(1, dtype=tla.Int32)
        active_rows, _ = tla.update_mask(rows, dtype=tla.Float32)
        anchor = tla.full(_MODE2_SOFTMAX_ANCHOR, dtype=tla.Float32)
        zero = tla.full(0, dtype=tla.Int32)
        signless = tla.full(0x7FFFFFFF, dtype=tla.Int32)
        limit = tla.full(_MODE2_SOFTMAX_BOUND, dtype=tla.Int32)
        invalid = tla.full(_MODE2_INVALID_ROW if descriptor_mask else 0, dtype=tla.Int32)
        cmp_mode = "ne" if descriptor_mask else "eq"
        mask0 = tla.cmp(_vector_view(masks, 0, VL).load(), invalid, mode=cmp_mode)
        mask1 = tla.cmp(_vector_view(masks, 1, VL).load(), invalid, mode=cmp_mode)
        brc = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32)
        narrow = tla.params.CastParams(
            reg_slot=tla.params.RegSlot.ZERO,
            sat_mode=tla.params.SatMode.SAT,
            round_mode=tla.params.RoundMode.CAST_RINT,
        )
        block_store = tla.params.BlockStoreParams(block_stride=rows)
        write_sum = tla.const_expr(columns is None or last)
        sum_out = _vector_view(totals, 0, 1)
        sum_store = tla.params.UnalignStoreParams(post_mode=tla.params.PostMode.POST_MODE_UPDATE)
        magnitude = zero
        for row in tla.range(rows):
            if tla.const_expr(write_sum):
                previous = _vector_view(totals, row, 1).load(params=brc)
            s0 = tla.mul(_matrix_tile(cols, row, 0, 1, VL).load(), scale, mask=f32)
            s1 = tla.mul(_matrix_tile(cols, row, VL, 1, VL).load(), scale, mask=f32)
            m0 = tla.bitwise_and(s0.bitcast(tla.Int32), signless)
            m1 = tla.bitwise_and(s1.bitcast(tla.Int32), signless)
            magnitude = tla.max(magnitude, tla.where(mask0, m0, zero))
            magnitude = tla.max(magnitude, tla.where(mask1, m1, zero))
            p0 = tla.exp(tla.sub(s0, anchor, mask=f32), mask=mask0)
            p1 = tla.exp(tla.sub(s1, anchor, mask=f32), mask=mask1)
            a = p0.to(tla.BFloat16, narrow, mask=f32)
            b = p1.to(tla.BFloat16, narrow, mask=f32)
            # Sum the same rounded BF16 weights used by PV.
            # BF16 to FP32 widening uses CAST_NONE and SatMode.UNKNOWN.
            expand = _mode2_fp8_cast(tla.params.RegSlot.ZERO)
            total = tla.add(
                a.to(tla.Float32, expand, mask=bf),
                b.to(tla.Float32, expand, mask=bf),
            )
            if tla.const_expr(columns is not None and not first):
                total = total + _matrix_tile(columns, row, 0, 1, VL).load()
            if tla.const_expr(write_sum):
                denom = total.reduce(tla.ReductionOp.ADD, mask=f32)
                denom = tla.add(denom, previous, mask=one)
            else:
                _matrix_tile(columns, row, 0, 1, VL).store(total)
            bf16, _ = tla.deinterleave(a, b)
            _matrix_tile(packed, row, 0, 1, KV_BLOCK).store(bf16, params=block_store)
            if tla.const_expr(write_sum):
                sum_out = sum_out.store(denom, params=sum_store)
        if tla.const_expr(write_sum):
            maxima.store(anchor, mask=active_rows)
        upper = magnitude.reduce(tla.ReductionOp.MAX, mask=f32)
        outside = tla.cmp(upper, limit, mode="gt", mask=one)
        bad = tla.where(outside, tla.full(1, dtype=tla.Int32), zero)
        status.store(tla.max(status.load(), bad, mask=one), mask=one)
        tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)


@tla.jit
def _mode2_accumulate_columns(
    scores,
    probs,
    sums,
    peaks,
    weights,
    columns,
    scale,
    guard,
    first,
    last,
    descriptor_mask: tla.Constexpr[bool],
    q_rows: tla.Constexpr[int] = 64,
):
    if last != 0:
        if first != 0:
            _mode2_fixed_softmax(
                scores, probs, sums, peaks, weights, scale, guard, descriptor_mask, columns, True, True, q_rows=q_rows
            )
        else:
            _mode2_fixed_softmax(
                scores, probs, sums, peaks, weights, scale, guard, descriptor_mask, columns, False, True, q_rows=q_rows
            )
    else:
        if first != 0:
            _mode2_fixed_softmax(
                scores, probs, sums, peaks, weights, scale, guard, descriptor_mask, columns, True, False, q_rows=q_rows
            )
        else:
            _mode2_fixed_softmax(
                scores, probs, sums, peaks, weights, scale, guard, descriptor_mask, columns, False, False, q_rows=q_rows
            )


@tla.jit
def _mode2_softmax(
    sync,
    bufs,
    weights,
    scale,
    last,
    guard,
    fixed: tla.Constexpr[bool],
    first=False,
    column_sums: tla.Constexpr[bool] = False,
    descriptor_mask: tla.Constexpr[bool] = False,
    q_rows: tla.Constexpr[int] = 64,
):
    with tla.vector():
        rows = q_rows // 2
        dt = tla.BFloat16
        sub = tla.arch.sub_block_idx()
        peak = _max(bufs, rows).ptr
        total = _sum(bufs, rows).ptr
        prob = _ub_p(bufs, rows)
        _wait_both_aiv(sync.s_ready, tla.pipes.VECTOR)
        sync.m_p.lock(pipe=tla.pipes.VECTOR)
        if fixed:
            if tla.const_expr(column_sums):
                # PV stays in L0C while Vector accumulates sums in the unused output buffer.
                _mode2_accumulate_columns(
                    bufs.ub_s,
                    prob.ptr,
                    total,
                    peak,
                    weights,
                    bufs.ub_o,
                    scale,
                    guard,
                    tla.Int32(1 if first else 0),
                    tla.Int32(1 if last else 0),
                    descriptor_mask,
                    q_rows=q_rows,
                )
            else:
                _mode2_fixed_softmax(
                    bufs.ub_s,
                    prob.ptr,
                    total,
                    peak,
                    weights,
                    scale,
                    guard,
                    descriptor_mask,
                    q_rows=q_rows,
                )
        else:
            _mode2_online_softmax(
                bufs.ub_s,
                prob.ptr,
                peak,
                total,
                peak,
                total,
                _dm(bufs, rows).ptr,
                weights,
                scale,
                q_rows=q_rows,
            )
        if last:
            _mode2_guard_empty_rows(total, peak, q_rows=q_rows)
        _set_both_aiv(sync.s_free, tla.pipes.VECTOR)
        sync.m_p.unlock(pipe=tla.pipes.VECTOR)
        sync.m_p.lock(pipe=tla.pipes.MTE3)
        if fixed:
            _wait_both_aiv(sync.p_free, tla.pipes.MTE3)
        p_l1 = l1_p_tensor(bufs.l1_p, dt, q_rows)
        tla.copy(_matrix_view(p_l1, sub, 0, rows, KV_BLOCK), prob)
        sync.m_p.unlock(pipe=tla.pipes.MTE3)
        _set_both_aiv(sync.p_ready, tla.pipes.MTE3)


@tla.jit
def _mode2_resolve_query(
    sync,
    input_banks,
    indices,
    table,
    resolved,
    first,
    count,
    tiles,
    visible,
    pages,
    pair_descriptors: tla.Constexpr[bool],
    physical_indices: tla.Constexpr[bool] = False,
):
    with tla.vector():
        # Keep IDs in resolved: MTE2 prefetch can overwrite the raw-record input bank.
        raw = tla.recast_ptr(resolved, dtype=tla.Int32)
        record_lock = sync.m_dq_rec0
        width = tiles * KV_BLOCK
        _signal_pipe(sync.bc_v2m)
        layout = _vector_layout(width, 1)
        record_lock.lock(pipe=tla.pipes.MTE2)
        tla.copy(tla.make_tensor(raw, layout), tla.make_tensor(indices.ptr + first, layout))
        record_lock.unlock(pipe=tla.pipes.MTE2)
        record_lock.lock(pipe=tla.pipes.VECTOR)
        _mode2_resolve_records(
            raw,
            table,
            resolved,
            None,
            count,
            visible,
            pages,
            width,
            pair_descriptors,
            physical_indices,
        )
        record_lock.unlock(pipe=tla.pipes.VECTOR)
        _signal_pipe(sync.phy_vs)


@tla.jit
def _mode2_copy_records(dst, src, rows, gm_pitch, cache_policy):
    dst_words = tla.recast_ptr(dst, dtype=tla.UInt32)
    src_words = tla.recast_ptr(src, dtype=tla.UInt32)
    width = _MODE2_RECORD_BYTES // 4
    ub_pitch = _MODE2_UB_RECORD_BYTES // 4
    if tla.const_expr(isinstance(gm_pitch, int)):
        gm_stride = gm_pitch // 4
    else:
        gm_stride = gm_pitch.to(tla.Int64) // tla.Int64(4)
    dst_rows = _matrix_tensor(dst_words, rows, width, ub_pitch, 1, tla.arch.RowMajor)
    src_rows = _matrix_tensor(src_words, rows, width, gm_stride, 1, tla.arch.RowMajor)
    tla.copy(dst_rows, src_rows, cache_policy=cache_policy)


@tla.jit
def _mode2_copy_singles(dst, src, a, b, offset_a, offset_b, cache_policy):
    if a != tla.Int32(_MODE2_INVALID_ROW):
        _mode2_copy_records(dst, src + offset_a, 1, _MODE2_RECORD_BYTES, cache_policy)
    if b != tla.Int32(_MODE2_INVALID_ROW):
        _mode2_copy_records(dst + _MODE2_UB_RECORD_BYTES, src + offset_b, 1, _MODE2_RECORD_BYTES, cache_policy)


@tla.jit
def _mode2_gather(dst, src, resolved, rows, pair_descriptors, cache_policy):
    ids = _vector_tensor(tla.recast_ptr(resolved, dtype=tla.Int32), rows, 1)
    invalid = tla.Int32(_MODE2_INVALID_ROW)
    zero = tla.Int64(0)
    max_delta = tla.Int64(1 << 31)
    full_word = tla.Int64(0xFFFFFFFF)
    for row in tla.range(0, rows, 2):
        a = ids[row]
        output = dst + row * _MODE2_UB_RECORD_BYTES
        # An odd-length segment ends with a single record to avoid crossing the segment boundary.
        if row + 1 < rows:
            b = ids[row + 1]
            if tla.const_expr(pair_descriptors):
                offset_a = a.to(tla.Int64) * tla.Int64(16)
                if b < tla.Int32(_MODE2_PAIR_MAX_DELTA - _MODE2_PAIR_TAG):
                    stride = (b - tla.Int32(-_MODE2_PAIR_TAG)) * 16
                    _mode2_copy_records(output, src + offset_a, 2, stride, cache_policy)
                else:
                    offset_b = b.to(tla.Int64) * tla.Int64(16)
                    _mode2_copy_singles(output, src, a, b, offset_a, offset_b, cache_policy)
            else:
                offset_a = (a.to(tla.Int64) & full_word) * tla.Int64(_MODE2_RECORD_BYTES)
                offset_b = (b.to(tla.Int64) & full_word) * tla.Int64(_MODE2_RECORD_BYTES)
                low = offset_a if offset_a < offset_b else offset_b
                high = offset_b if offset_a < offset_b else offset_a
                delta = high - low
                # A paired MTE2 read always fills the lower destination lane from
                # ``src + low``.  That only reproduces the plan when column ``row``
                # is the lower address; a descending pair would swap the two
                # records.  Host plans over a 1M pool do hand out descending
                # neighbours about half the time, so require ascending order here
                # and fall back to two single reads otherwise.
                if not _MODE2_NO_PAIR and a != invalid and b != invalid and offset_a < offset_b and delta < max_delta:
                    _mode2_copy_records(output, src + offset_a, 2, delta, cache_policy)
                else:
                    _mode2_copy_singles(output, src, a, b, offset_a, offset_b, cache_policy)
        else:
            if tla.const_expr(pair_descriptors):
                offset_a = a.to(tla.Int64) * tla.Int64(16)
            else:
                offset_a = (a.to(tla.Int64) & full_word) * tla.Int64(_MODE2_RECORD_BYTES)
            if a != invalid:
                _mode2_copy_records(output, src + offset_a, 1, _MODE2_RECORD_BYTES, cache_policy)


@tla.jit
def _mode2_read_records(dst, src, resolved, rows, cache_mode, pair_descriptors: tla.Constexpr[bool]):
    if cache_mode == 4:
        _mode2_gather(dst, src, resolved, rows, pair_descriptors, tla.params.CachePolicy.DISABLE)
    else:
        _mode2_gather(dst, src, resolved, rows, pair_descriptors, tla.params.CachePolicy.NORMAL)


@tla.jit
def _mode2_read_mixed(
    dst,
    host_src,
    hot_src,
    host_ids,
    hot_ids,
    rows,
    split,
    cache_mode,
):
    """Gather one raw bank from Host for miss columns and from Hot for hits.

    ``split`` is how many of this bank's ``rows`` records are Host misses.  The
    prefix therefore comes from the registered Host pool (row ids in
    ``host_ids``) and the suffix from Hot (ids in ``hot_ids``).  The suffix is
    exactly what HiSparse leaves resident, so reading it is the only way a
    0%–99% miss plan can see the right keys; rewriting it would corrupt them.

    Descriptor pairing is disabled here on purpose: a pair spans two adjacent
    columns that may straddle the split and belong to different pools.
    """
    first = split
    if first > rows:
        first = rows
    if first < 0:
        first = tla.as_numeric(0)
    if first > 0:
        _mode2_read_records(dst, host_src, host_ids, first, cache_mode, False)
    rest = rows - first
    if rest > 0:
        _mode2_read_records(
            dst + first * _MODE2_UB_RECORD_BYTES,
            hot_src,
            hot_ids + first,
            rest,
            cache_mode,
            False,
        )


@tla.jit
def _mode2_scatter_refill(
    raw,
    hot,
    destinations,
    rows,
    contiguous: tla.Constexpr[bool] = False,
    first_col=None,
    count=None,
):
    """Scatter the live 656-byte raw UB records into dense Hot GM rows.

    ``first_col``/``count`` implement HiSparse partial refill: lane ``row`` of
    this bank carries absolute plan column ``first_col + row`` and is written
    only while that column stays below the query's ``miss_counts``.  Every
    column at or past ``count`` is a Hot-resident hit, so the Hot bytes there
    must stay exactly as the caller left them -- the attention read still walks
    all ``topk`` columns, only the write is gated.  ``count = 0`` therefore
    issues no MTE3 traffic at all (the 0% miss case).
    """
    width = _MODE2_RECORD_BYTES // 4
    ub_pitch = _MODE2_UB_RECORD_BYTES // 4
    dst_ids = _vector_tensor(tla.recast_ptr(destinations, dtype=tla.Int32), rows, 1)
    raw_words = tla.recast_ptr(raw, dtype=tla.UInt32)
    hot_words = tla.recast_ptr(hot, dtype=tla.UInt32)
    ub_layout = _matrix_layout(1, width, ub_pitch, 1, tla.arch.RowMajor)
    gm_layout = _matrix_layout(1, width, width, 1, tla.arch.RowMajor)
    live = rows
    if tla.const_expr(count is not None):
        live = count - first_col
        if live > rows:
            live = rows
        if live < 0:
            live = tla.as_numeric(0)
    if tla.const_expr(contiguous):
        # Full-refill allocation commonly hands each query one consecutive Hot
        # range.  Emit one strided 2-D DMA instead of 32 tiny MTE3 commands.
        # A partial plan never reaches here: its tail must not be rewritten.
        if live == rows:
            dst = dst_ids[0]
            source = tla.make_tensor(
                raw_words,
                tla.make_layout(
                    tla.make_shape(KV_BLOCK // 4, width), tla.make_stride(ub_pitch, 1), layoutTag=tla.arch.RowMajor
                ),
            )
            target = tla.make_tensor(
                hot_words + dst.to(tla.Int64) * tla.Int64(width),
                tla.make_layout(
                    tla.make_shape(KV_BLOCK // 4, width), tla.make_stride(width, 1), layoutTag=tla.arch.RowMajor
                ),
            )
            tla.copy(target, source)
            live = tla.as_numeric(0)
    for row in tla.range(live):
        dst = dst_ids[row]
        if dst >= 0:
            source = tla.make_tensor(raw_words + row * ub_pitch, ub_layout)
            target = tla.make_tensor(hot_words + dst.to(tla.Int64) * tla.Int64(width), gm_layout)
            tla.copy(target, source)


@tla.jit
def _mode2_prefetch_half(
    kv,
    resolved,
    raw_left,
    raw_right,
    left_lock,
    right_lock,
    cache_mode,
    pair_descriptors: tla.Constexpr[bool],
    refill_hot=None,
    refill_dst=None,
    refill_ready=None,
    refill_free=None,
    contiguous_refill: tla.Constexpr[bool] = False,
    refill_count=None,
    refill_first=None,
):
    start = tla.arch.sub_block_idx() * (KV_BLOCK // 2)
    half = KV_BLOCK // 4
    if tla.const_expr(refill_hot is not None):
        tla.wait_flag(refill_free)
    # Absolute plan columns covered by this bank's two halves.  When the plan is
    # partial, columns before ``refill_count`` are Host misses and must be read
    # from the registered Host pool, columns at or past it are Hot hits and must
    # be read from Hot.  One bank can straddle the split, so the split point is
    # computed per half instead of per tile.
    abs_left = (refill_first + start) if tla.const_expr(refill_first is not None) else start
    abs_right = abs_left + half
    left_lock.lock(pipe=tla.pipes.MTE2)
    if tla.const_expr(refill_hot is not None):
        split_left = refill_count - abs_left
        if split_left > half:
            split_left = tla.as_numeric(half)
        if split_left < 0:
            split_left = tla.as_numeric(0)
        _mode2_read_mixed(
            raw_left,
            kv.ptr,
            refill_hot.ptr,
            resolved + start,
            refill_dst + start,
            half,
            split_left,
            cache_mode,
        )
    else:
        _mode2_read_records(raw_left, kv.ptr, resolved + start, tla.Int32(half), cache_mode, pair_descriptors)
    left_lock.unlock(pipe=tla.pipes.MTE2)
    right_lock.lock(pipe=tla.pipes.MTE2)
    if tla.const_expr(refill_hot is not None):
        split_right = refill_count - abs_right
        if split_right > half:
            split_right = tla.as_numeric(half)
        if split_right < 0:
            split_right = tla.as_numeric(0)
        _mode2_read_mixed(
            raw_right,
            kv.ptr,
            refill_hot.ptr,
            resolved + start + half,
            refill_dst + start + half,
            half,
            split_right,
            cache_mode,
        )
    else:
        _mode2_read_records(raw_right, kv.ptr, resolved + start + half, tla.Int32(half), cache_mode, pair_descriptors)
    right_lock.unlock(pipe=tla.pipes.MTE2)
    if tla.const_expr(refill_hot is not None):
        tla.set_flag(refill_ready)
        tla.wait_flag(refill_ready)
        # ``start`` is this bank's absolute plan column (0/64 for the two
        # sub-blocks of one KV tile); the partial-refill gate compares against
        # the query's live miss count.
        _mode2_scatter_refill(
            raw_left,
            refill_hot.ptr,
            refill_dst + start,
            tla.Int32(half),
            contiguous_refill,
            abs_left,
            refill_count,
        )
        _mode2_scatter_refill(
            raw_right,
            refill_hot.ptr,
            refill_dst + start + half,
            tla.Int32(half),
            contiguous_refill,
            abs_right,
            refill_count,
        )
        tla.set_flag(refill_free)


@tla.jit
def _mode2_prefetch_tile(
    sync,
    kv,
    resolved,
    input_banks,
    bank,
    right_locks,
    cache_mode,
    pair_descriptors: tla.Constexpr[bool],
    refill_hot=None,
    refill_dst=None,
    contiguous_refill: tla.Constexpr[bool] = False,
    refill_count=None,
    refill_first=None,
):
    with tla.vector():
        if bank == 0:
            _mode2_prefetch_half(
                kv,
                resolved,
                input_banks[0],
                input_banks[1],
                sync.m_dq_rec0,
                right_locks[0],
                cache_mode,
                pair_descriptors,
                refill_hot,
                refill_dst,
                sync.kv_mte2_mte3_0,
                sync.kv_mte3_mte2_0,
                contiguous_refill,
                refill_count,
                refill_first,
            )
        else:
            _mode2_prefetch_half(
                kv,
                resolved,
                input_banks[2],
                input_banks[3],
                sync.m_dq_rec1,
                right_locks[1],
                cache_mode,
                pair_descriptors,
                refill_hot,
                refill_dst,
                sync.kv_mte2_mte3_1,
                sync.kv_mte3_mte2_1,
                contiguous_refill,
                refill_count,
                refill_first,
            )


@tla.jit
def _mode2_pack_half(
    sync,
    bufs,
    raw_left,
    raw_right,
    left_lock,
    right_lock,
    weights,
    slot,
    cache_mode,
    kv=None,
    resolved=None,
    interleaved_cast=None,
    pair_descriptors: tla.Constexpr[bool] = False,
    descriptor_mask: tla.Constexpr[bool] = False,
    refill_hot=None,
    refill_dst=None,
    refill_count=None,
    refill_first=None,
):
    start = tla.arch.sub_block_idx() * (KV_BLOCK // 2)
    dst_key = tla.recast_ptr(_k_slot_ptr(bufs, slot, _MODE2_QUERY_DIM), dtype=tla.UInt16)
    pitch = _MODE2_GATHER_ROWS + 1
    chunks = KV_BLOCK // (2 * _MODE2_GATHER_ROWS)
    quarter = KV_BLOCK // 4
    abs_left = (refill_first + start) if tla.const_expr(refill_first is not None) else start
    abs_right = abs_left + quarter
    if tla.const_expr(kv is not None):
        # Same two-pool split as the staging path: miss columns come from the
        # registered Host pool, Hot-resident hits come from Hot.
        left_lock.lock(pipe=tla.pipes.MTE2)
        if tla.const_expr(refill_hot is not None):
            split_left = refill_count - abs_left
            if split_left > quarter:
                split_left = tla.as_numeric(quarter)
            if split_left < 0:
                split_left = tla.as_numeric(0)
            _mode2_read_mixed(
                raw_left,
                kv.ptr,
                refill_hot.ptr,
                resolved + start,
                refill_dst + start,
                quarter,
                split_left,
                cache_mode,
            )
        else:
            _mode2_read_records(raw_left, kv.ptr, resolved + start, tla.Int32(quarter), cache_mode, pair_descriptors)
        left_lock.unlock(pipe=tla.pipes.MTE2)
    for chunk in static_range(chunks):
        if tla.const_expr(kv is not None and chunk == chunks // 2):
            right_lock.lock(pipe=tla.pipes.MTE2)
            if tla.const_expr(refill_hot is not None):
                split_right = refill_count - abs_right
                if split_right > quarter:
                    split_right = tla.as_numeric(quarter)
                if split_right < 0:
                    split_right = tla.as_numeric(0)
                _mode2_read_mixed(
                    raw_right,
                    kv.ptr,
                    refill_hot.ptr,
                    resolved + start + quarter,
                    refill_dst + start + quarter,
                    quarter,
                    split_right,
                    cache_mode,
                )
            else:
                _mode2_read_records(
                    raw_right,
                    kv.ptr,
                    resolved + start + quarter,
                    tla.Int32(quarter),
                    cache_mode,
                    pair_descriptors,
                )
            right_lock.unlock(pipe=tla.pipes.MTE2)
        left = chunk < chunks // 2
        raw = raw_left if left else raw_right
        record_lock = left_lock if left else right_lock
        if chunk % (chunks // 2) == 0:
            record_lock.lock(pipe=tla.pipes.VECTOR)
        raw = raw + (chunk % (chunks // 2)) * _MODE2_GATHER_ROWS * _MODE2_UB_RECORD_BYTES
        row = start + chunk * _MODE2_GATHER_ROWS
        packed_lock = sync.m_dq_out0 if chunk % 2 == 0 else sync.m_o16
        packed_ptr = bufs.ub_kv1 if chunk % 2 == 0 else bufs.ub_o16
        packed = tla.recast_ptr(packed_ptr, dtype=tla.UInt16)
        packed_lock.lock(pipe=tla.pipes.VECTOR)
        if tla.const_expr(interleaved_cast is not None):
            _mode2_pack_records_with_masked_cast(raw, packed, weights + row, interleaved_cast)
        else:
            _mode2_pack_records_for_cache(raw, packed, weights + row, cache_mode, descriptor_mask)
        if chunk % (chunks // 2) == chunks // 2 - 1:
            record_lock.unlock(pipe=tla.pipes.VECTOR)
        packed_lock.unlock(pipe=tla.pipes.VECTOR)
        packed_lock.lock(pipe=tla.pipes.MTE3)
        if chunk == 0:
            _wait_both_aiv(sync.kv_l1_free, tla.pipes.MTE3)
        _single_query_insert_nz(
            dst_key + row * 16,
            packed,
            _MODE2_GATHER_ROWS,
            KV_BLOCK,
            pitch,
            _MODE2_QUERY_DIM,
        )
        packed_lock.unlock(pipe=tla.pipes.MTE3)
    _set_both_aiv(sync.kv_stage_ready, tla.pipes.MTE3)


@tla.jit
def _mode2_prime_high_wave(
    sync,
    bufs,
    kv,
    banks,
    locks,
    resolved,
    weights,
    slot,
    cache_mode,
    depth_ready,
    pair_descriptors: tla.Constexpr[bool],
):
    # The first two raw banks are contiguous, so one VF can cover all 64 rows.
    with tla.vector():
        start = tla.arch.sub_block_idx() * (KV_BLOCK // 2)
        # Bank 0 is contiguous. Both this write and the first VF read
        # use its left lock. Later MTE2 sequences acquire that lock first.
        sync.m_dq_rec0.lock(pipe=tla.pipes.MTE2)
        _mode2_read_records(banks[0], kv.ptr, resolved + start, tla.Int32(KV_BLOCK // 2), cache_mode, pair_descriptors)
        sync.m_dq_rec0.unlock(pipe=tla.pipes.MTE2)

    with tla.vector():
        sub_start = tla.arch.sub_block_idx() * (KV_BLOCK // 2)
        dst = tla.recast_ptr(_k_slot_ptr(bufs, slot, _MODE2_QUERY_DIM), dtype=tla.UInt16) + sub_start * 16
        left = sync.m_dq_rec0
        left.lock(pipe=tla.pipes.VECTOR)
        prefix = tla.recast_ptr(bufs.ub_o16, dtype=tla.UInt16)
        # This wave does not write PV output before all QK tiles
        # have consumed the key ring. The prefix lock also orders the
        # suffix's vector stores before both MTE3 copies.
        suffix = tla.recast_ptr(bufs.ub_o, dtype=tla.UInt16)
        sync.m_o16.lock(pipe=tla.pipes.VECTOR)
        _mode2_pack_initial_tile(banks[0], prefix, suffix, weights + sub_start)
        left.unlock(pipe=tla.pipes.VECTOR)
        sync.m_o16.unlock(pipe=tla.pipes.VECTOR)
        sync.m_o16.lock(pipe=tla.pipes.MTE3)
        _wait_both_aiv(sync.kv_l1_free, tla.pipes.MTE3)
        _single_query_insert_nz(dst, prefix, 64, KV_BLOCK, 65, 128)
        sync.m_o16.unlock(pipe=tla.pipes.MTE3)
        _set_both_aiv(depth_ready, tla.pipes.MTE3)
        _single_query_insert_nz(dst + 128 * KV_BLOCK, suffix, 64, KV_BLOCK, 65, _MODE2_QUERY_DIM - 128)
        _set_both_aiv(sync.kv_stage_ready, tla.pipes.MTE3)
    _mode2_prefetch_tile(sync, kv, resolved + KV_BLOCK, banks, 1, locks, cache_mode, pair_descriptors)


@tla.jit
def _mode2_pack_tile(
    sync,
    bufs,
    input_banks,
    weights,
    bank,
    slot,
    right_locks,
    cache_mode,
    interleaved_cast,
    descriptor_mask: tla.Constexpr[bool] = False,
    refill_hot=None,
    refill_dst=None,
    refill_count=None,
    refill_first=None,
):
    with tla.vector():
        if bank == 0:
            _mode2_pack_half(
                sync,
                bufs,
                input_banks[0],
                input_banks[1],
                sync.m_dq_rec0,
                right_locks[0],
                weights,
                slot,
                cache_mode,
                interleaved_cast=interleaved_cast,
                descriptor_mask=descriptor_mask,
                refill_hot=refill_hot,
                refill_dst=refill_dst,
                refill_count=refill_count,
                refill_first=refill_first,
            )
        else:
            _mode2_pack_half(
                sync,
                bufs,
                input_banks[2],
                input_banks[3],
                sync.m_dq_rec1,
                right_locks[1],
                weights,
                slot,
                cache_mode,
                interleaved_cast=interleaved_cast,
                descriptor_mask=descriptor_mask,
                refill_hot=refill_hot,
                refill_dst=refill_dst,
                refill_count=refill_count,
                refill_first=refill_first,
            )


@tla.jit
def _mode2_query_bounds(
    task,
    cu_q,
    used_kv,
    batch,
    q_span,
    table_width,
    causal: tla.Constexpr[bool],
    infer_bounds: tla.Constexpr[bool],
):
    seq = tla.as_numeric(0)
    if q_span > 0:
        seq = task // q_span
    # Positive q_span means the host checked equally spaced offsets.
    if q_span == 0 or (not infer_bounds and (task < cu_q[seq] or task >= cu_q[seq + 1])):
        for b in tla.range(1, batch):
            if task >= cu_q[b]:
                seq = b
    visible = used_kv[seq]
    if causal:
        end = (seq + 1) * q_span if infer_bounds and q_span > 0 else cu_q[seq + 1]
        visible = visible - (end - task - 1)
    visible = _clamp_row_count(visible, table_width * _MODE2_PAGE_SIZE)
    return seq, visible


@tla.jit
def _mode2_load_table(table, block_table, seq, table_width):
    with tla.vector():
        layout = _vector_layout(table_width, 1)
        tla.copy(tla.make_tensor(table, layout), tla.make_tensor(block_table.ptr + seq * table_width, layout))


@tla.jit
def _mode2_fix_output_half(sync, bufs, ready, free, part: tla.Constexpr[int], q_rows: tla.Constexpr[int] = 64):
    m = q_rows
    width = HEAD_DIM // 2
    src = tla.make_tensor(
        bufs.l0c_o + part * m * width,
        tla.make_layout_with_tag((m, width), tla.Float32, tla.arch.L0Clayout),
    )
    dst = _matrix_tensor(
        bufs.ub_o + part * width,
        m,
        width,
        HEAD_DIM,
        1,
        tla.arch.RowMajor,
    )
    _signal_pipe(sync.o_mm_ready0 if part == 0 else sync.o_mm_ready1)
    _wait_both_aiv(free, tla.pipes.FIX)
    params = tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.SPLIT_M)
    tla.copy(dst, src, params)
    if tla.const_expr(part == 1):
        # The stable replay may reuse L0C only after both halves reach UB.
        tla.set_flag(sync.o_fix_done0)
    _set_both_aiv(ready, tla.pipes.FIX)


@tla.jit
def _mode2_value_tiles(
    sync,
    bufs,
    k_slot,
    first,
    swap_l0: tla.Constexpr[bool],
    prob_l0_free,
    preload,
    right_ready=None,
    right_free=None,
    q_rows: tla.Constexpr[int] = 64,
):
    with tla.cube():
        dtype = tla.BFloat16
        m = q_rows
        p_l0 = tla.make_tensor(
            bufs.l0a1 + m * D_CHUNK,
            tla.make_layout_with_tag((m, KV_BLOCK), dtype, tla.arch.zN),
        )
        if first:
            tla.wait_flag(sync.o_fix_done0)
        v_base = _k_slot_ptr(bufs, k_slot, _MODE2_QUERY_DIM)
        for seg in static_range(V_SEGS):
            bank = (seg + int(swap_l0)) % 2
            b = bufs.l0b0 if bank == 0 else bufs.l0b1
            free = sync.ab_free0 if bank == 0 else sync.ab_free1
            ready = sync.ab_ready0 if bank == 0 else sync.ab_ready1
            values = l1_v_seg_tensor(v_base + seg * KV_BLOCK * D_CHUNK, dtype)
            v_l0 = tla.make_tensor_like(b, values)
            output = tla.make_tensor(
                bufs.l0c_o + seg * m * D_CHUNK,
                tla.make_layout_with_tag((m, D_CHUNK), tla.Float32, tla.arch.L0Clayout),
            )
            tla.wait_flag(free)
            tla.copy(v_l0, values)
            if tla.const_expr(seg == 0):
                if preload:
                    _mode2_load_prob(sync, bufs, prob_l0_free, q_rows=q_rows)
            _signal_pipe(ready)
            tla.mmad(output, p_l0, v_l0, init_c=first)
            tla.set_flag(free)
            if tla.const_expr(right_ready is not None):
                if seg == 1:
                    _mode2_fix_output_half(sync, bufs, sync.o_ready, sync.o_free, 0, q_rows=q_rows)
                elif seg == 3:
                    _mode2_fix_output_half(sync, bufs, right_ready, right_free, 1, q_rows=q_rows)
        tla.set_flag(prob_l0_free)


@tla.jit
def _mode2_query_prefix(bufs, slot, reuse_rope, q_rows: tla.Constexpr[int] = 64):
    dtype = tla.BFloat16
    ptr = _k_slot_ptr(bufs, slot, _MODE2_QUERY_DIM)
    if reuse_rope:
        ptr = ptr + HEAD_DIM * KV_BLOCK
    return tla.make_tensor(ptr, tla.make_layout_with_tag((q_rows, D_CHUNK), dtype, tla.arch.zN))


@tla.jit
def _mode2_fetch_query(sync, q_l1, prefix, q, task, q_rows: tla.Constexpr[int] = 64):
    with tla.cube():
        m = q_rows
        gm = _matrix_tensor(
            q.ptr + task * m * _MODE2_QUERY_DIM,
            m,
            _MODE2_QUERY_DIM,
            _MODE2_QUERY_DIM,
            1,
            tla.arch.RowMajor,
        )
        tla.wait_flag(sync.q_l0a_free)
        tla.copy(prefix, _matrix_tile(gm, 0, 0, m, D_CHUNK))
        tla.copy(q_l1, _matrix_tile(gm, 0, D_CHUNK, m, _MODE2_QUERY_DIM - D_CHUNK))
        tla.set_flag(sync.q_l1_ready)


@tla.jit
def _mode2_install_query(sync, bufs, prefix, q_rows: tla.Constexpr[int] = 64):
    with tla.cube():
        resident = tla.make_tensor_like(bufs.l0a0 + q_rows * D_CHUNK, prefix)
        tla.wait_flag(sync.q_l1_ready)
        tla.copy(resident, prefix)


@tla.jit
def _mode2_consume_output_halves(
    sync,
    bufs,
    out,
    lse,
    task,
    right_ready,
    right_free,
    want_lse: tla.Constexpr[bool],
    q_rows: tla.Constexpr[int] = 64,
):
    for part in static_range(2):
        ready = sync.o_ready if part == 0 else right_ready
        free = sync.o_free if part == 0 else right_free
        _mode2_write_output_half(sync, bufs, out, lse, task, part, want_lse, free, ready, q_rows=q_rows)


@tla.jit
def _mode2_fixed_tiles(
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
    physical_indices: tla.Constexpr[bool] = False,
    refill_hot=None,
    refill_dst=None,
    contiguous_refill: tla.Constexpr[bool] = False,
    refill_count=None,
    q_rows: tla.Constexpr[int] = 64,
    refill_counts=None,
):
    refill_base = None
    next_refill_base = None
    next_refill_count = None
    if tla.const_expr(refill_hot is not None):
        refill_base = refill_dst.ptr + task * _MODE2_TOPK
        next_refill_base = refill_dst.ptr + next_task * _MODE2_TOPK
        next_refill_count = refill_count
        if tla.const_expr(refill_counts is not None):
            next_refill_count = _clamp_row_count(refill_counts[next_task], _MODE2_TOPK)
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
                refill_hot,
                refill_base,
                contiguous_refill,
                refill_count,
                tla.as_numeric(0),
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
                    refill_hot,
                    refill_base + KV_BLOCK if refill_base is not None else None,
                    contiguous_refill,
                    refill_count,
                    tla.as_numeric(KV_BLOCK),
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
                    interleaved_cast = tla.Int32(1 if early_guard and step < 2 else 0)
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
                    # The two-pool split has to survive this path as well: without
                    # the refill arguments a partial plan would read its Hot-resident
                    # hit columns out of the Host pool.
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
                            refill_hot=refill_hot,
                            refill_dst=refill_base,
                            refill_count=refill_count,
                            refill_first=tla.as_numeric(0),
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
                        refill_hot,
                        refill_base,
                        refill_count,
                        tla.as_numeric(step * KV_BLOCK),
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
                        refill_hot,
                        refill_base + KV_BLOCK if refill_base is not None else None,
                        contiguous_refill,
                        refill_count,
                        tla.as_numeric(KV_BLOCK),
                    )
        if step + 2 < tiles:
            offset = (step + 2) * KV_BLOCK
            _mode2_prefetch_tile(
                sync,
                kv,
                resolved + offset,
                input_banks,
                bank,
                right_locks,
                cache_mode,
                pair_descriptors,
                refill_hot,
                refill_base + offset if refill_base is not None else None,
                contiguous_refill,
                refill_count,
                tla.as_numeric(offset),
            )
        if stream_tiles:
            if carry_next and step + 2 == tiles:
                # The last current raw tile is already queued. Prepare the first
                # two tiles of the next query before the current pipeline drains.
                nseq, next_visible = _mode2_query_bounds(
                    next_task, cu_q, used_kv, batch, q_span, table_width, causal, split_output
                )
                if tla.const_expr(not physical_indices):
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
                    physical_indices,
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
                    refill_hot,
                    next_refill_base,
                    contiguous_refill,
                    next_refill_count,
                    tla.as_numeric(0),
                )
            if carry_next and step + 1 == tiles:
                # Offset the destination by tile; scatter only adds the sub-block offset.
                _mode2_prefetch_tile(
                    sync,
                    kv,
                    resolved + KV_BLOCK,
                    input_banks,
                    1,
                    right_locks,
                    cache_mode,
                    pair_descriptors,
                    refill_hot,
                    next_refill_base + KV_BLOCK if next_refill_base is not None else None,
                    contiguous_refill,
                    next_refill_count,
                    tla.as_numeric(KV_BLOCK),
                )
        if step >= 1 and step <= tiles:
            if tla.const_expr(descriptor_mask):
                score_weights = tla.recast_ptr(resolved + (step - 1) * KV_BLOCK, dtype=tla.Float32)
            else:
                score_weights = weights + ((step - 1) % 2) * KV_BLOCK
            key_slot = (slot_base + step - 1) % KV_SLOTS
            if not column_sums or not carried or step != 1:
                if step % 2 == 0:
                    _mode2_qk(sync, bufs, q_l1, key_slot, True, prob_l0_free, step >= 2, q_rows=q_rows)
                else:
                    if tla.const_expr(depth_ready is not None):
                        if step == 1:
                            _mode2_qk(sync, bufs, q_l1, key_slot, first_depth_ready=depth_ready, q_rows=q_rows)
                        else:
                            _mode2_qk(
                                sync,
                                bufs,
                                q_l1,
                                key_slot,
                                False,
                                prob_l0_free,
                                step >= 2,
                                q_rows=q_rows,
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
                            q_rows=q_rows,
                        )
            _mode2_softmax(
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
                q_rows=q_rows,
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
                prefix = _mode2_query_prefix(bufs, (slot_base + tiles - 1) % KV_SLOTS, True, q_rows=q_rows)
                _mode2_fetch_query(sync, q_l1, prefix, q, next_task, q_rows=q_rows)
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
                    physical_indices,
                )
        if step >= 2:
            value_key_slot = (slot_base + step - 2) % KV_SLOTS
            final_step = step == tiles + 1 if not early_guard else False
            if split_output and final_step:
                # A streamed query always visits all TOPK tiles.
                swap_last_bank = (_MODE2_TOPK // KV_BLOCK) % 2 != 0
                _mode2_value_tiles(
                    sync,
                    bufs,
                    value_key_slot,
                    False,
                    swap_last_bank,
                    prob_l0_free,
                    True,
                    right_ready,
                    right_free,
                    q_rows=q_rows,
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
                    q_rows=q_rows,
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
                    q_rows=q_rows,
                )
            with tla.cube():
                _set_both_aiv(sync.kv_l1_free, tla.pipes.MTE1)
            if not early_guard:
                if final_step:
                    if tla.const_expr(not split_output):
                        iterate_bmm2_fixpipe(sync, bufs, q_rows, start_output=True)
                    if column_sums and carry_next:
                        next_score_prefix = _mode2_query_prefix(
                            bufs,
                            (slot_base + tiles - 1) % KV_SLOTS,
                            True,
                            q_rows=q_rows,
                        )
                        _mode2_install_query(sync, bufs, next_score_prefix, q_rows=q_rows)
                        _mode2_qk(sync, bufs, q_l1, (slot_base + tiles) % KV_SLOTS, q_rows=q_rows)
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
                            q_rows=q_rows,
                        )
                    else:
                        _csa_pv_update(
                            sync,
                            bufs,
                            out,
                            lse,
                            task,
                            q_rows,
                            q_rows // 2,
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
                q_rows=q_rows,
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
                q_rows=q_rows,
            )
        with tla.cube():
            _set_both_aiv(sync.kv_l1_free, tla.pipes.MTE1)
        _mode2_consume_output_halves(
            sync,
            bufs,
            out,
            lse,
            task,
            right_ready,
            right_free,
            want_lse,
            q_rows=q_rows,
        )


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
    fixed: tla.Constexpr[bool],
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
    physical_indices: tla.Constexpr[bool] = False,
    refill_hot=None,
    refill_dst=None,
    contiguous_refill: tla.Constexpr[bool] = False,
    refill_counts=None,
    q_rows: tla.Constexpr[int] = 64,
):
    dt = tla.BFloat16
    m = q_rows
    rows = m // 2
    cache_mode = tla.Int32(4 if bypass_kv_cache else 0)
    if tla.const_expr(mixed_kv_cache):
        # Keep L2 available to one in four blocks and reduce cache pressure
        # from the others' sparse reads.
        if tla.arch.block_idx() % 4 < 3:
            cache_mode = tla.Int32(4)
    for task in tla.range(tla.arch.block_idx(), query_rows, tla.arch.block_num()):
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
        stream_tiles = fixed and stream_queries
        first_task = tla.arch.block_idx()
        core_count = tla.arch.block_num()
        carried = task != first_task if stream_tiles else False
        carry_next = task + core_count < query_rows if stream_tiles else False
        slot_base = ((task - first_task) // core_count * (_MODE2_TOPK // KV_BLOCK)) % KV_SLOTS if stream_tiles else 0
        count = tla.as_numeric(_MODE2_TOPK)
        if has_topk_length:
            # Noncausal physical decode binds the resolver's compact lengths
            # as used_kv. The topk operand still carries independent miss counts.
            count = _clamp_row_count(used_kv[task] if physical_indices else topk[task], _MODE2_TOPK)
        # Partial refill: the plan's first ``miss`` columns are Host misses and
        # get written back; the rest are Hot hits and must stay untouched.  The
        # attention span is independent of the number of misses.
        miss = count
        if tla.const_expr(refill_counts is not None):
            miss = _clamp_row_count(refill_counts[task], _MODE2_TOPK)
        tiles = (count + KV_BLOCK - 1) // KV_BLOCK
        tiles = tiles if tiles > 0 else tla.as_numeric(1)
        prefix = _mode2_query_prefix(bufs, (slot_base + 2) % KV_SLOTS, carried, q_rows=q_rows)
        if not carried:
            _mode2_fetch_query(sync, q_l1, prefix, q, task, q_rows=q_rows)
        if not column_sums or not carried:
            _mode2_install_query(sync, bufs, prefix, q_rows=q_rows)
        if not carried and tla.const_expr(not physical_indices):
            _mode2_load_table(table, block_table, seq, table_width)
        if fixed:
            # Replay uses this FP32 tile buffer only after all prefetch banks drain.
            raw = tla.recast_ptr(bufs.ub_otmp_full, dtype=tla.UInt8)
            stride = KV_BLOCK // 4 * _MODE2_UB_RECORD_BYTES
            banks = (raw, raw + stride, raw + 2 * stride, tla.recast_ptr(bufs.ub_kv0, dtype=tla.UInt8))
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
                    physical_indices,
                )
            _csa_init_fixed_decode(sync, bufs, sinks, rows, 0, tla.as_numeric(int(has_sinks)) == 1, guard)
            _mode2_fixed_tiles(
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
                stream_tiles and not mixed_kv_cache,
                pair_descriptors,
                depth_ready,
                descriptor_mask,
                physical_indices,
                refill_hot,
                refill_dst,
                contiguous_refill,
                miss,
                q_rows=q_rows,
                refill_counts=refill_counts,
            )
        else:
            vec_init_from_sinks(sync, bufs, sinks, task, m, rows, dt, has_sinks=int(has_sinks))
            # Reuse the refill plan when recomputing attention.
            stage_base = None
            if tla.const_expr(refill_hot is not None):
                stage_base = refill_dst.ptr + task * _MODE2_TOPK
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
                physical_indices,
                refill_hot,
                stage_base,
                contiguous_refill,
                _clamp_row_count(miss, _MODE2_TOPK),
            )
            for tile in tla.range(tiles):
                slot = tile % 2
                last = tile + 1 == tiles
                _mode2_qk(sync, bufs, q_l1, slot, q_rows=q_rows)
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
                        physical_indices,
                        refill_hot,
                        refill_dst.ptr + task * _MODE2_TOPK + pos if tla.const_expr(refill_hot is not None) else None,
                        # Pass the miss count remaining from the start of this tile.
                        contiguous_refill,
                        _clamp_row_count(miss - pos, _MODE2_TOPK),
                    )
                _mode2_softmax(
                    sync,
                    bufs,
                    weights + slot * KV_BLOCK,
                    softmax_scale,
                    last,
                    guard,
                    False,
                    q_rows=q_rows,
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
                        q_rows=q_rows,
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
    refill_hot: tla.Tensor,
    refill_dst: tla.Tensor,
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
    do_refill: tla.Constexpr[bool] = False,
    physical_indices: tla.Constexpr[bool] = False,
    contiguous_refill: tla.Constexpr[bool] = False,
    gated_refill: tla.Constexpr[bool] = False,
    q_rows: tla.Constexpr[int] = 64,
):
    dt = tla.BFloat16
    m = q_rows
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
        q_rows=q_rows,
    )
    sync = declare_sync(need_fused_dequant=True, direct_kv=True)
    table = tla.allocate(_MODE2_LOCAL_TABLE_PAGES, tla.Int32, tla.AddressSpace.ub, 256)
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
    right_locks = (tla.mutex("mode2_raw_right_even", id=13), tla.mutex("mode2_raw_right_odd", id=14))
    high_single_wave = early_guard and not split_startup and not has_topk_length
    depth_ready = tla.cross_flag("mode2_wide_initial", mode=4) if high_single_wave else None
    guard_written = tla.cross_flag("mode2_range_written", mode=4)
    guard_visible = tla.cross_flag("mode2_range_visible", mode=4)
    # The split stores interfere with the high-occupancy L2 policy.
    split_output = early_guard or (stream_queries and not mixed_kv_cache)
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
        physical_indices,
        refill_hot if do_refill else None,
        refill_dst if do_refill else None,
        contiguous_refill,
        topk if gated_refill else None,
        q_rows=q_rows,
    )
    if not early_guard:
        _store_decode_guard(guard, guard_data, guard_written)
    _wait_decode_guard(guard_written, guard_visible)
    flags = _vector_tensor(tla.recast_ptr(guard_data, dtype=tla.Int32), 16, 1)
    if flags[0] | flags[8] != 0:
        # The fixed exponent is safe for |score| <= 32. Replay this core's
        # query range with online softmax when any live score exceeds the bound.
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
            None,
            False,
            physical_indices,
            refill_hot if do_refill else None,
            refill_dst if do_refill else None,
            contiguous_refill,
            topk if gated_refill else None,
            q_rows=q_rows,
        )


def _run_quant_mode2(q, kv, indices, table, cu_q, q_lengths, kv_lengths, topk, sinks, scale, mask, want_lse):
    _check_tensor("q", q, torch.bfloat16, 3)
    heads = int(q.shape[1])
    if q.ndim != 3 or int(q.shape[2]) != _MODE2_QUERY_DIM or not 0 < heads <= 64:
        raise ValueError("quant_mode=2 requires BF16 q [T, H, 576] with 1 <= H <= 64")
    q, padded_from = _pad_query(q)
    q_rows = int(q.shape[1])
    if sinks is not None and sinks.numel() == heads and padded_from is not None:
        padded_sinks = torch.zeros((q_rows,), dtype=sinks.dtype, device=sinks.device)
        padded_sinks[:heads] = sinks
        sinks = padded_sinks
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
    if not 0 < width <= _MODE2_LOCAL_TABLE_PAGES:
        raise ValueError(f"quant_mode=2 requires 1–{_MODE2_LOCAL_TABLE_PAGES} page-table columns")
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
        if sinks.numel() != q_rows:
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
    if cu_q is None:
        cu_q, offsets = _build_cu_impl(None, q_lengths, batch, None, device)
    else:
        cu_q, offsets = _build_cu(cu_q, None, batch, None, device)
    if offsets[0] != 0 or offsets[-1] != rows or any(a > b for a, b in zip(offsets, offsets[1:])):
        raise ValueError("query offsets must be nondecreasing and span all T rows")
    q_span = offsets[1] if batch and all(offset == i * offsets[1] for i, offset in enumerate(offsets)) else 0
    if rows == 0:
        out = torch.empty((0, q_rows, HEAD_DIM), dtype=q.dtype, device=device)
        lse = torch.empty((1, 0, q_rows), dtype=torch.float32, device=device) if want_lse else _zero_len(device)
        return _truncate_heads(out, padded_from), lse
    scale = HEAD_DIM**-0.5 if scale is None else float(scale)
    # The kernel uses flat pointers and receives the live extents at launch.
    # Changing batch size, KV pool size or page-table width reuses the executable.
    dummy = _dummy(device, torch.float32) if sinks is None or not want_lse else None
    cores = _cube_cores(device)
    blocks = min(cores, rows)
    waves = (rows + blocks - 1) // blocks
    stream_queries = topk is None and waves >= 2
    # Start dequantization sooner on lightly occupied single waves.
    split_startup = waves == 1 and rows < cores
    # Two waves reuse cached KV. Longer streams bypass L2 for the sparse gathers.
    bypass_kv_cache = stream_queries and waves >= 3
    if stream_queries:
        # Use the fewest cores that can finish in the same number of waves.
        blocks = (rows + waves - 1) // waves
    # Shorten the initial decode for single waves with the full TOPK.
    # Two waves benefit from predicated casts while the Cube grid has spare capacity.
    full_topk_single_wave = topk is None and waves == 1
    light_two_wave = stream_queries and waves == 2 and 4 * blocks <= 3 * cores
    masked_cast = full_topk_single_wave or light_two_wave
    mixed_kv_cache = stream_queries and waves == 2 and not light_two_wave
    # Moving address arithmetic to Vector helps when the sparse read is
    # latency-bound. A fuller grid benefits more from the shorter resolver.
    # The guard is on the largest record byte offset (``pages * PAGE *
    # RECORD_BYTES``), not on ``pages * PAGE * (RECORD_BYTES / 16)``: the
    # latter is a page count times a byte count and rejects the 1M pool
    # (6.9e8 B < 2^31) even though every offset it computes fits in Int32.
    pair_descriptors = (
        topk is None
        and (split_startup or (light_two_wave and 3 * blocks <= 2 * cores))
        and kv.shape[0] * _MODE2_PAGE_SIZE * _MODE2_RECORD_BYTES < (1 << 31)
    )
    # All bytes of the invalid descriptor are 0xff. The record pack can
    # test its highest byte directly when live physical rows stay below it.
    descriptor_mask = (mixed_kv_cache or bypass_kv_cache) and kv.shape[0] * _MODE2_PAGE_SIZE <= 0xFF000000
    constants = (
        mask == 3,
        sinks is not None,
        topk is not None,
        bool(want_lse),
        stream_queries,
        waves == 1,
        bypass_kv_cache,
        stream_queries and waves <= 2,
        split_startup,
        masked_cast,
        mixed_kv_cache,
        pair_descriptors,
        descriptor_mask,
        False,
        False,
        False,
        False,
        q_rows,
    )
    run_key = (
        str(device),
        rows,
        batch,
        q_span,
        blocks,
        float(scale),
        constants,
        q.data_ptr(),
        kv.data_ptr(),
        indices.data_ptr(),
        table.data_ptr(),
        cu_q.data_ptr(),
        kv_lengths.data_ptr(),
        0 if topk is None else topk.data_ptr(),
        0 if sinks is None else sinks.data_ptr(),
    )
    prepared = _HOT_RUN_CACHE.get(run_key)
    if prepared is not None:
        executor, args, prepared_out, prepared_lse, keepalive = prepared
        executor(*args, block_num=blocks)
        return _truncate_heads(prepared_out, padded_from), prepared_lse

    out = torch.empty((rows, q_rows, HEAD_DIM), dtype=q.dtype, device=device)
    lse = torch.empty((1, rows, q_rows), dtype=torch.float32, device=device) if want_lse else _zero_len(device)
    guard_ws = torch.empty((blocks, 16), dtype=torch.float32, device=device)
    inputs = (
        q,
        kv.view(torch.uint8),
        indices,
        table,
        cu_q,
        kv_lengths,
        topk if topk is not None else kv_lengths,
        sinks if sinks is not None else dummy,
        kv.view(torch.uint8),
        indices,
        out,
        lse if want_lse else dummy,
        guard_ws,
    )
    args = tuple(
        from_dlpack(tensor, layout_tag=tla.arch.RowMajor, origin_shape=(tensor.numel(),)).mark_layout_dynamic()
        for tensor in inputs
    ) + (
        tla.Float32(scale),
        tla.Int32(rows),
        tla.Int32(batch),
        tla.Int32(q_span),
        tla.Int32(kv.shape[0]),
        tla.Int32(width),
    )
    key = (id(sparse_flash_mla_quant_mode2_kernel), str(device), q_rows, constants)
    executor = _EXECUTOR_CACHE.get(key)
    if executor is None:
        executor = compile_with_cache_lock(sparse_flash_mla_quant_mode2_kernel, *args, *constants, options=NPU_ARCH)
        if len(_EXECUTOR_CACHE) >= _EXECUTOR_CACHE_LIMIT:
            _EXECUTOR_CACHE.clear()
        _EXECUTOR_CACHE[key] = executor
    if len(_HOT_RUN_CACHE) >= _EXECUTOR_CACHE_LIMIT:
        _HOT_RUN_CACHE.clear()
    _HOT_RUN_CACHE[run_key] = (executor, args, out, lse, inputs)
    executor(*args, block_num=blocks)
    return _truncate_heads(out, padded_from), lse


_FULL_MISS_META = {}
_FULL_MISS_RUN_CACHE = {}


def _make_prepacked_launcher(compiled, args, blocks, direct_c=False):
    """Cache the stable ABI payload while resolving the live stream per call."""
    from catlass import execution as execution_mod
    from catlass.base_dsl.runtime.ascend_stream_adapter import current_stream

    executor = compiled._get_executor()
    module = executor.jit_module
    print_config = module.print_config
    if print_config.uses_tensor_print or print_config.uses_scalar_print:
        raise RuntimeError("prepacked full-miss launch does not support debug printing")
    payload = module.execution_args.generate_launch_payload(args)
    payload = execution_mod._append_debug_print_workspace_payload(payload, enabled=False)
    function_handle = executor.function_handle
    device = executor.device

    if direct_c:
        import ctypes

        try:
            library = ctypes.CDLL("libascendcl.so")
            launch_host_args = library.aclrtLaunchKernelWithHostArgs
        except (OSError, AttributeError):
            launch_host_args = None
    else:
        launch_host_args = None

    if launch_host_args is not None:
        launch_host_args.argtypes = (
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_void_p,
            ctypes.c_size_t,
        )
        launch_host_args.restype = ctypes.c_int
        stable_payload = payload or (b"\x00" * ctypes.sizeof(ctypes.c_uint64))

        def launch():
            # The runtime relocates/mutates host args, so every submission must
            # receive a fresh copy even though the immutable ABI template is cached.
            host_buffer = (ctypes.c_uint8 * len(stable_payload)).from_buffer_copy(stable_payload)
            status = launch_host_args(
                ctypes.c_void_p(function_handle),
                blocks,
                ctypes.c_void_p(int(current_stream(device))),
                None,
                ctypes.cast(host_buffer, ctypes.c_void_p),
                len(stable_payload),
                None,
                0,
            )
            if status:
                raise RuntimeError(f"aclrtLaunchKernelWithHostArgs failed: {status}")

        return launch

    def launch():
        execution_mod.launch_kernel(
            function_handle=function_handle,
            stream=int(current_stream(device)),
            block_num=blocks,
            payload=payload,
            dyn_ubuf_bytes=0,
            print_config=print_config,
            device_id=device,
        )

    return launch


def _bind_registered_host(address, rows):
    ptr = tla.make_ptr(tla.UInt8, int(address), tla.AddressSpace.gm)
    layout = tla.make_layout(
        tla.make_shape(rows, _MODE2_RECORD_BYTES),
        tla.make_stride(_MODE2_RECORD_BYTES, 1),
        layoutTag=tla.arch.RowMajor,
    )
    return tla.make_tensor(ptr, layout)


def _full_miss_metadata(device, rows, host_rows, decode_batch=False):
    key = (str(device), rows, host_rows, bool(decode_batch))
    cached = _FULL_MISS_META.get(key)
    if cached is None:
        pages = (host_rows + _MODE2_PAGE_SIZE - 1) // _MODE2_PAGE_SIZE
        if not 0 < pages <= _MODE2_MAX_HOST_PAGES:
            raise ValueError(f"registered Host KV exceeds the {_MODE2_MAX_HOST_PAGES}-page fused Host limit")
        base_table = torch.arange(pages, dtype=torch.int32, device=device).view(1, pages)
        if decode_batch:
            # Decode: T requests, one query token per request.  The benchmark
            # intentionally shares one physical KV pool while preserving
            # independent sequence metadata and sparse-mode-3 visibility.
            table = base_table.expand(rows, pages).contiguous()
            cu_q = torch.arange(rows + 1, dtype=torch.int32, device=device)
            used = torch.full((rows,), host_rows, dtype=torch.int32, device=device)
        else:
            table = base_table
            cu_q = torch.tensor([0, rows], dtype=torch.int32, device=device)
            used = torch.tensor([host_rows], dtype=torch.int32, device=device)
        cached = (table, cu_q, used)
        _FULL_MISS_META[key] = cached
    return cached


# Each Vector core publishes one 32-byte report through _store_decode_guard.
_GATHER_REPORT_STRIDE = 8


@tla.jit
def _gather_tile_count(indices, start, resolved, scratch, reports, task):
    tiles = tla.Int32(_MODE2_TOPK // KV_BLOCK)
    # Hits have source zero, non-owner misses have negative destinations.
    # Inspect source validity across both halves, including after interior holes.
    if indices[start + _MODE2_TOPK - 1] < 0:
        written = tla.cross_flag("gather_extent_written", mode=4)
        visible = tla.cross_flag("gather_extent_visible", mode=4)
        shared = reports.ptr + task * (2 * _GATHER_REPORT_STRIDE)
        with tla.vector():
            sub = tla.arch.sub_block_idx()
            source = _vector_tensor(resolved, _MODE2_TOPK, 1)
            result = _vector_tensor(scratch, VL, 1)
            with tla.vec.func(mode="simd"):
                zero = tla.full(0, dtype=tla.Int32)
                # A fully masked row goes through one tile to produce zeros.
                last = tla.full(1, dtype=tla.Int32)
                for tile in tla.range(_MODE2_TOPK // KV_BLOCK):
                    ids = _vector_view(source, tile * 2 + sub, VL).load().bitcast(tla.Int32)
                    last = tla.where(tla.cmp(ids, zero, mode="ge"), tla.full(tile + 1, dtype=tla.Int32), last)
                full = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Int32)
                result.store(tla.gather(last.reduce(tla.ReductionOp.MAX, mask=full), zero))
        # Cube and both Vector cores must drain the same number of stages.
        _store_decode_guard(scratch, shared, written)
        _wait_decode_guard(written, visible)
        report = _vector_tensor(shared, 2 * _GATHER_REPORT_STRIDE, 1)
        left = report[0]
        right = report[_GATHER_REPORT_STRIDE]
        tiles = left if left > right else right
    return tiles


@tla.jit
def _gather_load_query(sync, bufs, q_l1, q, rope, task):
    prefix = _mode2_query_prefix(bufs, KV_SLOTS - 1, False)
    # MLA Prolog already emits separate contiguous NoPE and RoPE tensors.
    # Join the two pieces in L1 without materializing a 576-wide GM tensor.
    with tla.cube():
        nope = _matrix_tensor(q.ptr + task * Q_ROWS * HEAD_DIM, Q_ROWS, HEAD_DIM, HEAD_DIM, 1, tla.arch.RowMajor)
        pos_q = _matrix_tensor(rope.ptr + task * Q_ROWS * ROPE_DIM, Q_ROWS, ROPE_DIM, ROPE_DIM, 1, tla.arch.RowMajor)
        tla.wait_flag(sync.q_l0a_free)
        tla.copy(prefix, _matrix_tile(nope, 0, 0, Q_ROWS, D_CHUNK))
        remaining = HEAD_DIM - D_CHUNK
        tla.copy(_matrix_tile(q_l1, 0, 0, Q_ROWS, remaining), _matrix_tile(nope, 0, D_CHUNK, Q_ROWS, remaining))
        tla.copy(_matrix_tile(q_l1, 0, remaining, Q_ROWS, ROPE_DIM), pos_q)
        tla.set_flag(sync.q_l1_ready)
    _mode2_install_query(sync, bufs, prefix)


@tla.jit
def _gather_prefetch(sync, kv, resolved, raw_left, raw_right, right_lock, cache_mode, hot, dst, miss, pos):
    _mode2_prefetch_half(
        kv,
        resolved + pos,
        raw_left,
        raw_right,
        sync.m_dq_rec0,
        right_lock,
        cache_mode,
        False,
        hot,
        dst + pos,
        sync.kv_mte2_mte3_0,
        sync.kv_mte3_mte2_0,
        False,
        miss,
        pos,
    )


@tla.jit
def _pipeline_buffers():
    dt = tla.BFloat16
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
    table = tla.allocate(_MODE2_LOCAL_TABLE_PAGES, tla.Int32, tla.AddressSpace.ub, 256)
    resolved = tla.allocate(_MODE2_TOPK, tla.UInt32, tla.AddressSpace.ub, 256)
    weights = tla.allocate(2 * KV_BLOCK, tla.Float32, tla.AddressSpace.ub, 256)
    q_l1 = tla.make_tensor(bufs.l1_q, tla.make_layout_with_tag((Q_ROWS, _MODE2_QUERY_DIM - D_CHUNK), dt, tla.arch.zN))
    prob_l0_free = tla.flag("mode2_prob_l0_free", tla.pipes.CUBE, tla.pipes.MTE1, id=6)
    table_right = tla.mutex("mode2_resolve_right", id=13)
    init_sync(sync)
    with tla.cube():
        tla.set_flag(prob_l0_free)
        _set_both_aiv(sync.p_free, tla.pipes.MTE1)
        for _ in static_range(KV_SLOTS):
            _set_both_aiv(sync.kv_l1_free, tla.pipes.MTE1)
    return sync, bufs, table, resolved, weights, q_l1, prob_l0_free, table_right


@tla.jit
def _online_step(
    sync, bufs, q_l1, weights, out, lse, scale, task, step, tiles, prob_l0_free, want_lse: tla.Constexpr[bool]
):
    rows = Q_ROWS // 2
    output_lock = sync.m_o16
    if step >= 1 and step <= tiles:
        prev = step - 1
        # Load P for the preceding PV while the next QK is in the Cube pipeline.
        _mode2_qk(sync, bufs, q_l1, prev % KV_SLOTS, False, prob_l0_free, step >= 2)
        _publish_prob(sync, bufs, weights + (prev % 2) * KV_BLOCK, scale, prev % 2, step == tiles, False)
    if step >= 2:
        tile = step - 2
        last = tile + 1 == tiles
        # Each PV produces an independent FP32 tile. Vector applies its matching decay.
        _stream_value_tiles(sync, bufs, tile % KV_SLOTS, True, True, prob_l0_free, last, tile == 0)
        with tla.cube():
            _set_both_aiv(sync.kv_l1_free, tla.pipes.MTE1)
        with tla.vector():
            for part in static_range(2):
                _wait_both_aiv(sync.o_ready, tla.pipes.VECTOR)
                if last:
                    if tla.const_expr(part == 0):
                        output_lock.lock(pipe=tla.pipes.VECTOR)
                    if tile == 0:
                        _mode2_finish_values(
                            bufs.ub_o,
                            bufs.ub_o,
                            bufs.ub_o16,
                            _dm(bufs, rows, tile % 2).ptr,
                            _sum(bufs, rows, tile % 2).ptr,
                            _max(bufs, rows, tile % 2).ptr,
                            bufs.ub_pv_stats,
                            part,
                            256,
                            False,
                            True,
                            want_lse,
                        )
                    else:
                        _mode2_finish_values(
                            bufs.ub_o,
                            bufs.ub_otmp_full,
                            bufs.ub_o16,
                            _dm(bufs, rows, tile % 2).ptr,
                            _sum(bufs, rows, tile % 2).ptr,
                            _max(bufs, rows, tile % 2).ptr,
                            bufs.ub_pv_stats,
                            part,
                            256,
                            True,
                            True,
                            want_lse,
                        )
                    if tla.const_expr(part == 1):
                        output_lock.unlock(pipe=tla.pipes.VECTOR)
                elif tile != 0:
                    _mode2_finish_values(
                        bufs.ub_o,
                        bufs.ub_otmp_full,
                        bufs.ub_o16,
                        _dm(bufs, rows, tile % 2).ptr,
                        _sum(bufs, rows, tile % 2).ptr,
                        _max(bufs, rows, tile % 2).ptr,
                        bufs.ub_pv_stats,
                        part,
                        256,
                        True,
                        False,
                        False,
                    )
                _set_both_aiv(sync.o_free, tla.pipes.VECTOR)
            if last:
                row = task * 64 + tla.arch.sub_block_idx() * rows
                layout = tla.make_layout_with_tag((rows, HEAD_DIM), tla.BFloat16, tla.arch.RowMajor)
                output_lock.lock(pipe=tla.pipes.MTE3)
                tla.copy(
                    tla.make_tensor(out.ptr + row.to(tla.Int64) * tla.Int64(HEAD_DIM), layout),
                    tla.make_tensor(bufs.ub_o16, layout),
                )
                if tla.const_expr(want_lse):
                    tla.copy(
                        tla.make_tensor(lse.ptr + row, _vector_layout(rows, 1)), _stats(bufs.ub_pv_stats + VL, rows)
                    )
                output_lock.unlock(pipe=tla.pipes.MTE3)


@tla.kernel
def gather_qsfa_online_kernel(
    q: tla.Tensor,
    rope: tla.Tensor,
    kv: tla.Tensor,
    indices: tla.Tensor,
    hot: tla.Tensor,
    destinations: tla.Tensor,
    miss_counts: tla.Tensor,
    num_valid_rows: tla.Tensor,
    reports: tla.Tensor,
    out: tla.Tensor,
    scale: tla.Float32,
    pages: tla.Int32,
):
    """One physical decode row per block. Gather, refill and attend once."""
    sync, bufs, table, resolved, weights, q_l1, prob_l0_free, right_lock = _pipeline_buffers()
    task = tla.arch.block_idx()
    if task >= num_valid_rows[0]:
        # A padded row can contain stale or nonfinite query and plan data.
        # Do not read it or scatter anything, even on graph replay.
        with tla.vector():
            rows = Q_ROWS // 2
            width = 2 * VL
            row = task * Q_ROWS + tla.arch.sub_block_idx() * rows
            buffer = _vector_tensor(bufs.ub_o16, rows * HEAD_DIM, 1)
            with tla.vec.func(mode="simd"):
                zero = tla.full(0, dtype=tla.BFloat16)
                for chunk in tla.range(rows * HEAD_DIM // width):
                    _vector_view(buffer, chunk, width).store(zero)
            _signal_pipe(sync.init_v_mte3)
            tla.copy(_vector_tensor(out.ptr + row * HEAD_DIM, rows * HEAD_DIM, 1), buffer)
    else:
        tiles = _MODE2_TOPK // KV_BLOCK
        start = task * _MODE2_TOPK
        miss = _clamp_row_count(miss_counts[task], _MODE2_TOPK)
        dst = destinations.ptr + start
        cache_mode = tla.Int32(0)
        _gather_load_query(sync, bufs, q_l1, q, rope, task)

        # Keep the lower half of ub_otmp_full free for each 32 x 256 FP32 PV
        # transfer. The two 32-record raw banks hold one tile per Vector pair.
        raw_left = tla.recast_ptr(bufs.ub_kv0, dtype=tla.UInt8)
        raw_right = tla.recast_ptr(bufs.ub_otmp_full + (Q_ROWS // 2) * (HEAD_DIM // 2), dtype=tla.UInt8)
        _mode2_resolve_query(
            sync,
            (raw_left, raw_right),
            indices,
            table,
            resolved,
            start,
            None,
            tiles,
            pages * _MODE2_PAGE_SIZE,
            pages,
            False,
            True,
        )
        tiles = _gather_tile_count(indices, start, resolved, table, reports, task)
        with tla.vector():
            _gather_prefetch(
                sync, kv, resolved, raw_left, raw_right, right_lock, cache_mode, hot, dst, miss, tla.as_numeric(0)
            )
        # No sinks or LSE for fused decode. Tile zero reads the initial stats in slot one.
        vec_init_from_sinks(
            sync, bufs, out, task, Q_ROWS, Q_ROWS // 2, tla.BFloat16, has_sinks=0, slot_sum=1, slot_max=1
        )
        for step in tla.range(tiles + 2):
            if step < tiles:
                offset = step * KV_BLOCK
                mask = weights + (step % 2) * KV_BLOCK
                with tla.vector():
                    _mode2_tile_weights(resolved + offset, mask)
                    _mode2_pack_half(
                        sync,
                        bufs,
                        raw_left,
                        raw_right,
                        sync.m_dq_rec0,
                        right_lock,
                        mask,
                        step % KV_SLOTS,
                        cache_mode,
                    )
                    if step + 1 < tiles:
                        pos = offset + KV_BLOCK
                        _gather_prefetch(
                            sync, kv, resolved, raw_left, raw_right, right_lock, cache_mode, hot, dst, miss, pos
                        )
            _online_step(sync, bufs, q_l1, weights, out, out, scale, task, step, tiles, prob_l0_free, False)


def try_gather_qsfa_decode(
    q,
    rope,
    host_address,
    host_rows,
    hot,
    source,
    destination,
    miss_counts,
    num_valid_rows,
    scale,
    *,
    compile_only=False,
):
    """Launch single-wave HiSparse graph decode with one block per row."""
    rows = q.shape[0]
    device = q.device
    if (
        device.type != "npu"
        or not 1 < rows <= _cube_cores(device)
        or q.shape != (rows, Q_ROWS, HEAD_DIM)
        or rope.shape != (rows, Q_ROWS, ROPE_DIM)
        or q.dtype != torch.bfloat16
        or rope.dtype != torch.bfloat16
        or hot.dtype != torch.uint8
        or hot.ndim != 4
        or hot.shape[1:] != (_MODE2_PAGE_SIZE, 1, _MODE2_RECORD_BYTES)
        or source.shape != (rows, _MODE2_TOPK)
        or destination.shape != source.shape
        or miss_counts.shape != (rows,)
        or num_valid_rows.shape != (1,)
        or any(t.dtype != torch.int32 for t in (source, destination, miss_counts, num_valid_rows))
        or any(
            t.device != device or not t.is_contiguous()
            for t in (q, rope, hot, source, destination, miss_counts, num_valid_rows)
        )
    ):
        return None
    pages = (int(host_rows) + _MODE2_PAGE_SIZE - 1) // _MODE2_PAGE_SIZE
    if not 0 < pages <= _MODE2_MAX_HOST_PAGES:
        raise ValueError(f"registered Host KV exceeds the {_MODE2_MAX_HOST_PAGES}-page fused Host limit")
    out = torch.empty((rows, Q_ROWS, HEAD_DIM), dtype=q.dtype, device=device)
    # Bind the current layer's addresses at capture. Only the executable is
    # cached. Every replay reads the live request boundary and refill counts.
    reports = torch.empty((rows, 2 * _GATHER_REPORT_STRIDE), dtype=torch.int32, device=device)
    inputs = (q, rope, source, hot, destination, miss_counts, num_valid_rows, reports, out)
    bound = tuple(
        from_dlpack(t, layout_tag=tla.arch.RowMajor, origin_shape=(t.numel(),)).mark_layout_dynamic() for t in inputs
    )
    host = _bind_registered_host(host_address, int(host_rows))
    args = (*bound[:2], host, *bound[2:], tla.Float32(scale), tla.Int32(pages))
    key = ("gather_online", str(device))
    executor = _EXECUTOR_CACHE.get(key)
    if executor is None:
        executor = compile_with_cache_lock(gather_qsfa_online_kernel, *args, options=NPU_ARCH)
        if len(_EXECUTOR_CACHE) >= _EXECUTOR_CACHE_LIMIT:
            _EXECUTOR_CACHE.pop(next(iter(_EXECUTOR_CACHE)))
        _EXECUTOR_CACHE[key] = executor
    if not compile_only:
        executor(*args, block_num=rows)
    return out


def run_full_miss_fused(
    q,
    host_device_address,
    host_rows,
    hot,
    miss_host_physical_rows,
    miss_device_physical_rows,
    *,
    softmax_scale=None,
    miss_counts=None,
    valid_counts=None,
    sparse_mode=3,
    compile_only=False,
    contiguous_refill=False,
    decode_batch=False,
    fast_launch=True,
    direct_c_launch=True,
    block_num=None,
    enable_streaming=True,
):
    """Consume a resolver compact miss plan, attend from Host, and refill Hot.

    ``miss_host_physical_rows`` and ``miss_device_physical_rows`` are the
    post-resolver ``swap_*_physical_rows`` tensors.  This entry point never
    interprets its source as a logical token index and never parses the source
    block table, regardless of logical KV length.

    ``miss_counts`` is HiSparse's per-query live-miss count.  When supplied,
    only plan columns ``< miss_counts[r]`` are copied into Hot; the columns at
    or past it are Hot-resident hits whose bytes must survive untouched.  The
    optional valid_counts tensor limits attention to the compact live prefix
    on each replay, including both Host misses and Hot hits.
    """
    _check_tensor("q", q, torch.bfloat16, 3)
    heads = int(q.shape[1])
    if int(q.shape[2]) != _MODE2_QUERY_DIM or not 0 < heads <= 64:
        raise ValueError("q must be BF16 [T, H, 576] with 1 <= H <= 64")
    q, padded_from = _pad_query(q)
    q_rows = int(q.shape[1])
    rows = q.shape[0]
    for name, value in (
        ("miss_host_physical_rows", miss_host_physical_rows),
        ("miss_device_physical_rows", miss_device_physical_rows),
    ):
        _check_tensor(name, value, torch.int32, 2)
        if tuple(value.shape) != (rows, _MODE2_TOPK):
            raise ValueError(f"{name} must be [T,2048]")
    gated_refill = miss_counts is not None
    if gated_refill:
        _check_tensor("miss_counts", miss_counts, torch.int32, 1)
        if miss_counts.numel() != rows:
            raise ValueError("miss_counts must have one live count per query row")
        miss_counts = miss_counts.contiguous()
    if hot.dtype != torch.uint8 or hot.ndim != 4 or tuple(hot.shape[1:]) != (128, 1, 656):
        raise ValueError("hot must be contiguous uint8 [pages,128,1,656]")
    if (
        not hot.is_contiguous()
        or q.device.type != "npu"
        or any(x.device != q.device for x in (hot, miss_host_physical_rows, miss_device_physical_rows))
    ):
        raise ValueError("q/hot/index tensors must be contiguous on one NPU")
    device = q.device
    table, cu_q, used = _full_miss_metadata(device, rows, int(host_rows), decode_batch)
    if valid_counts is not None:
        _check_tensor("valid_counts", valid_counts, torch.int32, 1)
        if not decode_batch or sparse_mode != 0 or not gated_refill:
            raise ValueError("valid_counts requires noncausal decode with a compact refill plan")
        if valid_counts.device != device or valid_counts.numel() != rows:
            raise ValueError("valid_counts must have one entry per query on the query device")
        used = valid_counts
    if rows == 0:
        return torch.empty((0, q_rows, HEAD_DIM), dtype=torch.bfloat16, device=device)
    scale = HEAD_DIM**-0.5 if softmax_scale is None else float(softmax_scale)
    if int(sparse_mode) not in (0, 3):
        raise ValueError("sparse_mode must be 0 or 3")
    cores = _cube_cores(device)
    # One query row per block keeps each request's KV stream independent.  When
    # ``rows`` exceeds the core count the natural grid (``min(cores, rows)``)
    # leaves a short second wave -- 40 rows on 32 cores becomes 32 + 8, so the
    # eight stragglers hold the whole launch for a full second wave.  Splitting
    # into equal waves instead (40 -> 2 x 20, 64 -> 2 x 32) removes the tail;
    # measured on b40-kv1m: 74.8 -> 70.5 us at miss=0 and 1653 -> 1629 us at
    # full miss.  Single-wave shapes (rows <= cores) are unchanged.
    blocks = min(cores, rows)
    waves = (rows + blocks - 1) // blocks
    if rows > cores:
        balanced = (rows + waves - 1) // waves
        if balanced < blocks:
            blocks = balanced
            waves = (rows + blocks - 1) // blocks
    if block_num is not None:
        blocks = max(1, min(int(block_num), rows))
    if valid_counts is not None:
        # The persistent loop carries tile state across rows. A partial
        # last tile must not seed a different request on the next wave.
        # Give every compact row a fresh block, even above the core count.
        blocks = rows
    # B=1 cannot hide the cache round trip or descriptor setup behind another
    # query. Read Host KV directly and resolve two descriptors per operation.
    # Every multi-query specialization remains byte-for-byte unchanged.
    tune_b1 = rows == 1 and decode_batch
    early_guard = False
    split_startup = False
    masked_cast = False
    # Paired descriptors cannot span Host and Hot memory.
    pair_descriptors = False
    # Cross-query prefetch assumes every row has all TOPK tiles.
    stream_queries = bool(enable_streaming) and waves >= 2 and valid_counts is None
    # Use the same normalization order for streamed and non-streamed queries.
    column_sums = False
    bypass_kv_cache = tune_b1 or (stream_queries and waves >= 3)
    # Submitting through the prepacked launcher is a *transport* choice, not an
    # algorithmic one: it replays a cached ABI payload through
    # ``aclrtLaunchKernelWithHostArgs`` instead of re-entering the generic
    # ``executor(*args)`` marshaller on every call.  It used to be gated on
    # ``tune_b1`` only because that was the single-row tuning entry point, which
    # left every multi-query shape on the slow path for no reason.  Measured at
    # T=48/H=16/miss=0: host enqueue 128 -> 65 us, and the end-to-end Event span
    # 189 -> 129 us, because the device no longer idles waiting for the next
    # submission.  The kernel binary and ``blocks`` are unchanged, so this cannot
    # alter results; ``bypass_kv_cache`` and ``pair_descriptors`` stay scoped to
    # ``tune_b1`` because those *do* change the algorithm.
    use_fast_launch = bool(fast_launch)
    use_direct_c = use_fast_launch and bool(direct_c_launch)
    # Physical row descriptors below 0xff000000 carry their own validity mask.
    descriptor_mask = (not pair_descriptors) and int(hot.shape[0]) * _MODE2_PAGE_SIZE <= 0xFF000000
    constants = (
        int(sparse_mode) == 3,
        False,
        valid_counts is not None,
        False,
        stream_queries,
        early_guard,
        bypass_kv_cache,
        column_sums,
        split_startup,
        masked_cast,
        False,
        pair_descriptors,
        descriptor_mask,
        True,  # refill Host misses into Hot
        True,  # resolver plans contain physical rows
        bool(contiguous_refill),
        gated_refill,
        q_rows,
    )
    batch = rows if decode_batch else 1
    q_span = 1 if decode_batch else rows
    physical_pages = (int(host_rows) + 127) // 128
    # Runtime extents belong to the launch key, not the compiled executor key.
    executor_key = ("full_miss", str(device), q_rows, constants)
    executor = _EXECUTOR_CACHE.get(executor_key)
    # Include rows and blocks because the allocator can reuse pointers across launch shapes.
    run_key = (
        str(device),
        int(host_device_address),
        int(host_rows),
        int(rows),
        int(blocks),
        float(scale),
        bool(decode_batch),
        constants,
        use_fast_launch,
        use_direct_c,
        q.data_ptr(),
        hot.data_ptr(),
        hot.numel(),
        physical_pages,
        miss_host_physical_rows.data_ptr(),
        miss_device_physical_rows.data_ptr(),
        0 if miss_counts is None else miss_counts.data_ptr(),
        0 if valid_counts is None else valid_counts.data_ptr(),
    )
    prepared = _FULL_MISS_RUN_CACHE.get(run_key)
    if prepared is not None:
        launcher, executor, args, out, keepalive = prepared
        if not compile_only:
            if use_fast_launch:
                if launcher is None:
                    launcher = _make_prepacked_launcher(executor, args, blocks, use_direct_c)
                    _FULL_MISS_RUN_CACHE[run_key] = (launcher, executor, args, out, keepalive)
                launcher()
            else:
                executor(*args, block_num=blocks)
        return _truncate_heads(out, padded_from)
    out = torch.empty((rows, q_rows, HEAD_DIM), dtype=torch.bfloat16, device=device)
    guard_ws = torch.empty((blocks, 16), dtype=torch.float32, device=device)
    dummy = _dummy(device, torch.float32)
    torch_inputs = (
        q,
        miss_host_physical_rows,
        table,
        cu_q,
        used,
        miss_counts if gated_refill else used,
        dummy,
        hot,
        miss_device_physical_rows,
        out,
        dummy,
        guard_ws,
    )
    bound = tuple(
        from_dlpack(tensor, layout_tag=tla.arch.RowMajor, origin_shape=(tensor.numel(),)).mark_layout_dynamic()
        for tensor in torch_inputs
    )
    # Both the fixed-exponent and online-softmax paths read this KV binding.
    kv_t = _bind_registered_host(host_device_address, int(host_rows))
    args = (bound[0], kv_t, *bound[1:]) + (
        tla.Float32(scale),
        tla.Int32(rows),
        tla.Int32(batch),
        tla.Int32(q_span),
        tla.Int32(physical_pages),
        tla.Int32(table.shape[1]),
    )
    if executor is None:
        executor = compile_with_cache_lock(sparse_flash_mla_quant_mode2_kernel, *args, *constants, options=NPU_ARCH)
        if len(_EXECUTOR_CACHE) >= _EXECUTOR_CACHE_LIMIT:
            _EXECUTOR_CACHE.pop(next(iter(_EXECUTOR_CACHE)), None)
        _EXECUTOR_CACHE[executor_key] = executor
    # Warmup needs only the dynamic executor. Do not retain synthetic
    # launch buffers, mapped addresses or a reference to the Hot cache.
    if compile_only:
        return _truncate_heads(out, padded_from)
    if len(_FULL_MISS_RUN_CACHE) >= _EXECUTOR_CACHE_LIMIT:
        _FULL_MISS_RUN_CACHE.pop(next(iter(_FULL_MISS_RUN_CACHE)), None)
    launcher = None
    _FULL_MISS_RUN_CACHE[run_key] = (launcher, executor, args, out, torch_inputs)
    if use_fast_launch:
        launcher = _make_prepacked_launcher(executor, args, blocks, use_direct_c)
        _FULL_MISS_RUN_CACHE[run_key] = (launcher, executor, args, out, torch_inputs)
        launcher()
    else:
        executor(*args, block_num=blocks)
    return _truncate_heads(out, padded_from)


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
):
    """Run quant_mode=2 on the current NPU stream.

    Mode 2 takes TND BF16 queries of width 576 and one paged FP8 KV head.
    Each 128-token page contains 656-byte records with 512 E4M3FN NoPE
    bytes, 64 BF16 RoPE values and four FP32 scales for 128 NoPE values each.
    Only the 512 NoPE values contribute to the output. The logical top-k
    indices may be padded with -1. TND query offsets include the initial zero.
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
        return _run_quant_mode2(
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
        )
    raise NotImplementedError("this kernel implements quant_mode=2")


class GraphRun:
    """A captured NPU graph that replays one fixed set of tensors.

    A graph bakes every device address it saw at capture time, so the only
    supported way to feed it new work is to rewrite the *contents* of the
    captured tensors.  ``check_inputs`` is the guard for that contract: passing
    a tensor whose storage was replaced is reported instead of silently
    replaying with the stale address, which would return plausible but wrong
    numbers.

    Replay returns the captured output tensor, which is the same object (and
    storage) every time.  Callers that need independent results must clone.
    """

    __slots__ = ("graph", "_out", "_ptrs", "_shape")

    def __init__(self, graph, out, ptrs, shape):
        self.graph = graph
        self._out = out
        self._ptrs = ptrs
        self._shape = shape

    def replay(self):
        """Re-run the captured launch sequence and return the output tensor."""
        self.graph.replay()
        return self._out

    __call__ = replay

    def check_inputs(self, **tensors):
        """Raise if any named tensor no longer points at its captured storage."""
        mismatched = []
        for name, tensor in tensors.items():
            if not isinstance(tensor, torch.Tensor):
                continue
            want = self._ptrs.get(name)
            got = tensor.data_ptr()
            if want is not None and want != got:
                mismatched.append(f"{name}: capture=0x{want:x} now=0x{got:x}")
        if mismatched:
            raise ValueError(
                "graph replay cannot take a tensor whose storage changed; "
                "capture a new graph for new buffers (" + ", ".join(mismatched) + ")"
            )

    @property
    def output(self):
        return self._out

    def __repr__(self):
        return f"GraphRun(shape={self._shape}, out={tuple(self._out.shape)})"


def capture_graph(fn, *, tensors=None, warmup=3, pool=None, sync=True):
    """Capture ``fn`` into an ``NPUGraph`` and return a replayable ``GraphRun``.

    ``fn`` must close over one fixed set of device tensors and must not
    synchronise the stream: graph capture records the launch sequence, so any
    host device wait inside ``fn`` either deadlocks the capture or forces a
    graph break.  ``run_full_miss_fused`` satisfies this -- it only resolves the
    live stream and submits one kernel launch.

    ``warmup`` eager calls run before capture so lowering, executor and
    per-pointer output caches are all populated; without them the capture would
    swallow first-call compilation and fail.  ``tensors`` maps names to the
    inputs so a later ``check_inputs`` can detect replaced storage.
    """
    if warmup:
        for _ in range(int(warmup)):
            fn()
        if sync:
            torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, pool=pool):
        out = fn()
    ptrs = {name: int(t.data_ptr()) for name, t in (tensors or {}).items() if isinstance(t, torch.Tensor)}
    run = GraphRun(graph, out, ptrs, tuple(getattr(out, "shape", ())))
    # The capture pass records without producing a usable result; one replay
    # leaves the output buffer holding real numbers.
    run.graph.replay()
    if sync:
        torch.npu.synchronize()
    return run


def capture_full_miss_graph(
    q,
    host_device_address,
    host_rows,
    hot,
    miss_host_physical_rows,
    miss_device_physical_rows,
    *,
    miss_counts=None,
    softmax_scale=None,
    sparse_mode=3,
    decode_batch=False,
    warmup=3,
    pool=None,
    sync=True,
):
    """Capture ``run_full_miss_fused`` for one static input set.

    Shapes, dtypes and the registered Host address are frozen at capture, so a
    caller that changes any of them must build a new graph.  Rewriting input
    contents between replays is supported and expected -- including ``q`` when
    ``H < 64``, whose zero-padding copy is part of the captured sequence and
    therefore refreshes on every replay.
    """
    kwargs = dict(
        softmax_scale=softmax_scale,
        miss_counts=miss_counts,
        sparse_mode=sparse_mode,
        decode_batch=decode_batch,
    )

    def fn():
        return run_full_miss_fused(
            q,
            host_device_address,
            host_rows,
            hot,
            miss_host_physical_rows,
            miss_device_physical_rows,
            **kwargs,
        )

    run = capture_graph(
        fn,
        tensors={
            "q": q,
            "hot": hot,
            "miss_host_physical_rows": miss_host_physical_rows,
            "miss_device_physical_rows": miss_device_physical_rows,
            "miss_counts": miss_counts,
        },
        warmup=warmup,
        pool=pool,
        sync=sync,
    )
    run._ptrs["host_device_address"] = int(host_device_address)
    run._ptrs["host_rows"] = int(host_rows)
    return run


def __getattr__(name):
    # Keep the original dispatcher's entry points and loader probe available.
    if name == "_run_pass1":
        return _run_quant_mode2
    if name == "sparse_flash_mla_pass1_kernel":
        return sparse_flash_mla_quant_mode2_kernel
    if name == "_shared":
        return None
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
