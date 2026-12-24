# Adapted from aaaakai/QuantSparseFlashAttention@4de4acabfa10/operator/qsfa_phys64.py.
# Preserve the upstream CATLASS DSL control flow and temporary bindings.
# ruff: noqa: F841, FURB136, SIM102
# Copyright (c) 2026 Huawei Technologies Co., Ltd.

"""Paged FP8 sparse attention for quant_mode=2."""

import builtins
from dataclasses import dataclass

import torch
import torch_npu
from catlass import tla

from .._paged_kv import gather_pages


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
):
    rows = Q_ROWS // 2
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
KV_SLOTS = 3


@dataclass
class Sync:
    s_ready: object
    s_free: object
    p_ready: object
    o_ready: object
    o_free: object
    kv_l1_free: object
    kv_stage_ready: object
    q_l1_ready: object
    q_l0a_free: object
    k_l0b_free0: object
    k_l0b_free1: object
    k_l0b_free2: object
    s_mm_ready: object
    s_fix_done: object
    s_fix_done1: object
    o_mm_ready0: object
    o_mm_ready1: object
    o_fix_done0: object
    o_fix_done1: object
    kv_mte3_mte2_0: object
    kv_mte3_mte2_1: object
    phy_m2v: object
    phy_vs: object
    m_dq_rec0: object
    m_dq_rec1: object
    m_dq_out0: object
    bc_v2m: object
    p_free: object
    m_o16: object
    m_p: object
    m_sink: object
    ab_ready0: object
    ab_ready1: object
    ab_free0: object
    ab_free1: object


@dataclass
class Bufs:
    l1_p: object
    l1_q: object
    l1_k: object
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
    ub_pv_stats: object


@tla.jit
def declare_sync() -> Sync:
    def cross(name, mode=4):
        return tla.cross_flag(name, mode=mode)

    return Sync(
        s_ready=cross("smla_s_ready"),
        s_free=cross("smla_s_free"),
        p_ready=cross("smla_p_ready"),
        o_ready=cross("smla_o_ready"),
        o_free=cross("smla_o_free"),
        kv_stage_ready=cross("smla_kv_stage_ready"),
        kv_l1_free=cross("smla_kv_l1_free"),
        q_l1_ready=tla.flag("smla_q_l1_ready", tla.pipes.MTE2, tla.pipes.MTE1, id=0),
        q_l0a_free=tla.flag("smla_q_l0a_free", tla.pipes.MTE1, tla.pipes.MTE2, id=0),
        k_l0b_free0=tla.flag("smla_k_l0b_free0", tla.pipes.MTE1, tla.pipes.MTE2, id=1),
        k_l0b_free1=tla.flag("smla_k_l0b_free1", tla.pipes.MTE1, tla.pipes.MTE2, id=2),
        k_l0b_free2=tla.flag("smla_k_l0b_free2", tla.pipes.MTE1, tla.pipes.MTE2, id=3),
        s_mm_ready=tla.flag("smla_s_mm_ready", tla.pipes.CUBE, tla.pipes.FIX, id=0),
        s_fix_done=tla.flag("smla_s_fix_done", tla.pipes.FIX, tla.pipes.CUBE, id=0),
        s_fix_done1=tla.flag("smla_s_fix_done1", tla.pipes.FIX, tla.pipes.CUBE, id=3),
        o_mm_ready0=tla.flag("smla_o_mm_ready0", tla.pipes.CUBE, tla.pipes.FIX, id=1),
        o_mm_ready1=tla.flag("smla_o_mm_ready1", tla.pipes.CUBE, tla.pipes.FIX, id=2),
        o_fix_done0=tla.flag("smla_o_fix_done0", tla.pipes.FIX, tla.pipes.CUBE, id=1),
        o_fix_done1=tla.flag("smla_o_fix_done1", tla.pipes.FIX, tla.pipes.CUBE, id=2),
        kv_mte3_mte2_0=tla.flag("smla_kv_m3m2_0", tla.pipes.MTE3, tla.pipes.MTE2, id=4),
        kv_mte3_mte2_1=tla.flag("smla_kv_m3m2_1", tla.pipes.MTE3, tla.pipes.MTE2, id=5),
        phy_m2v=tla.flag("smla_phy_m2v", tla.pipes.MTE2, tla.pipes.VECTOR, id=1),
        phy_vs=tla.flag("smla_phy_vs", tla.pipes.VECTOR, tla.pipes.SCALAR, id=1),
        bc_v2m=tla.flag("smla_bc_v2m", tla.pipes.VECTOR, tla.pipes.MTE2, id=7),
        p_free=cross("smla_p_free"),
        ab_ready0=tla.flag("smla_ab_ready0", tla.pipes.MTE1, tla.pipes.CUBE, id=4),
        ab_ready1=tla.flag("smla_ab_ready1", tla.pipes.MTE1, tla.pipes.CUBE, id=5),
        ab_free0=tla.flag("smla_ab_free0", tla.pipes.CUBE, tla.pipes.MTE1, id=4),
        ab_free1=tla.flag("smla_ab_free1", tla.pipes.CUBE, tla.pipes.MTE1, id=5),
        m_dq_rec0=tla.mutex("smla_dq_rec0", id=9),
        m_dq_rec1=tla.mutex("smla_dq_rec1", id=10),
        m_dq_out0=tla.mutex("smla_dq_out0", id=11),
        m_o16=tla.mutex("smla_o16", id=4),
        m_p=tla.mutex("smla_p", id=5),
        m_sink=tla.mutex("smla_sink", id=6),
    )


@tla.jit
def init_sync(sync: Sync) -> None:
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
        _set_both_aiv(sync.s_free, tla.pipes.VECTOR)
        _set_both_aiv(sync.o_free, tla.pipes.VECTOR)


@tla.jit
def alloc_buffers(dtype_in) -> Bufs:
    # Q prefix resides in L0A after the first DMA; the other 448 columns remain in L1.
    l1_p = tla.allocate(Q_ROWS * KV_BLOCK, dtype_in, tla.AddressSpace.l1, 512)
    l1_q = tla.allocate(Q_ROWS * (_MODE2_QUERY_DIM - D_CHUNK), dtype_in, tla.AddressSpace.l1, 512)
    l1_k = tla.allocate(KV_SLOTS * _MODE2_QUERY_DIM * KV_BLOCK, dtype_in, tla.AddressSpace.l1, 512)
    l0a_size = Q_ROWS * D_CHUNK * 2
    l0a0 = tla.allocate(l0a_size, dtype_in, tla.AddressSpace.l0a, 512)
    l0a1 = tla.allocate(l0a_size, dtype_in, tla.AddressSpace.l0a, 512)
    l0b0 = tla.allocate(D_CHUNK * KV_BLOCK, dtype_in, tla.AddressSpace.l0b, 512)
    l0b1 = tla.allocate(D_CHUNK * KV_BLOCK, dtype_in, tla.AddressSpace.l0b, 512)
    l0c_s = tla.allocate(Q_ROWS * KV_BLOCK * 2, tla.Float32, tla.AddressSpace.l0c, 1024)
    l0c_o = tla.allocate(Q_ROWS * HEAD_DIM, tla.Float32, tla.AddressSpace.l0c, 1024)
    half = Q_ROWS // 2
    ub_s = tla.allocate(half * KV_BLOCK, tla.Float32, tla.AddressSpace.ub, 256)
    ub_p = tla.allocate(half * KV_BLOCK, dtype_in, tla.AddressSpace.ub, 256)
    # The two halves of otmp are a 32x256 PV slice and the second 32-record gather bank.
    ub_otmp_full = tla.allocate(half * HEAD_DIM, tla.Float32, tla.AddressSpace.ub, 256)
    ub_o = tla.allocate(half * HEAD_DIM, tla.Float32, tla.AddressSpace.ub, 256)
    ub_o16 = tla.allocate(half * HEAD_DIM, dtype_in, tla.AddressSpace.ub, 256)
    ub_sink = tla.allocate(half, tla.Float32, tla.AddressSpace.ub, 256)
    ub_max = tla.allocate(half * 2 + VL, tla.Float32, tla.AddressSpace.ub, 256)
    ub_sum = tla.allocate(half * 2 + VL, tla.Float32, tla.AddressSpace.ub, 256)
    ub_dm = tla.allocate(half * 2, tla.Float32, tla.AddressSpace.ub, 256)
    ub_kv0 = tla.allocate(32 * _MODE2_UB_RECORD_BYTES, tla.UInt8, tla.AddressSpace.ub, 256)
    ub_kv1 = tla.allocate((_MODE2_GATHER_ROWS + 1) * _MODE2_QUERY_DIM, dtype_in, tla.AddressSpace.ub, 256)
    ub_pv_stats = tla.allocate(128, tla.Float32, tla.AddressSpace.ub, 256)
    return Bufs(
        l1_p=l1_p,
        l1_q=l1_q,
        l1_k=l1_k,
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
        ub_pv_stats=ub_pv_stats,
    )


ROPE_DIM = 64


@tla.jit
def l1_v_seg_tensor(ptr, dtype):
    return tla.make_tensor(ptr, tla.make_layout_with_tag((KV_BLOCK, D_CHUNK), dtype, tla.arch.zN))


@tla.jit
def l1_p_tensor(ptr, dtype, rows):
    return tla.make_tensor(ptr, tla.make_layout_with_tag((rows, KV_BLOCK), dtype, tla.arch.zN))


@tla.jit
def _k_slot_ptr(bufs, slot, columns: tla.Constexpr[int] = HEAD_DIM):
    return bufs.l1_k + slot * columns * KV_BLOCK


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
            brc = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32)
            zero = tla.full(0.0, dtype=tla.Float32)
            one = tla.full(1.0, dtype=tla.Float32)
            for r in tla.range(rows):
                ub_max_r = _vector_view(ub_max, r, 1)
                ub_sum_r = _vector_view(ub_sum, r, 1)
                if has_sinks == 1:
                    sink_row = sink_off + sub * rows + r if sink_cap > 0 else r
                    ub_sink_r = _vector_view(ub_sink, sink_row, 1)
                    ub_max_r.store(ub_sink_r.load(params=brc), params=tla.params.UnalignStoreParams())
                    ub_sum_r.store(one, params=tla.params.UnalignStoreParams())
                else:
                    # No virtual key. A finite floor keeps exp(old - new) defined on empty leading tiles.
                    floor = tla.full(-3.4028234663852886e38, dtype=tla.Float32)
                    ub_max_r.store(floor, params=tla.params.UnalignStoreParams())
                    ub_sum_r.store(zero, params=tla.params.UnalignStoreParams())
            tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)
        sync.m_sink.unlock(pipe=tla.pipes.VECTOR)


def _bc_rows8(rows):
    return (rows + 7) // 8 * 8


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


NPU_ARCH = "--npu-arch 3510"
_DUMMY_CACHE = {}
_DEV_PROP = {}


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


_MODE2_QUERY_DIM = HEAD_DIM + ROPE_DIM
_MODE2_RECORD_BYTES = HEAD_DIM + 2 * ROPE_DIM + 4 * 4
_MODE2_TOPK = 2048
_MODE2_GATHER_ROWS = 16
_MODE2_FP8_GROUP = 128
_MODE2_SCALE_OFFSET = HEAD_DIM + 2 * ROPE_DIM
_MODE2_INVALID_ROW = -1
_MODE2_UB_RECORD_BYTES = 672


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
def _mode2_unpack_group(fp8, row, column, scale, byte_mask, cast_mask):
    slot0 = tla.params.RegSlot.ZERO
    slot1 = tla.params.RegSlot.ONE
    expand0 = _mode2_fp8_cast(slot0)
    narrow0 = _mode2_bf16_cast(slot0)
    unpack = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_UNPACK_B16)
    values = _matrix_tile(fp8, row, column // 2, 1, 64).load(params=unpack).bitcast(tla.Float8E4M3FN)
    lo = values.to(tla.Float32, expand0, mask=byte_mask)
    hi = values.to(tla.Float32, _mode2_fp8_cast(slot1), mask=byte_mask)
    even = tla.mul(lo, scale).to(tla.BFloat16, narrow0, mask=cast_mask)
    odd = tla.mul(hi, scale).to(tla.BFloat16, _mode2_bf16_cast(slot1), mask=cast_mask)
    packed = tla.bitwise_or(even.bitcast(tla.UInt16), odd.bitcast(tla.UInt16)).bitcast(tla.BFloat16)
    return packed


@tla.jit
def _mode2_pack_records(raw, out, weights):
    rows = _MODE2_GATHER_ROWS
    pitch = rows + 1
    tag = tla.arch.RowMajor
    fp8 = _matrix_tensor(
        tla.recast_ptr(raw, dtype=tla.UInt16), rows, HEAD_DIM // 2, _MODE2_UB_RECORD_BYTES // 2, 1, tag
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
    out_cols = _MODE2_QUERY_DIM
    out_tile = _matrix_tensor(tla.recast_ptr(out, dtype=tla.BFloat16), rows, out_cols * pitch, 16, 1, tag)
    with tla.vec.func(mode="simd"):
        fp8_mask = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float8E4M3FN)
        bf16_mask = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.BFloat16)
        rope_mask, _ = tla.update_mask(ROPE_DIM, dtype=tla.BFloat16)
        zero = tla.full(0, dtype=tla.BFloat16)
        invalid = tla.full(0, dtype=tla.Int32)
        invalid16 = tla.full(0, dtype=tla.Int16).bitcast(tla.UInt16)
        brc32 = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32)
        brc16 = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B16)
        block_store = tla.params.BlockStoreParams(block_stride=pitch)
        for row in tla.range(rows):
            wt16 = _matrix_tile(weight_high, row, 1, 1, 1).load(params=brc16)
            live16 = tla.cmp(wt16, invalid16, mode="eq")
            wt = _vector_view(weights_i32, row, 1).load(params=brc32)
            live32 = tla.cmp(wt, invalid, mode="eq")
            for group in static_range(HEAD_DIM // _MODE2_FP8_GROUP):
                scale = _matrix_tile(scales, row, group, 1, 1).load(params=brc32)
                values = _mode2_unpack_group(fp8, row, group * _MODE2_FP8_GROUP, scale, fp8_mask, live32)
                start = group * _MODE2_FP8_GROUP * pitch
                output = _matrix_tile(out_tile, row, start, 1, _MODE2_FP8_GROUP)
                output.store(values, params=block_store, mask=bf16_mask)
            rope_data = _matrix_tile(rope, row, 0, 1, ROPE_DIM).load()
            out_rope = _matrix_tile(out_tile, row, HEAD_DIM * pitch, 1, ROPE_DIM)
            out_rope.store(tla.where(live16, rope_data, zero), params=block_store, mask=rope_mask)


@tla.jit
def _mode2_guard_empty_rows(sums, maxima, zero_lse: tla.Constexpr[bool] = False):
    sum_tensor = _vector_tensor(sums, VL, 1)
    max_tensor = _vector_tensor(maxima, VL, 1)
    with tla.vec.func(mode="simd"):
        rows = Q_ROWS // 2
        active, _ = tla.update_mask(rows, dtype=tla.Float32)
        total = sum_tensor.load()
        peak = max_tensor.load()
        nonempty = tla.cmp(total, 0.0, mode="gt", mask=active)
        one = tla.full(1.0, dtype=tla.Float32)
        masked = tla.full(float("-inf"), dtype=tla.Float32)
        sum_tensor.store(tla.where(nonempty, total, one), mask=active)
        empty_lse = tla.full(0.0, dtype=tla.Float32) if zero_lse else masked
        max_tensor.store(tla.where(nonempty, peak, empty_lse), mask=active)
        tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)


@tla.jit
def _mode2_load_prob(sync, bufs, prob_l0_free):
    tla.wait_flag(prob_l0_free)
    _wait_both_aiv(sync.p_ready, tla.pipes.MTE1)
    probs = l1_p_tensor(bufs.l1_p, tla.BFloat16, Q_ROWS)
    p_l0 = tla.make_tensor(
        bufs.l0a1 + Q_ROWS * D_CHUNK,
        tla.make_layout_with_tag((Q_ROWS, KV_BLOCK), tla.BFloat16, tla.arch.zN),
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
):
    with tla.cube():
        dt = tla.BFloat16
        m = Q_ROWS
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
                q_ptr = bufs.l0a0 + Q_ROWS * D_CHUNK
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
def _mode2_gather(dst, src, resolved, rows, cache_policy):
    ids = _vector_tensor(tla.recast_ptr(resolved, dtype=tla.Int32), rows, 1)
    invalid = tla.Int32(_MODE2_INVALID_ROW)
    zero = tla.Int64(0)
    max_delta = tla.Int64(1 << 31)
    full_word = tla.Int64(0xFFFFFFFF)
    for row in tla.range(0, rows, 2):
        a = ids[row]
        b = ids[row + 1]
        output = dst + row * _MODE2_UB_RECORD_BYTES
        offset_a = (a.to(tla.Int64) & full_word) * tla.Int64(_MODE2_RECORD_BYTES)
        offset_b = (b.to(tla.Int64) & full_word) * tla.Int64(_MODE2_RECORD_BYTES)
        delta = offset_b - offset_a
        if a != invalid and b != invalid and delta > zero and delta < max_delta:
            _mode2_copy_records(output, src + offset_a, 2, delta, cache_policy)
        else:
            _mode2_copy_singles(output, src, a, b, offset_a, offset_b, cache_policy)


@tla.jit
def _mode2_read_records(dst, kv, resolved, rows):
    # Both layouts can coalesce forward pairs, but neither may reorder them.
    if tla.const_expr(len(kv.stride) == 2):
        gather_pages(dst, kv, resolved, rows, tla.params.CachePolicy.NORMAL)
    else:
        _mode2_gather(dst, kv.ptr, resolved, rows, tla.params.CachePolicy.NORMAL)


@tla.jit
def _mode2_query_prefix(bufs, slot, reuse_rope):
    dtype = tla.BFloat16
    ptr = _k_slot_ptr(bufs, slot, _MODE2_QUERY_DIM)
    if reuse_rope:
        ptr = ptr + HEAD_DIM * KV_BLOCK
    return tla.make_tensor(ptr, tla.make_layout_with_tag((Q_ROWS, D_CHUNK), dtype, tla.arch.zN))


@tla.jit
def _mode2_fetch_query(sync, q_l1, prefix, q, task):
    with tla.cube():
        m = Q_ROWS
        gm = _matrix_tensor(
            q.ptr + task.to(tla.Int64) * tla.Int64(Q_ROWS * _MODE2_QUERY_DIM),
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
def _mode2_install_query(sync, bufs, prefix):
    with tla.cube():
        resident = tla.make_tensor_like(bufs.l0a0 + Q_ROWS * D_CHUNK, prefix)
        tla.wait_flag(sync.q_l1_ready)
        tla.copy(resident, prefix)
