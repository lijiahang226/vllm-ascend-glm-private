# Adapted from aaaakai/QuantSparseFlashAttention@4de4acabfa10/operator/qsfa_online_pipeline.py.
# Preserve the upstream CATLASS DSL control flow and temporary bindings.
# ruff: noqa: SIM102
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
"""Single-pass online softmax in the three-slot 950 attention pipeline."""

from catlass import tla

from .qsfa_phys64 import (
    _MODE2_GATHER_ROWS,
    _MODE2_MAX_PAGES_PER_SEQ,
    _MODE2_QUERY_DIM,
    _MODE2_TOPK,
    _MODE2_UB_RECORD_BYTES,
    D_CHUNK,
    HEAD_DIM,
    KV_BLOCK,
    KV_SLOTS,
    Q_ROWS,
    V_SEGS,
    VL,
    _dm,
    _k_slot_ptr,
    _matrix_tensor,
    _matrix_tile,
    _matrix_view,
    _max,
    _mode2_finish_values,
    _mode2_guard_empty_rows,
    _mode2_load_prob,
    _mode2_pack_records_for_cache,
    _mode2_qk,
    _mode2_read_records,
    _mode2_tile_weights,
    _set_both_aiv,
    _signal_pipe,
    _single_query_insert_nz,
    _stats,
    _sum,
    _ub_p,
    _vector_layout,
    _vector_tensor,
    _vector_view,
    _wait_both_aiv,
    alloc_buffers,
    declare_sync,
    init_sync,
    l1_p_tensor,
    l1_v_seg_tensor,
    static_range,
    vec_init_from_sinks,
)
from .store_first_stage import _decoded_nz, _read_decoded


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
    table = tla.allocate(_MODE2_MAX_PAGES_PER_SEQ, tla.Int32, tla.AddressSpace.ub, 256)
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
def _read32(kv, desc, raw, lock, cache_mode, paired: tla.Constexpr[bool]):
    lock.lock(pipe=tla.pipes.MTE2)
    _mode2_read_records(raw, kv, desc, tla.Int32(32), cache_mode, paired)
    lock.unlock(pipe=tla.pipes.MTE2)


@tla.jit
def _pack_prefetched(sync, bufs, kv, desc, weights, slot, another, cache_mode, paired: tla.Constexpr[bool]):
    # Two 32-record banks share UB with one 32-by-256 FP32 PV slice.
    rows = _MODE2_GATHER_ROWS
    with tla.vector():
        start = tla.arch.sub_block_idx() * 64
        raw_a = tla.recast_ptr(bufs.ub_kv0, dtype=tla.UInt8)
        raw_b = tla.recast_ptr(bufs.ub_otmp_full + 8192, dtype=tla.UInt8)
        dst = tla.recast_ptr(_k_slot_ptr(bufs, slot, 576), dtype=tla.UInt16)
        for chunk in static_range(4):
            lock = sync.m_dq_rec0 if chunk < 2 else sync.m_dq_rec1
            raw_bank = raw_a if chunk < 2 else raw_b
            raw = raw_bank + (chunk % 2) * rows * _MODE2_UB_RECORD_BYTES
            pack_lock = sync.m_dq_out0 if chunk % 2 == 0 else sync.m_o16
            packed = tla.recast_ptr(bufs.ub_kv1 if chunk % 2 == 0 else bufs.ub_o16, dtype=tla.UInt16)
            row = start + chunk * rows
            lock.lock(pipe=tla.pipes.VECTOR)
            pack_lock.lock(pipe=tla.pipes.VECTOR)
            _mode2_pack_records_for_cache(raw, packed, weights + row, cache_mode, False)
            pack_lock.unlock(pipe=tla.pipes.VECTOR)
            lock.unlock(pipe=tla.pipes.VECTOR)
            if tla.const_expr(chunk % 2 == 1):
                if another:
                    _read32(kv, desc + 128 + start + (chunk // 2) * 32, raw_bank, lock, cache_mode, paired)
            pack_lock.lock(pipe=tla.pipes.MTE3)
            if tla.const_expr(chunk == 0):
                _wait_both_aiv(sync.kv_l1_free, tla.pipes.MTE3)
            _single_query_insert_nz(dst + row * 16, packed, rows, 128, 17, 576)
            pack_lock.unlock(pipe=tla.pipes.MTE3)
        _set_both_aiv(sync.kv_stage_ready, tla.pipes.MTE3)


@tla.jit
def _pack_short_pool(sync, bufs, kv, desc, slot, another):
    with tla.vector():
        start = tla.arch.sub_block_idx() * 64
        dest = tla.recast_ptr(_k_slot_ptr(bufs, slot, 576), dtype=tla.UInt16)
        for chunk in static_range(4):
            even = chunk % 2 == 0
            lock = sync.m_dq_rec0 if even else sync.m_dq_rec1
            pack = sync.m_dq_out0 if even else sync.m_o16
            raw = tla.recast_ptr(bufs.ub_kv0 if even else bufs.ub_otmp_full + 8192, dtype=tla.UInt8)
            nz = tla.recast_ptr(bufs.ub_kv1 if even else bufs.ub_o16, dtype=tla.UInt16)
            row = start + 16 * chunk
            lock.lock(pipe=tla.pipes.VECTOR)
            pack.lock(pipe=tla.pipes.VECTOR)
            _decoded_nz(raw, nz, desc + row)
            pack.unlock(pipe=tla.pipes.VECTOR)
            lock.unlock(pipe=tla.pipes.VECTOR)
            if tla.const_expr(chunk < 2):
                _read_decoded(raw, kv.ptr, desc + row + 32, lock)
            elif another:
                _read_decoded(raw, kv.ptr, desc + (96 + row), lock)
            pack.lock(pipe=tla.pipes.MTE3)
            if tla.const_expr(chunk == 0):
                _wait_both_aiv(sync.kv_l1_free, tla.pipes.MTE3)
            _single_query_insert_nz(dest + row * 16, nz, 16, 128, 17, 576)
            pack.unlock(pipe=tla.pipes.MTE3)
        _set_both_aiv(sync.kv_stage_ready, tla.pipes.MTE3)


@tla.jit
def _online_tile_probabilities(scores, probs, max_read, sum_read, max_write, sum_write, decay, weights, scale):
    # Read and write slots are distinct. Compute the row maxima before publishing P.
    rows = Q_ROWS // 2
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
        active, _ = tla.update_mask(rows, dtype=tla.Float32)
        for row in tla.range(rows):
            logits0 = tla.add(tla.mul(_matrix_tile(scores, row, 0, 1, VL).load(), scale), weight0)
            logits1 = tla.add(tla.mul(_matrix_tile(scores, row, VL, 1, VL).load(), scale), weight1)
            maximum = tla.max(logits0, logits1).reduce(tla.ReductionOp.MAX, mask=full)
            max_out = max_out.store(maximum, params=stat_store)
        tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)
        previous = max_read.load()
        peak = tla.max(max_write.load(), previous, mask=active)
        ratio = tla.exp(tla.sub(previous, peak, mask=active), mask=active)
        max_write.store(peak, mask=active)
        decay.store(ratio, mask=active)
        tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)
        sum_out = _vector_view(sum_write, 0, 1)
        for rp in tla.range(rows):
            center = _vector_view(max_write, rp, 1).load(params=brc)
            scaled0 = tla.add(tla.mul(_matrix_tile(scores, rp, 0, 1, VL).load(), scale), weight0)
            scaled1 = tla.add(tla.mul(_matrix_tile(scores, rp, VL, 1, VL).load(), scale), weight1)
            a = tla.exp(tla.sub(scaled0, center))
            b = tla.exp(tla.sub(scaled1, center))
            total = (a + b).reduce(tla.ReductionOp.ADD, mask=full)
            sum_out = sum_out.store(total, params=stat_store)
            lo = a.to(tla.BFloat16, bf16_cast, mask=full)
            hi = b.to(tla.BFloat16, bf16_cast, mask=full)
            probabilities, _ = tla.deinterleave(lo, hi)
            _matrix_tile(packed, rp, 0, 1, KV_BLOCK).store(probabilities, params=block_store)
        tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)
        sum_write.store(
            tla.add(sum_write.load(), tla.mul(sum_read.load(), ratio, mask=active), mask=active), mask=active
        )
        tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)


@tla.jit
def _publish_prob(sync, bufs, weights, scale, slot, last):
    rows = Q_ROWS // 2
    with tla.vector():
        peak = _max(bufs, rows, slot).ptr
        total = _sum(bufs, rows, slot).ptr
        prob = _ub_p(bufs, rows)
        _wait_both_aiv(sync.s_ready, tla.pipes.VECTOR)
        sync.m_p.lock(pipe=tla.pipes.VECTOR)
        _online_tile_probabilities(
            bufs.ub_s,
            prob.ptr,
            _max(bufs, rows, 1 - slot).ptr,
            _sum(bufs, rows, 1 - slot).ptr,
            peak,
            total,
            _dm(bufs, rows, slot).ptr,
            weights,
            scale,
        )
        if last:
            _mode2_guard_empty_rows(total, peak)
        _set_both_aiv(sync.s_free, tla.pipes.VECTOR)
        sync.m_p.unlock(pipe=tla.pipes.VECTOR)
        sync.m_p.lock(pipe=tla.pipes.MTE3)
        _wait_both_aiv(sync.p_free, tla.pipes.MTE3)
        p_l1 = l1_p_tensor(bufs.l1_p, tla.BFloat16, Q_ROWS)
        tla.copy(_matrix_view(p_l1, tla.arch.sub_block_idx(), 0, rows, KV_BLOCK), prob)
        sync.m_p.unlock(pipe=tla.pipes.MTE3)
        _set_both_aiv(sync.p_ready, tla.pipes.MTE3)


@tla.jit
def _online_fix_half(sync, bufs, tile_first, part: tla.Constexpr[int]):
    m = Q_ROWS
    width = HEAD_DIM // 2
    src = tla.make_tensor(
        bufs.l0c_o + part * m * width,
        tla.make_layout_with_tag((m, width), tla.Float32, tla.arch.L0Clayout),
    )
    _signal_pipe(sync.o_mm_ready0 if part == 0 else sync.o_mm_ready1)
    _wait_both_aiv(sync.o_free, tla.pipes.FIX)
    params = tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.SPLIT_M)
    if tile_first:
        dst = _matrix_tensor(bufs.ub_o + part * width, m, width, HEAD_DIM, 1, tla.arch.RowMajor)
        tla.copy(dst, src, params)
    else:
        dst = _matrix_tensor(bufs.ub_otmp_full, m, width, width, 1, tla.arch.RowMajor)
        tla.copy(dst, src, params)
    if tla.const_expr(part == 1):
        # The stable replay may reuse L0C only after both halves reach UB.
        tla.set_flag(sync.o_fix_done0)
    _set_both_aiv(sync.o_ready, tla.pipes.FIX)


@tla.jit
def _stream_value_tiles(
    sync,
    bufs,
    k_slot,
    first,
    swap_l0: tla.Constexpr[bool],
    prob_l0_free,
    preload,
    tile_first,
):
    with tla.cube():
        dtype = tla.BFloat16
        m = Q_ROWS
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
                    _mode2_load_prob(sync, bufs, prob_l0_free)
            _signal_pipe(ready)
            tla.mmad(output, p_l0, v_l0, init_c=first)
            tla.set_flag(free)
            if tla.const_expr(seg == 1):
                _online_fix_half(sync, bufs, tile_first, 0)
            elif tla.const_expr(seg == 3):
                _online_fix_half(sync, bufs, tile_first, 1)
        tla.set_flag(prob_l0_free)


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
        _publish_prob(sync, bufs, weights + (prev % 2) * KV_BLOCK, scale, prev % 2, step == tiles)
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


# An empty first tile must have a finite center so masked -inf logits
# exponentiate to zero. The sum starts at zero, so the center has no weight.
_FP32_MIN = -3.4028234663852886e38


@tla.jit
def _init_empty_softmax(bufs):
    rows = Q_ROWS // 2
    with tla.vector():
        # Tile zero reads slot one and publishes its own statistics to slot zero.
        peak = _max(bufs, rows, 1)
        total = _sum(bufs, rows, 1)
        with tla.vec.func(mode="simd"):
            active, _ = tla.update_mask(rows, dtype=tla.Float32)
            peak.store(tla.full(_FP32_MIN, dtype=tla.Float32), mask=active)
            total.store(tla.full(0.0, dtype=tla.Float32), mask=active)
            tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)


@tla.jit
def _online_tiles(
    sync,
    bufs,
    q_l1,
    kv,
    resolved,
    weights,
    out,
    lse,
    sinks,
    scale,
    task,
    tiles,
    cache_mode,
    prob_l0_free,
    paired: tla.Constexpr[bool],
    has_sinks: tla.Constexpr[bool],
    want_lse: tla.Constexpr[bool],
    decoded: tla.Constexpr[bool],
):
    rows = Q_ROWS // 2
    with tla.vector():
        raw = tla.recast_ptr(bufs.ub_kv0, dtype=tla.UInt8)
        start = tla.arch.sub_block_idx() * (KV_BLOCK // 2)
        if tla.const_expr(decoded):
            _read_decoded(raw, kv.ptr, resolved + start, sync.m_dq_rec0)
            _read_decoded(
                tla.recast_ptr(bufs.ub_otmp_full + 8192, dtype=tla.UInt8), kv.ptr, resolved + start + 16, sync.m_dq_rec1
            )
        else:
            _read32(kv, resolved + start, raw, sync.m_dq_rec0, cache_mode, paired)
            _read32(
                kv,
                resolved + start + 32,
                tla.recast_ptr(bufs.ub_otmp_full + 8192, dtype=tla.UInt8),
                sync.m_dq_rec1,
                cache_mode,
                paired,
            )
    if tla.const_expr(sinks is None):
        _init_empty_softmax(bufs)
    else:
        # The published entry always passes a tensor, even for its implicit zero logit.
        vec_init_from_sinks(
            sync, bufs, sinks, task, Q_ROWS, rows, tla.BFloat16, has_sinks=int(has_sinks), slot_sum=1, slot_max=1
        )
    for step in tla.range(tiles + 2):
        if step < tiles:
            desc = resolved + step * KV_BLOCK
            mask = weights + (step % 2) * KV_BLOCK
            with tla.vector():
                _mode2_tile_weights(desc, mask)
            if tla.const_expr(decoded):
                _pack_short_pool(sync, bufs, kv, desc, step % KV_SLOTS, step + 1 < tiles)
            else:
                _pack_prefetched(sync, bufs, kv, desc, mask, step % KV_SLOTS, step + 1 < tiles, cache_mode, paired)
        _online_step(sync, bufs, q_l1, weights, out, lse, scale, task, step, tiles, prob_l0_free, want_lse)
