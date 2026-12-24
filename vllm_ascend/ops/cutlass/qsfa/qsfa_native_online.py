# Adapted from aaaakai/QuantSparseFlashAttention@4de4acabfa10/operator/qsfa_native_online.py.
"""Online 128-KV BF16 softmax with FP32 denominator and L0C PV accumulation.

A tile uses its actual running maximum to compute p and q = BF16(p). To carry
q to the first maximum's units in BF16, use the midpoint of p and q before
that second rounding. The denominator always uses p in FP32. This keeps the
original BF16 Q/K/V data path and avoids spilling each partial PV to memory.
"""

from catlass import tla

from .qsfa_phys64 import (
    _MODE2_INVALID_ROW,
    _MODE2_QUERY_DIM,
    KV_BLOCK,
    Q_ROWS,
    VL,
    _k_slot_ptr,
    _matrix_tensor,
    _matrix_tile,
    _matrix_view,
    _set_both_aiv,
    _ub_p,
    _vector_tensor,
    _vector_view,
    _wait_both_aiv,
    l1_p_tensor,
)


@tla.jit
def _rebase_tile(bufs, weights, scale, guard, first, last, descriptor_mask: tla.Constexpr[bool]):
    rows = Q_ROWS // 2
    scores = _matrix_tensor(bufs.ub_s, rows, KV_BLOCK, KV_BLOCK, 1, tla.arch.RowMajor)
    packed = _matrix_tensor(bufs.ub_p, rows, rows * KV_BLOCK, 16, 1, tla.arch.RowMajor)
    total = _vector_tensor(bufs.ub_sum, VL, 1)
    running = _vector_tensor(bufs.ub_max, VL, 1)
    basis = _vector_tensor(bufs.ub_max + VL, VL, 1)
    gain_buf = _vector_tensor(bufs.ub_dm + rows, rows, 1)
    record = _vector_tensor(guard, VL, 1)
    masks = _vector_tensor(tla.recast_ptr(weights, dtype=tla.Int32), KV_BLOCK, 1)
    with tla.vec.func(mode="simd"):
        full = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
        active, _ = tla.update_mask(rows, dtype=tla.Float32)
        one, _ = tla.update_mask(1, dtype=tla.Float32)
        invalid = tla.full(_MODE2_INVALID_ROW if descriptor_mask else 0, dtype=tla.Int32)
        mode = "ne" if descriptor_mask else "eq"
        valid_a = tla.cmp(_vector_view(masks, 0, VL).load(), invalid, mode=mode)
        valid_b = tla.cmp(_vector_view(masks, 1, VL).load(), invalid, mode=mode)
        zero = tla.full(0.0, dtype=tla.Float32)
        ones = tla.full(1.0, dtype=tla.Float32)
        brc = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32)
        store = tla.params.UnalignStoreParams(post_mode=tla.params.PostMode.POST_MODE_UPDATE)
        narrow = tla.params.CastParams(
            reg_slot=tla.params.RegSlot.ZERO, sat_mode=tla.params.SatMode.SAT, round_mode=tla.params.RoundMode.CAST_RINT
        )
        widen = tla.params.CastParams(reg_slot=tla.params.RegSlot.ZERO)
        bf_all = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.BFloat16)
        block = tla.params.BlockStoreParams(block_stride=rows)
        old_peak = zero if first else running.load()
        old_denom = ones if first else total.load()
        max_out = _vector_view(running, 0, 1)
        # Invalid V and K lanes were zeroed in the load path. The zero-logit sink
        # participates in the running maximum. Take the raw extremum before scaling.
        if scale >= 0.0:
            for hi_row in tla.range(rows):
                v0 = _matrix_tile(scores, hi_row, 0, 1, VL).load()
                v1 = _matrix_tile(scores, hi_row, VL, 1, VL).load()
                max_out = max_out.store(tla.max(v0, v1).reduce(tla.ReductionOp.MAX, mask=full), params=store)
        else:
            for lo_row in tla.range(rows):
                w0 = _matrix_tile(scores, lo_row, 0, 1, VL).load()
                w1 = _matrix_tile(scores, lo_row, VL, 1, VL).load()
                max_out = max_out.store(tla.min(w0, w1).reduce(tla.ReductionOp.MIN, mask=full), params=store)
        tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)
        peak = tla.max(old_peak, tla.mul(running.load(), scale, mask=active), mask=active)
        start = peak if first else basis.load()
        if first:
            basis.store(start, mask=active)
        shift = tla.sub(peak, start, mask=active)
        factor = tla.exp(shift, mask=active)
        decay = tla.exp(tla.sub(old_peak, peak, mask=active), mask=active)
        running.store(peak, mask=active)
        gain_buf.store(tla.mul(factor, 0.5, mask=active), mask=active)
        # Preserve bounded weights. The existing per-core guard replays large range queries.
        outside = tla.cmp(
            shift.reduce(tla.ReductionOp.MAX, mask=active), tla.full(32.0, dtype=tla.Float32), mode="gt", mask=one
        )
        flags = tla.where(outside, tla.full(1, dtype=tla.Int32), tla.full(0, dtype=tla.Int32))
        # The common-basis transport targets full 128-KV tiles. For sparse holes,
        # replay this core with direct BF16 tile updates and the original lane order.
        all_live = tla.bitwise_and(valid_a, valid_b)
        holes = tla.where(all_live, tla.full(0, dtype=tla.Int32), tla.full(1, dtype=tla.Int32))
        missing = holes.reduce(tla.ReductionOp.MAX, mask=full)
        flags = tla.max(flags, missing, mask=one)
        record.store(tla.max(record.load(), flags, mask=one), mask=one)
        tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)
        sum_out = _vector_view(total, 0, 1)
        for h in tla.range(rows):
            center = _vector_view(running, h, 1).load(params=brc)
            change_basis = _vector_view(gain_buf, h, 1).load(params=brc)
            pa = tla.exp(tla.sub(tla.mul(_matrix_tile(scores, h, 0, 1, VL).load(), scale), center), mask=valid_a)
            pb = tla.exp(tla.sub(tla.mul(_matrix_tile(scores, h, VL, 1, VL).load(), scale), center), mask=valid_b)
            sum_out = sum_out.store(tla.add(pa, pb).reduce(tla.ReductionOp.ADD, mask=full), params=store)
            qa = pa.to(tla.BFloat16, narrow, mask=full)
            qb = pb.to(tla.BFloat16, narrow, mask=full)
            wa = tla.mul(tla.add(pa, qa.to(tla.Float32, widen, mask=bf_all)), change_basis).to(
                tla.BFloat16, narrow, mask=full
            )
            wb = tla.mul(tla.add(pb, qb.to(tla.Float32, widen, mask=bf_all)), change_basis).to(
                tla.BFloat16, narrow, mask=full
            )
            nz, _ = tla.deinterleave(wa, wb)
            _matrix_tile(packed, h, 0, 1, KV_BLOCK).store(nz, params=block)
        tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)
        denom = tla.add(total.load(), tla.mul(old_denom, decay, mask=active), mask=active)
        if last:
            total.store(tla.mul(denom, factor, mask=active), mask=active)
        else:
            total.store(denom, mask=active)
        tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)


@tla.jit
def native_online_softmax(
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
    key_slot=None,
):
    with tla.vector():
        rows = Q_ROWS // 2
        _wait_both_aiv(sync.s_ready, tla.pipes.VECTOR)
        sync.m_p.lock(pipe=tla.pipes.VECTOR)
        _rebase_tile(bufs, weights, scale, guard, first, last, descriptor_mask)
        _set_both_aiv(sync.s_free, tla.pipes.VECTOR)
        sync.m_p.unlock(pipe=tla.pipes.VECTOR)
        sync.m_p.lock(pipe=tla.pipes.MTE3)
        target = bufs.l1_p
        if tla.const_expr(key_slot is not None):
            if last:
                _wait_both_aiv(sync.p_free, tla.pipes.MTE3)
            else:
                target = _k_slot_ptr(bufs, key_slot, _MODE2_QUERY_DIM) + 512 * KV_BLOCK
        else:
            _wait_both_aiv(sync.p_free, tla.pipes.MTE3)
        p_l1 = l1_p_tensor(target, tla.BFloat16, Q_ROWS)
        tla.copy(_matrix_view(p_l1, tla.arch.sub_block_idx(), 0, rows, KV_BLOCK), _ub_p(bufs, rows))
        sync.m_p.unlock(pipe=tla.pipes.MTE3)
        _set_both_aiv(sync.p_ready, tla.pipes.MTE3)
