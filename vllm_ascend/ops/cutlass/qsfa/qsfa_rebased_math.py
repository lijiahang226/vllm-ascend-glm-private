# Adapted from aaaakai/QuantSparseFlashAttention@4de4acabfa10/operator/qsfa_rebased_math.py.
"""Single-pass tile probabilities expressed in the first running maximum's units."""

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
        negative = tla.full(float("-inf"), dtype=tla.Float32)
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
        abs_score = zero
        for r in tla.range(rows):
            a = tla.where(valid_a, tla.mul(_matrix_tile(scores, r, 0, 1, VL).load(), scale), negative)
            b = tla.where(valid_b, tla.mul(_matrix_tile(scores, r, VL, 1, VL).load(), scale), negative)
            magnitude_a = tla.where(valid_a, tla.abs(a), zero)
            magnitude_b = tla.where(valid_b, tla.abs(b), zero)
            abs_score = tla.max(abs_score, tla.max(magnitude_a, magnitude_b))
            max_out = max_out.store(tla.max(a, b).reduce(tla.ReductionOp.MAX, mask=full), params=store)
        tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)
        peak = tla.max(old_peak, running.load(), mask=active)
        start = peak if first else basis.load()
        if first:
            basis.store(start, mask=active)
        shift = tla.sub(peak, start, mask=active)
        factor = tla.exp(shift, mask=active)
        decay = tla.exp(tla.sub(old_peak, peak, mask=active), mask=active)
        running.store(peak, mask=active)
        gain_buf.store(factor, mask=active)
        # Preserve bounded weights. The existing per-core guard replays large range queries.
        outside = tla.cmp(
            abs_score.reduce(tla.ReductionOp.MAX, mask=full), tla.full(4.5, dtype=tla.Float32), mode="gt", mask=one
        )
        flags = tla.where(outside, tla.full(1, dtype=tla.Int32), tla.full(0, dtype=tla.Int32))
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
            wa = (
                tla.mul(qa.to(tla.Float32, widen, mask=bf_all), change_basis)
                .to(tla.Float16, narrow, mask=full)
                .bitcast(tla.BFloat16)
            )
            wb = (
                tla.mul(qb.to(tla.Float32, widen, mask=bf_all), change_basis)
                .to(tla.Float16, narrow, mask=full)
                .bitcast(tla.BFloat16)
            )
            nz, _ = tla.deinterleave(wa, wb)
            _matrix_tile(packed, h, 0, 1, KV_BLOCK).store(nz, params=block)
        tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)
        denom = tla.add(total.load(), tla.mul(old_denom, decay, mask=active), mask=active)
        if last:
            total.store(tla.mul(tla.mul(denom, factor, mask=active), 8192.0, mask=active), mask=active)
        else:
            total.store(denom, mask=active)
        tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)


@tla.jit
def _rebased_softmax(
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
        if last:
            _wait_both_aiv(sync.p_free, tla.pipes.MTE3)
        else:
            target = _k_slot_ptr(bufs, key_slot, _MODE2_QUERY_DIM) + 512 * 128
        p_l1 = l1_p_tensor(target, tla.BFloat16, Q_ROWS)
        tla.copy(_matrix_view(p_l1, tla.arch.sub_block_idx(), 0, rows, KV_BLOCK), _ub_p(bufs, rows))
        sync.m_p.unlock(pipe=tla.pipes.MTE3)
        _set_both_aiv(sync.p_ready, tla.pipes.MTE3)
