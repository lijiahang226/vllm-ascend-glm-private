# Adapted from aaaakai/QuantSparseFlashAttention@4de4acabfa10/operator/long_decoded_stage.py.
# Preserve the upstream CATLASS DSL control flow and temporary bindings.
# ruff: noqa: FURB136
"""16-row BF16 staging for the long-query QSFA resident-PV pass. Replay stays on FP8."""

from catlass import tla

from .qsfa_tile_ops import (
    KV_BLOCK,
    _k_slot_ptr,
    _matrix_tensor,
    _matrix_tile,
    _set_both_aiv,
    _single_query_insert_nz,
    _vector_tensor,
    _wait_both_aiv,
    static_range,
)


@tla.jit
def _read_decoded(raw, source, descriptors, lock):
    lock.lock(pipe=tla.pipes.MTE2)
    ids = _vector_tensor(tla.recast_ptr(descriptors, dtype=tla.Int32), 16, 1)
    gm = tla.recast_ptr(source, dtype=tla.BFloat16)
    ub = tla.recast_ptr(raw, dtype=tla.BFloat16)
    layout = tla.arch.RowMajor
    for group in tla.range(4):
        for pair in static_range(2):
            row = group * 4 + pair * 2
            a = ids[row]
            b = ids[row + 1]
            low = a if a < b else b
            high = b if a < b else a
            dest = ub + row * 576
            # Both operands move together. Each pair of live tokens can change order.
            if low >= 0 and high > low and high - low <= 1864135:
                src = gm + low.to(tla.Int64) * tla.Int64(576)
                tla.copy(
                    _matrix_tensor(dest, 2, 576, 576, 1, layout),
                    _matrix_tensor(src, 2, 576, (high - low).to(tla.Int64) * tla.Int64(576), 1, layout),
                )
            else:
                # Keep the FP8 gather order even if a BF16 stride needs two DMAs.
                if low >= 0 and high > low and high - low <= 3273603:
                    a = low
                    b = high
                if a >= 0:
                    tla.copy(
                        _matrix_tensor(dest, 1, 576, 576, 1, layout),
                        _matrix_tensor(gm + a.to(tla.Int64) * tla.Int64(576), 1, 576, 576, 1, layout),
                    )
                if b >= 0:
                    tla.copy(
                        _matrix_tensor(dest + 576, 1, 576, 576, 1, layout),
                        _matrix_tensor(gm + b.to(tla.Int64) * tla.Int64(576), 1, 576, 576, 1, layout),
                    )
    lock.unlock(pipe=tla.pipes.MTE2)


@tla.jit
def _decoded_nz(raw, packed, desc):
    layout = tla.arch.RowMajor
    values = _matrix_tensor(tla.recast_ptr(raw, dtype=tla.BFloat16), 16, 576, 576, 1, layout)
    mask_words = _matrix_tensor(tla.recast_ptr(desc, dtype=tla.UInt16), 16, 2, 2, 1, layout)
    out = _matrix_tensor(tla.recast_ptr(packed, dtype=tla.BFloat16), 16, 576 * 17, 16, 1, layout)
    with tla.vec.func(mode="simd"):
        brc = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B16)
        store = tla.params.BlockStoreParams(block_stride=17)
        invalid = tla.full(-1, dtype=tla.Int16).bitcast(tla.UInt16)
        zero = tla.full(0, dtype=tla.BFloat16)
        mask, _ = tla.update_mask(64, dtype=tla.BFloat16)
        for row in tla.range(16):
            live = tla.cmp(_matrix_tile(mask_words, row, 1, 1, 1).load(params=brc), invalid, mode="ne")
            for group in static_range(4):
                v = _matrix_tile(values, row, group * 128, 1, 128).load()
                _matrix_tile(out, row, group * 128 * 17, 1, 128).store(tla.where(live, v, zero), params=store)
            r = _matrix_tile(values, row, 512, 1, 64).load()
            _matrix_tile(out, row, 512 * 17, 1, 64).store(tla.where(live, r, zero), params=store, mask=mask)


@tla.jit
def _front(kv, desc, left, right, lock_l, lock_r):
    first = desc + tla.arch.sub_block_idx() * 64
    _read_decoded(left, kv.ptr, first, lock_l)
    _read_decoded(right, kv.ptr, first + 16, lock_r)


@tla.jit
def _decoded_prefetch(sync, kv, desc, banks, bank, locks, ahead: tla.Constexpr[bool]):
    if tla.const_expr(ahead):
        with tla.vector():
            if bank == 0:
                _front(kv, desc, banks[0], banks[1], sync.m_dq_rec0, locks[0])
            else:
                _front(kv, desc, banks[2], banks[3], sync.m_dq_rec1, locks[1])


@tla.jit
def _consume(sync, bufs, kv, desc, left, right, lock_l, lock_r, slot, ahead: tla.Constexpr[bool]):
    start = tla.arch.sub_block_idx() * 64
    target = tla.recast_ptr(_k_slot_ptr(bufs, slot, 576), dtype=tla.UInt16)
    if tla.const_expr(not ahead):
        _front(kv, desc, left, right, lock_l, lock_r)
    for chunk in static_range(4):
        raw = left if chunk % 2 == 0 else right
        lock = lock_l if chunk % 2 == 0 else lock_r
        packed_lock = sync.m_dq_out0 if chunk % 2 == 0 else sync.m_o16
        packed = tla.recast_ptr(bufs.ub_kv1 if chunk % 2 == 0 else bufs.ub_o16, dtype=tla.UInt16)
        row = start + 16 * chunk
        lock.lock(pipe=tla.pipes.VECTOR)
        packed_lock.lock(pipe=tla.pipes.VECTOR)
        _decoded_nz(raw, packed, desc + row)
        lock.unlock(pipe=tla.pipes.VECTOR)
        packed_lock.unlock(pipe=tla.pipes.VECTOR)
        packed_lock.lock(pipe=tla.pipes.MTE3)
        if chunk == 0:
            _wait_both_aiv(sync.kv_l1_free, tla.pipes.MTE3)
        _single_query_insert_nz(target + row * 16, packed, 16, KV_BLOCK, 17, 576)
        packed_lock.unlock(pipe=tla.pipes.MTE3)
        if chunk < 2:
            _read_decoded(raw, kv.ptr, desc + row + 32, lock)
    _set_both_aiv(sync.kv_stage_ready, tla.pipes.MTE3)


@tla.jit
def _decoded_stage(sync, bufs, kv, desc, banks, bank, slot, locks, ahead: tla.Constexpr[bool]):
    with tla.vector():
        if bank == 0:
            _consume(sync, bufs, kv, desc, banks[0], banks[1], sync.m_dq_rec0, locks[0], slot, ahead)
        else:
            _consume(sync, bufs, kv, desc, banks[2], banks[3], sync.m_dq_rec1, locks[1], slot, ahead)
