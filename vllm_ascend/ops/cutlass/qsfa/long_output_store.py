# Adapted from aaaakai/QuantSparseFlashAttention@4de4acabfa10/operator/long_output_store.py.
from catlass import tla

from .qsfa_tile_ops import (
    HEAD_DIM,
    Q_ROWS,
    VL,
    _dm,
    _matrix_layout,
    _max,
    _mode2_finish_values,
    _set_both_aiv,
    _signal_pipe,
    _stats,
    _sum,
    _vector_layout,
    _wait_both_aiv,
    static_range,
)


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
):
    rows = Q_ROWS // 2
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
        )
        if part == 1:
            lock.unlock(pipe=tla.pipes.VECTOR)
        _set_both_aiv(free_flag, tla.pipes.VECTOR)
        row = task * Q_ROWS + tla.arch.sub_block_idx() * rows
        width = HEAD_DIM // 2
        layout = _matrix_layout(rows, width, HEAD_DIM, 1)
        gm = tla.make_tensor(out.ptr + row.to(tla.Int64) * tla.Int64(HEAD_DIM) + part * width, layout)
        ub = tla.make_tensor(bufs.ub_o16 + part * width, layout)
        if part == 0:
            _signal_pipe(sync.lse_v_mte3)
            tla.copy(gm, ub, cache_policy=tla.params.CachePolicy.DISABLE)
        else:
            lock.lock(pipe=tla.pipes.MTE3)
            tla.copy(gm, ub, cache_policy=tla.params.CachePolicy.DISABLE)
            if emit_lse:
                ld = _vector_layout(rows, 1)
                tla.copy(tla.make_tensor(lse.ptr + row, ld), _stats(bufs.ub_pv_stats + VL, rows))
            lock.unlock(pipe=tla.pipes.MTE3)


@tla.jit
def _mode2_consume_output_halves(sync, bufs, out, lse, task, right_ready, right_free, want_lse: tla.Constexpr[bool]):
    for part in static_range(2):
        ready = sync.o_ready if part == 0 else right_ready
        free = sync.o_free if part == 0 else right_free
        _mode2_write_output_half(sync, bufs, out, lse, task, part, want_lse, free, ready)
