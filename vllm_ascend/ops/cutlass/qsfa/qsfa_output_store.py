# ruff: noqa
# Distributed under the CANN Open Software License Agreement Version 2.0.
# See LICENSE in this directory.
import catlass.tla as tla
from .qsfa_tile_ops import (
    Q_ROWS,
    HEAD_DIM,
    VL,
    _wait_both_aiv,
    _mode2_finish_values,
    _dm,
    _sum,
    _max,
    _set_both_aiv,
    _matrix_layout,
    _signal_pipe,
    _vector_layout,
    _stats,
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
        gm = tla.make_tensor(out.ptr + row * HEAD_DIM + part * width, layout)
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
