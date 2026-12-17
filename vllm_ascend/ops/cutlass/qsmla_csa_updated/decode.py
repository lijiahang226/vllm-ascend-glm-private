# SPDX-License-Identifier: Apache-2.0
"""Pipelined GLM decode over physical window and history rows."""

import catlass.tla as tla

from ..qsfa.updated import qsfa_phys64 as base
from ..qsfa.updated.qsfa_online_pipeline import _online_tiles, _pipeline_buffers

_WINDOW = base.KV_BLOCK
_HISTORY = base._MODE2_TOPK
# _store_decode_guard transfers one 32-byte block from each Vector core.
_REPORT_STRIDE = 8


@tla.jit
def _load_query(sync, bufs, q_l1, latent, rope, task):
    # Install the first panel in L0A before recycling the last KV slot.
    prefix = base._mode2_query_prefix(bufs, base.KV_SLOTS - 1, False)
    with tla.cube():
        heads = base.Q_ROWS
        width = base.HEAD_DIM
        dim = base.ROPE_DIM
        depth = base.D_CHUNK
        nope = base._matrix_tensor(latent.ptr + task * heads * width, heads, width, width, 1, tla.arch.RowMajor)
        pos = base._matrix_tensor(rope.ptr + task * heads * dim, heads, dim, dim, 1, tla.arch.RowMajor)
        tla.wait_flag(sync.q_l0a_free)
        tla.copy(prefix, base._matrix_tile(nope, 0, 0, heads, depth))
        tla.copy(
            base._matrix_tile(q_l1, 0, 0, heads, width - depth),
            base._matrix_tile(nope, 0, depth, heads, width - depth),
        )
        tla.copy(base._matrix_tile(q_l1, 0, width - depth, heads, dim), pos)
        tla.set_flag(sync.q_l1_ready)
    base._mode2_install_query(sync, bufs, prefix)


@tla.jit
def _copy_rows(dst, indices, task, count):
    src = tla.recast_ptr(indices.ptr + task * count, dtype=tla.UInt32)
    tla.copy(base._vector_tensor(dst, count, 1), base._vector_tensor(src, count, 1))


@tla.jit
def _history_tiles(slots, task, width, indices, scratch, reports):
    tiles = width // _WINDOW
    # A live final slot proves the whole stride is needed. Otherwise scan
    # both halves of every tile. Counting valid slots would lose sparse tails.
    if slots[task * width + width - 1] < 0:
        written = tla.cross_flag("csa_extent_written", mode=4)
        visible = tla.cross_flag("csa_extent_visible", mode=4)
        shared = reports.ptr + task * (2 * _REPORT_STRIDE)
        with tla.vector():
            sub = tla.arch.sub_block_idx()
            source = base._vector_tensor(indices, width, 1)
            result = base._vector_tensor(scratch, base.VL, 1)
            with tla.vec.func(mode="simd"):
                zero = tla.full(0, dtype=tla.Int32)
                last = zero
                for tile in tla.range(tiles):
                    ids = base._vector_view(source, tile * 2 + sub, base.VL).load().bitcast(tla.Int32)
                    last = tla.where(tla.cmp(ids, zero, mode="ge"), tla.full(tile + 1, dtype=tla.Int32), last)
                full = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Int32)
                extent = last.reduce(tla.ReductionOp.MAX, mask=full)
                result.store(tla.gather(extent, zero))
        # Publish a common loop bound to Cube and both Vector cores.
        base._store_decode_guard(scratch, shared, written)
        base._wait_decode_guard(written, visible)
        report = base._vector_tensor(shared, 2 * _REPORT_STRIDE, 1)
        left = report[0]
        right = report[_REPORT_STRIDE]
        tiles = left if left > right else right
    return tiles


@tla.jit
def _zero_output(sync, bufs, out, task):
    with tla.vector():
        size = base.Q_ROWS // 2 * base.HEAD_DIM
        offset = (task * 2 + tla.arch.sub_block_idx()) * size
        zero_tile = base._vector_tensor(bufs.ub_o16, size, 1)
        sync.m_o16.lock(pipe=tla.pipes.VECTOR)
        with tla.vec.func(mode="simd"):
            zero = tla.full(0, dtype=tla.BFloat16)
            for i in tla.range(size // 128):
                base._vector_view(zero_tile, i, 128).store(zero)
        sync.m_o16.unlock(pipe=tla.pipes.VECTOR)
        sync.m_o16.lock(pipe=tla.pipes.MTE3)
        tla.copy(base._vector_tensor(out.ptr + offset, size, 1), zero_tile)
        sync.m_o16.unlock(pipe=tla.pipes.MTE3)


@tla.kernel
def csa_decode_kernel(
    latent: tla.Tensor,
    rope: tla.Tensor,
    window: tla.Tensor,
    history: tla.Tensor,
    window_rows: tla.Tensor,
    slots: tla.Tensor,
    live: tla.Tensor,
    reports: tla.Tensor,
    out: tla.Tensor,
    scale: tla.Float32,
    rows: tla.Int32,
    width: tla.Int32,
):
    sync, bufs, scratch, resolved, weights, q_l1, prob_free, _ = _pipeline_buffers(_WINDOW + _HISTORY)
    for task in tla.range(tla.arch.block_idx(), rows, tla.arch.block_num()):
        if live[task].to(tla.Int32) == 0:
            # Padding may contain nonfinite Q or stale physical indices.
            _zero_output(sync, bufs, out, task)
        else:
            _load_query(sync, bufs, q_l1, latent, rope, task)
            with tla.vector():
                _copy_rows(resolved, window_rows, task, _WINDOW)
                _copy_rows(resolved + _WINDOW, slots, task, width)
                base._signal_pipe(sync.phy_m2v)
                base._signal_pipe(sync.phy_vs)
            tiles = _history_tiles(slots, task, width, resolved + _WINDOW, scratch, reports)
            # One online normalization across both banks. Mode zero reads the
            # original 656-byte GLM records with four FP32 scale factors.
            _online_tiles(
                sync,
                bufs,
                q_l1,
                history,
                resolved,
                weights,
                out,
                out,
                out,
                scale,
                task,
                1 + tiles,
                tla.Int32(0),
                prob_free,
                paired=False,
                has_sinks=False,
                want_lse=False,
                decoded=False,
                window=window,
            )
            # Release the query panel and finish descriptor reads before
            # this core reuses the same L1 and UB storage for its next row.
            with tla.cube():
                tla.set_flag(sync.q_l0a_free)
            with tla.vector():
                base._signal_pipe(sync.bc_v2m)
