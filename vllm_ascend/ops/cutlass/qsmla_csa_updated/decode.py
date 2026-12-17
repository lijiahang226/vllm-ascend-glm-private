# SPDX-License-Identifier: Apache-2.0
"""Single-wave GLM decode over physical window and history rows."""

import catlass.tla as tla

from ..qsfa.updated import qsfa_phys64 as base
from ..qsfa.updated.qsfa_online_pipeline import _online_tiles, _pipeline_buffers

_WINDOW = base.KV_BLOCK
_HISTORY = base._MODE2_TOPK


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
def _copy_rows(dst, indices, task, count: tla.Constexpr[int]):
    src = tla.recast_ptr(indices.ptr + task * count, dtype=tla.UInt32)
    tla.copy(base._vector_tensor(dst, count, 1), base._vector_tensor(src, count, 1))


@tla.jit
def _zero_output(sync, bufs, out, task):
    with tla.vector():
        size = base.Q_ROWS // 2 * base.HEAD_DIM
        offset = (task * 2 + tla.arch.sub_block_idx()) * size
        zero_tile = base._vector_tensor(bufs.ub_o16, size, 1)
        with tla.vec.func(mode="simd"):
            zero = tla.full(0, dtype=tla.BFloat16)
            for i in tla.range(size // 128):
                base._vector_view(zero_tile, i, 128).store(zero)
        base._signal_pipe(sync.init_v_mte3)
        tla.copy(base._vector_tensor(out.ptr + offset, size, 1), zero_tile)


@tla.kernel
def csa_decode_kernel(
    latent: tla.Tensor,
    rope: tla.Tensor,
    window: tla.Tensor,
    history: tla.Tensor,
    window_rows: tla.Tensor,
    slots: tla.Tensor,
    live: tla.Tensor,
    out: tla.Tensor,
    scale: tla.Float32,
):
    sync, bufs, _, resolved, weights, q_l1, prob_free, _ = _pipeline_buffers(_WINDOW + _HISTORY)
    task = tla.arch.block_idx()
    if live[task].to(tla.Int32) == 0:
        # Padding may contain nonfinite Q or stale physical indices.
        _zero_output(sync, bufs, out, task)
    else:
        _load_query(sync, bufs, q_l1, latent, rope, task)
        with tla.vector():
            _copy_rows(resolved, window_rows, task, _WINDOW)
            _copy_rows(resolved + _WINDOW, slots, task, _HISTORY)
            base._signal_pipe(sync.phy_m2v)
            base._signal_pipe(sync.phy_vs)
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
            tla.Int32(1 + _HISTORY // _WINDOW),
            tla.Int32(0),
            prob_free,
            paired=False,
            has_sinks=False,
            want_lse=False,
            decoded=False,
            window=window,
        )
