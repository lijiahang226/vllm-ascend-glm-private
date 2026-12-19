# SPDX-License-Identifier: Apache-2.0
"""Pipelined CSA over the window and history descriptors resolved for prefill."""

import catlass.tla as tla

from ..qsfa.updated import qsfa_phys64 as base
from ..qsfa.updated.qsfa_online_pipeline import _online_tiles, _pipeline_buffers


@tla.kernel
def csa_prefill_kernel(
    q: tla.Tensor,
    window: tla.Tensor,
    history: tla.Tensor,
    indices: tla.Tensor,
    out: tla.Tensor,
    scale: tla.Float32,
    rows: tla.Int32,
    tiles: tla.Int32,
):
    sync, bufs, _, resolved, weights, q_l1, prob_free, _ = _pipeline_buffers(base.KV_BLOCK + base._MODE2_TOPK)
    width = tiles * base.KV_BLOCK
    for task in tla.range(tla.arch.block_idx(), rows, tla.arch.block_num()):
        prefix = base._mode2_query_prefix(bufs, base.KV_SLOTS - 1, False)
        base._mode2_fetch_query(sync, q_l1, prefix, q, task)
        base._mode2_install_query(sync, bufs, prefix)
        with tla.vector():
            # resolve_model already applied both page tables and the per-row masks.
            src = tla.recast_ptr(indices.ptr + task * width, dtype=tla.UInt32)
            tla.copy(base._vector_tensor(resolved, width, 1), base._vector_tensor(src, width, 1))
            base._signal_pipe(sync.phy_m2v)
            base._signal_pipe(sync.phy_vs)
        # GLM uses 656-byte KV records with four FP32 scales. Tile zero comes
        # from the window. All subsequent prefetches use the history bank.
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
            tiles,
            tla.Int32(base._MODE2_CACHE_L2_PACKED),
            prob_free,
            paired=False,
            has_sinks=False,
            want_lse=False,
            decoded=False,
            window=window,
        )
        # Release the query panel and drain descriptor reads before reuse.
        with tla.cube():
            tla.set_flag(sync.q_l0a_free)
        with tla.vector():
            base._signal_pipe(sync.bc_v2m)
