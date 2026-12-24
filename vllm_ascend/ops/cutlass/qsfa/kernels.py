"""One device pipeline for GLM QSFA and CSA. Inputs are already masked physical rows."""

import torch
from catlass import tla

from .._paged_kv import with_page_stride
from . import qsfa_phys64 as base
from .qsfa_launch import launch_args
from .qsfa_online_pipeline import _online_tiles, _pipeline_buffers
from .qsfa_page_translation import TRAILER

# Keep descriptors below 69 MiB and all query offsets inside a signed 32-bit launch.
CHUNK_ROWS = 8192
_cache = {}


@tla.kernel
def online_attention_kernel(
    q: tla.Tensor,
    ori: tla.Tensor,
    cmp: tla.Tensor,
    indices: tla.Tensor,
    sinks: tla.Tensor,
    out: tla.Tensor,
    lse: tla.Tensor,
    scale: tla.Float32,
    rows: tla.Int32,
    width: tla.Int32,
    ori_pitch: tla.Int64,
    cmp_pitch: tla.Int64,
    csa: tla.Constexpr[bool],
    has_sinks: tla.Constexpr[bool],
    want_lse: tla.Constexpr[bool],
):
    ori = with_page_stride(ori, ori_pitch)
    cmp = with_page_stride(cmp, cmp_pitch)
    sync, bufs, resolved, weights, q_l1, free = _pipeline_buffers()
    for task in tla.range(tla.arch.block_idx(), rows, tla.arch.block_num()):
        # Both Cube and Vector read the live trip count; holes inside a tile never move.
        tiles = indices[(task + 1) * width - TRAILER]
        active = tiles * base.KV_BLOCK
        prefix = base._mode2_query_prefix(bufs, base.KV_SLOTS - 1, False)
        base._mode2_fetch_query(sync, q_l1, prefix, q, task)
        base._mode2_install_query(sync, bufs, prefix)
        with tla.vector():
            src = tla.recast_ptr(indices.ptr + task * width, dtype=tla.UInt32)
            tla.copy(base._vector_tensor(resolved, active, 1), base._vector_tensor(src, active, 1))
            base._signal_pipe(sync.phy_m2v)
            base._signal_pipe(sync.phy_vs)
        _online_tiles(
            sync,
            bufs,
            q_l1,
            cmp if tla.const_expr(csa) else ori,
            resolved,
            weights,
            out,
            lse,
            sinks,
            scale,
            task,
            tiles,
            free,
            has_sinks,
            want_lse,
            ori,
            csa,
        )
        with tla.cube():
            tla.set_flag(sync.q_l0a_free)
        with tla.vector():
            base._signal_pipe(sync.bc_v2m)


def attend(q, ori, desc, out, stats, scale, *, history=None, sinks=None):
    """Write directly into the public outputs. Scalar pitches stay dynamic across launches."""
    device = q.device
    cmp = history if history is not None else base._dummy(device, torch.uint8)
    sink = sinks if sinks is not None else base._dummy(device, torch.float32)
    lse = stats if stats is not None else base._dummy(device, torch.float32)
    tensors = (q, ori, cmp, desc, sink, out, lse)
    options = (history is not None, sinks is not None, stats is not None)
    scalars = (
        tla.Float32(scale),
        tla.Int32(len(q)),
        tla.Int32(desc.shape[1]),
        tla.Int64(ori.stride(0)),
        tla.Int64(cmp.stride(0)),
    )
    launch, args = launch_args(_cache, options, online_attention_kernel, tensors, scalars, options, base.NPU_ARCH)
    launch(*args, block_num=min(len(q), base._cube_cores(device)))
