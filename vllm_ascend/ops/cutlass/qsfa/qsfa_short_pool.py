# Adapted from aaaakai/QuantSparseFlashAttention@4de4acabfa10/operator/qsfa_short_pool.py.
"""Prepare a small paged KV pool and its query descriptors in one Vector launch."""

import torch
from catlass import tla

from .predecode import _ROWS, _expand
from .qsfa_launch import launch_args
from .qsfa_page_translation import TOPK, _translate_tile
from .qsfa_phys64 import NPU_ARCH, _cube_cores, _signal_pipe, _vector_layout, static_range
from .qsfa_tile_ops import _matrix_tensor

_CACHE = {}


@tla.kernel
def qsfa_prepare_short_pool(
    kv: tla.Tensor,
    pool: tla.Tensor,
    indices: tla.Tensor,
    block_table: tla.Tensor,
    lengths: tla.Tensor,
    output: tla.Tensor,
    rows: tla.Int32,
    span: tla.Int32,
    width: tla.Int32,
    pages: tla.Int32,
    group: tla.Constexpr[int],
):
    with tla.vector():
        raw = tla.allocate(2 * _ROWS * 672, tla.UInt8, tla.AddressSpace.ub, 256)
        decoded = tla.allocate(_ROWS * 576, tla.BFloat16, tla.AddressSpace.ub, 256)
        loaded = tla.flag("short_kv_read", tla.pipes.MTE2, tla.pipes.VECTOR, id=0)
        consumed = tla.flag("short_raw_free", tla.pipes.VECTOR, tla.pipes.MTE2, id=0)
        expanded = tla.flag("short_kv_expanded", tla.pipes.VECTOR, tla.pipes.MTE3, id=0)
        stored = tla.flag("short_pool_stored", tla.pipes.MTE3, tla.pipes.VECTOR, id=0)
        layout = tla.arch.RowMajor
        for chunk in tla.range(tla.arch.block_idx(), pages * 2, tla.arch.block_num()):
            src = tla.recast_ptr(kv.ptr, dtype=tla.UInt32) + chunk * (_ROWS * 164)
            dst = tla.recast_ptr(raw, dtype=tla.UInt32)
            tla.copy(_matrix_tensor(dst, _ROWS, 164, 168, 1, layout), _matrix_tensor(src, _ROWS, 164, 164, 1, layout))
            _signal_pipe(loaded)
            _expand(raw, decoded)
            _signal_pipe(consumed)
            _signal_pipe(expanded)
            address = pool.ptr + chunk * (_ROWS * 576)
            tla.copy(
                _matrix_tensor(address, _ROWS, 576, 576, 1, layout), _matrix_tensor(decoded, _ROWS, 576, 576, 1, layout)
            )
            _signal_pipe(stored)
        # KV DMA has drained. Reuse its UB workspace for logical-to-physical translation.
        logical = tla.recast_ptr(raw, dtype=tla.Int32)
        mapped = logical + group * TOPK
        table = mapped + group * TOPK
        m2v = tla.flag("short_read", tla.pipes.MTE2, tla.pipes.VECTOR, id=3)
        v2m = tla.flag("short_reuse", tla.pipes.VECTOR, tla.pipes.MTE2, id=3)
        v2s = tla.flag("short_ready", tla.pipes.VECTOR, tla.pipes.MTE3, id=3)
        s2v = tla.flag("short_stored", tla.pipes.MTE3, tla.pipes.VECTOR, id=3)
        last_seq = tla.as_numeric(-1)
        data_layout = _vector_layout(group * TOPK, 1)
        for block in tla.range(tla.arch.block_idx(), rows // group, tla.arch.block_num()):
            first = block * group
            seq = first // span
            length = lengths[seq]
            if last_seq != seq:
                tab_layout = _vector_layout(width, 1)
                tla.copy(tla.make_tensor(table, tab_layout), tla.make_tensor(block_table.ptr + seq * width, tab_layout))
                last_seq = seq
            tla.copy(tla.make_tensor(logical, data_layout), tla.make_tensor(indices.ptr + first * TOPK, data_layout))
            _signal_pipe(m2v)
            for j in static_range(group):
                visible = length - ((seq + 1) * span - first - j - 1)
                _translate_tile(
                    logical + j * TOPK,
                    mapped + j * TOPK,
                    table,
                    0,
                    width,
                    visible if visible > 0 else tla.as_numeric(0),
                    pages,
                )
            _signal_pipe(v2m)
            _signal_pipe(v2s)
            tla.copy(tla.make_tensor(output.ptr + first * TOPK, data_layout), tla.make_tensor(mapped, data_layout))
            _signal_pipe(s2v)


def prepare(indices, table, lengths, span, kv):
    rows, pages = indices.shape[0], kv.shape[0]
    group = 4 if span % 4 == 0 and rows >= 256 else 1
    resolved = torch.empty_like(indices)
    pool = torch.empty((pages, 128, 1, 576), dtype=torch.bfloat16, device=kv.device)
    tensors = (kv.view(torch.uint8), pool, indices, table, lengths, resolved)
    scalars = tuple(map(tla.Int32, (rows, span, table.shape[1], pages)))
    executor, args = launch_args(
        _CACHE, (str(kv.device), group), qsfa_prepare_short_pool, tensors, scalars, (group,), NPU_ARCH
    )
    props = torch.npu.get_device_properties(kv.device)
    cores = int(getattr(props, "vector_core_num", 2 * _cube_cores(kv.device)))
    executor(*args, block_num=min(cores, max(rows // group, pages * 2)))
    return resolved, pool
