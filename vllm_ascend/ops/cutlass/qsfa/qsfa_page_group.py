# Adapted from aaaakai/QuantSparseFlashAttention@4de4acabfa10/operator/qsfa_page_group.py.
"""Batch four adjacent rows into each paged-index translation DMA."""

import torch
from catlass import tla

from .qsfa_launch import launch_args
from .qsfa_page_translation import SEG, TOPK, TRAILER, _translate_tile
from .qsfa_page_translation import resolve as resolve_single
from .qsfa_phys64 import NPU_ARCH, _cube_cores, _signal_pipe, _vector_layout, static_range

_GROUP = 4
_cache = {}


@tla.kernel
def qsfa_translate_groups(
    indices: tla.Tensor,
    block_table: tla.Tensor,
    cu: tla.Tensor,
    lengths: tla.Tensor,
    output: tla.Tensor,
    rows: tla.Int32,
    q_span: tla.Int32,
    width: tla.Int32,
    pages: tla.Int32,
    first: tla.Int32,
    causal: tla.Constexpr[bool],
):
    logical = tla.allocate(_GROUP * TOPK, tla.Int32, tla.AddressSpace.ub, 256)
    mapped = tla.allocate(_GROUP * (TOPK + TRAILER), tla.Int32, tla.AddressSpace.ub, 256)
    table = tla.allocate(SEG, tla.Int32, tla.AddressSpace.ub, 256)
    m2v = tla.flag("pt_group_m2v", tla.pipes.MTE2, tla.pipes.VECTOR, id=1)
    v2m = tla.flag("pt_group_v2m", tla.pipes.VECTOR, tla.pipes.MTE2, id=1)
    v2s = tla.flag("pt_group_v2s", tla.pipes.VECTOR, tla.pipes.MTE3, id=1)
    s2v = tla.flag("pt_group_s2v", tla.pipes.MTE3, tla.pipes.VECTOR, id=1)
    with tla.vector():
        last_seq = tla.as_numeric(-1)
        for group in tla.range(tla.arch.block_idx(), rows // _GROUP, tla.arch.block_num()):
            task = group * _GROUP
            seq = (first + task) // q_span
            end = (seq + 1) * q_span
            length = lengths[seq]
            if seq != last_seq:
                table_layout = _vector_layout(width, 1)
                tla.copy(
                    tla.make_tensor(table, table_layout), tla.make_tensor(block_table.ptr + seq * width, table_layout)
                )
                last_seq = seq
            layout = _vector_layout(_GROUP * TOPK, 1)
            tla.copy(tla.make_tensor(logical, layout), tla.make_tensor(indices.ptr + task * TOPK, layout))
            _signal_pipe(m2v)
            for j in static_range(_GROUP):
                visible = length - (end - first - task - j - 1) if causal else length
                visible = visible if visible > 0 else tla.as_numeric(0)
                _translate_tile(logical + j * TOPK, mapped + j * (TOPK + TRAILER), table, 0, width, visible, pages)
            _signal_pipe(v2m)
            _signal_pipe(v2s)
            dst_layout = _vector_layout(_GROUP * (TOPK + TRAILER), 1)
            tla.copy(
                tla.make_tensor(output.ptr + task * (TOPK + TRAILER), dst_layout), tla.make_tensor(mapped, dst_layout)
            )
            _signal_pipe(s2v)


def resolve(indices, table, cu, lengths, q_span, pages, causal, first=0, topk=None):
    rows = indices.shape[0]
    if topk is not None or q_span <= 0 or q_span % _GROUP or rows < 256:
        return resolve_single(indices, table, cu, lengths, q_span, pages, causal, first, topk)
    out = indices.new_empty((rows, TOPK + TRAILER))
    scalars = tuple(map(tla.Int32, (rows, q_span, table.shape[1], pages, first)))
    executor, args = launch_args(
        _cache,
        (str(indices.device), causal),
        qsfa_translate_groups,
        (indices, table, cu, lengths, out),
        scalars,
        (causal,),
        NPU_ARCH,
    )
    props = torch.npu.get_device_properties(indices.device)
    vector_cores = getattr(props, "vector_core_num", 2 * _cube_cores(indices.device))
    executor(*args, block_num=min(rows // _GROUP, int(vector_cores)))
    return out
