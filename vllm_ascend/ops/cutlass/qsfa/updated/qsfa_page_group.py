"""Batch four adjacent rows into each paged-index translation DMA."""

import catlass.tla as tla
import torch

from .qsfa_launch import launch_args
from .qsfa_page_translation import SEG, TOPK, _translate_tile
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
    causal: tla.Constexpr[bool],
):
    logical = tla.allocate(_GROUP * TOPK, tla.Int32, tla.AddressSpace.ub, 256)
    mapped = tla.allocate(_GROUP * TOPK, tla.Int32, tla.AddressSpace.ub, 256)
    table = tla.allocate(SEG, tla.Int32, tla.AddressSpace.ub, 256)
    m2v = tla.flag("pt_group_m2v", tla.pipes.MTE2, tla.pipes.VECTOR, id=1)
    v2m = tla.flag("pt_group_v2m", tla.pipes.VECTOR, tla.pipes.MTE2, id=1)
    v2s = tla.flag("pt_group_v2s", tla.pipes.VECTOR, tla.pipes.MTE3, id=1)
    s2v = tla.flag("pt_group_s2v", tla.pipes.MTE3, tla.pipes.VECTOR, id=1)
    with tla.vector():
        last_seq = tla.as_numeric(-1)
        for group in tla.range(tla.arch.block_idx(), rows // _GROUP, tla.arch.block_num()):
            task = group * _GROUP
            seq = task // q_span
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
                visible = length - (end - task - j - 1) if causal else length
                visible = visible if visible > 0 else tla.as_numeric(0)
                _translate_tile(logical + j * TOPK, mapped + j * TOPK, table, 0, width, visible, pages)
            _signal_pipe(v2m)
            _signal_pipe(v2s)
            tla.copy(tla.make_tensor(output.ptr + task * TOPK, layout), tla.make_tensor(mapped, layout))
            _signal_pipe(s2v)


def uses_grouped_translation(rows, q_span):
    return q_span > 0 and q_span % _GROUP == 0 and rows >= 256


def resolve(indices, table, cu, lengths, q_span, pages, causal, *, compile_only=False):
    rows = indices.shape[0]
    if not uses_grouped_translation(rows, q_span):
        return resolve_single(indices, table, cu, lengths, q_span, pages, causal, compile_only=compile_only)
    out = torch.empty_like(indices)
    scalars = tuple(map(tla.Int32, (rows, q_span, table.shape[1], pages)))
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
    if not compile_only:
        executor(*args, block_num=min(rows // _GROUP, int(vector_cores)))
    return out
