# ruff: noqa
# Distributed under the CANN Open Software License Agreement Version 2.0.
# See LICENSE in this directory.
"""Wide-page-table resolver. The short-attention kernel keeps its existing UB budget."""
import catlass.tla as tla
from .qsfa_launch import launch_args
import torch
from .mixed_quant_sparse_flash_mla_prefill import (
    _signal_pipe, _vector_layout, _vector_tensor, _vector_view, _cube_cores, NPU_ARCH, VL,
)

_cache = {}
TOPK = 2048
SEG = 8192


@tla.jit
def _translate_tile(logical, mapped, table, offset, count, visible, pages):
    src = _vector_tensor(logical, TOPK, 1)
    dst = _vector_tensor(mapped, TOPK, 1)
    tab = _vector_tensor(table, count, 1)
    with tla.vec.func(mode="simd"):
        base = tla.full(offset, dtype=tla.Int32)
        span = tla.full(count, dtype=tla.Int32).bitcast(tla.UInt32)
        limit = tla.full(visible, dtype=tla.Int32).bitcast(tla.UInt32)
        npage = tla.full(pages, dtype=tla.Int32).bitcast(tla.UInt32)
        lowmask = tla.full(127, dtype=tla.Int32)
        invalid = tla.full(-1, dtype=tla.Int32)
        for i in tla.range(TOPK // VL):
            token = _vector_view(src, i, VL).load()
            idx = tla.shift_right(token, 7) - base
            tiled = tla.cmp(idx.bitcast(tla.UInt32), span, mode="lt")
            live = tla.cmp(token.bitcast(tla.UInt32), limit, mode="lt", mask=tiled)
            pg = tla.gather(tab, idx, mask=live)
            valid = tla.cmp(pg.bitcast(tla.UInt32), npage, mode="lt", mask=live)
            physical = tla.shift_left(pg, 7) + tla.bitwise_and(token, lowmask)
            row = tla.where(valid, physical, invalid)
            _vector_view(dst, i, VL).store(row)
        tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)


@tla.kernel
def qsfa_translate_paged_topk(indices: tla.Tensor, block_table: tla.Tensor, cu: tla.Tensor,
                              lengths: tla.Tensor, output: tla.Tensor, rows: tla.Int32,
                              batch: tla.Int32, q_span: tla.Int32, width: tla.Int32,
                              pages: tla.Int32, causal: tla.Constexpr[bool]):
    logical = tla.allocate(TOPK, tla.Int32, tla.AddressSpace.ub, 256)
    mapped = tla.allocate(TOPK, tla.Int32, tla.AddressSpace.ub, 256)
    table = tla.allocate(SEG, tla.Int32, tla.AddressSpace.ub, 256)
    m2v = tla.flag("pt_m2v", tla.pipes.MTE2, tla.pipes.VECTOR, id=1)
    v2m = tla.flag("pt_v2m", tla.pipes.VECTOR, tla.pipes.MTE2, id=1)
    v2s = tla.flag("pt_v2s", tla.pipes.VECTOR, tla.pipes.MTE3, id=1)
    s2v = tla.flag("pt_s2v", tla.pipes.MTE3, tla.pipes.VECTOR, id=1)
    with tla.vector():
        last_seq = tla.as_numeric(-1)
        for task in tla.range(tla.arch.block_idx(), rows, tla.arch.block_num()):
            seq = tla.as_numeric(0)
            if q_span > 0:
                seq = task // q_span
            else:
                for b in tla.range(1, batch):
                    if task >= cu[b]:
                        seq = b
            visible = lengths[seq]
            if tla.const_expr(causal):
                visible = visible - (cu[seq + 1] - task - 1)
            if visible < 0:
                visible = tla.as_numeric(0)
            layout = _vector_layout(TOPK, 1)
            if seq != last_seq:
                lay = _vector_layout(width, 1)
                tla.copy(tla.make_tensor(table, lay), tla.make_tensor(block_table.ptr + seq * width, lay))
                last_seq = seq
            tla.copy(tla.make_tensor(logical, layout), tla.make_tensor(indices.ptr + task * TOPK, layout))
            _signal_pipe(m2v)
            _translate_tile(logical, mapped, table, 0, width, visible, pages)
            _signal_pipe(v2m)
            _signal_pipe(v2s)
            tla.copy(tla.make_tensor(output.ptr + task * TOPK, layout), tla.make_tensor(mapped, layout))
            _signal_pipe(s2v)


def resolve(indices, table, cu, lengths, q_span, pages, causal):
    rows = indices.shape[0]
    out = torch.empty_like(indices)
    tensors = (indices, table, cu, lengths, out)
    scalars = tuple(map(tla.Int32, (rows, table.shape[0], q_span, table.shape[1], pages)))
    key = str(indices.device), causal
    executor, args = launch_args(_cache, key, qsfa_translate_paged_topk, tensors,
                                 scalars, (causal,), NPU_ARCH)
    executor(*args, block_num=min(rows, _cube_cores(indices.device)))
    return out
