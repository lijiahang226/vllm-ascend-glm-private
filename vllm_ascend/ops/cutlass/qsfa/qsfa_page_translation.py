# Adapted from aaaakai/QuantSparseFlashAttention@4de4acabfa10/operator/qsfa_page_translation.py.
"""Wide-page-table resolver. The short-attention kernel keeps its existing UB budget."""

from catlass import tla

from .qsfa_launch import launch_args
from .qsfa_phys64 import (
    NPU_ARCH,
    VL,
    _cube_cores,
    _signal_pipe,
    _vector_layout,
    _vector_tensor,
    _vector_view,
)

_cache = {}
TOPK = 2048
SEG = 8192
TRAILER = 8  # One 32-byte DMA unit. Word zero is the last live tile count.


@tla.jit
def _translate_tile(
    logical, mapped, table, offset, count, visible, pages, topk=None, slots=TOPK, prefix=0, report=True
):
    src = _vector_tensor(logical, slots, 1)
    dst = _vector_tensor(mapped, slots, 1)
    tab = _vector_tensor(table, count, 1)
    if tla.const_expr(report):
        tail = _vector_tensor(mapped + slots, TRAILER, 1)
    with tla.vec.func(mode="simd"):
        base = tla.full(offset, dtype=tla.Int32)
        span = tla.full(count, dtype=tla.Int32).bitcast(tla.UInt32)
        limit = tla.full(visible, dtype=tla.Int32).bitcast(tla.UInt32)
        npage = tla.full(pages, dtype=tla.Int32).bitcast(tla.UInt32)
        lowmask = tla.full(127, dtype=tla.Int32)
        invalid = tla.full(-1, dtype=tla.Int32)
        lanes = tla.arange(dtype=tla.Int32)
        last = tla.full(1, dtype=tla.Int32)
        for i in tla.range(slots // VL):
            token = _vector_view(src, i, VL).load()
            idx = tla.shift_right(token, 7) - base
            tiled = tla.cmp(idx.bitcast(tla.UInt32), span, mode="lt")
            live = tla.cmp(token.bitcast(tla.UInt32), limit, mode="lt", mask=tiled)
            if tla.const_expr(topk is not None):
                live = tla.cmp(lanes, topk, mode="lt", mask=live)
                lanes = lanes + VL
            pg = tla.gather(tab, idx, mask=live)
            valid = tla.cmp(pg.bitcast(tla.UInt32), npage, mode="lt", mask=live)
            if tla.const_expr(report):
                last = tla.where(valid, tla.full(i // 2 + 1 + prefix, dtype=tla.Int32), last)
            physical = tla.shift_left(pg, 7) + tla.bitwise_and(token, lowmask)
            row = tla.where(valid, physical, invalid)
            _vector_view(dst, i, VL).store(row)
        if tla.const_expr(report):
            # The window (if present) is tile 0. Keep at least one tile for empty-row/LSE handling.
            count_live = last.reduce(tla.ReductionOp.MAX, mask=tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Int32))
            tail.store(count_live, mask=tla.update_mask(1, dtype=tla.Int32)[0])
        tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)


@tla.kernel
def qsfa_translate_paged_topk(
    indices: tla.Tensor,
    block_table: tla.Tensor,
    cu: tla.Tensor,
    lengths: tla.Tensor,
    topk: tla.Tensor,
    output: tla.Tensor,
    rows: tla.Int32,
    batch: tla.Int32,
    q_span: tla.Int32,
    width: tla.Int32,
    pages: tla.Int32,
    first: tla.Int32,
    causal: tla.Constexpr[bool],
    has_topk: tla.Constexpr[bool],
):
    logical = tla.allocate(TOPK, tla.Int32, tla.AddressSpace.ub, 256)
    mapped = tla.allocate(TOPK + TRAILER, tla.Int32, tla.AddressSpace.ub, 256)
    table = tla.allocate(SEG, tla.Int32, tla.AddressSpace.ub, 256)
    m2v = tla.flag("pt_m2v", tla.pipes.MTE2, tla.pipes.VECTOR, id=1)
    v2m = tla.flag("pt_v2m", tla.pipes.VECTOR, tla.pipes.MTE2, id=1)
    v2s = tla.flag("pt_v2s", tla.pipes.VECTOR, tla.pipes.MTE3, id=1)
    s2v = tla.flag("pt_s2v", tla.pipes.MTE3, tla.pipes.VECTOR, id=1)
    with tla.vector():
        last_seq = tla.as_numeric(-1)
        for task in tla.range(tla.arch.block_idx(), rows, tla.arch.block_num()):
            query = first + task
            seq = tla.as_numeric(0)
            if q_span > 0:
                seq = query // q_span
            else:
                for b in tla.range(1, batch):
                    if query >= cu[b]:
                        seq = b
            visible = lengths[seq]
            if tla.const_expr(causal):
                end = (seq + 1) * q_span if q_span > 0 else cu[seq + 1]
                visible = visible - (end - query - 1)
            if visible < 0:
                visible = tla.as_numeric(0)
            layout = _vector_layout(TOPK, 1)
            if seq != last_seq:
                lay = _vector_layout(width, 1)
                tla.copy(tla.make_tensor(table, lay), tla.make_tensor(block_table.ptr + seq * width, lay))
                last_seq = seq
            tla.copy(tla.make_tensor(logical, layout), tla.make_tensor(indices.ptr + task * TOPK, layout))
            _signal_pipe(m2v)
            count = topk[query] if tla.const_expr(has_topk) else None
            _translate_tile(logical, mapped, table, 0, width, visible, pages, count)
            _signal_pipe(v2m)
            _signal_pipe(v2s)
            dst_layout = _vector_layout(TOPK + TRAILER, 1)
            tla.copy(
                tla.make_tensor(output.ptr + task * (TOPK + TRAILER), dst_layout), tla.make_tensor(mapped, dst_layout)
            )
            _signal_pipe(s2v)


def resolve(indices, table, cu, lengths, q_span, pages, causal, first=0, topk=None):
    rows = indices.shape[0]
    out = indices.new_empty((rows, TOPK + TRAILER))
    tensors = (indices, table, cu, lengths, topk if topk is not None else lengths, out)
    scalars = tuple(map(tla.Int32, (rows, table.shape[0], q_span, table.shape[1], pages, first)))
    key = str(indices.device), causal, topk is not None
    executor, args = launch_args(
        _cache, key, qsfa_translate_paged_topk, tensors, scalars, (causal, topk is not None), NPU_ARCH
    )
    executor(*args, block_num=min(rows, 2 * _cube_cores(indices.device)))
    return out
