# ruff: noqa
# Distributed under the CANN Open Software License Agreement Version 2.0.
# See LICENSE in this directory.
"""Translate a query in the attention kernel using a 1024-column UB window."""
import catlass.tla as tla
from .qsfa_addr64 import VL, _signal_pipe, _vector_layout, _vector_tensor, _vector_view
from .qsfa_phys64 import _mode2_resolve_records as _physical_descriptors


@tla.jit
def _accumulate(logical, translated, table, slots, offset, size, visible, pages,
                first: tla.Constexpr[bool]):
    src = _vector_tensor(logical, slots, 1)
    dst = _vector_tensor(translated, slots, 1)
    tab = _vector_tensor(table, size, 1)
    with tla.vec.func(mode='simd'):
        base = tla.full(offset, dtype=tla.Int32)
        span = tla.full(size, dtype=tla.Int32).bitcast(tla.UInt32)
        limit = tla.full(visible, dtype=tla.Int32).bitcast(tla.UInt32)
        npage = tla.full(pages, dtype=tla.Int32).bitcast(tla.UInt32)
        low = tla.full(127, dtype=tla.Int32)
        invalid = tla.full(-1, dtype=tla.Int32)
        for i in tla.range(slots // VL):
            token = _vector_view(src, i, VL).load()
            pos = tla.shift_right(token, 7) - base
            inside = tla.cmp(pos.bitcast(tla.UInt32), span, mode='lt')
            live = tla.cmp(token.bitcast(tla.UInt32), limit, mode='lt', mask=inside)
            pg = tla.gather(tab, pos, mask=live)
            valid = tla.cmp(pg.bitcast(tla.UInt32), npage, mode='lt', mask=live)
            mapped = tla.shift_left(pg, 7) + tla.bitwise_and(token, low)
            if tla.const_expr(first):
                previous = invalid
            else:
                previous = _vector_view(dst, i, VL).load()
            _vector_view(dst, i, VL).store(tla.where(valid, mapped, previous))
        tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)


@tla.jit
def resolve_windowed(sync, ids, table, resolved, weights, count, visible, pages, slots,
                     pair_descriptors: tla.Constexpr[bool]):
    scratch, gm, width = table
    mapped = tla.recast_ptr(resolved, dtype=tla.Int32)
    # The public dispatch enters only for widths > 1024. Copy subsequent tails
    # by their live size so an odd final page never reads the following sequence.
    window = 1024
    layout = _vector_layout(window, 1)
    tla.copy(tla.make_tensor(scratch, layout), tla.make_tensor(gm, layout))
    _signal_pipe(sync.phy_m2v)
    first_size = width if width < window else tla.as_numeric(window)
    _accumulate(ids, mapped, scratch, slots, 0, first_size, visible, pages, True)
    _signal_pipe(sync.bc_v2m)
    for start in tla.range(window, width, window):
        size = width - start if width - start < window else tla.as_numeric(window)
        layout_tail = _vector_layout(size, 1)
        tla.copy(tla.make_tensor(scratch, layout_tail), tla.make_tensor(gm + start, layout_tail))
        _signal_pipe(sync.phy_m2v)
        _accumulate(ids, mapped, scratch, slots, start, size, visible, pages, False)
        _signal_pipe(sync.bc_v2m)
    _physical_descriptors(mapped, scratch, resolved, weights, count, visible, pages,
                          slots, pair_descriptors)
