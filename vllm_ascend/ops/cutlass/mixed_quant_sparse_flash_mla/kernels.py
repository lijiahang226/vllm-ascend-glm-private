# Adapted from aaaakai/QuantSparseFlashMla: CSA right-aligned logical descriptor resolver.
"""Translate the 128-token window and causal sparse history without reordering either."""

import torch
from catlass import tla

from ..qsfa import qsfa_phys64 as base
from ..qsfa.qsfa_launch import launch_args
from ..qsfa.qsfa_page_translation import TRAILER, _translate_tile

_cache = {}


@tla.kernel
def resolve_model(
    ot: tla.Tensor,
    ct: tla.Tensor,
    idx: tla.Tensor,
    desc: tla.Tensor,
    ol: tla.Tensor,
    cl: tla.Tensor,
    cu: tla.Tensor,
    rows: tla.Int32,
    batch: tla.Int32,
    first: tla.Int32,
    span: tla.Int32,
    ow: tla.Int32,
    cw: tla.Int32,
    opages: tla.Int32,
    cpages: tla.Int32,
    slots: tla.Int32,
):
    otu = tla.allocate(16, tla.Int32, tla.AddressSpace.ub, 256)
    ctu = tla.allocate(8192, tla.Int32, tla.AddressSpace.ub, 256)
    ids = tla.allocate(2176, tla.Int32, tla.AddressSpace.ub, 256)
    dst = tla.allocate(2176 + TRAILER, tla.Int32, tla.AddressSpace.ub, 256)
    tmp = tla.allocate(64, tla.Int32, tla.AddressSpace.ub, 256)
    read = tla.flag("model_read", tla.pipes.MTE2, tla.pipes.VECTOR, id=0)
    scan = tla.flag("model_scan", tla.pipes.VECTOR, tla.pipes.SCALAR, id=0)
    done = tla.flag("model_done", tla.pipes.VECTOR, tla.pipes.MTE3, id=0)
    drain = tla.flag("model_drain", tla.pipes.MTE3, tla.pipes.VECTOR, id=0)
    free = tla.flag("model_free", tla.pipes.VECTOR, tla.pipes.MTE2, id=0)
    with tla.vector():
        ov = base._vector_tensor(ol.ptr, batch, 1)
        cv = base._vector_tensor(cl.ptr, batch, 1)
        previous = tla.as_numeric(-1)
        for row in tla.range(tla.arch.block_idx(), rows, tla.arch.block_num()):
            logical = first + row
            sequence = tla.as_numeric(0)
            if span > 0:
                sequence = logical // span
            else:
                for request in tla.range(1, batch):
                    if logical >= cu[request]:
                        sequence = request
            end = (sequence + 1) * span if span > 0 else cu[sequence + 1]
            rel = logical + 1 - end
            olen = base._clamp_row_count(ov[sequence], ow * 128)
            clen = base._clamp_row_count(cv[sequence], cw * 128)
            oend = base._clamp_row_count(olen + rel, ow * 128)
            cend = base._clamp_row_count(clen + rel, cw * 128)
            # Window intersects at most two pages. Keep a short aligned table even at 1M.
            kept = ow if ow < 16 else 16
            start = oend - 128 if oend > 128 else 0
            page = (start // 1024) * 8
            page = page if page <= ow - kept else ow - kept
            window_end = oend - page * 128
            tla.copy(base._vector_tensor(otu, kept, 1), base._vector_tensor(ot.ptr + sequence * ow + page, kept, 1))
            if sequence != previous:
                tla.copy(base._vector_tensor(ctu, cw, 1), base._vector_tensor(ct.ptr + sequence * cw, cw, 1))
                previous = sequence
            tla.copy(base._vector_tensor(ids + 128, slots, 1), base._vector_tensor(idx.ptr + row * 2048, slots, 1))
            base._signal_pipe(read)
            ov_ids = base._vector_tensor(ids, 128, 1)
            cv_ids = base._vector_tensor(ids + 128, slots, 1)
            stop = base._vector_tensor(tmp, 64, 1)
            with tla.vec.func(mode="simd"):
                lanes = tla.arange(dtype=tla.Int32)
                miss = tla.full(slots, dtype=tla.Int32)
                first_bad = miss
                pos = lanes
                for i in tla.range(slots // base.VL):
                    token = base._vector_view(cv_ids, i, base.VL).load()
                    first_bad = tla.min(
                        first_bad, tla.where(tla.cmp(token, tla.full(-1, dtype=tla.Int32), mode="eq"), pos, miss)
                    )
                    pos = pos + base.VL
                stop.store(
                    first_bad.reduce(tla.ReductionOp.MIN, mask=tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Int32)),
                    mask=tla.update_mask(1, dtype=tla.Int32)[0],
                )
                for j in base.static_range(128 // base.VL):
                    base._vector_view(ov_ids, j, base.VL).store(lanes + (window_end - 128 + j * base.VL))
                tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)
            base._signal_pipe(scan)
            limit = stop[0]
            count = limit if limit < cend else cend
            # -1 terminates the CMP list; other invalid entries are holes, not a reason to compact.
            _translate_tile(ids, dst, otu, 0, kept, window_end, opages, slots=128, report=False)
            _translate_tile(ids + 128, dst + 128, ctu, 0, cw, cend, cpages, count, slots, prefix=1)
            base._signal_pipe(done)
            ptr = desc.ptr + row * (slots + 128 + TRAILER)
            tla.copy(
                base._vector_tensor(ptr, slots + 128 + TRAILER, 1), base._vector_tensor(dst, slots + 128 + TRAILER, 1)
            )
            base._signal_pipe(drain)
            base._signal_pipe(free)


def resolve(ot, ct, idx, ol, cl, cu, first, span, opages, cpages):
    rows = idx.shape[0]
    slots = min(2048, ct.shape[1] * 128)
    desc = torch.empty((rows, slots + 128 + TRAILER), dtype=torch.int32, device=idx.device)
    values = (rows, len(ot), first, span, ot.shape[1], ct.shape[1], opages, cpages, slots)
    launch, args = launch_args(
        _cache, (), resolve_model, (ot, ct, idx, desc, ol, cl, cu), tuple(map(tla.Int32, values)), (), base.NPU_ARCH
    )
    launch(*args, block_num=min(rows, 2 * base._cube_cores(idx.device)))
    return desc
