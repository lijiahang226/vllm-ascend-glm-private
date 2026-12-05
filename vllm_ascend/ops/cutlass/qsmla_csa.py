# ruff: noqa
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Distributed under the CANN Open Software License Agreement Version 2.0.
# See LICENSE.qsmla-csa in this directory.

"""CSA with a joint softmax over one SWA tile and up to 16 sparse tiles."""

import torch
from .csa_flat_binding import launch_args
import catlass.tla as tla
from . import qsmla_csa_base as base


@tla.jit
def _csa_online_rows(
    sync,
    bufs,
    q_l1,
    resolved,
    weights,
    q,
    ori,
    cmp,
    indices,
    out,
    lse,
    scale,
    rows,
    tiles,
    want_lse: tla.Constexpr[bool],
):
    dt = tla.BFloat16
    for task in tla.range(tla.arch.block_idx(), rows, tla.arch.block_num()):
        prefix = base._mode2_query_prefix(bufs, 2, False)
        base._mode2_fetch_query(sync, q_l1, prefix, q, task)
        base._mode2_install_query(sync, bufs, prefix)
        base.vec_init_from_sinks(sync, bufs, lse, task, 64, 32, dt, has_sinks=0)
        first = task * tiles * 128
        base._mode2_stage_tile(sync, bufs, ori, indices, None, None, resolved, weights, first, None, 0, 0, 0, 0, True)
        for tile in tla.range(tiles):
            slot = tile % 2
            last = tile + 1 == tiles
            base._mode2_qk(sync, bufs, q_l1, slot)
            base._mode2_softmax(sync, bufs, weights + slot * 128, scale, last, None, False)
            base.wait_p_ready(sync)
            for seg in base.static_range(base.V_SEGS):
                base.iterate_bmm2_seg(sync, bufs, seg, slot, 64, dt, single_p_l1=True, key_columns=576)
            base.iterate_bmm2_fixpipe(sync, bufs, 64, start_output=tile == 0)
            if not last:
                other = 1 - slot
                base._mode2_stage_tile(
                    sync,
                    bufs,
                    cmp,
                    indices,
                    None,
                    None,
                    resolved,
                    weights + other * 128,
                    first + (tile + 1) * 128,
                    None,
                    0,
                    0,
                    other,
                    0,
                    True,
                )
            base._csa_pv_update(sync, bufs, out, lse, task, 64, 32, 0, dt, tile == 0, last, False, emit_lse=want_lse)
        with tla.cube():
            tla.set_flag(sync.q_l0a_free)


@tla.kernel
def csa_kernel(
    q: tla.Tensor,
    ori: tla.Tensor,
    cmp: tla.Tensor,
    indices: tla.Tensor,
    out: tla.Tensor,
    lse: tla.Tensor,
    scale: tla.Float32,
    rows: tla.Int32,
    tiles: tla.Int32,
    want_lse: tla.Constexpr[bool],
):
    dt = tla.BFloat16
    bufs = base.alloc_buffers(
        dt,
        kv_pad=4,
        kv_raw_pad=5,
        stat_pad=base.VL,
        one_ub_score=True,
        keep_q=True,
        single_p_l1=True,
        query_columns=576 - base.D_CHUNK,
        key_columns=576,
    )
    sync = base.declare_sync(need_fused_dequant=True, direct_kv=True)
    resolved = tla.allocate(128, tla.UInt32, tla.AddressSpace.ub, 256)
    weights = tla.allocate(256, tla.Float32, tla.AddressSpace.ub, 256)
    q_l1 = tla.make_tensor(bufs.l1_q, tla.make_layout_with_tag((64, 576 - base.D_CHUNK), dt, tla.arch.zN))
    base.init_sync(sync)
    _csa_online_rows(sync, bufs, q_l1, resolved, weights, q, ori, cmp, indices, out, lse, scale, rows, tiles, want_lse)


@tla.kernel
def csa_fixed_kernel(
    q: tla.Tensor,
    ori: tla.Tensor,
    cmp: tla.Tensor,
    indices: tla.Tensor,
    out: tla.Tensor,
    lse: tla.Tensor,
    guard_ws: tla.Tensor,
    scale: tla.Float32,
    rows: tla.Int32,
    tiles: tla.Int32,
    want_lse: tla.Constexpr[bool],
    full_prefill: tla.Constexpr[bool],
):
    dt = tla.BFloat16
    bufs = base.alloc_buffers(
        dt,
        kv_pad=4,
        kv_raw_pad=5,
        stat_pad=base.VL,
        one_ub_score=True,
        keep_q=True,
        single_p_l1=True,
        query_columns=576 - base.D_CHUNK,
        key_columns=576,
    )
    sync = base.declare_sync(need_fused_dequant=True, direct_kv=True)
    resolved = tla.allocate(2176, tla.UInt32, tla.AddressSpace.ub, 256)
    weights = tla.allocate(256, tla.Float32, tla.AddressSpace.ub, 256)
    q_l1 = tla.make_tensor(bufs.l1_q, tla.make_layout_with_tag((64, 576 - base.D_CHUNK), dt, tla.arch.zN))
    base.init_sync(sync)
    prob_free = tla.flag("mode2_prob_l0_free", tla.pipes.CUBE, tla.pipes.MTE1, id=6)
    with tla.cube():
        tla.set_flag(prob_free)
        base._set_both_aiv(sync.p_free, tla.pipes.MTE1)
        for _ in base.static_range(base.KV_SLOTS):
            base._set_both_aiv(sync.kv_l1_free, tla.pipes.MTE1)
    guard = tla.allocate(64, tla.Int32, tla.AddressSpace.ub, 256)
    locks = (tla.mutex("mode2_raw_right_even", id=13), tla.mutex("mode2_raw_right_odd", id=14))
    written = tla.cross_flag("mode2_range_written", mode=4)
    visible = tla.cross_flag("mode2_range_visible", mode=4)
    with tla.vector():
        guard_view = base._vector_tensor(guard, 64, 1)
        with tla.vec.func(mode="simd"):
            guard_view.store(tla.full(0, dtype=tla.Int32))
            tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)
    shared = guard_ws.ptr + tla.arch.block_idx() * 16
    raw = tla.recast_ptr(bufs.ub_otmp_full, dtype=tla.UInt8)
    stride = base.KV_BLOCK // 4 * base._MODE2_UB_RECORD_BYTES
    banks = (raw, raw + stride, raw + 2 * stride, tla.recast_ptr(bufs.ub_kv0, dtype=tla.UInt8))
    for task in tla.range(tla.arch.block_idx(), rows, tla.arch.block_num()):
        stride_q = tla.arch.block_num()
        next_task = task + stride_q
        carried = task != tla.arch.block_idx()
        carry_next = next_task < rows
        slot_base = ((task - tla.arch.block_idx()) // stride_q * 17) % base.KV_SLOTS
        prefix = base._mode2_query_prefix(bufs, (slot_base + 2) % base.KV_SLOTS, carried)
        if not carried:
            base._mode2_fetch_query(sync, q_l1, prefix, q, task)
            base._csa_copy_descriptors(sync, indices, resolved, task * 2176, 2176)
        if not carried:
            base._mode2_install_query(sync, bufs, prefix)
        if tla.const_expr(not full_prefill):
            base._csa_init_fixed_decode(sync, bufs, lse, 32, 0, False, guard)
        base._csa_stream_tiles(
            sync,
            bufs,
            q,
            q_l1,
            cmp,
            resolved,
            weights,
            out,
            lse,
            guard,
            scale,
            task,
            tiles,
            banks,
            want_lse,
            indices,
            None,
            None,
            None,
            None,
            0,
            0,
            0,
            0,
            carried,
            carry_next,
            next_task,
            slot_base,
            tla.Int32(0),
            False,
            locks,
            shared,
            written,
            prob_free,
            None,
            None,
            False,
            True,
            True,
            False,
            False,
            False,
            False,
            None,
            True,
            ori,
            full_prefill,
        )
        if not carry_next:
            with tla.cube():
                tla.set_flag(sync.q_l0a_free)
    base._store_decode_guard(guard, shared, written)
    base._wait_decode_guard(written, visible)
    flags = base._vector_tensor(tla.recast_ptr(shared, dtype=tla.Int32), 16, 1)
    # Both vector lanes publish their range checks. Replay all rows on this core
    # with online softmax if any live score exceeded the fixed-exponent bound.
    if flags[0] | flags[8] != 0:
        _csa_online_rows(
            sync, bufs, q_l1, resolved, weights, q, ori, cmp, indices, out, lse, scale, rows, tiles, want_lse
        )


@tla.kernel
def csa_resolve_kernel(
    ori_pages_table: tla.Tensor,
    ct: tla.Tensor,
    idx: tla.Tensor,
    desc: tla.Tensor,
    rows: tla.Int32,
    ori_first_end: tla.Int32,
    cmp_first_end: tla.Int32,
    ori_pages: tla.Int32,
    cmp_pages: tla.Int32,
    ow: tla.Int32,
    cw: tla.Int32,
    span: tla.Int32,
    slots: tla.Int32,
    per_sequence: tla.Constexpr[bool],
    group_rows: tla.Constexpr[int],
):
    """Resolve SWA and sparse tiles with the query sequence's independent page tables."""
    if tla.const_expr(group_rows > 0):
        lane_buf = tla.allocate(64, tla.Int32, tla.AddressSpace.ub, 256)
        ot_ub = tla.allocate(8192, tla.Int32, tla.AddressSpace.ub, 256)
        ct_ub = tla.allocate(8192, tla.Int32, tla.AddressSpace.ub, 256)
        ids = tla.allocate(group_rows * 2048, tla.Int32, tla.AddressSpace.ub, 256)
        resolved = tla.allocate(group_rows * 2176, tla.UInt32, tla.AddressSpace.ub, 256)
        copied = tla.flag("desc_input_ready", tla.pipes.MTE2, tla.pipes.VECTOR, id=0)
        ready = tla.flag("desc_output_ready", tla.pipes.VECTOR, tla.pipes.MTE3, id=0)
        drained = tla.flag("desc_output_drained", tla.pipes.MTE3, tla.pipes.VECTOR, id=0)
        read_done = tla.flag("desc_input_free", tla.pipes.VECTOR, tla.pipes.MTE2, id=0)
        with tla.vector():
            ori_table = base._vector_tensor(ot_ub, ow, 1)
            cmp_table = base._vector_tensor(ct_ub, cw, 1)
            if not per_sequence:
                tla.copy(ori_table, base._vector_tensor(ori_pages_table.ptr, ow, 1))
                tla.copy(cmp_table, base._vector_tensor(ct.ptr, cw, 1))
            tla.set_flag(read_done)
            tla.set_flag(drained)
            for group in tla.range(tla.arch.block_idx(), rows // group_rows, tla.arch.block_num()):
                row0 = group * group_rows
                offset = row0
                tla.wait_flag(read_done)
                if tla.const_expr(per_sequence):
                    sequence = row0 // span
                    offset = row0 % span
                    tla.copy(ori_table, base._vector_tensor(ori_pages_table.ptr + sequence * ow, ow, 1))
                    tla.copy(cmp_table, base._vector_tensor(ct.ptr + sequence * cw, cw, 1))
                input_tile = base._vector_tensor(ids, group_rows * 2048, 1)
                tla.copy(input_tile, base._vector_tensor(idx.ptr + row0 * 2048, group_rows * 2048, 1))
                base._signal_pipe(copied)
                tla.wait_flag(drained)
                for part in tla.range(group_rows):
                    end = ori_first_end + offset + part
                    visible = cmp_first_end + offset + part
                    sparse = base._vector_tensor(ids + part * 2048, 2048, 1)
                    dense_out = base._vector_tensor(resolved + part * 2176, 128, 1)
                    sparse_out = base._vector_tensor(resolved + part * 2176 + 128, 2048, 1)
                    lane_view = base._vector_tensor(lane_buf, 64, 1)
                    with tla.vec.func(mode="simd"):
                        lanes = tla.arange(dtype=tla.Int32)
                        zero = tla.full(0, dtype=tla.Int32)
                        invalid = tla.full(-1, dtype=tla.Int32)
                        page_mask = tla.full(127, dtype=tla.Int32)
                        ori_limit = tla.full(ori_pages, dtype=tla.Int32).bitcast(tla.UInt32)
                        cmp_limit = tla.full(cmp_pages, dtype=tla.Int32).bitcast(tla.UInt32)
                        limit = tla.full(visible, dtype=tla.Int32).bitcast(tla.UInt32)
                        full = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Int32)
                        # The dispatcher guarantees all 128 dense positions are visible.
                        for j in base.static_range(128 // base.VL):
                            token = lanes + (end - 128 + j * base.VL)
                            page = tla.gather(ori_table, tla.shift_right(token, 7), mask=full)
                            valid = tla.cmp(page.bitcast(tla.UInt32), ori_limit, mode="lt")
                            row_id = tla.shift_left(page, 7) + tla.bitwise_and(token, page_mask)
                            base._vector_view(dense_out, j, base.VL).store(
                                tla.where(valid, row_id, invalid).bitcast(tla.UInt32)
                            )
                        miss = tla.full(2048, dtype=tla.Int32)
                        first = miss
                        pos = lanes
                        for k in tla.range(2048 // base.VL):
                            token = base._vector_view(sparse, k, base.VL).load()
                            first = tla.min(first, tla.where(tla.cmp(token, invalid, mode="eq"), pos, miss))
                            pos = pos + base.VL
                        first_lane = first.reduce(tla.ReductionOp.MIN, mask=full)
                        lane_view.store(first_lane, mask=tla.update_mask(1, dtype=tla.Int32)[0])
                        tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)
                        stop = lane_view.load(
                            params=tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32)
                        )
                        pos = lanes
                        for idx_vec in tla.range(2048 // base.VL):
                            token = base._vector_view(sparse, idx_vec, base.VL).load()
                            prefix = tla.cmp(pos, stop, mode="lt")
                            live = tla.cmp(token.bitcast(tla.UInt32), limit, mode="lt", mask=prefix)
                            page = tla.gather(cmp_table, tla.shift_right(token, 7), mask=live)
                            valid = tla.cmp(page.bitcast(tla.UInt32), cmp_limit, mode="lt", mask=live)
                            row_id = tla.shift_left(page, 7) + tla.bitwise_and(token, page_mask)
                            base._vector_view(sparse_out, idx_vec, base.VL).store(
                                tla.where(valid, row_id, invalid).bitcast(tla.UInt32)
                            )
                            pos = pos + base.VL
                tla.set_flag(read_done)
                base._signal_pipe(ready)
                dst = tla.recast_ptr(desc.ptr + row0 * 2176, dtype=tla.UInt32)
                tla.copy(
                    base._vector_tensor(dst, group_rows * 2176, 1), base._vector_tensor(resolved, group_rows * 2176, 1)
                )
                tla.set_flag(drained)
            tla.wait_flag(drained)
            tla.wait_flag(read_done)
    else:
        ot_ub = tla.allocate(8192, tla.Int32, tla.AddressSpace.ub, 256)
        ct_ub = tla.allocate(8192, tla.Int32, tla.AddressSpace.ub, 256)
        ids = tla.allocate(2176, tla.Int32, tla.AddressSpace.ub, 256)
        resolved = tla.allocate(2176, tla.UInt32, tla.AddressSpace.ub, 256)
        stop = tla.allocate(64, tla.Int32, tla.AddressSpace.ub, 256)
        copied = tla.flag("desc_input_ready", tla.pipes.MTE2, tla.pipes.VECTOR, id=0)
        resolved_ready = tla.flag("desc_output_ready", tla.pipes.VECTOR, tla.pipes.MTE3, id=0)
        scalar_ready = tla.flag("desc_bound_ready", tla.pipes.VECTOR, tla.pipes.SCALAR, id=0)
        drained = tla.flag("desc_output_drained", tla.pipes.MTE3, tla.pipes.VECTOR, id=0)
        read_done = tla.flag("desc_input_free", tla.pipes.VECTOR, tla.pipes.MTE2, id=0)
        with tla.vector():
            if not per_sequence:
                tla.copy(base._vector_tensor(ot_ub, ow, 1), base._vector_tensor(ori_pages_table.ptr, ow, 1))
                tla.copy(base._vector_tensor(ct_ub, cw, 1), base._vector_tensor(ct.ptr, cw, 1))
            for row in tla.range(tla.arch.block_idx(), rows, tla.arch.block_num()):
                offset = row
                if tla.const_expr(per_sequence):
                    sequence = row // span
                    offset = row % span
                    tla.copy(
                        base._vector_tensor(ot_ub, ow, 1),
                        base._vector_tensor(ori_pages_table.ptr + sequence * ow, ow, 1),
                    )
                    tla.copy(base._vector_tensor(ct_ub, cw, 1), base._vector_tensor(ct.ptr + sequence * cw, cw, 1))
                end = ori_first_end + offset
                visible = cmp_first_end + offset
                tla.copy(base._vector_tensor(ids + 128, slots, 1), base._vector_tensor(idx.ptr + row * 2048, slots, 1))
                base._signal_pipe(copied)
                dense_ids = base._vector_tensor(ids, 128, 1)
                sparse_ids = base._vector_tensor(ids + 128, slots, 1)
                stop_view = base._vector_tensor(stop, 64, 1)
                with tla.vec.func(mode="simd"):
                    lanes = tla.arange(dtype=tla.Int32)
                    first = tla.full(slots, dtype=tla.Int32)
                    miss = tla.full(slots, dtype=tla.Int32)
                    neg = tla.full(-1, dtype=tla.Int32)
                    pos = lanes
                    for i in tla.range(slots // base.VL):
                        val = base._vector_view(sparse_ids, i, base.VL).load()
                        first = tla.min(first, tla.where(tla.cmp(val, neg, mode="eq"), pos, miss))
                        pos = pos + base.VL
                    stop_view.store(
                        first.reduce(tla.ReductionOp.MIN, mask=tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Int32)),
                        mask=tla.update_mask(1, dtype=tla.Int32)[0],
                    )
                    for j in base.static_range(128 // base.VL):
                        base._vector_view(dense_ids, j, base.VL).store(lanes + (end - 128 + j * base.VL))
                    tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)
                base._signal_pipe(scalar_ready)
                first_stop = stop_view[0]
                count = first_stop if first_stop < visible else visible
                base._mode2_resolve_records(ids, ot_ub, resolved, None, None, end, ori_pages, 128, False)
                base._mode2_resolve_records(
                    ids + 128, ct_ub, resolved + 128, None, count, visible, cmp_pages, slots, False
                )
                base._signal_pipe(resolved_ready)
                dst = tla.recast_ptr(desc.ptr + row * (slots + 128), dtype=tla.UInt32)
                tla.copy(base._vector_tensor(dst, slots + 128, 1), base._vector_tensor(resolved, slots + 128, 1))
                base._signal_pipe(drained)
                base._signal_pipe(read_done)


def _resolve_full_rows(
    q, ori_table, cmp_table, indices, ori_first_end, cmp_first_end, ori_pages, cmp_pages, span=0, slots=2048
):
    rows = len(indices)
    desc = torch.empty((rows, 128 + slots), dtype=torch.int32, device=q.device)
    tensors = (ori_table, cmp_table, indices, desc)
    scalar_args = tuple(
        tla.Int32(v)
        for v in (
            rows,
            ori_first_end,
            cmp_first_end,
            ori_pages,
            cmp_pages,
            ori_table.size(-1),
            cmp_table.size(-1),
            span,
            slots,
        )
    )
    blocks = 2 * base._cube_cores(q.device)
    group_rows = 0
    extent = span or rows
    if (
        rows >= 128
        and extent >= 128
        and (not span or rows % span == 0)
        and slots == 2048
        and ori_first_end >= 128
        and cmp_first_end >= 2048
        and ori_first_end + extent - 1 <= ori_table.size(-1) * 128
        and cmp_first_end + extent - 1 <= cmp_table.size(-1) * 128
    ):
        group_rows = 8
        while group_rows > 1 and (extent % group_rows or rows // group_rows < blocks):
            group_rows //= 2
    constants = (bool(span), group_rows)
    key = (id(csa_resolve_kernel), str(q.device), *constants)
    executor, args = launch_args(
        base._EXECUTOR_CACHE,
        key,
        csa_resolve_kernel,
        tensors,
        scalar_args,
        constants,
        base.NPU_ARCH,
        base._EXECUTOR_CACHE_LIMIT,
    )
    executor(*args, block_num=min(rows // max(1, group_rows), blocks))
    return desc


def _physical_rows(tokens, live, table, pages):
    # Clamp before reading the page table, including entirely invisible rows.
    col = (tokens.clamp(0, table.numel() * 128 - 1) // 128).long()
    page = table.index_select(0, col.flatten()).view_as(tokens)
    valid = live & (page >= 0) & (page < pages)
    return torch.where(valid, page * 128 + (tokens % 128), -1)


def _run_csa(
    q,
    ori,
    ori_table,
    ori_lengths,
    offsets,
    cmp,
    cmp_table,
    indices,
    cmp_lengths,
    topk_lengths,
    ratio,
    mask,
    scale,
    want_lse,
    host_cmp_lengths=None,
):
    if ratio != 1 or mask not in (0, 3):
        raise ValueError("Expected cmp_ratio=1 and cmp_mask_mode in (0,3)")
    if any(x is None for x in (cmp, cmp_table, indices)) or (cmp_lengths is None and host_cmp_lengths is None):
        raise ValueError("CSA requires cmp_kv, cmp_block_table, cmp_sparse_indices and seqused_cmp_kv")
    if (
        cmp.dtype not in (torch.uint8, torch.float8_e4m3fn)
        or cmp.shape[1:] != (128, 1, 656)
        or not cmp.is_contiguous()
        or not 0 < len(cmp) < (1 << 25)
    ):
        raise ValueError("Expected contiguous CMP KV [pages,128,1,656]")
    for name, value, ndim in [
        ("cmp_block_table", cmp_table, 2),
        ("seqused_cmp_kv", cmp_lengths, 1),
        ("cmp_sparse_indices", indices, None),
        ("cmp_topk_length", topk_lengths, None),
    ]:
        if value is not None:
            base._check_tensor(name, value, torch.int32, ndim)
    if any(x.device != q.device for x in (cmp, cmp_table, indices, cmp_lengths) if x is not None) or (
        topk_lengths is not None and topk_lengths.device != q.device
    ):
        raise ValueError("All CSA inputs must be on the same NPU")
    total, batch = len(q), len(ori_lengths)
    cmp_used = cmp_lengths.tolist() if host_cmp_lengths is None else host_cmp_lengths
    if (
        len(cmp_table) != batch
        or len(cmp_used) != batch
        or not 1 <= cmp_table.size(1) <= 8192
        or tuple(indices.shape) not in ((total, 2048), (total, 1, 2048))
    ):
        raise ValueError("Invalid CMP table, batch or Top-K shape")
    if topk_lengths is not None and tuple(topk_lengths.shape) not in ((total,), (total, 1)):
        raise ValueError("cmp_topk_length expects one length per query [T] or [T,1]")
    if any(x < 0 or x > cmp_table.size(1) * 128 for x in cmp_used):
        raise ValueError("CMP length outside the page table capacity")
    indices = indices.view(total, 2048)
    out = q.new_empty((total, 64, 512))
    lse = q.new_empty((1, total, 64) if want_lse else (0,), dtype=torch.float32)
    lanes = None
    scale = 576**-0.5 if scale is None else float(scale)
    with torch.npu.device(q.device):
        # A homogeneous decode batch fits one grid. Flatten page tables so all
        # rows can be resolved in one pass, retaining per-sequence visibility.
        span = offsets[1]
        batched = (
            batch > 1
            and total <= 256
            and span > 0
            and all(v == i * span for i, v in enumerate(offsets))
            and len(set(ori_lengths)) == len(set(cmp_used)) == 1
            and batch * max(ori_table.size(1), cmp_table.size(1)) * 128 < 2**31
        )
        long_batch = (
            batch > 1
            and 128 <= span <= 8192
            and total <= 32768
            and mask == 3
            and topk_lengths is None
            and all(v == i * span for i, v in enumerate(offsets))
            and len(set(ori_lengths)) == len(set(cmp_used)) == 1
            and ori_lengths[0] - span + 1 >= 128
            and cmp_used[0] - span + 1 >= 2048
        )
        batched = batched or long_batch
        groups = [(0, total)] if batched else zip(offsets, offsets[1:])
        for b, (start, stop) in enumerate(groups):
            large = (
                not batched
                and mask == 3
                and topk_lengths is None
                and ori_lengths[b] - (stop - start) + 1 >= 128
                and cmp_used[b] - (stop - start) + 1 >= 2048
            )
            chunk = total if long_batch else (8192 if large else 1024)
            for lo in range(start, stop, chunk):
                hi = min(lo + chunk, stop)
                ori_first = ori_lengths[b] + lo - stop + 1
                cmp_first = cmp_used[b] + lo - stop + 1
                seq_span = span if batched else stop - start
                full_prefill = False
                if long_batch:
                    full_prefill = True
                    nslot = 2048
                    desc = _resolve_full_rows(
                        q,
                        ori_table,
                        cmp_table,
                        indices,
                        ori_lengths[0] - span + 1,
                        cmp_used[0] - span + 1,
                        len(ori),
                        len(cmp),
                        span,
                        nslot,
                    )
                elif (
                    mask == 3
                    and topk_lengths is None
                    and 0 < seq_span <= 16
                    and ori_lengths[b] - seq_span + 1 >= 128
                    and cmp_used[b] >= seq_span
                    and max(ori_table.size(1), cmp_table.size(1)) <= 8192
                ):
                    nslot = (min(2048, cmp_used[b]) + 127) // 128 * 128
                    ori_pages_table = ori_table if batched else ori_table[b]
                    ct = cmp_table if batched else cmp_table[b]
                    desc = _resolve_full_rows(
                        q,
                        ori_pages_table,
                        ct,
                        indices[lo:hi],
                        ori_lengths[b] - seq_span + 1,
                        cmp_used[b] - seq_span + 1,
                        len(ori),
                        len(cmp),
                        seq_span,
                        nslot,
                    )
                elif (
                    not batched
                    and mask == 3
                    and topk_lengths is None
                    and hi - lo >= 128
                    and ori_first >= 128
                    and cmp_first >= 2048
                    and max(ori_table.size(1), cmp_table.size(1)) <= 8192
                ):
                    full_prefill = True
                    nslot = 2048
                    desc = _resolve_full_rows(
                        q, ori_table[b], cmp_table[b], indices[lo:hi], ori_first, cmp_first, len(ori), len(cmp)
                    )
                else:
                    if lanes is None:
                        lanes = torch.arange(2048, device=q.device, dtype=torch.int32)
                    if batched:
                        row = torch.arange(lo, hi, device=q.device, dtype=torch.int32)[:, None]
                        seq = row // span
                        rel = row % span - span + 1
                    else:
                        rel = torch.arange(lo - stop + 1, hi - stop + 1, device=q.device, dtype=torch.int32)[:, None]
                    end = ori_lengths[b] + rel
                    tok = end - 128 + lanes[:128]
                    ori_tokens = tok + seq * (ori_table.size(1) * 128) if batched else tok
                    ori_pages = ori_table.view(-1) if batched else ori_table[b]
                    ori_desc = _physical_rows(ori_tokens, (tok >= 0) & (tok < end), ori_pages, len(ori))
                    cap = min(2048, max(0, cmp_used[b] + (hi - stop if mask == 3 and not batched else 0)))
                    nslot = (cap + 127) // 128 * 128
                    desc = ori_desc
                    if nslot:
                        ids = indices[lo:hi, :nslot]
                        visible = cmp_used[b] + rel if mask == 3 else cmp_used[b]
                        pos = lanes[:nslot]
                        sentinel = torch.where(ids == -1, pos, nslot).amin(-1, keepdim=True)
                        live = (pos < sentinel) & (pos < visible) & (ids >= 0) & (ids < visible)
                        if topk_lengths is not None:
                            live = live & (pos < topk_lengths[lo:hi].view(-1, 1))
                        cmp_tokens = (
                            ids.clamp(0, cmp_table.size(1) * 128 - 1) + seq * (cmp_table.size(1) * 128)
                            if batched
                            else ids
                        )
                        cmp_pages = cmp_table.view(-1) if batched else cmp_table[b]
                        cmp_desc = _physical_rows(cmp_tokens, live, cmp_pages, len(cmp))
                        desc = torch.cat((ori_desc, cmp_desc), dim=1)
                aux = lse[0, lo:hi] if want_lse else base._dummy(q.device, torch.float32)
                tensors = (q[lo:hi], ori.view(torch.uint8), cmp.view(torch.uint8), desc, out[lo:hi], aux)
                kernel = csa_fixed_kernel if nslot == 2048 else csa_kernel
                if kernel is csa_fixed_kernel:
                    guard_ws = torch.empty(
                        (min(hi - lo, base._cube_cores(q.device)), 16), device=q.device, dtype=torch.float32
                    )
                    tensors += (guard_ws,)
                static_args = (bool(want_lse), full_prefill) if kernel is csa_fixed_kernel else (bool(want_lse),)
                key = (id(kernel), str(q.device), *static_args)
                scalar_args = (tla.Float32(scale), tla.Int32(hi - lo), tla.Int32(1 + nslot // 128))
                executor, args = launch_args(
                    base._EXECUTOR_CACHE,
                    key,
                    kernel,
                    tensors,
                    scalar_args,
                    static_args,
                    base.NPU_ARCH,
                    base._EXECUTOR_CACHE_LIMIT,
                )
                executor(*args, block_num=min(hi - lo, base._cube_cores(q.device)))
                if want_lse:
                    # The upstream CSA golden leaves fully empty rows at its initialization value.
                    aux.masked_fill_((desc == -1).all(-1, keepdim=True), 0.0)
    return out, lse


def run_csa(q, ori, ori_table, ori_lengths, cmp, cmp_table, cmp_lengths, indices, offsets, scale):
    """Use the release's eager launch selection with the scheduler's exact CPU lengths."""
    output, _ = _run_csa(
        q, ori, ori_table, ori_lengths, offsets, cmp, cmp_table, indices, None, None, 1, 3, scale, False, cmp_lengths
    )
    return output


@tla.kernel
def csa_resolve_model_kernel(
    ori_table: tla.Tensor,
    cmp_table: tla.Tensor,
    idx: tla.Tensor,
    desc: tla.Tensor,
    ori_lengths: tla.Tensor,
    cmp_lengths: tla.Tensor,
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
    ori_table_ub = tla.allocate(8192, tla.Int32, tla.AddressSpace.ub, 256)
    cmp_table_ub = tla.allocate(8192, tla.Int32, tla.AddressSpace.ub, 256)
    ids = tla.allocate(2176, tla.Int32, tla.AddressSpace.ub, 256)
    dst = tla.allocate(2176, tla.UInt32, tla.AddressSpace.ub, 256)
    tmp = tla.allocate(64, tla.Int32, tla.AddressSpace.ub, 256)
    read = tla.flag("model_read", tla.pipes.MTE2, tla.pipes.VECTOR, id=0)
    scan = tla.flag("model_scan", tla.pipes.VECTOR, tla.pipes.SCALAR, id=0)
    done = tla.flag("model_done", tla.pipes.VECTOR, tla.pipes.MTE3, id=0)
    drain = tla.flag("model_drain", tla.pipes.MTE3, tla.pipes.VECTOR, id=0)
    free = tla.flag("model_free", tla.pipes.VECTOR, tla.pipes.MTE2, id=0)
    with tla.vector():
        ov = base._vector_tensor(ori_lengths.ptr, batch, 1)
        cv = base._vector_tensor(cmp_lengths.ptr, batch, 1)
        for row in tla.range(tla.arch.block_idx(), rows, tla.arch.block_num()):
            sequence = (first + row) // span
            rel = (first + row) % span - span + 1
            # Bound addresses even if the caller accidentally supplies an invalid length.
            ori_length = base._clamp_row_count(ov[sequence], ow * 128)
            cmp_length = base._clamp_row_count(cv[sequence], cw * 128)
            ori_end = ori_length + rel
            cmp_end = cmp_length + rel
            ori_end = ori_end if ori_end > 0 else 0
            cmp_end = cmp_end if cmp_end > 0 else 0
            tla.copy(
                base._vector_tensor(ori_table_ub, ow, 1), base._vector_tensor(ori_table.ptr + sequence * ow, ow, 1)
            )
            tla.copy(
                base._vector_tensor(cmp_table_ub, cw, 1), base._vector_tensor(cmp_table.ptr + sequence * cw, cw, 1)
            )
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
                    base._vector_view(ov_ids, j, base.VL).store(lanes + (ori_end - 128 + j * base.VL))
                tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)
            base._signal_pipe(scan)
            limit = stop[0]
            count = limit if limit < cmp_end else cmp_end
            # Nonempty layout is needed for the gather, even when no lane is live.
            base._mode2_resolve_records(
                ids, ori_table_ub, dst, None, None, ori_end if ori_end > 0 else 1, opages, 128, False
            )
            base._mode2_resolve_records(
                ids + 128, cmp_table_ub, dst + 128, None, count, cmp_end if cmp_end > 0 else 1, cpages, slots, False
            )
            base._signal_pipe(done)
            ptr = tla.recast_ptr(desc.ptr + row * (slots + 128), dtype=tla.UInt32)
            tla.copy(base._vector_tensor(ptr, slots + 128, 1), base._vector_tensor(dst, slots + 128, 1))
            base._signal_pipe(drain)
            base._signal_pipe(free)


_CSA_MODEL_CHUNK_ROWS = 8192


def run_csa_model(q, ori, cmp, ori_table, cmp_table, indices, ori_lengths, cmp_lengths, want_lse, scale):
    """Launch the model graph path without reading effective lengths on the host."""
    batch, ori_width = ori_table.shape
    cmp_width = cmp_table.size(1)
    slots = min(2048, cmp_width * 128)
    total = q.shape[0]
    span = total // batch
    indices = indices.view(total, 2048)
    output = q.new_empty((total, 64, 512))
    lse = q.new_empty((1, total, 64) if want_lse else (0,), dtype=torch.float32)
    ori_bytes, cmp_bytes = ori.view(torch.uint8), cmp.view(torch.uint8)
    fixed = slots == 2048
    kernel = csa_fixed_kernel if fixed else csa_kernel
    constants = (bool(want_lse), False) if fixed else (bool(want_lse),)
    kernel_key = (id(kernel), str(q.device), *constants)
    resolver_key = (id(csa_resolve_model_kernel), str(q.device))
    with torch.npu.device(q.device):
        cores = base._cube_cores(q.device)
        dummy_lse = None if want_lse else base._dummy(q.device, torch.float32)
        # Chunk query and output views so their flattened offsets fit in int32.
        for start in range(0, total, _CSA_MODEL_CHUNK_ROWS):
            end = min(total, start + _CSA_MODEL_CHUNK_ROWS)
            rows = end - start
            desc = q.new_empty((rows, 128 + slots), dtype=torch.int32)
            inputs = (ori_table, cmp_table, indices[start:end], desc, ori_lengths, cmp_lengths)
            scalars = tuple(
                tla.Int32(v) for v in (rows, batch, start, span, ori_width, cmp_width, len(ori), len(cmp), slots)
            )
            resolver, args = launch_args(
                base._EXECUTOR_CACHE,
                resolver_key,
                csa_resolve_model_kernel,
                inputs,
                scalars,
                (),
                base.NPU_ARCH,
                base._EXECUTOR_CACHE_LIMIT,
            )
            resolver(*args, block_num=min(rows, 2 * cores))

            aux = lse[0, start:end] if want_lse else dummy_lse
            inputs = (q[start:end], ori_bytes, cmp_bytes, desc, output[start:end], aux)
            blocks = min(rows, cores)
            if fixed:
                inputs += (q.new_empty((blocks, 16), dtype=torch.float32),)
            scalars = (tla.Float32(scale), tla.Int32(rows), tla.Int32(1 + slots // 128))
            executor, args = launch_args(
                base._EXECUTOR_CACHE,
                kernel_key,
                kernel,
                inputs,
                scalars,
                constants,
                base.NPU_ARCH,
                base._EXECUTOR_CACHE_LIMIT,
            )
            executor(*args, block_num=blocks)
            if want_lse:
                aux.masked_fill_((desc == -1).all(-1, keepdim=True), 0.0)
    return output, lse
