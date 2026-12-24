# Adapted from aaaakai/flashinfer-ascend-private@3394e675ca86, QSMLA qsmla_csa.py.
"""CSA with a joint softmax over one SWA tile and up to 16 sparse tiles."""

# These conditionals are lowered by the Catlass device compiler.
# ruff: noqa: FURB136
from catlass import tla

from .._paged_kv import with_page_stride
from . import mixed_quant_sparse_flash_mla_quant_mode2 as base


@tla.jit
def _stage_tile(sync, bufs, pool, indices, resolved, weights, offset, slot, prepared: tla.Constexpr[int]):
    base._mode2_stage_tile(
        sync, bufs, pool, indices, None, None, resolved, weights, offset, None, 0, 0, slot, 0, True, prepared=prepared
    )


@tla.jit
def _scan_cmp_peaks(sync, bufs, q_l1, cmp, indices, resolved, weights, first, end, scale, prepared: tla.Constexpr[int]):
    # Do not round ORI probabilities before seeing a larger CMP score. Seed the
    # online pass with the CMP peak only; ORI participates in its first max.
    for tile in tla.range(1, end):
        slot = tile % 2
        _stage_tile(sync, bufs, cmp, indices, resolved, weights, first + tile * 128, slot, prepared)
        base._mode2_qk(sync, bufs, q_l1, slot)
        with tla.vector():
            base._wait_both_aiv(sync.s_ready, tla.pipes.VECTOR)
            peak = base._max(bufs, 32).ptr
            total = base._sum(bufs, 32).ptr
            base._mode2_online_softmax(
                bufs.ub_s,
                base._ub_p(bufs, 32).ptr,
                peak,
                total,
                peak,
                total,
                base._dm(bufs, 32).ptr,
                weights,
                scale,
                peak_only=True,
            )
            base._set_both_aiv(sync.s_free, tla.pipes.VECTOR)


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
    origin,
    packed_span,
    capacity_bias,
    causal_tail: tla.Constexpr[bool],
    want_lse: tla.Constexpr[bool],
    prepared: tla.Constexpr[int] = 0,
    replay_all=True,
):
    dt = tla.BFloat16
    short_rows = base._vector_tensor(indices.ptr + (indices.shape[0] - rows * 8), rows * 8, 1)
    for task in tla.range(tla.arch.block_idx(), rows, tla.arch.block_num()):
        short_tiles = short_rows[task * 8]
        if replay_all or short_tiles != 0:
            prefix = base._mode2_query_prefix(bufs, 2, False)
            base._mode2_fetch_query(sync, q_l1, prefix, q, task)
            base._mode2_install_query(sync, bufs, prefix)
            base.vec_init_from_sinks(sync, bufs, lse, task, 64, 32, dt, has_sinks=0)
            first = task * tiles * 128
            row_tiles = tiles
            if causal_tail:
                # The resolver only admits sparse positions strictly below cend.
                # Runtime CMP length is bounded by the page-table capacity.
                visible = capacity_bias + (origin + task) % packed_span
                visible = visible if visible > 0 else 0
                row_tiles = 1 + (visible + 127) // 128
            if short_tiles != 0:
                row_tiles = short_tiles
                _scan_cmp_peaks(sync, bufs, q_l1, cmp, indices, resolved, weights, first, short_tiles, scale, prepared)
            _stage_tile(sync, bufs, ori, indices, resolved, weights, first, 0, prepared)
            for tile in tla.range(row_tiles):
                slot = tile % 2
                last = tile + 1 == row_tiles
                base._mode2_qk(sync, bufs, q_l1, slot)
                base._mode2_softmax(sync, bufs, weights + slot * 128, scale, last, None, False)
                base.wait_p_ready(sync)
                for seg in base.static_range(base.V_SEGS):
                    base.iterate_bmm2_seg(sync, bufs, seg, slot, 64, dt, single_p_l1=True, key_columns=576)
                base.iterate_bmm2_fixpipe(sync, bufs, 64, start_output=tile == 0)
                if not last:
                    other = 1 - slot
                    _stage_tile(
                        sync,
                        bufs,
                        cmp,
                        indices,
                        resolved,
                        weights + other * 128,
                        first + (tile + 1) * 128,
                        other,
                        prepared,
                    )
                base._csa_pv_update(
                    sync, bufs, out, lse, task, 64, 32, 0, dt, tile == 0, last, False, emit_lse=want_lse
                )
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
    origin: tla.Int32,
    packed_span: tla.Int32,
    capacity_bias: tla.Int32,
    ori_pitch: tla.Int64,
    cmp_pitch: tla.Int64,
    causal_tail: tla.Constexpr[bool],
    want_lse: tla.Constexpr[bool],
):
    _csa_dispatch(
        q,
        ori,
        cmp,
        indices,
        out,
        lse,
        scale,
        rows,
        tiles,
        origin,
        packed_span,
        capacity_bias,
        ori_pitch,
        cmp_pitch,
        causal_tail,
        want_lse,
        0,
    )


@tla.kernel
def glm_csa_kernel(
    q: tla.Tensor,
    ori: tla.Tensor,
    cmp: tla.Tensor,
    indices: tla.Tensor,
    out: tla.Tensor,
    lse: tla.Tensor,
    scale: tla.Float32,
    rows: tla.Int32,
    tiles: tla.Int32,
    origin: tla.Int32,
    packed_span: tla.Int32,
    capacity_bias: tla.Int32,
    ori_pitch: tla.Int64,
    cmp_pitch: tla.Int64,
    causal_tail: tla.Constexpr[bool],
    want_lse: tla.Constexpr[bool],
):
    _csa_dispatch(
        q,
        ori,
        cmp,
        indices,
        out,
        lse,
        scale,
        rows,
        tiles,
        origin,
        packed_span,
        capacity_bias,
        ori_pitch,
        cmp_pitch,
        causal_tail,
        want_lse,
        base._MODE2_GLM_FP32,
    )


@tla.jit
def _csa_dispatch(
    q: tla.Tensor,
    ori: tla.Tensor,
    cmp: tla.Tensor,
    indices: tla.Tensor,
    out: tla.Tensor,
    lse: tla.Tensor,
    scale: tla.Float32,
    rows: tla.Int32,
    tiles: tla.Int32,
    origin: tla.Int32,
    packed_span: tla.Int32,
    capacity_bias: tla.Int32,
    ori_pitch: tla.Int64,
    cmp_pitch: tla.Int64,
    causal_tail: tla.Constexpr[bool],
    want_lse: tla.Constexpr[bool],
    prepared: tla.Constexpr[int] = 0,
):
    ori = with_page_stride(ori, ori_pitch)
    cmp = with_page_stride(cmp, cmp_pitch)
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
    _csa_online_rows(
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
        origin,
        packed_span,
        capacity_bias,
        causal_tail,
        want_lse,
        prepared=prepared,
    )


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
    ori_pitch: tla.Int64,
    cmp_pitch: tla.Int64,
    want_lse: tla.Constexpr[bool],
    full_prefill: tla.Constexpr[bool],
    bypass_sparse_l2: tla.Constexpr[bool] = False,
    prepared: tla.Constexpr[int] = 0,
    detect_dense: tla.Constexpr[bool] = False,
    decode_interleaved: tla.Constexpr[bool] = False,
):
    ori = with_page_stride(ori, ori_pitch)
    cmp = with_page_stride(cmp, cmp_pitch)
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
    # Mode 1 reads a newly staged page through L2. Mode 4 streams sparse payloads.
    # Both unpack 128 FP8 channels as two register lanes with independent E8M0 factors.
    if tla.const_expr(decode_interleaved or prepared == 2):
        kv_mode = tla.Int32(4)
    elif tla.const_expr(prepared == 1):
        kv_mode = tla.Int32(1)
    else:
        kv_mode = tla.Int32(8 if bypass_sparse_l2 else 0)
    for task in tla.range(tla.arch.block_idx(), rows, tla.arch.block_num()):
        stride_q = tla.arch.block_num()
        next_task = task + stride_q
        carried = task != tla.arch.block_idx()
        carry_next = next_task < rows
        slot_base = ((task - tla.arch.block_idx()) // stride_q * tiles) % base.KV_SLOTS
        prefix = base._mode2_query_prefix(bufs, (slot_base + 2) % base.KV_SLOTS, carried)
        if not carried:
            base._mode2_fetch_query(sync, q_l1, prefix, q, task)
            base._csa_copy_descriptors(sync, indices, resolved, task * tiles * 128, tiles * 128)
        if not carried:
            base._mode2_install_query(sync, bufs, prefix)
        if tla.const_expr(not full_prefill):
            base._csa_init_fixed_decode(sync, bufs, lse, 32, 0, False, guard)
        row_flags = None
        if tla.const_expr(detect_dense):
            row_flags = indices.ptr + rows * tiles * 128
        sm = None
        if tla.const_expr(prepared == 2):
            sm = tla.recast_ptr(indices.ptr + rows * tiles * 128, dtype=tla.UInt32)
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
            kv_mode,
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
            tiles * 128,
            prepared=prepared,
            scale_stream=sm,
            row_flags=row_flags,
        )
        if not carry_next:
            with tla.cube():
                tla.set_flag(sync.q_l0a_free)
    base._store_decode_guard(guard, shared, written)
    base._wait_decode_guard(written, visible)
    flags = base._vector_tensor(tla.recast_ptr(shared, dtype=tla.Int32), 16, 1)
    # Extreme scores still require a full-core replay. Otherwise only revisit
    # short rows: the fixed shift changes how probabilities round to BF16 and
    # the errors can dominate when a few large V contributions cancel.
    _csa_online_rows(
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
        0,
        1,
        0,
        False,
        want_lse,
        prepared=(0 if prepared == 2 else prepared),
        replay_all=(flags[0] | flags[8]) != 0,
    )
