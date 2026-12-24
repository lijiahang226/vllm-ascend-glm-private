# Adapted from aaaakai/QuantSparseFlashAttention@4de4acabfa10/operator/qsfa_qk_panels.py.
# Preserve the upstream CATLASS DSL control flow and temporary bindings.
# ruff: noqa: SIM102, SIM114
"""Fixed-pass QK panels for the 950 shared-page attention kernel."""

from catlass import tla

from .qsfa_tile_ops import (
    _MODE2_QUERY_DIM,
    D_CHUNK,
    KV_BLOCK,
    KV_SLOTS,
    NUM_D_CHUNKS,
    Q_ROWS,
    _k_slot_ptr,
    _matrix_layout,
    _matrix_tile,
    _mode2_load_prob,
    _set_both_aiv,
    _signal_pipe,
    _wait_both_aiv,
    static_range,
)


@tla.jit
def _resident_qk(
    sync,
    bufs,
    q_l1,
    slot,
    swap_l0: tla.Constexpr[bool] = False,
    prob_l0_free=None,
    has_value=False,
    first_depth_ready=None,
):
    with tla.cube():
        dt = tla.BFloat16
        m = Q_ROWS
        score_done = sync.s_fix_done1 if swap_l0 else sync.s_fix_done
        score_ready = sync.s_mm_ready1 if swap_l0 else sync.s_mm_ready
        scores = tla.make_tensor(
            bufs.l0c_s + (Q_ROWS * KV_BLOCK if swap_l0 else 0),
            tla.make_layout_with_tag((m, KV_BLOCK), tla.Float32, tla.arch.L0Clayout),
        )
        score_layout = _matrix_layout(m, KV_BLOCK, KV_BLOCK, 1, tla.arch.RowMajor)
        tla.wait_flag(score_done)
        for ordinal in static_range(NUM_D_CHUNKS + 1):
            # Forward leaves panels 3/4 in L0A. The alternate traversal leaves 1/2 there.
            panel = (0, 3, 4, 1, 2)[ordinal] if swap_l0 else ordinal
            # Keep the resident prefix and cover the full 576-wide QK feature dimension.
            depth = (128, 112, 112, 112, 112)[panel]
            offset = (0, 128, 240, 352, 464)[panel]
            ptr = _k_slot_ptr(bufs, slot, _MODE2_QUERY_DIM) + offset * KV_BLOCK
            k_panel = tla.make_tensor(ptr, tla.make_layout_with_tag((depth, KV_BLOCK), dt, tla.arch.nZ))
            bank = (ordinal + int(swap_l0)) % 2
            free = sync.ab_free0 if bank == 0 else sync.ab_free1
            ready = sync.ab_ready0 if bank == 0 else sync.ab_ready1
            q_ptr = bufs.l0a0 if panel % 2 == 0 else bufs.l0a1
            if panel == 0:
                q_ptr = bufs.l0a0 + Q_ROWS * D_CHUNK
            a = tla.make_tensor(q_ptr, tla.make_layout_with_tag((m, depth), dt, tla.arch.zN))
            b = tla.make_tensor_like(bufs.l0b0 if bank == 0 else bufs.l0b1, k_panel)
            tla.wait_flag(free)
            if tla.const_expr(panel != 0):
                # A new query starts with a forward pass and has_value=False.
                if tla.const_expr((not swap_l0 and panel > 2) or (swap_l0 and panel < 3)):
                    tla.copy(a, _matrix_tile(q_l1, 0, offset - D_CHUNK, m, depth))
                elif not has_value:
                    tla.copy(a, _matrix_tile(q_l1, 0, offset - D_CHUNK, m, depth))
            if ordinal == 0:
                _wait_both_aiv(
                    sync.kv_stage_ready if first_depth_ready is None else first_depth_ready,
                    tla.pipes.MTE1,
                )
            if tla.const_expr(ordinal == 1 and first_depth_ready is not None):
                _wait_both_aiv(sync.kv_stage_ready, tla.pipes.MTE1)
            tla.copy(b, k_panel)
            _signal_pipe(ready)
            tla.mmad(scores, a, b, init_c=ordinal == 0)
            tla.set_flag(free)
            if tla.const_expr(prob_l0_free is not None and ordinal == 4):
                if has_value:
                    _mode2_load_prob(sync, bufs, prob_l0_free, (slot + KV_SLOTS - 1) % KV_SLOTS)
        _signal_pipe(score_ready)
        _wait_both_aiv(sync.s_free, tla.pipes.FIX)
        tla.copy(
            tla.make_tensor(bufs.ub_s, score_layout),
            scores,
            tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.SPLIT_M),
        )
        tla.set_flag(score_done)
        _set_both_aiv(sync.s_ready, tla.pipes.FIX)
