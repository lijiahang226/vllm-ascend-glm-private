"""Shared PA128 score epilogues and FIX transfers.

The split-M path sends unrounded FP32 QK to both AIVs in one transfer.
Prefill and decode must apply ReLU before the same ordered head reduction.
Only the final score is rounded to BF16.
"""

from __future__ import annotations

import catlass.tla as tla

MX_SCALE_GROUP_NUM = 32
WEIGHT_ROW_OFFSETS = (0, 128, 512, 640)  # BF16 elements


# ---- TopK 常量（全部与 max_k 无关） ---------------------------------------
# =========================================================================
# S1: QK + per-head ReLU 加权 BF16 归约
# =========================================================================
@tla.jit
def _store_score_row(scores, row, acc, zero, mask):
    # Canonicalize signed zero so the radix order agrees with BF16 comparisons.
    tla.tile_view(scores, tla.make_shape(1, 128), tla.make_coord(row, 0)).store(
        tla.add(acc, zero, mask=mask),
        mask=mask,
    )


@tla.jit
def _reduce_score_page(raw, weights, score_full, raw_pitch, query_heads, tile_rows):
    lanes = tla.make_layout(tla.make_shape(128), tla.make_stride(1))
    single = tla.make_layout(tla.make_shape(1), tla.make_stride(1))
    row_stride = query_heads * raw_pitch
    dot0 = raw
    dot1 = raw + row_stride
    dot2 = raw + row_stride * 2
    dot3 = raw + row_stride * 3
    wgt0 = weights + WEIGHT_ROW_OFFSETS[0]
    wgt1 = weights + WEIGHT_ROW_OFFSETS[1]
    wgt2 = weights + WEIGHT_ROW_OFFSETS[2]
    wgt3 = weights + WEIGHT_ROW_OFFSETS[3]
    with tla.vec.func(mode="simd"):
        mask = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.BFloat16)
        zero = tla.full(0.0, tla.BFloat16)
        broadcast = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B16)
        acc0 = zero
        acc1 = zero
        acc2 = zero
        acc3 = zero
        # Interleave QK and weight loads from independent query rows.
        for head in tla.range(0, query_heads, 1):
            dot_offset = head * raw_pitch
            d0 = tla.make_tensor(dot0 + dot_offset, lanes).load()
            if tla.const_expr(tile_rows >= 4):
                w1 = tla.make_tensor(wgt1 + head, single).load(params=broadcast)
            if tla.const_expr(tile_rows >= 6):
                d2 = tla.make_tensor(dot2 + dot_offset, lanes).load()
            w0 = tla.make_tensor(wgt0 + head, single).load(params=broadcast)
            if tla.const_expr(tile_rows >= 4):
                d1 = tla.make_tensor(dot1 + dot_offset, lanes).load()
            if tla.const_expr(tile_rows >= 8):
                w3 = tla.make_tensor(wgt3 + head, single).load(params=broadcast)
                d3 = tla.make_tensor(dot3 + dot_offset, lanes).load()
            if tla.const_expr(tile_rows >= 6):
                w2 = tla.make_tensor(wgt2 + head, single).load(params=broadcast)
            acc0 = tla.arch.mul_inplace_add(acc0, d0, w0, mask=mask)
            if tla.const_expr(tile_rows >= 4):
                acc1 = tla.arch.mul_inplace_add(acc1, d1, w1, mask=mask)
            if tla.const_expr(tile_rows >= 6):
                acc2 = tla.arch.mul_inplace_add(acc2, d2, w2, mask=mask)
            if tla.const_expr(tile_rows >= 8):
                acc3 = tla.arch.mul_inplace_add(acc3, d3, w3, mask=mask)
        _store_score_row(score_full, 0, acc0, zero, mask)
        if tla.const_expr(tile_rows >= 4):
            _store_score_row(score_full, 1, acc1, zero, mask)
        if tla.const_expr(tile_rows >= 6):
            _store_score_row(score_full, 2, acc2, zero, mask)
        if tla.const_expr(tile_rows >= 8):
            _store_score_row(score_full, 3, acc3, zero, mask)


@tla.jit
def _encode_score(bits):
    sign = tla.full(-32768, tla.Int16).bitcast(tla.UInt16)
    return tla.where(tla.cmp(bits, sign, "ge"), tla.bitwise_not(bits), tla.bitwise_xor(bits, sign))


@tla.jit
def _reduce_score_page_fp32(raw, weights, score_full, raw_pitch, query_heads, tile_rows, split_m, encode):
    lanes = tla.make_layout(tla.make_shape(128), tla.make_stride(1))
    scalar = tla.make_layout(tla.make_shape(1), tla.make_stride(1))
    with tla.vec.func(mode="simd"):
        split = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_DINTLV_B32)
        broadcast = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32)
        cast_even = tla.params.CastParams(
            reg_slot=tla.params.RegSlot.ZERO,
            sat_mode=tla.params.SatMode.SAT,
            round_mode=tla.params.RoundMode.CAST_RINT,
        )
        cast_odd = tla.params.CastParams(
            reg_slot=tla.params.RegSlot.ONE,
            sat_mode=tla.params.SatMode.SAT,
            round_mode=tla.params.RoundMode.CAST_RINT,
        )
        lane = tla.arange(0, dtype=tla.Int16)
        even_lanes = tla.cmp(tla.bitwise_and(lane, tla.full(1, tla.Int16)), 0, "eq")
        mask_f32, _ = tla.update_mask(64, tla.Float32)
        mask_bf16, _ = tla.update_mask(128, tla.BFloat16)
        zero_bf16 = tla.full(0.0, tla.BFloat16)
        if tla.const_expr(split_m):
            zero = tla.full(0.0, tla.Float32)
        for row in tla.range_constexpr(0, tile_rows // 2, 1):
            row_qk = raw + row * query_heads * raw_pitch
            row_weights = weights + row * query_heads
            first_weight = tla.make_tensor(row_weights, scalar).load(params=broadcast)
            even, odd = tla.make_tensor(row_qk, lanes).load(params=split)
            if tla.const_expr(split_m):
                even = tla.max(even, zero)
                odd = tla.max(odd, zero)
            acc_even = tla.mul(even, first_weight)
            acc_odd = tla.mul(odd, first_weight)
            for head in tla.range(1, query_heads, 1):
                weight = tla.make_tensor(row_weights + head, scalar).load(params=broadcast)
                even, odd = tla.make_tensor(row_qk + head * raw_pitch, lanes).load(params=split)
                if tla.const_expr(split_m):
                    even = tla.max(even, zero)
                    odd = tla.max(odd, zero)
                acc_even = tla.arch.mul_inplace_add(acc_even, even, weight)
                acc_odd = tla.arch.mul_inplace_add(acc_odd, odd, weight)
            score = tla.where(
                even_lanes,
                acc_even.to(tla.BFloat16, cast_even, mask_f32),
                acc_odd.to(tla.BFloat16, cast_odd, mask_f32),
            )
            # Prefill stores radix keys. Decode stores raw BF16 for the paged selector.
            if tla.const_expr(encode):
                bits = tla.add(score, zero_bf16, mask=mask_bf16).bitcast(tla.UInt16)
                tla.tile_view(score_full, tla.make_shape(1, 128), tla.make_coord(row, 0)).store(
                    _encode_score(bits).bitcast(tla.BFloat16), mask=mask_bf16
                )
            else:
                _store_score_row(score_full, row, score, zero_bf16, mask_bf16)


_FIX_SOURCE = r"""
#include "kernel_operator.h"

extern "C" {
[aicore] __attribute__((always_inline)) void qli_init_fix() {
  // One NZ-to-ND tile, with no batch offsets. Set once for the cube loop.
  set_loop3_para(1ULL);
  AscendC::PipeBarrier<PIPE_FIX>();
}

[aicore] __attribute__((always_inline)) void qli_fix_bf16(
    uint64_t dst_addr, uint64_t src_addr, int32_t n, int32_t pitch,
    int32_t m0, int32_t m1, int32_t src_stride) {
  auto dst = reinterpret_cast<__ubuf__ bfloat16_t*>(dst_addr);
  auto src = reinterpret_cast<__cc__ float*>(src_addr);
  constexpr uint64_t quant_mode = static_cast<uint64_t>(QuantMode_t::F322BF16);
  copy_matrix_cc_to_ub(
      dst, src, 0, n, m0, pitch, src_stride, 0, false, 0, 0,
      quant_mode, 1, false, true, 0, 0, false, false, 0, false, false,
      false, false, false, false);
  if (m1 > 0) {
    // L0C stores M in 16-column fractal rows.
    copy_matrix_cc_to_ub(
        dst, src + m0 * 16, 0, n, m1, pitch, src_stride, 0, true, 0, 0,
        quant_mode, 1, false, true, 0, 0, false, false, 0, false, false,
        false, false, false, false);
  }
}
}
"""


@tla.extern(source=_FIX_SOURCE, name="qli_init_fix")
def _init_fix() -> None: ...


@tla.extern(source=_FIX_SOURCE, name="qli_fix_bf16")
def _fix_to_aivs(
    dst: tla.Pointer[tla.BFloat16, tla.AddressSpace.ub],
    src: tla.Pointer[tla.Float32, tla.AddressSpace.l0c],
    n: tla.Int32,
    pitch: tla.Int32,
    m0: tla.Int32,
    m1: tla.Int32,
    src_stride: tla.Int32,
) -> None: ...


_FIX_SOURCE_PF = r"""
#include "kernel_operator.h"

extern "C" {
[aicore] __attribute__((always_inline)) void qli_init_fix_pf() {
  // One NZ-to-ND tile, with no batch offsets. Set once for the cube loop.
  set_loop3_para(1ULL);
  AscendC::PipeBarrier<PIPE_FIX>();
}

[aicore] __attribute__((always_inline)) void qli_fix_bf16_pf(
    uint64_t dst_addr, uint64_t src_addr, int32_t n, int32_t pitch,
    int32_t m_offset, int32_t m_size, int32_t src_stride, int32_t sub_block) {
  auto dst = reinterpret_cast<__ubuf__ bfloat16_t*>(dst_addr);
  auto src = reinterpret_cast<__cc__ float*>(src_addr);
  constexpr uint64_t quant_mode = static_cast<uint64_t>(QuantMode_t::F322BF16);
  auto src_half = src + m_offset * 16;
  copy_matrix_cc_to_ub(
      dst, src_half, 0, n, m_size, pitch, src_stride, 0, sub_block != 0, 0, 0,
      quant_mode, 1, false, true, 0, 0, false, false, 0, false, false,
      false, false, false, false);
}

// 3510 dual destination mode splits M equally. It requires no quantization
// and no FIX ReLU. Both vector halves apply the same ReLU before weighting.
[aicore] __attribute__((always_inline)) void qli_fix_split_m_pf(
    uint64_t dst_addr, uint64_t src_addr, int32_t n, int32_t pitch, int32_t m) {
  auto dst = reinterpret_cast<__ubuf__ float*>(dst_addr);
  auto src = reinterpret_cast<__cc__ float*>(src_addr);
  constexpr uint8_t split_m = 1;
  copy_matrix_cc_to_ub(
      dst, src, 0, n, m, pitch, m, split_m, false, 0, 0,
      0, 0, false, true, 0, 0, false, false, 0, false, false,
      false, false, false, false);
}

[aicore] __attribute__((always_inline)) void qli_fix_fp32_pf(
    uint64_t dst_addr, uint64_t src_addr, int32_t n, int32_t pitch,
    int32_t m_offset, int32_t m_size, int32_t src_stride, int32_t sub_block) {
  auto dst = reinterpret_cast<__ubuf__ float*>(dst_addr);
  auto src = reinterpret_cast<__cc__ float*>(src_addr) + m_offset * 16;
  constexpr uint64_t no_quant = 0;
  copy_matrix_cc_to_ub(
      dst, src, 0, n, m_size, pitch, src_stride, 0, sub_block != 0, 0, 0,
      no_quant, 1, false, true, 0, 0, false, false, 0, false, false,
      false, false, false, false);
}
}
"""


@tla.extern(source=_FIX_SOURCE_PF, name="qli_init_fix_pf")
def _init_fix_pf() -> None: ...


@tla.extern(source=_FIX_SOURCE_PF, name="qli_fix_bf16_pf")
def _fix_to_aivs_pf(
    dst: tla.Pointer[tla.BFloat16, tla.AddressSpace.ub],
    src: tla.Pointer[tla.Float32, tla.AddressSpace.l0c],
    n: tla.Int32,
    pitch: tla.Int32,
    m_offset: tla.Int32,
    m_size: tla.Int32,
    src_stride: tla.Int32,
    sub_block: tla.Int32,
) -> None: ...


@tla.extern(source=_FIX_SOURCE_PF, name="qli_fix_split_m_pf")
def _fix_split_m_pf(
    dst: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    src: tla.Pointer[tla.Float32, tla.AddressSpace.l0c],
    n: tla.Int32,
    pitch: tla.Int32,
    m: tla.Int32,
) -> None: ...


@tla.extern(source=_FIX_SOURCE_PF, name="qli_fix_fp32_pf")
def _fix_to_aivs_fp32_pf(
    dst: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    src: tla.Pointer[tla.Float32, tla.AddressSpace.l0c],
    n: tla.Int32,
    pitch: tla.Int32,
    m_offset: tla.Int32,
    m_size: tla.Int32,
    src_stride: tla.Int32,
    sub_block: tla.Int32,
) -> None: ...


__all__ = [
    "MX_SCALE_GROUP_NUM",
    "WEIGHT_ROW_OFFSETS",
    "_init_fix",
    "_init_fix_pf",
    "_fix_to_aivs",
    "_fix_to_aivs_pf",
    "_reduce_score_page",
    "_reduce_score_page_fp32",
    "_encode_score",
    "_fix_split_m_pf",
]
