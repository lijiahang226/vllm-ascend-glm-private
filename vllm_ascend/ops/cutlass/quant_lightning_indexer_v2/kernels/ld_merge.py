"""LD partial merge for the strict slot layout, ported from cannBot ``LdMergeStage``.

No cache/streaming/byte/owner/DMA variants are included.  Input partials are
``(index, bits)`` pairs in a row-major flat form:

    partial_idx  int64  [slot_rows, topk]
    partial_bits uint16 [slot_rows, topk]  (raw BF16 bits)
    ld_base      int32  [rows]
    ld_parts     int32  [rows]
    ld_m         int32  [rows]

For output row ``r`` the parts are slots
``ld_base[r] .. ld_base[r] + ld_parts[r] - 1`` and the source partial row
is ``(ld_base[r] + part) * 6 + ld_m[r]``.  This is exactly the cannBot
workspace layout: one six-row group per slot.

The kernel rebuilds each monotonic UINT16 key from the raw bits, maps invalid
``index < 0`` to key 0, and repeatedly merges at most ``parts_per_round`` new
parts with the previous round's carry.  A carry is placed *before* the new
parts, exactly matching ``LdMergeStage``.  Any total ``part_count`` is allowed;
``parts_per_round`` is a UB-capacity choice, not a public split limit.

Selection is the same scalar fixed-slot two-level radix reference used by the
local TopK module: high CDF -> conditional low CDF -> ``kth``, then all gt
positions in merge order followed by the first quota eq positions in merge
order.  Offset is applied only to valid indices in the final round.

External and carry indices are Int64.
"""

from __future__ import annotations

import catlass.tla as tla

from vllm_ascend.ops.cutlass.compiler import compile_with_cache_lock


CHUNK = 128
N_BINS = 256
SIMT_THREADS = 256
UB_LIMIT_BYTES = 219136
MAX_TOPK = 8192
_COMPILE_OPTIONS = "--npu-arch 3510"


def _align256(value: int) -> int:
    return (value + 255) // 256 * 256


def _topk_pad(topk: int) -> int:
    return (topk + 255) // 256 * 256


def estimate_ld_merge_ub(topk: int, parts_per_round: int) -> int:
    topk_pad = _topk_pad(topk)
    allocations = (
        (topk_pad + parts_per_round * topk) * 2,  # merge keys
        2 * topk_pad * 8,  # carry indices, two Int64 slots
        topk_pad * 2,  # carry keys
        (topk_pad + CHUNK) * 2,  # selected merge positions
        N_BINS * 4,  # histogram
        (N_BINS + 32) * 4,  # prefix scalars
    )
    return sum(_align256(size) for size in allocations)


def choose_parts_per_round(topk: int) -> int:
    best = 0
    for parts in range(1, 65):
        if _topk_pad(topk) + parts * topk > 32767:
            break
        if estimate_ld_merge_ub(topk, parts) <= UB_LIMIT_BYTES:
            best = parts
    if best < 1:
        raise ValueError(f"topk={topk} cannot fit an LD merge round")
    return best


@tla.kernel
def qli_v2_ld_merge_slots(
    partial_idx: tla.Tensor,  # int64 [slot_rows, topk]
    partial_bits: tla.Tensor,  # uint16 [slot_rows, topk]
    ld_base: tla.Tensor,  # int32 [rows]
    ld_parts: tla.Tensor,  # int32 [rows]
    ld_m: tla.Tensor,  # int32 [rows]
    offsets: tla.Tensor,  # int64 [rows]
    out_idx: tla.Tensor,  # int64 [rows, topk]
    out_val: tla.Tensor,  # bf16 [rows, topk]
    rows: tla.Constexpr[int],
    topk: tla.Constexpr[int],
    max_parts: tla.Constexpr[int],
    parts_per_round: tla.Constexpr[int],
    slot_rows: tla.Constexpr[int],
) -> None:
    topk_pad = _topk_pad(topk)
    merge_cap = topk_pad + parts_per_round * topk

    merge_ub = tla.allocate(merge_cap, tla.UInt16, tla.AddressSpace.ub, 256)
    carry_idx_ub = tla.allocate(2 * topk_pad, tla.Int64, tla.AddressSpace.ub, 256)
    carry_key_ub = tla.allocate(topk_pad, tla.UInt16, tla.AddressSpace.ub, 256)
    selected_pos_ub = tla.allocate(topk_pad + CHUNK, tla.Int16, tla.AddressSpace.ub, 256)
    hist_ub = tla.allocate(N_BINS, tla.Int32, tla.AddressSpace.ub, 256)
    cdf_ub = tla.allocate(N_BINS + 32, tla.Int32, tla.AddressSpace.ub, 256)

    merge_t = tla.make_tensor(
        merge_ub, tla.make_layout(tla.make_shape(merge_cap), tla.make_stride(1))
    )
    carry_idx_t = tla.make_tensor(
        carry_idx_ub,
        tla.make_layout(tla.make_shape(2 * topk_pad), tla.make_stride(1)),
    )
    carry_key_t = tla.make_tensor(
        carry_key_ub,
        tla.make_layout(tla.make_shape(topk_pad), tla.make_stride(1)),
    )
    selected_t = tla.make_tensor(
        selected_pos_ub,
        tla.make_layout(tla.make_shape(topk_pad + CHUNK), tla.make_stride(1)),
    )
    hist_t = tla.make_tensor(
        hist_ub, tla.make_layout(tla.make_shape(N_BINS), tla.make_stride(1))
    )
    cdf_t = tla.make_tensor(
        cdf_ub, tla.make_layout(tla.make_shape(N_BINS + 32), tla.make_stride(1))
    )
    bf16_neg_inf = tla.Float32(float("-inf")).to(tla.BFloat16)

    with tla.vector():
        for row in tla.range(tla.arch.block_idx(), rows, tla.arch.block_num()):
            actual_parts = ld_parts[row]
            if actual_parts > max_parts:
                actual_parts = max_parts
            part_base = ld_base[row].to(tla.Int64)
            group_row = ld_m[row].to(tla.Int64)
            n_rounds = (actual_parts + parts_per_round - 1) // parts_per_round
            for round_i in tla.range(0, n_rounds, 1):
                use_carry = round_i > 0
                write_slot = round_i % 2
                read_slot = 1 - write_slot
                prefix = tla.Int32(0)
                if use_carry:
                    prefix = tla.Int32(topk_pad)
                parts_this = actual_parts - round_i * parts_per_round
                if parts_this > parts_per_round:
                    parts_this = parts_per_round
                part_begin = round_i * parts_per_round
                merge_len = prefix + parts_this * topk

                # Build the cannBot merge array: carry first, then new parts.
                with tla.vec.func(mode="simt", thread_block_dim=SIMT_THREADS):
                    ld_build_tid, _, _ = tla.arch.thread_idx()
                    if use_carry:
                        for ld_pad in tla.range(
                            ld_build_tid, topk_pad - topk, SIMT_THREADS
                        ):
                            merge_t[topk + ld_pad] = tla.Int16(0).bitcast(
                                tla.UInt16
                            )
                        for ld_hist in tla.range(ld_build_tid, topk, SIMT_THREADS):
                            merge_t[ld_hist] = carry_key_t[ld_hist]
                    for ld_elem in tla.range(
                        ld_build_tid, parts_this * topk, SIMT_THREADS
                    ):
                        ld_part = ld_elem // topk
                        ld_in_part = ld_elem - ld_part * topk
                        ld_src = (
                            (part_base + tla.Int64(part_begin + ld_part))
                            * tla.Int64(6)
                            + group_row
                        ).to(tla.Int32)
                        ld_spos = ld_in_part
                        ld_index = partial_idx[ld_src, ld_spos]
                        ld_key = tla.Int32(0)
                        if ld_index >= tla.Int64(0):
                            ld_raw = tla.Int32(partial_bits[ld_src, ld_spos])
                            if ld_raw >= 32768:
                                ld_key = ld_raw ^ tla.Int32(65535)
                            else:
                                ld_key = ld_raw ^ tla.Int32(32768)
                        merge_t[prefix + ld_elem] = tla.Int16(ld_key).bitcast(
                            tla.UInt16
                        )
                tla.pipe_barrier(tla.pipes.ALL)

                # Two-level radix and fixed-slot compaction.
                with tla.vec.func(mode="simt", thread_block_dim=SIMT_THREADS):
                    ld_select_tid, _, _ = tla.arch.thread_idx()
                    if ld_select_tid == 0:
                        for ld_bin in tla.range(0, N_BINS, 1):
                            hist_t[ld_bin] = tla.Int32(0)
                        for ld_scan in tla.range(0, merge_len, 1):
                            ld_skey = tla.Int32(merge_t[ld_scan])
                            ld_hi = ld_skey >> 8
                            hist_t[ld_hi] = hist_t[ld_hi] + tla.Int32(1)
                        ld_running = tla.Int32(0)
                        for ld_bin2 in tla.range(0, N_BINS, 1):
                            ld_running = ld_running + hist_t[ld_bin2]
                            cdf_t[ld_bin2] = ld_running
                        ld_total = ld_running
                        ld_rank = ld_total - tla.Int32(topk) + 1
                        ld_target = tla.Int32(-1)
                        ld_prev = tla.Int32(0)
                        for ld_bin3 in tla.range(0, N_BINS, 1):
                            if ld_target < 0 and cdf_t[ld_bin3] >= ld_rank:
                                ld_target = ld_bin3
                                if ld_bin3 > 0:
                                    ld_prev = cdf_t[ld_bin3 - 1]
                        ld_htotal = ld_total - ld_prev
                        for ld_bin4 in tla.range(0, N_BINS, 1):
                            hist_t[ld_bin4] = tla.Int32(0)
                        for ld_scan2 in tla.range(0, merge_len, 1):
                            ld_skey2 = tla.Int32(merge_t[ld_scan2])
                            if (ld_skey2 >> 8) == ld_target:
                                ld_lo = ld_skey2 & tla.Int32(255)
                                hist_t[ld_lo] = hist_t[ld_lo] + tla.Int32(1)
                        ld_lorun = tla.Int32(0)
                        ld_lorank = ld_rank - ld_prev
                        ld_low = tla.Int32(-1)
                        ld_loprev = tla.Int32(0)
                        ld_locdf = tla.Int32(0)
                        for ld_bin5 in tla.range(0, N_BINS, 1):
                            ld_lorun = ld_lorun + hist_t[ld_bin5]
                            if ld_low < 0 and ld_lorun >= ld_lorank:
                                ld_low = ld_bin5
                                ld_loprev = ld_lorun - hist_t[ld_bin5]
                                ld_locdf = ld_lorun
                        ld_gt = (
                            ld_total
                            - (ld_prev + ld_htotal)
                            + (ld_htotal - ld_locdf)
                        )
                        ld_kth = (ld_target << 8) | ld_low
                        ld_quota = tla.Int32(topk) - ld_gt
                        ld_gtw = tla.Int32(0)
                        ld_eqw = tla.Int32(0)
                        for ld_scan3 in tla.range(0, merge_len, 1):
                            ld_ckey = tla.Int32(merge_t[ld_scan3])
                            if ld_ckey > ld_kth:
                                selected_t[ld_gtw] = tla.Int16(ld_scan3)
                                ld_gtw = ld_gtw + tla.Int32(1)
                            else:
                                if ld_ckey == ld_kth and ld_eqw < ld_quota:
                                    selected_t[ld_gt + ld_eqw] = tla.Int16(
                                        ld_scan3
                                    )
                                    ld_eqw = ld_eqw + tla.Int32(1)
                tla.pipe_barrier(tla.pipes.ALL)

                # Carry keys and original Int64 indices for the next round.
                with tla.vec.func(mode="simt", thread_block_dim=SIMT_THREADS):
                    ld_map_tid, _, _ = tla.arch.thread_idx()
                    for ld_map in tla.range(ld_map_tid, topk, SIMT_THREADS):
                        ld_pos = selected_t[ld_map].to(tla.Int32)
                        carry_key_t[ld_map] = merge_t[ld_pos]
                        ld_index_out = tla.Int64(-1)
                        if use_carry and ld_pos < topk_pad:
                            if ld_pos < topk:
                                ld_index_out = carry_idx_t[
                                    read_slot * topk_pad + ld_pos
                                ]
                        else:
                            ld_rel = ld_pos - prefix
                            ld_src_part = ld_rel // topk
                            ld_src_elem = ld_rel - ld_src_part * topk
                            ld_src2 = (
                                (part_base + tla.Int64(part_begin + ld_src_part))
                                * tla.Int64(6)
                                + group_row
                            ).to(tla.Int32)
                            ld_index_out = partial_idx[ld_src2, ld_src_elem]
                        carry_idx_t[write_slot * topk_pad + ld_map] = ld_index_out
                tla.pipe_barrier(tla.pipes.ALL)

            # Rows with no LD parts are either direct local-TopK output or
            # padding; the host pre-fills them and this kernel must not touch
            # them.
            if actual_parts > 0:
                final_slot = (n_rounds - 1) % 2
                row_offset = offsets[row]
                with tla.vec.func(mode="simt", thread_block_dim=SIMT_THREADS):
                    ld_out_tid, _, _ = tla.arch.thread_idx()
                    for ld_out in tla.range(ld_out_tid, topk, SIMT_THREADS):
                        ld_final_idx = carry_idx_t[final_slot * topk_pad + ld_out]
                        out_idx[row, ld_out] = tla.Int64(-1)
                        out_val[row, ld_out] = bf16_neg_inf
                        if ld_final_idx >= tla.Int64(0):
                            out_idx[row, ld_out] = ld_final_idx + row_offset
                            ld_out_key = tla.Int32(carry_key_t[ld_out])
                            ld_out_bits = tla.Int32(0)
                            if ld_out_key >= 32768:
                                ld_out_bits = ld_out_key - 32768
                            else:
                                ld_out_bits = 65535 - ld_out_key
                            out_val[row, ld_out] = tla.Int16(ld_out_bits).bitcast(
                                tla.BFloat16
                            )
                tla.pipe_barrier(tla.pipes.ALL)


def _validate(rows: int, topk: int, max_parts: int, parts_per_round: int) -> None:
    if rows < 1:
        raise ValueError("rows must be positive")
    if not 1 <= topk <= MAX_TOPK:
        raise ValueError(f"topk must be in [1,{MAX_TOPK}]")
    if max_parts < 1:
        raise ValueError("max_parts must be positive")
    if parts_per_round < 1:
        raise ValueError("parts_per_round must be positive")
    if _topk_pad(topk) + parts_per_round * topk > 32767:
        raise ValueError("merge positions exceed Int16; reduce parts_per_round")
    estimate = estimate_ld_merge_ub(topk, parts_per_round)
    if estimate > UB_LIMIT_BYTES:
        raise ValueError(
            f"UB estimate {estimate} exceeds {UB_LIMIT_BYTES} for topk={topk}, "
            f"parts_per_round={parts_per_round}"
        )


def compile_qli_v2_ld_merge_slots(
    partial_idx_t,
    partial_bits_t,
    ld_base_t,
    ld_parts_t,
    ld_m_t,
    offsets_t,
    out_idx_t,
    out_val_t,
    rows,
    topk,
    max_parts,
    slot_rows,
    *,
    parts_per_round=None,
):
    """Compile the strict slot-layout LD carry-merge kernel."""
    rows, topk, max_parts, slot_rows = (
        int(rows), int(topk), int(max_parts), int(slot_rows)
    )
    if parts_per_round is None:
        parts_per_round = choose_parts_per_round(topk)
    parts_per_round = int(parts_per_round)
    _validate(rows, topk, max_parts, parts_per_round)
    artifact = compile_with_cache_lock(
        qli_v2_ld_merge_slots,
        partial_idx_t,
        partial_bits_t,
        ld_base_t,
        ld_parts_t,
        ld_m_t,
        offsets_t,
        out_idx_t,
        out_val_t,
        rows,
        topk,
        max_parts,
        parts_per_round,
        slot_rows,
        options=_COMPILE_OPTIONS,
    )
    ub = artifact.get_kernel_ub_size()
    if ub > UB_LIMIT_BYTES:
        raise RuntimeError(f"compiled UB {ub} exceeds {UB_LIMIT_BYTES}")
    return artifact


__all__ = [
    "MAX_TOPK",
    "UB_LIMIT_BYTES",
    "choose_parts_per_round",
    "estimate_ld_merge_ub",
    "qli_v2_ld_merge_slots",
    "compile_qli_v2_ld_merge_slots",
]
