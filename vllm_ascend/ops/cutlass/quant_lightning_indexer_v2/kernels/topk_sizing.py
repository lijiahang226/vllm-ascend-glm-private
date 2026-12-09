"""Per-row AIV radix TopK core ported from the cannBot QLI reference.

Only the local core algorithm lives here: no cache, streaming, byte fallback,
owner64 path, or DMA path.

One AIV owns a row and scans it in 16K trunks (or a smaller UB-bounded trunk
for topk=8192).  History is exactly ``topk`` entries in two alternating slots.

Selection semantics match ``QliRawTopKSelector``:

* BF16 values map to monotonic UINT16 keys;
* threshold rank is ascending ``valid_len - topk + 1``;
* a high-byte CDF picks the high bin, then a conditional low-byte CDF picks the
  low byte, so ``kth = (high << 8) | low``;
* emitted order is every ``key > kth`` in merge order followed by the first
  ``topk - count(gt)`` entries with ``key == kth`` in merge order.

The squeeze length is not read back.  Counts come from the two radix
histograms and compaction writes fixed slots directly.  This first version is a
scalar SIMT reference path: AIV threads cooperate on key construction and
history mapping, while histogram/prefix/compaction scans run on thread 0.  It
trades throughput for strict deterministic parity.

Global row bases and all external/history indices are Int64.
"""

from __future__ import annotations

import catlass.tla as tla

from vllm_ascend.ops.cutlass.compiler import compile_with_cache_lock


CHUNK = 128
N_BINS = 256
SIMT_THREADS = 256
UB_LIMIT_BYTES = 219136
MAX_TOPK = 8192
DEFAULT_TRUNK = 16384
TRUNK_CHOICES = (16384, 8192, 4096, 2048, 1024, 512, 256, 128)
_COMPILE_OPTIONS = "--npu-arch 3510"


def _align256(value: int) -> int:
    return (value + 255) // 256 * 256


def _topk_pad(topk: int) -> int:
    return (topk + 255) // 256 * 256


def estimate_local_topk_ub(topk: int, trunk: int) -> int:
    topk_pad = _topk_pad(topk)
    trunk_pad = (trunk + CHUNK - 1) // CHUNK * CHUNK
    allocations = (
        (topk_pad + trunk_pad) * 2,  # merge keys, UINT16
        2 * topk_pad * 2,  # history keys, two slots
        2 * topk_pad * 8,  # history indices, two Int64 slots
        (topk_pad + CHUNK) * 2,  # selected merge positions, Int16
        N_BINS * 4,  # radix histogram
        (N_BINS + 32) * 4,  # prefix / target scalars
    )
    return sum(_align256(size) for size in allocations)


def choose_local_trunk(topk: int) -> int:
    for trunk in TRUNK_CHOICES:
        if estimate_local_topk_ub(topk, trunk) <= UB_LIMIT_BYTES:
            return trunk
    raise ValueError(f"topk={topk} does not fit the {UB_LIMIT_BYTES} B UB budget")


@tla.kernel
def qli_v2_local_topk(
    scores: tla.Tensor,  # bf16 [rows, max_k]
    visible: tla.Tensor,  # int32 [rows]
    out_idx: tla.Tensor,  # int64 [rows, topk]
    out_val: tla.Tensor,  # bf16 [rows, topk]
    rows: tla.Constexpr[int],
    max_k: tla.Constexpr[int],
    topk: tla.Constexpr[int],
    trunk: tla.Constexpr[int],
) -> None:
    topk_pad = _topk_pad(topk)
    trunk_pad = (trunk + CHUNK - 1) // CHUNK * CHUNK
    merge_cap = topk_pad + trunk_pad

    merge_ub = tla.allocate(merge_cap, tla.UInt16, tla.AddressSpace.ub, 256)
    history_key_ub = tla.allocate(
        2 * topk_pad, tla.UInt16, tla.AddressSpace.ub, 256
    )
    history_idx_ub = tla.allocate(2 * topk_pad, tla.Int64, tla.AddressSpace.ub, 256)
    selected_pos_ub = tla.allocate(topk_pad + CHUNK, tla.Int16, tla.AddressSpace.ub, 256)
    hist_ub = tla.allocate(N_BINS, tla.Int32, tla.AddressSpace.ub, 256)
    cdf_ub = tla.allocate(N_BINS + 32, tla.Int32, tla.AddressSpace.ub, 256)

    merge_t = tla.make_tensor(
        merge_ub, tla.make_layout(tla.make_shape(merge_cap), tla.make_stride(1))
    )
    history_key_t = tla.make_tensor(
        history_key_ub,
        tla.make_layout(tla.make_shape(2 * topk_pad), tla.make_stride(1)),
    )
    history_idx_t = tla.make_tensor(
        history_idx_ub,
        tla.make_layout(tla.make_shape(2 * topk_pad), tla.make_stride(1)),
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
            vis = visible[row]
            if vis > max_k:
                vis = tla.Int32(max_k)
            if vis < 0:
                vis = tla.Int32(0)

            if vis <= topk:
                with tla.vec.func(mode="simt", thread_block_dim=SIMT_THREADS):
                    direct_tid, _, _ = tla.arch.thread_idx()
                    for direct_j in tla.range(direct_tid, topk, SIMT_THREADS):
                        out_idx[row, direct_j] = tla.Int64(-1)
                        out_val[row, direct_j] = bf16_neg_inf
                        if direct_j < vis:
                            out_idx[row, direct_j] = direct_j.to(tla.Int64)
                            out_val[row, direct_j] = scores[row, direct_j]
                tla.pipe_barrier(tla.pipes.ALL)
            else:
                trunk_count = (vis + trunk - 1) // trunk
                first_len = vis
                if first_len > trunk:
                    first_len = trunk

                # First trunk: encode scores to monotonic keys.
                with tla.vec.func(mode="simt", thread_block_dim=SIMT_THREADS):
                    first_key_tid, _, _ = tla.arch.thread_idx()
                    for first_pos in tla.range(first_key_tid, first_len, SIMT_THREADS):
                        first_raw = scores[row, first_pos].bitcast(tla.Int16)
                        first_bits = tla.Int32(first_raw) & tla.Int32(65535)
                        first_key = tla.Int32(0)
                        if first_bits >= 32768:
                            first_key = first_bits ^ tla.Int32(65535)
                        else:
                            first_key = first_bits ^ tla.Int32(32768)
                        merge_t[first_pos] = tla.Int16(first_key).bitcast(tla.UInt16)
                tla.pipe_barrier(tla.pipes.ALL)

                # Two-level radix and gt-first/eq-first fixed-slot compaction.
                with tla.vec.func(mode="simt", thread_block_dim=SIMT_THREADS):
                    first_select_tid, _, _ = tla.arch.thread_idx()
                    if first_select_tid == 0:
                        for first_bin in tla.range(0, N_BINS, 1):
                            hist_t[first_bin] = tla.Int32(0)
                        for first_scan in tla.range(0, first_len, 1):
                            first_skey = tla.Int32(merge_t[first_scan])
                            first_hi = first_skey >> 8
                            hist_t[first_hi] = hist_t[first_hi] + tla.Int32(1)
                        first_running = tla.Int32(0)
                        for first_bin2 in tla.range(0, N_BINS, 1):
                            first_running = first_running + hist_t[first_bin2]
                            cdf_t[first_bin2] = first_running
                        first_total = first_running
                        first_rank = first_total - tla.Int32(topk) + 1
                        first_target = tla.Int32(-1)
                        first_prev = tla.Int32(0)
                        for first_bin3 in tla.range(0, N_BINS, 1):
                            if first_target < 0 and cdf_t[first_bin3] >= first_rank:
                                first_target = first_bin3
                                if first_bin3 > 0:
                                    first_prev = cdf_t[first_bin3 - 1]
                        first_htotal = first_total - first_prev
                        for first_bin4 in tla.range(0, N_BINS, 1):
                            hist_t[first_bin4] = tla.Int32(0)
                        for first_scan2 in tla.range(0, first_len, 1):
                            first_skey2 = tla.Int32(merge_t[first_scan2])
                            if (first_skey2 >> 8) == first_target:
                                first_lo = first_skey2 & tla.Int32(255)
                                hist_t[first_lo] = hist_t[first_lo] + tla.Int32(1)
                        first_lorun = tla.Int32(0)
                        first_lorank = first_rank - first_prev
                        first_low = tla.Int32(-1)
                        first_loprev = tla.Int32(0)
                        first_locdf = tla.Int32(0)
                        for first_bin5 in tla.range(0, N_BINS, 1):
                            first_lorun = first_lorun + hist_t[first_bin5]
                            if first_low < 0 and first_lorun >= first_lorank:
                                first_low = first_bin5
                                first_loprev = first_lorun - hist_t[first_bin5]
                                first_locdf = first_lorun
                        first_gt = (
                            first_total
                            - (first_prev + first_htotal)
                            + (first_htotal - first_locdf)
                        )
                        first_kth = (first_target << 8) | first_low
                        first_quota = tla.Int32(topk) - first_gt
                        first_gtw = tla.Int32(0)
                        first_eqw = tla.Int32(0)
                        for first_scan3 in tla.range(0, first_len, 1):
                            first_ckey = tla.Int32(merge_t[first_scan3])
                            if first_ckey > first_kth:
                                selected_t[first_gtw] = tla.Int16(first_scan3)
                                first_gtw = first_gtw + tla.Int32(1)
                            else:
                                if (
                                    first_ckey == first_kth
                                    and first_eqw < first_quota
                                ):
                                    selected_t[first_gt + first_eqw] = tla.Int16(
                                        first_scan3
                                    )
                                    first_eqw = first_eqw + tla.Int32(1)
                tla.pipe_barrier(tla.pipes.ALL)

                with tla.vec.func(mode="simt", thread_block_dim=SIMT_THREADS):
                    first_map_tid, _, _ = tla.arch.thread_idx()
                    for first_map in tla.range(first_map_tid, topk, SIMT_THREADS):
                        first_mpos = selected_t[first_map].to(tla.Int32)
                        history_key_t[first_map] = merge_t[first_mpos]
                        history_idx_t[first_map] = first_mpos.to(tla.Int64)
                tla.pipe_barrier(tla.pipes.ALL)

                for trunk_idx in tla.range(1, trunk_count, 1):
                    parity = trunk_idx % 2
                    read_slot = 1 - parity
                    trunk_base = trunk_idx.to(tla.Int64) * tla.Int64(trunk)
                    trunk_len = vis - trunk_idx * trunk
                    if trunk_len > trunk:
                        trunk_len = trunk
                    merge_len = topk_pad + trunk_len

                    # Merge order is history first, then this contiguous trunk.
                    with tla.vec.func(mode="simt", thread_block_dim=SIMT_THREADS):
                        next_build_tid, _, _ = tla.arch.thread_idx()
                        for pad_pos in tla.range(next_build_tid, topk_pad, SIMT_THREADS):
                            merge_t[pad_pos] = tla.Int16(0).bitcast(tla.UInt16)
                        for hist_pos in tla.range(next_build_tid, topk, SIMT_THREADS):
                            merge_t[hist_pos] = history_key_t[
                                read_slot * topk_pad + hist_pos
                            ]
                        for trunk_pos in tla.range(next_build_tid, trunk_len, SIMT_THREADS):
                            global_pos = trunk_pos + trunk_idx * trunk
                            trunk_raw = scores[row, global_pos].bitcast(tla.Int16)
                            trunk_bits = tla.Int32(trunk_raw) & tla.Int32(65535)
                            trunk_key0 = tla.Int32(0)
                            if trunk_bits >= 32768:
                                trunk_key0 = trunk_bits ^ tla.Int32(65535)
                            else:
                                trunk_key0 = trunk_bits ^ tla.Int32(32768)
                            merge_t[topk_pad + trunk_pos] = tla.Int16(
                                trunk_key0
                            ).bitcast(tla.UInt16)
                    tla.pipe_barrier(tla.pipes.ALL)

                    with tla.vec.func(mode="simt", thread_block_dim=SIMT_THREADS):
                        next_select_tid, _, _ = tla.arch.thread_idx()
                        if next_select_tid == 0:
                            for next_bin in tla.range(0, N_BINS, 1):
                                hist_t[next_bin] = tla.Int32(0)
                            for next_scan in tla.range(0, merge_len, 1):
                                next_skey = tla.Int32(merge_t[next_scan])
                                next_hi = next_skey >> 8
                                hist_t[next_hi] = hist_t[next_hi] + tla.Int32(1)
                            next_running = tla.Int32(0)
                            for next_bin2 in tla.range(0, N_BINS, 1):
                                next_running = next_running + hist_t[next_bin2]
                                cdf_t[next_bin2] = next_running
                            next_total = next_running
                            next_rank = next_total - tla.Int32(topk) + 1
                            next_target = tla.Int32(-1)
                            next_prev = tla.Int32(0)
                            for next_bin3 in tla.range(0, N_BINS, 1):
                                if (
                                    next_target < 0
                                    and cdf_t[next_bin3] >= next_rank
                                ):
                                    next_target = next_bin3
                                    if next_bin3 > 0:
                                        next_prev = cdf_t[next_bin3 - 1]
                            next_htotal = next_total - next_prev
                            for next_bin4 in tla.range(0, N_BINS, 1):
                                hist_t[next_bin4] = tla.Int32(0)
                            for next_scan2 in tla.range(0, merge_len, 1):
                                next_skey2 = tla.Int32(merge_t[next_scan2])
                                if (next_skey2 >> 8) == next_target:
                                    next_lo = next_skey2 & tla.Int32(255)
                                    hist_t[next_lo] = hist_t[next_lo] + tla.Int32(1)
                            next_lorun = tla.Int32(0)
                            next_lorank = next_rank - next_prev
                            next_low = tla.Int32(-1)
                            next_loprev = tla.Int32(0)
                            next_locdf = tla.Int32(0)
                            for next_bin5 in tla.range(0, N_BINS, 1):
                                next_lorun = next_lorun + hist_t[next_bin5]
                                if next_low < 0 and next_lorun >= next_lorank:
                                    next_low = next_bin5
                                    next_loprev = next_lorun - hist_t[next_bin5]
                                    next_locdf = next_lorun
                            next_gt = (
                                next_total
                                - (next_prev + next_htotal)
                                + (next_htotal - next_locdf)
                            )
                            next_kth = (next_target << 8) | next_low
                            next_quota = tla.Int32(topk) - next_gt
                            next_gtw = tla.Int32(0)
                            next_eqw = tla.Int32(0)
                            for next_scan3 in tla.range(0, merge_len, 1):
                                next_ckey = tla.Int32(merge_t[next_scan3])
                                if next_ckey > next_kth:
                                    selected_t[next_gtw] = tla.Int16(next_scan3)
                                    next_gtw = next_gtw + tla.Int32(1)
                                else:
                                    if (
                                        next_ckey == next_kth
                                        and next_eqw < next_quota
                                    ):
                                        selected_t[next_gt + next_eqw] = tla.Int16(
                                            next_scan3
                                        )
                                        next_eqw = next_eqw + tla.Int32(1)
                    tla.pipe_barrier(tla.pipes.ALL)

                    with tla.vec.func(mode="simt", thread_block_dim=SIMT_THREADS):
                        next_map_tid, _, _ = tla.arch.thread_idx()
                        for next_map in tla.range(next_map_tid, topk, SIMT_THREADS):
                            next_pos = selected_t[next_map].to(tla.Int32)
                            history_key_t[parity * topk_pad + next_map] = merge_t[
                                next_pos
                            ]
                            if next_pos < topk_pad:
                                history_idx_t[
                                    parity * topk_pad + next_map
                                ] = history_idx_t[
                                    read_slot * topk_pad + next_pos
                                ]
                            else:
                                history_idx_t[
                                    parity * topk_pad + next_map
                                ] = trunk_base + (next_pos - topk_pad).to(tla.Int64)
                    tla.pipe_barrier(tla.pipes.ALL)

                final_slot = (trunk_count - 1) % 2
                with tla.vec.func(mode="simt", thread_block_dim=SIMT_THREADS):
                    final_tid, _, _ = tla.arch.thread_idx()
                    for out_j in tla.range(final_tid, topk, SIMT_THREADS):
                        out_idx[row, out_j] = history_idx_t[
                            final_slot * topk_pad + out_j
                        ]
                        out_key = tla.Int32(
                            history_key_t[final_slot * topk_pad + out_j]
                        )
                        out_bits = tla.Int32(0)
                        if out_key >= 32768:
                            out_bits = out_key - 32768
                        else:
                            out_bits = 65535 - out_key
                        out_val[row, out_j] = tla.Int16(out_bits).bitcast(
                            tla.BFloat16
                        )
                tla.pipe_barrier(tla.pipes.ALL)


def _validate(rows: int, max_k: int, topk: int, trunk: int) -> None:
    if rows < 1:
        raise ValueError("rows must be positive")
    if max_k < CHUNK or max_k % CHUNK:
        raise ValueError("max_k must be a positive multiple of 128")
    if not 1 <= topk <= MAX_TOPK:
        raise ValueError(f"topk must be in [1,{MAX_TOPK}]")
    if trunk < CHUNK or trunk % CHUNK or trunk > DEFAULT_TRUNK:
        raise ValueError("trunk must be a multiple of 128 in [128,16384]")
    estimate = estimate_local_topk_ub(topk, trunk)
    if estimate > UB_LIMIT_BYTES:
        raise ValueError(
            f"UB estimate {estimate} exceeds {UB_LIMIT_BYTES} for "
            f"topk={topk}, trunk={trunk}"
        )
    if _topk_pad(topk) + trunk > 32767:
        raise ValueError("merge positions exceed Int16; reduce trunk")


def compile_qli_v2_local_topk(
    scores_t,
    visible_t,
    out_idx_t,
    out_val_t,
    rows,
    max_k,
    topk,
    *,
    trunk=None,
):
    """Compile the per-row local TopK kernel.

    ``out_idx`` is Int64.  ``out_val`` is BF16; its raw bits can be passed to
    the LD merge module as UINT16 without conversion.
    """
    rows, max_k, topk = int(rows), int(max_k), int(topk)
    if trunk is None:
        trunk = choose_local_trunk(topk)
    trunk = int(trunk)
    _validate(rows, max_k, topk, trunk)
    artifact = compile_with_cache_lock(
        qli_v2_local_topk,
        scores_t,
        visible_t,
        out_idx_t,
        out_val_t,
        rows,
        max_k,
        topk,
        trunk,
        options=_COMPILE_OPTIONS,
    )
    ub = artifact.get_kernel_ub_size()
    if ub > UB_LIMIT_BYTES:
        raise RuntimeError(f"compiled UB {ub} exceeds {UB_LIMIT_BYTES}")
    return artifact


__all__ = [
    "MAX_TOPK",
    "DEFAULT_TRUNK",
    "UB_LIMIT_BYTES",
    "choose_local_trunk",
    "estimate_local_topk_ub",
    "qli_v2_local_topk",
    "compile_qli_v2_local_topk",
]
