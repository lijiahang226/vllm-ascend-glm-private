# ruff: noqa
# Distributed under the CANN Open Software License Agreement Version 2.0.
# See LICENSE in this directory.
from .qsfa_phased_tiles_wide_address import (
    HEAD_DIM,
    NPU_ARCH,
    Q_ROWS,
    ROPE_DIM,
    _EXECUTOR_CACHE,
    _EXECUTOR_CACHE_LIMIT,
    _MODE2_MAX_PAGES_PER_SEQ,
    _MODE2_PAGE_SIZE,
    _MODE2_QUERY_DIM,
    _MODE2_RECORD_BYTES,
    _MODE2_TOPK,
    _build_cu,
    _build_cu_impl,
    _check_tensor,
    _cube_cores,
    _dummy,
    _zero_len,
    launch_args,
    sparse_flash_mla_quant_mode2_kernel,
    tla,
    torch,
)


def _run_quant_mode2(
    q,
    kv,
    indices,
    table,
    cu_q,
    q_lengths,
    kv_lengths,
    topk,
    sinks,
    scale,
    mask,
    want_lse,
    packed_causal_topk,
    query_offsets_cpu=None,
):
    _check_tensor("q", q, torch.bfloat16, 3)
    if tuple(q.shape[1:]) != (Q_ROWS, _MODE2_QUERY_DIM):
        raise ValueError("quant_mode=2 requires BF16 q [T, 64, 576]")
    if (
        kv is None
        or kv.dtype not in (torch.uint8, torch.float8_e4m3fn)
        or kv.ndim != 4
        or tuple(kv.shape[1:]) != (_MODE2_PAGE_SIZE, 1, _MODE2_RECORD_BYTES)
        or not kv.is_contiguous()
        or not 0 < kv.shape[0] < (1 << 32) // _MODE2_PAGE_SIZE
    ):
        raise ValueError(
            "quant_mode=2 requires contiguous FP8/uint8 ori_kv [pages, 128, 1, 656]"
        )
    _check_tensor("ori_block_table", table, torch.int32, 2)
    batch, width = table.shape
    if not 0 < width <= _MODE2_MAX_PAGES_PER_SEQ:
        raise ValueError("quant_mode=2 requires 1–1024 page-table columns")
    _check_tensor("seqused_ori_kv", kv_lengths, torch.int32, 1)
    if kv_lengths.numel() != batch:
        raise ValueError("seqused_ori_kv must have one length per sequence")
    rows = q.shape[0]
    _check_tensor("ori_sparse_indices", indices, torch.int32)
    if tuple(indices.shape) not in ((rows, _MODE2_TOPK), (rows, 1, _MODE2_TOPK)):
        raise ValueError(
            "quant_mode=2 requires ori_sparse_indices [T, 2048] or [T, 1, 2048]"
        )
    if topk is not None:
        _check_tensor("ori_topk_length", topk, torch.int32)
        if tuple(topk.shape) not in ((rows,), (rows, 1)):
            raise ValueError("ori_topk_length must have one length per query")
    if sinks is not None:
        _check_tensor("sinks", sinks, torch.float32, 1)
        if sinks.numel() != Q_ROWS:
            raise ValueError("sinks must have one value per query head")
    if cu_q is not None:
        _check_tensor("cu_seqlens_q", cu_q, torch.int32, 1)
        if cu_q.numel() != batch + 1:
            raise ValueError("cu_seqlens_q must have B+1 offsets, starting at zero")
    else:
        _check_tensor("seqused_q", q_lengths, torch.int32, 1)
        if q_lengths.numel() != batch:
            raise ValueError("seqused_q must have one length per sequence")
    device = q.device
    if device.type != "npu" or any(
        tensor is not None and tensor.device != device
        for tensor in (kv, indices, table, cu_q, q_lengths, kv_lengths, topk, sinks)
    ):
        raise ValueError("quant_mode=2 inputs must be on the same NPU device")
    if query_offsets_cpu is not None:
        if cu_q is None or len(query_offsets_cpu) != batch + 1:
            raise ValueError('Host QSFA offsets require matching device offsets')
        offsets = query_offsets_cpu
    elif cu_q is None:
        cu_q, offsets = _build_cu_impl(None, q_lengths, batch, None, device)
    else:
        cu_q, offsets = _build_cu(cu_q, None, batch, None, device)
    if (
        offsets[0] != 0
        or offsets[-1] != rows
        or any(a > b for a, b in zip(offsets, offsets[1:]))
    ):
        raise ValueError("query offsets must be nondecreasing and span all T rows")
    q_span = (
        offsets[1]
        if batch and all(offset == i * offsets[1] for i, offset in enumerate(offsets))
        else 0
    )
    out = torch.empty((rows, Q_ROWS, HEAD_DIM), dtype=q.dtype, device=device)
    lse = (
        torch.empty((1, rows, Q_ROWS), dtype=torch.float32, device=device)
        if want_lse
        else _zero_len(device)
    )
    if rows == 0:
        return out, lse
    scale = HEAD_DIM**-0.5 if scale is None else float(scale)
    # The kernel uses flat pointers and receives the live extents at launch.
    # Changing batch size, KV pool size or page-table width reuses the executable.
    dummy = _dummy(device, torch.float32) if sinks is None or not want_lse else None
    cores = _cube_cores(device)
    blocks = min(cores, rows)
    waves = (rows + blocks - 1) // blocks
    packed_lengths = (
        packed_causal_topk
        and mask == 3
        and topk is None
        and (rows >= 1024 or width * _MODE2_PAGE_SIZE < _MODE2_TOPK)
        and width * _MODE2_PAGE_SIZE < (q_span or rows) + _MODE2_TOPK
        and width <= 80
    )
    stream_queries = topk is None and not packed_lengths and waves >= 2
    # Start dequantization sooner on lightly occupied single waves.
    split_startup = (waves == 1 and rows < cores) or (packed_lengths and batch == 1)
    # Two waves reuse cached KV. Longer streams bypass L2 for the sparse gathers.
    bypass_kv_cache = stream_queries and waves >= 3
    if stream_queries:
        # Use the fewest cores that can finish in the same number of waves.
        blocks = (rows + waves - 1) // waves
    # Shorten the initial decode for single waves with the full TOPK.
    # Two waves benefit from predicated casts while the Cube grid has spare capacity.
    full_topk_single_wave = topk is None and waves == 1
    light_two_wave = stream_queries and waves == 2 and 4 * blocks <= 3 * cores
    masked_cast = (
        full_topk_single_wave or light_two_wave or (packed_lengths and batch == 1)
    )
    mixed_kv_cache = stream_queries and waves == 2 and not light_two_wave
    # Moving address arithmetic to Vector helps when the sparse read is
    # latency-bound. A fuller grid benefits more from the shorter resolver.
    pair_descriptors = (
        topk is None
        and (
            packed_lengths
            or split_startup
            or (light_two_wave and 3 * blocks <= 2 * cores)
        )
        and kv.shape[0] * _MODE2_PAGE_SIZE * (_MODE2_RECORD_BYTES // 16) <= (1 << 31)
    )
    # All bytes of the invalid descriptor are 0xff. The record pack can
    # test its highest byte directly when live physical rows stay below it.
    descriptor_mask = (
        not pair_descriptors and (packed_lengths or mixed_kv_cache or bypass_kv_cache)
    ) and kv.shape[0] * _MODE2_PAGE_SIZE <= 0xFF000000
    guard_ws = torch.empty((blocks, 16), dtype=torch.float32, device=device)
    inputs = (
        q,
        kv.view(torch.uint8),
        indices,
        table,
        cu_q,
        kv_lengths,
        topk if topk is not None else kv_lengths,
        sinks if sinks is not None else dummy,
        out,
        lse if want_lse else dummy,
        guard_ws,
    )
    scalars = (
        tla.Float32(scale),
        tla.Int32(rows),
        tla.Int32(batch),
        tla.Int32(q_span),
        tla.Int32(kv.shape[0]),
        tla.Int32(width),
    )
    constants = (
        mask == 3,
        sinks is not None,
        topk is not None or packed_lengths,
        bool(want_lse),
        stream_queries,
        waves == 1,
        bypass_kv_cache,
        packed_lengths
        or (stream_queries and (waves <= 2 or (q_span or rows) >= 1024)),
        split_startup,
        masked_cast,
        mixed_kv_cache,
        pair_descriptors,
        descriptor_mask,
        packed_lengths,
    )
    key = (id(sparse_flash_mla_quant_mode2_kernel), str(device), constants)
    executor, args = launch_args(
        _EXECUTOR_CACHE, key, sparse_flash_mla_quant_mode2_kernel, inputs,
        scalars, constants, NPU_ARCH, _EXECUTOR_CACHE_LIMIT,
    )
    if packed_lengths and batch > 1 and not want_lse and sinks is None and q_span > width * _MODE2_PAGE_SIZE:
        # Each slice is contiguous. The attention kernel writes the entire suffix.
        empty_rows = q_span - width * _MODE2_PAGE_SIZE
        for base in range(0, rows, q_span):
            out[base:base + empty_rows].zero_()
    executor(*args, block_num=blocks)
    if (
        packed_lengths
        and batch == 1
        and not want_lse
        and sinks is None
        and rows > width * _MODE2_PAGE_SIZE
    ):
        out[: rows - width * _MODE2_PAGE_SIZE].zero_()
    return out, lse


def run(
    q,
    quant_mode,
    ori_kv=None,
    cmp_kv=None,
    ori_sparse_indices=None,
    cmp_sparse_indices=None,
    ori_block_table=None,
    cmp_block_table=None,
    cu_seqlens_q=None,
    cu_seqlens_ori_kv=None,
    cu_seqlens_cmp_kv=None,
    seqused_q=None,
    seqused_ori_kv=None,
    seqused_cmp_kv=None,
    cmp_residual_kv=None,
    ori_topk_length=None,
    cmp_topk_length=None,
    sinks=None,
    metadata=None,
    rope_head_dim=None,
    softmax_scale=None,
    cmp_ratio=1,
    ori_mask_mode=0,
    cmp_mask_mode=0,
    ori_win_left=-1,
    ori_win_right=-1,
    layout_q="BSND",
    layout_kv="BSND",
    topk_value_mode=1,
    return_softmax_lse=False,
    packed_causal_topk=False,
    query_offsets_cpu=None,
):
    """Run quant_mode=2 on the current NPU stream.

    Mode 2 takes TND BF16 queries of width 576 and one paged FP8 KV head.
    Each 128-token page contains 656-byte records with 512 E4M3FN NoPE
    bytes, 64 BF16 RoPE values and four FP32 scales for 128 NoPE values each.
    Only the 512 NoPE values contribute to the output. The logical top-k
    indices may be padded with -1. Set packed_causal_topk only when valid
    entries occupy the first min(visible KV length, 2048) slots or fewer,
    with all remaining slots set to -1. TND query offsets include the initial zero.
    """
    if int(quant_mode) == 2:
        if layout_q != "TND" or layout_kv not in ("PA_BBND", "PA_BSND"):
            raise NotImplementedError("quant_mode=2 requires TND query and paged KV")
        if (
            any(
                tensor is not None
                for tensor in (
                    cmp_kv,
                    cmp_sparse_indices,
                    cmp_block_table,
                    cu_seqlens_cmp_kv,
                    seqused_cmp_kv,
                    cmp_residual_kv,
                    cmp_topk_length,
                )
            )
            or int(cmp_ratio) != 1
            or int(cmp_mask_mode) != 0
        ):
            raise NotImplementedError(
                "quant_mode=2 supports one original sparse KV input"
            )
        if int(ori_mask_mode) not in (0, 3) or int(topk_value_mode) != 1:
            raise NotImplementedError(
                "quant_mode=2 requires logical top-k and mask mode 0 or 3"
            )
        if rope_head_dim is not None and int(rope_head_dim) != ROPE_DIM:
            raise NotImplementedError("only rope_head_dim=64 is implemented")
        return _run_quant_mode2(
            q,
            ori_kv,
            ori_sparse_indices,
            ori_block_table,
            cu_seqlens_q,
            seqused_q,
            seqused_ori_kv,
            ori_topk_length,
            sinks,
            softmax_scale,
            int(ori_mask_mode),
            bool(return_softmax_lse),
            bool(packed_causal_topk), query_offsets_cpu,
        )
    raise NotImplementedError("this kernel implements quant_mode=2")
