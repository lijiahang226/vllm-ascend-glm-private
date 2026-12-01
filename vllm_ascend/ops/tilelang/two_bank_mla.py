# SPDX-License-Identifier: Apache-2.0

import math

import torch

from .two_bank_mla_config import (
    ALL_ROWS,
    BF16_DMA_ALIGNMENT,
    COMPENSATED_GEOMETRY,
    COMPLETE_ROWS,
    DIRECT_FP8_PAGE_SIZE,
    DIRECT_FP8_QUANT_BLOCK,
    DIRECT_FP8_ROW_BYTES,
    DIRECT_FP8_TOPK,
    DIRECT_FP8_WINDOW,
    LATENT_DIM_LIMIT,
    MAX_ACTIVE_BLOCKS,
    MAX_PACKED_DMA_BYTES,
    MAX_TRIM_TOPK,
    MIN_TP1_COMPENSATED_TOKENS,
    MIN_TP1_COMPENSATED_TOPK,
    MIN_TRIM_TOPK,
    PARTIAL_ROWS,
    PIPELINE_CHANNEL_TILE,
    QUANT_KEY_TILE,
    REUSE_HEAD_TILE,
    ROPE_DIM_LIMIT,
    WIDE_HEAD_TILE,
    select_head_tile,
    select_split_count,
)


def _use_pipelined_c8(q_latent, q_rope, head_tile, splits, formats, use_dma, quant_block_size):
    return (
        head_tile == WIDE_HEAD_TILE
        and q_latent.shape[1] % head_tile == 0
        and splits == 1
        and all(fmt != "c16" for fmt in formats)
        and all(use_dma)
        and quant_block_size % PIPELINE_CHANNEL_TILE == 0
        and q_latent.shape[-1] % PIPELINE_CHANNEL_TILE == 0
        and q_rope.shape[-1] > 0
        and q_rope.shape[-1] % PIPELINE_CHANNEL_TILE == 0
        and q_latent.dtype == torch.bfloat16
        and all(
            value.stride(-1) == 1
            and value.storage_offset() % BF16_DMA_ALIGNMENT == 0
            and value.stride(1) >= value.shape[-1]
            and value.stride(1) % BF16_DMA_ALIGNMENT == 0
            and value.stride(0) % BF16_DMA_ALIGNMENT == 0
            for value in (q_latent, q_rope)
        )
    )


def two_bank_mla_tilelang(
    q_latent: torch.Tensor,
    q_rope: torch.Tensor,
    first_cache: tuple[torch.Tensor, ...],
    local_cache: tuple[torch.Tensor, ...],
    first_indices: torch.Tensor,
    block_table: torch.Tensor,
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    window: int,
    scale: float,
    local_block_table: torch.Tensor | None = None,
    *,
    quant_block_size: int | None = None,
    query_positions: torch.Tensor | None = None,
    physical_history: bool = False,
) -> torch.Tensor:
    """Attend jointly to indexed global KV and causal window KV on Ascend 950.

    Each read-only bank independently contains BF16/FP16 (latent, RoPE)
    tensors or one native SFA FP8 E4M3FN/INT8 packed tensor. C8 rows contain
    latent payload bytes, BF16 RoPE bytes, then FP32 scales per
    quant_block_size latent channels. C8 is decoded on chip; softmax and
    accumulation use FP32. Caches have shape
    [pages, page_size, 1, channels] and support arbitrary strides.
    Tables use absolute logical page IDs;
    the local table must retain every query's window throughout this call.
    Metadata values follow vLLM's packed-query contract: starts begins at zero,
    ends at the actual token count, and seq_lens includes this step's queries.
    Rows beyond the final start offset or with zero seq_lens produce zero output.
    query_positions supplies live absolute positions for PCP's noncontiguous queries.
    With physical_history, each history page is one packed FP8 row and
    first_indices address those rows directly. Only the window uses a page table.
    """
    if type(window) is not int or window <= 0:
        raise ValueError("window must be a positive integer")
    if type(scale) not in (int, float) or not math.isfinite(scale):
        raise ValueError("scale must be finite")
    if q_latent.ndim != 3 or q_rope.ndim != 3 or q_rope.shape[:2] != q_latent.shape[:2]:
        raise ValueError("queries must have matching [tokens, heads, channels] shapes")
    tokens, heads, latent_dim = q_latent.shape
    rope_dim = q_rope.shape[-1]
    if heads < 1 or not 1 <= latent_dim <= LATENT_DIM_LIMIT or not 0 <= rope_dim <= ROPE_DIM_LIMIT:
        raise ValueError("expected heads > 0, latent_dim in [1, 512], and rope_dim in [0, 128]")
    if q_latent.dtype not in (torch.bfloat16, torch.float16) or q_rope.dtype != q_latent.dtype:
        raise ValueError("queries must use one BF16 or FP16 dtype")
    if len(first_cache) not in (1, 2) or len(local_cache) not in (1, 2):
        raise ValueError("each KV bank must contain one packed tensor or latent and RoPE tensors")
    packed = len(first_cache) == 1 or len(local_cache) == 1
    if packed and (type(quant_block_size) is not int or quant_block_size <= 0 or latent_dim % quant_block_size):
        raise ValueError("C8 quant_block_size must be a positive divisor of latent_dim")
    if physical_history and any(
        len(bank) != 1 or bank[0].dtype != torch.float8_e4m3fn for bank in (first_cache, local_cache)
    ):
        raise ValueError("Physical history requires two packed FP8 banks")
    paged = local_cache[0] if physical_history else first_cache[0]
    page_size = paged.shape[1] if paged.ndim == 4 else 0
    if page_size <= 0:
        raise ValueError("KV caches must have a positive page size")
    history_page_size = 1 if physical_history else page_size
    for bank, bank_page_size in ((first_cache, history_page_size), (local_cache, page_size)):
        if any(component.ndim != 4 for component in bank):
            raise ValueError("KV caches must have shape [pages, page_size, 1, channels]")
        pages = bank[0].shape[0]
        if len(bank) == 1:
            row_bytes = latent_dim + 2 * rope_dim + 4 * (latent_dim // quant_block_size)
            if bank[0].shape != (pages, bank_page_size, 1, row_bytes) or bank[0].dtype not in (
                torch.float8_e4m3fn,
                torch.int8,
            ):
                raise ValueError("C8 cache must use the native packed SFA FP8 E4M3FN or INT8 layout")
        else:
            for component, channels in zip(bank, (latent_dim, rope_dim)):
                if component.shape != (pages, page_size, 1, channels) or component.dtype != q_latent.dtype:
                    raise ValueError("KV cache shapes and dtypes must match the queries and page size")
        if tokens and pages == 0:
            raise ValueError("nonempty queries require nonempty KV banks")
    if local_block_table is None:
        local_block_table = block_table
    if seq_lens.ndim != 1 or query_start_loc.shape != (seq_lens.numel() + 1,):
        raise ValueError("query_start_loc must have one more entry than seq_lens")
    requests = seq_lens.numel()
    if tokens and requests == 0:
        raise ValueError("nonempty queries require request metadata")
    for table in (block_table, local_block_table):
        if table.ndim != 2 or table.shape[0] != requests or (tokens and table.shape[1] == 0):
            raise ValueError("block tables must have shape [requests, logical_pages]")
    if first_indices.ndim == 3:
        if first_indices.shape[1] != 1:
            raise ValueError("sparse indices must have a singleton KV-head dimension")
    elif first_indices.ndim != 2:
        raise ValueError("sparse indices must have shape [tokens, k] or [tokens, 1, k]")
    if first_indices.shape[0] != tokens:
        raise ValueError("sparse indices must contain one row per query token")
    metadata = (first_indices, block_table, local_block_table, query_start_loc, seq_lens)
    if any(value.dtype not in (torch.int32, torch.int64) for value in metadata):
        raise ValueError("attention metadata must use int32 or int64")
    if query_positions is not None and (
        query_positions.shape != (tokens,) or query_positions.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError("query_positions must contain one int32 or int64 absolute position per query")
    tensors = (q_rope, *first_cache, *local_cache, *metadata)
    if query_positions is not None:
        tensors = (*tensors, query_positions)
    if any(value.device != q_latent.device for value in tensors):
        raise ValueError("queries, caches and metadata must be on the same device")
    output = torch.empty(q_latent.shape, dtype=q_latent.dtype, device=q_latent.device)
    if tokens == 0:
        return output
    if q_latent.device.type != "npu":
        raise ValueError("TileLang two-bank MLA requires an Ascend 950 NPU")

    banks, formats, use_dma = [], [], []
    for bank in (first_cache, local_cache):
        if len(bank) == 1:
            raw = bank[0].view(torch.uint8)
            rotary = q_latent.as_strided((*raw.shape[:3], max(rope_dim, 1)), (0, 0, 0, 0))
            banks.append((raw, rotary))
            formats.append("fp8" if bank[0].dtype == torch.float8_e4m3fn else "int8")
            use_dma.append(raw.stride(-1) == 1 and raw.shape[-1] <= MAX_PACKED_DMA_BYTES)
        else:
            latent, rotary = bank
            if rope_dim == 0:
                rotary = q_latent.as_strided((*latent.shape[:3], 1), (0, 0, 0, 0))
            banks.append((latent, rotary))
            formats.append("c16")
            use_dma.append(latent.stride(-1) == 1 and (rope_dim == 0 or rotary.stride(-1) == 1))
    if rope_dim == 0:
        q_rope = q_latent.as_strided((tokens, heads, 1), (0, 0, 0))
    topk = first_indices.shape[-1]
    # Positive-extent aliases avoid zero-sized TileLang buffer layouts.
    indices = first_indices.squeeze(1) if first_indices.ndim == 3 else first_indices
    if topk == 0:
        indices = torch.empty((1, 1), dtype=first_indices.dtype, device=q_latent.device).expand(tokens, 1)
    explicit_positions = query_positions is not None
    positions = query_positions if explicit_positions else seq_lens[:1]
    position_dtype = str(positions.dtype).removeprefix("torch.")
    if (
        not physical_history
        and tokens >= MAX_ACTIVE_BLOCKS
        and heads == REUSE_HEAD_TILE
        and (latent_dim, rope_dim) == COMPENSATED_GEOMETRY
        and topk == DIRECT_FP8_TOPK
        and window == DIRECT_FP8_WINDOW
        and page_size == DIRECT_FP8_PAGE_SIZE
        and quant_block_size == DIRECT_FP8_QUANT_BLOCK
        and formats == ["fp8", "fp8"]
        and all(bank[0].is_contiguous() and bank[0].storage_offset() % 4 == 0 for bank in (first_cache, local_cache))
        and _use_pipelined_c8(q_latent, q_rope, WIDE_HEAD_TILE, 1, formats, use_dma, quant_block_size)
    ):
        from .two_bank_mla_fp8_kernel import prepare_fp8_metadata, two_bank_mla_fp8_kernel

        metadata_width = topk + window
        slots = torch.empty((tokens, metadata_width), dtype=torch.int32, device=q_latent.device)
        mask = torch.empty_like(slots)
        scales = torch.empty(
            (tokens, latent_dim // quant_block_size, metadata_width), dtype=torch.float32, device=q_latent.device
        )
        limits = torch.empty((tokens,), dtype=torch.int32, device=q_latent.device)
        global_cache = banks[0][0].view(-1, DIRECT_FP8_ROW_BYTES)
        local_cache_rows = banks[1][0].view(-1, DIRECT_FP8_ROW_BYTES)
        index_dtypes = tuple(str(value.dtype).removeprefix("torch.") for value in metadata)
        prepare_fp8_metadata(topk, window, page_size, index_dtypes, explicit_positions, position_dtype)(
            global_cache.view(torch.float32),
            local_cache_rows.view(torch.float32),
            indices,
            block_table,
            local_block_table,
            query_start_loc,
            seq_lens,
            positions,
            slots,
            mask,
            scales,
            limits,
        )
        two_bank_mla_fp8_kernel(topk, window, float(scale))(
            q_latent,
            q_rope,
            global_cache,
            local_cache_rows,
            slots,
            mask,
            scales,
            limits,
            output,
        )
        return output
    splits = select_split_count(tokens, heads, topk, window, packed)
    small_tp1_compensated = (
        MIN_TP1_COMPENSATED_TOKENS <= tokens < MAX_ACTIVE_BLOCKS
        and heads == REUSE_HEAD_TILE
        and (latent_dim, rope_dim) == COMPENSATED_GEOMETRY
        and topk >= MIN_TP1_COMPENSATED_TOPK
        and _use_pipelined_c8(q_latent, q_rope, WIDE_HEAD_TILE, 1, formats, use_dma, quant_block_size)
    )
    if small_tp1_compensated:
        splits = 1
    state = torch.empty(
        (tokens, splits, heads, latent_dim + 2) if splits > 1 else (1, 1, 1, 1),
        dtype=torch.float32,
        device=q_latent.device,
    )
    dtype = str(q_latent.dtype).removeprefix("torch.")
    index_dtypes = tuple(str(value.dtype).removeprefix("torch.") for value in metadata)
    from .two_bank_mla_kernel import index_limits, merge_parts, two_bank_mla_kernel

    head_tile = select_head_tile(tokens, heads, all(fmt != "c16" for fmt in formats))
    pipelined = small_tp1_compensated or _use_pipelined_c8(
        q_latent, q_rope, head_tile, splits, formats, use_dma, quant_block_size
    )
    compensated = small_tp1_compensated or (
        pipelined
        and (latent_dim, rope_dim) == COMPENSATED_GEOMETRY
        and tokens >= MAX_ACTIVE_BLOCKS
        and heads % REUSE_HEAD_TILE == 0
    )
    if compensated:
        head_tile = REUSE_HEAD_TILE
    extra_metadata = ()
    if (
        compensated
        and heads == REUSE_HEAD_TILE
        and tokens >= MAX_ACTIVE_BLOCKS
        and topk >= MIN_TRIM_TOPK
        and all(f == "int8" for f in formats)
    ):
        from .two_bank_mla_kernel import prepare_metadata

        metadata_width = (math.ceil(topk / QUANT_KEY_TILE) + math.ceil(window / QUANT_KEY_TILE)) * QUANT_KEY_TILE
        prepared_pages = torch.empty((tokens, metadata_width), dtype=torch.int64, device=q_latent.device)
        prepared_offsets = torch.empty((tokens, metadata_width), dtype=torch.int32, device=q_latent.device)
        prepared_mask = torch.empty_like(prepared_offsets)
        prepare_metadata(
            topk,
            window,
            page_size,
            index_dtypes,
            banks[0][0].shape[0],
            banks[1][0].shape[0],
            explicit_positions,
            position_dtype,
        )(
            indices,
            block_table,
            local_block_table,
            query_start_loc,
            seq_lens,
            positions,
            prepared_pages,
            prepared_offsets,
            prepared_mask,
        )
        extra_metadata = (prepared_pages, prepared_offsets, prepared_mask)
    trim_keys = pipelined and tokens >= MAX_ACTIVE_BLOCKS and MIN_TRIM_TOPK <= topk <= MAX_TRIM_TOPK
    if trim_keys:
        limits = torch.empty((tokens,), dtype=torch.int32, device=q_latent.device)
        index_limits(topk, index_dtypes[0])(indices, limits)
    else:
        limits = state.view(torch.int32).reshape(-1)[:1]
    # Keep the static pipeline for complete rows; each pass owns disjoint output rows.
    for trim_mode in (COMPLETE_ROWS, PARTIAL_ROWS) if trim_keys else (ALL_ROWS,):
        kernel = two_bank_mla_kernel(
            heads,
            latent_dim,
            rope_dim,
            topk,
            window,
            page_size,
            float(scale),
            dtype,
            index_dtypes,
            splits,
            tuple(formats),
            tuple(use_dma),
            quant_block_size if packed else latent_dim,
            head_tile,
            pipelined,
            trim_mode,
            compensated,
            prepared_metadata=bool(extra_metadata),
            explicit_positions=explicit_positions,
            position_dtype=position_dtype,
            physical_history=physical_history,
        )
        kernel(
            q_latent,
            q_rope,
            *banks[0],
            *banks[1],
            indices,
            block_table,
            local_block_table,
            query_start_loc,
            seq_lens,
            positions,
            limits,
            state,
            output,
            *extra_metadata,
        )
    if splits > 1:
        merge_parts(heads, latent_dim, splits, dtype)(state, output)
    return output
