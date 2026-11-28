# SPDX-License-Identifier: Apache-2.0

import math

import torch

CUBE_MAX_HEADS = 16


def two_bank_mla_tilelang(
    q_latent: torch.Tensor,
    q_rope: torch.Tensor,
    first_cache: tuple[torch.Tensor, torch.Tensor],
    local_cache: tuple[torch.Tensor, torch.Tensor],
    first_indices: torch.Tensor,
    block_table: torch.Tensor,
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    window: int,
    scale: float,
    local_block_table: torch.Tensor | None = None,
) -> torch.Tensor:
    """Attend jointly to indexed global KV and causal window KV on Ascend 950.

    Caches are read-only [pages, page_size, 1, channels] BF16/FP16 tensors.
    Page strides may include padding. Tables use absolute logical page IDs;
    the local table must retain every query's window throughout this call.
    Metadata values follow vLLM's packed-query contract: starts begins at zero,
    ends at the token count, and seq_lens includes this step's queries.
    """
    if type(window) is not int or window <= 0:
        raise ValueError("window must be a positive integer")
    if type(scale) not in (int, float) or not math.isfinite(scale):
        raise ValueError("scale must be finite")
    if q_latent.ndim != 3 or q_rope.ndim != 3 or q_rope.shape[:2] != q_latent.shape[:2]:
        raise ValueError("queries must have matching [tokens, heads, channels] shapes")
    tokens, heads, latent_dim = q_latent.shape
    rope_dim = q_rope.shape[-1]
    if heads < 1 or not 1 <= latent_dim <= 512 or not 1 <= rope_dim <= 128:
        raise ValueError("expected heads > 0, latent_dim in [1, 512], and rope_dim in [1, 128]")
    if q_latent.dtype not in (torch.bfloat16, torch.float16) or q_rope.dtype != q_latent.dtype:
        raise ValueError("queries must use one BF16 or FP16 dtype")
    if len(first_cache) != 2 or len(local_cache) != 2:
        raise ValueError("each KV bank must contain latent and RoPE tensors")
    page_size = first_cache[0].shape[1] if first_cache[0].ndim == 4 else 0
    if page_size <= 0:
        raise ValueError("KV caches must have a positive page size")
    for bank in (first_cache, local_cache):
        if any(component.ndim != 4 for component in bank):
            raise ValueError("KV caches must have shape [pages, page_size, 1, channels]")
        pages = bank[0].shape[0]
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
    if any(value.dtype not in (torch.int32, torch.int64) or not value.is_contiguous() for value in metadata):
        raise ValueError("attention metadata must be contiguous int32 or int64 tensors")
    tensors = (q_rope, *first_cache, *local_cache, *metadata)
    if any(value.device != q_latent.device for value in tensors):
        raise ValueError("queries, caches and metadata must be on the same device")
    output = torch.empty(q_latent.shape, dtype=q_latent.dtype, device=q_latent.device)
    if tokens == 0:
        return output
    if q_latent.device.type != "npu":
        raise ValueError("TileLang two-bank MLA requires an Ascend 950 NPU")

    if latent_dim == 512 and rope_dim == 64 and heads > CUBE_MAX_HEADS:
        # A multi-head-tile prepare kernel overflows the A5 SIMT stack.
        # Keep each launch within one head tile while allowing PCP/TP1's
        # full head count to use Cube instead of the slower Vector kernel.
        for start in range(0, heads, CUBE_MAX_HEADS):
            end = min(start + CUBE_MAX_HEADS, heads)
            output[:, start:end].copy_(
                two_bank_mla_tilelang(
                    q_latent[:, start:end],
                    q_rope[:, start:end],
                    first_cache,
                    local_cache,
                    first_indices,
                    block_table,
                    query_start_loc,
                    seq_lens,
                    window,
                    scale,
                    local_block_table,
                )
            )
        return output

    topk = first_indices.shape[-1]
    # An unused nonempty argument avoids zero-extent buffer layouts in TileLang.
    indices = (
        first_indices.view(tokens, topk)
        if topk
        else torch.empty((tokens, 1), dtype=first_indices.dtype, device=first_indices.device)
    )
    dtype = str(q_latent.dtype).removeprefix("torch.")
    strides = tuple(value.stride() for value in (q_latent, q_rope, *first_cache, *local_cache))
    index_dtypes = tuple(str(value.dtype).removeprefix("torch.") for value in metadata)
    # Larger head counts were split above to keep Cube within one head tile.
    if latent_dim == 512 and rope_dim == 64 and heads <= CUBE_MAX_HEADS:
        from .two_bank_mla_cube_kernel import (
            HEAD_TILE,
            KEY_TILE,
            QUERY_DIM,
            prepare_two_bank_mla,
            two_bank_mla_cube_kernel,
        )

        padded_heads = (heads + HEAD_TILE - 1) // HEAD_TILE * HEAD_TILE
        padded_keys = (topk + window + KEY_TILE - 1) // KEY_TILE * KEY_TILE
        packed_query = torch.empty((tokens, padded_heads, QUERY_DIM), device=q_latent.device, dtype=q_latent.dtype)
        packed_kv = torch.empty((tokens, padded_keys, QUERY_DIM), device=q_latent.device, dtype=q_latent.dtype)
        valid = torch.empty((tokens, padded_keys), device=q_latent.device, dtype=torch.int32)
        prepare = prepare_two_bank_mla(heads, topk, window, page_size, dtype, strides, index_dtypes)
        prepare(
            q_latent,
            q_rope,
            *first_cache,
            *local_cache,
            indices,
            block_table,
            local_block_table,
            query_start_loc,
            seq_lens,
            packed_query,
            packed_kv,
            valid,
        )
        kernel = two_bank_mla_cube_kernel(heads, topk, window, float(scale), dtype)
        kernel(packed_query, packed_kv, valid, output)
        return output

    from .two_bank_mla_kernel import two_bank_mla_kernel

    kernel = two_bank_mla_kernel(
        heads,
        latent_dim,
        rope_dim,
        topk,
        window,
        page_size,
        float(scale),
        dtype,
        strides,
        index_dtypes,
    )
    kernel(
        q_latent,
        q_rope,
        *first_cache,
        *local_cache,
        indices,
        block_table,
        local_block_table,
        query_start_loc,
        seq_lens,
        output,
    )
    return output
