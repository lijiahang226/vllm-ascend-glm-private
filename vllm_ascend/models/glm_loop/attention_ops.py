# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from typing import NamedTuple

import torch
from vllm.model_executor.layers.rotary_embedding.mrope import apply_interleaved_rope


class GlmLoopRotaryTables(NamedTuple):
    mla_cos: torch.Tensor
    mla_sin: torch.Tensor
    indexer_cos: torch.Tensor
    indexer_sin: torch.Tensor


def mrope_axes(sections: list[int], rotary_dim: int, *, interleaved: bool = False) -> list[int]:
    """Assign each complex frequency to its timestamp, height or width coordinate."""
    if len(sections) != 3 or min(sections) < 0 or rotary_dim <= 0 or 2 * sum(sections) != rotary_dim:
        raise ValueError(f"Invalid MRoPE sections {sections} for rotary dimension {rotary_dim}")
    if interleaved:
        coordinates = torch.arange(3, device="cpu")[:, None].expand(3, rotary_dim // 2)
        return apply_interleaved_rope(coordinates, sections).tolist()
    return [axis for axis, count in enumerate(sections) for _ in range(count)]


def rotary_tables(
    positions: torch.Tensor, axes: torch.Tensor, inverse_frequency: torch.Tensor, dtype: torch.dtype
) -> GlmLoopRotaryTables:
    if positions.ndim == 1:
        coordinates = positions[:, None]
    elif positions.ndim == 2 and positions.shape[0] == 3:
        coordinates = positions.index_select(0, axes).transpose(0, 1)
    else:
        raise ValueError(f"GLM loop expects token positions [T] or [3,T], got {tuple(positions.shape)}")
    angles = coordinates.float() * inverse_frequency
    cos = angles.cos().to(dtype)[:, None, None, :]
    sin = angles.sin().to(dtype)[:, None, None, :]
    # CANN packs adjacent input pairs into real and imaginary halves before
    # rotating MLA Q and cached K. Triton's indexer reads the first half.
    cos = torch.cat((cos, cos), dim=-1)
    sin = torch.cat((sin, sin), dim=-1)
    return GlmLoopRotaryTables(cos, sin, cos, sin)


def causal_window_indices(positions: torch.Tensor, window: int, num_actual_tokens: int) -> torch.Tensor:
    if positions.ndim != 1 or window < 1:
        raise ValueError("Causal window indices require one absolute position per token and a positive window")
    if not 0 <= num_actual_tokens <= positions.shape[0]:
        raise ValueError(f"Invalid live-token count {num_actual_tokens} for {positions.shape[0]} input tokens")
    offsets = torch.arange(window, dtype=torch.int32, device=positions.device)
    end = positions.to(torch.int32).unsqueeze(-1)
    logical_ids = (end - window + 1).clamp_min(0) + offsets
    live = torch.arange(positions.shape[0], device=positions.device) < num_actual_tokens
    # The CANN sparse kernel terminates each index list at the first -1.
    return logical_ids.masked_fill((logical_ids > end) | ~live.unsqueeze(-1), -1).unsqueeze(1)


def _bank_terms(bank, valid_rows: torch.Tensor):
    output, maximum, total = bank
    tokens, heads, _ = output.shape
    # CANN layout is [KV heads, tokens, query heads per KV head].
    if maximum.shape != total.shape or maximum.ndim != 3 or maximum.shape[1] != tokens:
        raise ValueError(f"Invalid sparse attention statistics {maximum.shape}, {total.shape} for {output.shape}")
    kv_heads, _, group_size = maximum.shape
    if kv_heads * group_size != heads or valid_rows.shape != (tokens, kv_heads):
        raise ValueError(f"Sparse attention heads do not match selection or statistics for {output.shape}")
    maximum = maximum.transpose(0, 1).reshape(tokens, heads, 1).float()
    total = total.transpose(0, 1).reshape(tokens, heads, 1).float()
    selected = valid_rows.repeat_interleave(group_size, dim=1).unsqueeze(-1)
    valid = selected & (total > 0) & torch.isfinite(maximum)
    return (
        torch.where(valid, output.float(), 0.0),
        torch.where(valid, maximum, -torch.inf),
        torch.where(valid, total, 0.0),
    )


def merge_attention_banks(first, second, first_valid: torch.Tensor, second_valid: torch.Tensor) -> torch.Tensor:
    """Normalize both sparse selections as one softmax without concatenating their KV caches."""
    if first[0].shape != second[0].shape:
        raise ValueError("Both GLM loop attention banks must have the same output shape")
    out_a, max_a, sum_a = _bank_terms(first, first_valid)
    out_b, max_b, sum_b = _bank_terms(second, second_valid)
    largest = torch.maximum(max_a, max_b)
    largest = torch.where(torch.isfinite(largest), largest, 0.0)
    a = (max_a - largest).exp() * sum_a
    b = (max_b - largest).exp() * sum_b
    denominator = a + b
    denominator = torch.where(denominator > 0, denominator, 1.0)
    return ((out_a * a + out_b * b) / denominator).to(first[0].dtype)


_QUERY_TILE = 16
_SELECTION_TILE = 256


def glm_cache_planes(raw: torch.Tensor, component_widths: tuple[int, ...]) -> tuple[torch.Tensor, ...]:
    """Bind a scheduler-owned [blocks, 1, tokens, width] page without allocating storage."""
    if raw.ndim != 4 or raw.shape[1] != 1 or raw.shape[3] != sum(component_widths):
        raise ValueError(f"Invalid GLM loop cache shape {tuple(raw.shape)} for components {component_widths}")
    blocks, _, tokens, width = raw.shape
    if raw.stride(3) != 1 or raw.stride(2) != width or raw.stride(0) < tokens * width:
        raise ValueError("GLM loop requires dense tokens within each scheduler page")
    offset = raw.storage_offset()
    planes = []
    for component in component_widths:
        planes.append(raw.as_strided((blocks, tokens, 1, component), (raw.stride(0), component, component, 1), offset))
        offset += tokens * component
    return tuple(planes)


def _selected_cache_rows(cache: torch.Tensor, blocks: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
    """Read selected rows from a single-head page view without copying the cache plane."""
    pages, page_size, heads, width = cache.shape
    if heads != 1 or cache.stride(3) != 1:
        raise ValueError("GLM loop cache requires one physical head and contiguous component values")
    block_stride, token_stride = cache.stride()[:2]
    starts = blocks * block_stride + offsets * token_stride
    span = (pages - 1) * block_stride + (page_size - 1) * token_stride + width
    if block_stride % width == 0 and token_stride % width == 0:
        rows = cache.as_strided((span // width, width), (width, 1))
        return rows.index_select(0, starts.flatten() // width).view(*starts.shape, width)
    elements = cache.as_strided((span,), (1,))
    indices = starts.unsqueeze(-1) + torch.arange(width, device=cache.device)
    return elements.index_select(0, indices.flatten()).view(*starts.shape, width)


def paged_glm_attention(query, query_rope, banks, scale: float, num_live_tokens: int, causal_positions=None):
    """Apply one FP32 softmax across the selected pages of one or two KV owners.

    Each bank supplies per-request logical selections, a physical block table
    and its own sequence lengths. Query heads share the gathered latent rows.
    """
    if query.ndim != 3 or query_rope.shape[:2] != query.shape[:2] or not banks:
        raise ValueError("GLM loop sparse attention requires token-major queries and at least one KV bank")
    tokens, heads, width = query.shape
    if not 0 <= num_live_tokens <= tokens:
        raise ValueError("Invalid GLM loop live-token count")
    result = torch.zeros_like(query)
    for start in range(0, num_live_tokens, _QUERY_TILE):
        stop = min(start + _QUERY_TILE, num_live_tokens)
        rows = torch.arange(start, stop, device=query.device)
        q = query[start:stop].float()
        qr = query_rope[start:stop].float()
        maximum = torch.full((stop - start, heads, 1), -torch.inf, device=query.device, dtype=torch.float32)
        denominator = torch.zeros_like(maximum)
        weighted = torch.zeros((stop - start, heads, width), dtype=torch.float32, device=query.device)
        for cache, selected, table, query_ends, lengths in banks:
            latent, rope = cache[:2]
            if selected.ndim != 3 or selected.shape[1] != 1 or latent.shape[:3] != rope.shape[:3]:
                raise ValueError("GLM loop requires a single KV head per bank and per token selection")
            request = torch.searchsorted(query_ends, rows.to(query_ends.dtype), right=True)
            request = request.clamp_max(table.shape[0] - 1)
            pages = table.index_select(0, request)
            limits = lengths.index_select(0, request).unsqueeze(-1)
            if causal_positions is not None:
                limits = torch.minimum(limits, causal_positions[start:stop, None] + 1)
            live_request = rows < query_ends.index_select(0, request)
            index = selected[start:stop, 0].long()
            # The indexer's first negative entry terminates the sparse list.
            valid_prefix = (index < 0).int().cumsum(-1) == 0
            for idx_start in range(0, index.shape[-1], _SELECTION_TILE):
                ids = index[:, idx_start : idx_start + _SELECTION_TILE]
                valid = (
                    valid_prefix[:, idx_start : idx_start + _SELECTION_TILE] & (ids < limits) & live_request[:, None]
                )
                block_ids = ids.clamp_min(0) // latent.shape[1]
                valid = valid & (block_ids < pages.shape[1])
                physical = pages.gather(1, block_ids.clamp_max(pages.shape[1] - 1)).long()
                valid = valid & (physical >= 0) & (physical < latent.shape[0])
                physical = physical.clamp(0, latent.shape[0] - 1)
                offset = ids.clamp_min(0) % latent.shape[1]
                values = _selected_cache_rows(latent, physical, offset).float()
                key_rope = _selected_cache_rows(rope, physical, offset).float()
                scores = (torch.bmm(q, values.transpose(1, 2)) + torch.bmm(qr, key_rope.transpose(1, 2))) * scale
                scores = scores.masked_fill(~valid[:, None, :], -torch.inf)
                next_max = torch.maximum(maximum, scores.amax(-1, keepdim=True))
                origin = torch.where(torch.isfinite(next_max), next_max, 0.0)
                prior_scale = (maximum - origin).exp()
                probability = (scores - origin).exp()
                # Invalid entries may address uninitialized cache rows.
                values = torch.where(valid.unsqueeze(-1), values, 0.0)
                weighted = weighted * prior_scale + torch.bmm(probability, values)
                denominator = denominator * prior_scale + probability.sum(-1, keepdim=True)
                maximum = next_max
        result[start:stop] = (weighted / denominator.clamp_min(1.0)).to(query.dtype)
    return result
