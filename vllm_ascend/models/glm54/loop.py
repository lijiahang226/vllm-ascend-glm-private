# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class LoopConfig:
    start: int
    end: int
    window: int

    @classmethod
    def from_hf_config(cls, config):
        if hasattr(config, "loop_prelude_layers"):
            start = config.loop_prelude_layers
            end = start + config.loop_layers
            if config.loop_cycles != 2:
                raise ValueError("GLM-5.4 currently requires two loop cycles")
            if end + config.loop_coda_layers != config.num_hidden_layers:
                raise ValueError("GLM-5.4 physical layers must equal prelude + loop + coda")
            values = (start, end, config.loop_swa_window)
        else:
            if getattr(config, "glm54_dummy", False) is not True:
                raise ValueError("GLM-5.4 requires loop regions in the checkpoint config")
            values = (config.loop_start_layer, config.loop_end_layer, config.loop_window_size)
        if any(type(value) is not int for value in values):
            raise ValueError("Loop bounds and window size must be integers")
        start, end, window = values
        if not 0 <= start < end <= config.num_hidden_layers or window <= 0:
            raise ValueError(
                "Expected 0 <= loop_start_layer < loop_end_layer <= num_hidden_layers and a positive window"
            )
        return cls(start, end, window)


class DampGate(nn.Module):
    def __init__(self, hidden_size: int):
        super().__init__()
        self.proj = nn.Linear(hidden_size, 1, bias=True)

    def forward(self, inputs: torch.Tensor, candidate: torch.Tensor) -> torch.Tensor:
        normalized = torch.nn.functional.rms_norm(inputs, (inputs.shape[-1],))
        beta = self.proj(normalized).sigmoid()
        return inputs + beta * (candidate - inputs)


def mrope_axis_map(sections):
    if len(sections) != 3 or any(type(width) is not int or width < 0 for width in sections) or not sum(sections):
        raise ValueError("GLM-5.4 MRoPE requires three nonnegative sections with a positive sum")
    remaining = list(sections)
    axes = []
    for lane in range(sum(sections)):
        axis = lane % 3
        while not remaining[axis]:
            axis = (axis + 1) % 3
        axes.append(axis)
        remaining[axis] -= 1
    return axes


def interleaved_rope(positions, inverse_frequency, axes, dtype):
    if positions.ndim == 1:
        positions = positions.expand(3, -1)
    phase = positions[axes].T.float() * inverse_frequency
    # Ascend MLA uses the same frequency vector in both real and imaginary halves.
    return tuple(torch.cat((value, value), dim=-1).to(dtype)[:, None, None, :] for value in (phase.cos(), phase.sin()))


def register_mrope(module, config, device):
    rope = getattr(config, "rope_parameters", None)
    axes = frequency = None
    if rope is not None and "mrope_section" in rope:
        sections = rope["mrope_section"]
        dim = config.qk_rope_head_dim
        if sum(sections) * 2 != dim:
            raise ValueError("GLM-5.4 MRoPE sections must cover the rotary dimensions")
        axes = torch.tensor(mrope_axis_map(sections), device=device)
        frequency = rope["rope_theta"] ** (-torch.arange(0, dim, 2, device=device).float() / dim)
    module.register_buffer("rope_axes", axes, persistent=False)
    module.register_buffer("rope_frequency", frequency, persistent=False)


_REFERENCE_QUERY_TILE = 64


def two_bank_mla(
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
) -> torch.Tensor:
    """Eager reference MLA over indexed first-pass KV and causal second-pass KV.

    Both banks use engine-managed pages and separate logical block tables.
    The local table must retain the windows for every query in this chunk,
    including earlier queries when the chunk is larger than the window.
    """
    num_tokens = q_latent.shape[0]
    if num_tokens == 0:
        return torch.empty_like(q_latent)
    query_lens = query_start_loc[1:] - query_start_loc[:-1]
    request_ids = torch.repeat_interleave(
        torch.arange(query_lens.numel(), device=q_latent.device), query_lens, output_size=num_tokens
    )
    query_positions = (
        seq_lens[request_ids]
        - query_lens[request_ids]
        + torch.arange(num_tokens, device=q_latent.device)
        - query_start_loc[request_ids]
    )
    sparse_positions = first_indices.reshape(num_tokens, -1).long()
    local_positions = query_positions[:, None] - torch.arange(window - 1, -1, -1, device=q_latent.device)
    sparse_mask = (sparse_positions >= 0) & (sparse_positions <= query_positions[:, None])
    local_mask = local_positions >= 0
    page_size = first_cache[0].shape[1]

    def gather(cache, positions, table, valid, requests):
        safe_positions = torch.where(valid, positions, 0).clamp(0, table.shape[1] * page_size - 1)
        pages = table[requests[:, None], safe_positions // page_size].long()
        slots = pages * page_size + safe_positions % page_size
        if quant_block_size is not None:
            (packed,) = cache
            rows = packed.view(torch.uint8).reshape(-1, packed.shape[-1])[slots]
            latent_dim, rope_dim = q_latent.shape[-1], q_rope.shape[-1]
            latent, rope, scales = rows.split((latent_dim, rope_dim * 2, latent_dim // quant_block_size * 4), dim=-1)
            latent = latent.view(packed.dtype).float().unflatten(-1, (-1, quant_block_size))
            scales = scales.contiguous().view(torch.float32)
            return (latent * scales.unsqueeze(-1)).flatten(-2), rope.contiguous().view(torch.bfloat16)
        return tuple(component.reshape(-1, component.shape[-1])[slots] for component in cache)

    local_block_table = block_table if local_block_table is None else local_block_table
    output = torch.empty_like(q_latent)
    # The gathered KV workspace is bounded independently of the prefill chunk.
    for start in range(0, num_tokens, _REFERENCE_QUERY_TILE):
        tile = slice(start, start + _REFERENCE_QUERY_TILE)
        requests = request_ids[tile]
        sparse_latent, sparse_rope = gather(
            first_cache, sparse_positions[tile], block_table, sparse_mask[tile], requests
        )
        local_latent, local_rope = gather(
            local_cache, local_positions[tile], local_block_table, local_mask[tile], requests
        )
        mask = torch.cat((sparse_mask[tile], local_mask[tile]), dim=1)
        latent = torch.cat((sparse_latent, local_latent), dim=1).float().masked_fill_(~mask[:, :, None], 0)
        rope = torch.cat((sparse_rope, local_rope), dim=1).float().masked_fill_(~mask[:, :, None], 0)
        scores = torch.einsum("thd,tkd->thk", q_latent[tile].float(), latent)
        scores += torch.einsum("thd,tkd->thk", q_rope[tile].float(), rope)
        scores = (scores * scale).masked_fill(~mask[:, None, :], -torch.inf)
        # Same-position entries from different passes are separate softmax terms.
        output[tile] = torch.einsum("thk,tkd->thd", scores.softmax(dim=-1), latent)
    return output
