# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Reference tensor operations shared by GLM Loop attention and tests."""

import torch


def mrope_axis_map(sections: list[int]) -> list[int]:
    if len(sections) != 3 or min(sections) < 0 or sum(sections) == 0:
        raise ValueError("GLM MRoPE requires three nonnegative, nonempty sections")
    remaining = list(sections)
    axes = []
    for lane in range(sum(sections)):
        axis = lane % 3
        while remaining[axis] == 0:
            axis = (axis + 1) % 3
        axes.append(axis)
        remaining[axis] -= 1
    return axes


def loop_rope(positions, inverse_frequency, axes, dtype):
    if positions.ndim == 1:
        positions = positions.unsqueeze(0).expand(3, -1)
    angles = positions.index_select(0, axes).transpose(0, 1).float() * inverse_frequency
    cos = angles.cos().repeat_interleave(2, dim=-1).to(dtype)
    sin = angles.sin().repeat_interleave(2, dim=-1).to(dtype)
    return cos[:, None, None, :], sin[:, None, None, :]


def causal_window_indices(positions: torch.Tensor, window: int) -> torch.Tensor:
    offsets = torch.arange(window, device=positions.device, dtype=positions.dtype)
    indices = (positions[:, None] - window + 1).clamp_min(0) + offsets
    # The CANN sparse kernel treats -1 as an end marker, not a hole.
    return indices.masked_fill(indices > positions[:, None], -1).to(torch.int32).unsqueeze(1)


def merge_attention_banks(first, second):
    """Merge normalized outputs with CANN's [KV-head, token, Q-group] statistics."""
    out_a, max_a, sum_a = first
    out_b, max_b, sum_b = second
    lse_a = max_a.float() + sum_a.float().log()
    lse_b = max_b.float() + sum_b.float().log()
    lse_a = lse_a.permute(1, 0, 2).reshape(out_a.shape[0], out_a.shape[1], 1)
    lse_b = lse_b.permute(1, 0, 2).reshape(out_b.shape[0], out_b.shape[1], 1)
    maximum = torch.maximum(lse_a, lse_b)
    safe_maximum = torch.where(torch.isfinite(maximum), maximum, 0)
    weight_a = torch.exp(lse_a - safe_maximum)
    weight_b = torch.exp(lse_b - safe_maximum)
    denominator = weight_a + weight_b
    numerator = out_a.float() * weight_a + out_b.float() * weight_b
    return torch.where(denominator > 0, numerator / denominator.clamp_min(1e-30), 0).to(out_a.dtype)
