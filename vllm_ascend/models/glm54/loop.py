# SPDX-License-Identifier: Apache-2.0

import weakref

import torch
from torch import nn
from vllm.forward_context import get_forward_context

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.attention.mla_v1 import AscendMLAAttention
from vllm_ascend.attention.sfa_v1 import needs_pcp_kv_gather
from vllm_ascend.models.glm54.cache_config import Glm54WindowCacheSpec
from vllm_ascend.ops.tilelang.two_bank_mla_config import LATENT_DIM_LIMIT, ROPE_DIM_LIMIT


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
    # Ascend MLA first groups the even/odd input lanes, then rotates them
    # using two identical frequency halves. The indexer also reads the first
    # half of these tables; repeating each frequency would rotate wrong pairs.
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
        if quant_block_size is not None and len(cache) == 1:
            (packed,) = cache
            rows = packed.view(torch.uint8).reshape(-1, packed.shape[-1])[slots]
            latent_dim, rope_dim = q_latent.shape[-1], q_rope.shape[-1]
            latent, rope, scales = rows.split((latent_dim, rope_dim * 2, latent_dim // quant_block_size * 4), dim=-1)
            latent = latent.view(packed.dtype).float().unflatten(-1, (latent_dim // quant_block_size, quant_block_size))
            scales = scales.clone(memory_format=torch.contiguous_format).view(torch.float32)
            rotary = (
                rope.clone(memory_format=torch.contiguous_format).view(torch.bfloat16)
                if rope_dim
                else torch.empty((*rows.shape[:-1], 0), device=rows.device, dtype=torch.bfloat16)
            )
            return (latent * scales.unsqueeze(-1)).flatten(-2), rotary
        return tuple(
            component.reshape(component.shape[0] * page_size, component.shape[-1])[slots] for component in cache
        )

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
        if q_rope.shape[-1]:
            scores += torch.einsum("thd,tkd->thk", q_rope[tile].float(), rope)
        scores = (scores * scale).masked_fill(~mask[:, None, :], -torch.inf)
        # Same-position entries from different passes are separate softmax terms.
        output[tile] = torch.einsum("thk,tkd->thd", scores.softmax(dim=-1), latent)
    return output


class LoopKVCache(AscendMLAAttention):
    """An independently managed window cache for the second loop pass."""

    def __init__(self, source: AscendMLAAttention, prefix: str, window: int, vllm_config):
        nn.Module.__init__(self)
        self._source_ref = weakref.ref(source)
        self.layer_name = prefix
        self.kv_cache = torch.tensor([])
        self.impl = source.impl
        self.impl.has_kv_reuse_cache = True
        self.window = window
        self.saved_indices: torch.Tensor | None = None
        context = vllm_config.compilation_config.static_forward_context
        if prefix in context:
            raise ValueError(f"Duplicate loop cache: {prefix}")
        context[prefix] = self

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            source = self._source_ref()
            if source is None:
                raise RuntimeError("Loop cache outlived its physical layer") from None
            return getattr(source, name)

    def get_attn_backend(self):
        return self._source_ref().get_attn_backend()

    def get_kv_cache_spec(self, vllm_config):
        source = self._source_ref().get_kv_cache_spec(vllm_config)
        return Glm54WindowCacheSpec(
            block_size=source.block_size,
            num_kv_heads=source.num_kv_heads,
            head_size=source.head_size,
            dtype=source.dtype,
            cache_dtype_str=source.cache_dtype_str,
            sliding_window=self.window,
            uses_packed_sfa_main_cache=source.uses_packed_sfa_main_cache,
        )

    def process_weights_after_loading(self, act_dtype=None):
        # The physical layer owns projection weights and their postprocessing.
        pass

    def save_topk(self, indices: torch.Tensor) -> None:
        # The indexer can overwrite its work buffer before the second pass.
        self.saved_indices = indices.clone()

    def attend(self, hidden_states, main_cache, metadata, output):
        impl = self.impl
        num_tokens = metadata.num_actual_tokens
        gather_kv = impl.pcp_enabled and needs_pcp_kv_gather(metadata, impl.is_pcp_decode_sharded)
        input_tokens = metadata.num_input_tokens if gather_kv else num_tokens
        if input_tokens == 0:
            return output.zero_()
        local_metadata = get_forward_context().attn_metadata[self.layer_name]
        slots = (
            impl._get_sfa_kv_slot_mapping(local_metadata) if gather_kv else local_metadata.slot_mapping[:input_tokens]
        )
        q_latent, q_rope = impl.preprocess_kv_reuse(
            hidden_states[:input_tokens],
            metadata.cos[:input_tokens],
            metadata.sin[:input_tokens],
            target_cache=self.kv_cache,
            slot_mapping=slots,
            attn_metadata=local_metadata,
        )
        impl._start_o_proj_weight_gather()
        if num_tokens == 0:
            latent_output = torch.zeros_like(q_latent)
            impl._finalize_o_proj(impl._v_up_proj(latent_output), output[:input_tokens])
            output[input_tokens:].zero_()
            return output
        assert self.saved_indices is not None
        kwargs = {"local_block_table": local_metadata.block_table}
        attention = two_bank_mla
        if impl.uses_packed_sfa_main_cache:
            kwargs["quant_block_size"] = impl.sfa_qsfa_tile_size
        if (
            get_ascend_config().ascend_fusion_config.fusion_ops_two_bank_mla
            and (not impl.uses_packed_sfa_main_cache or impl.enable_sparse_sfa_c8)
            and 1 <= q_latent.shape[-1] <= LATENT_DIM_LIMIT
            and 0 <= q_rope.shape[-1] <= ROPE_DIM_LIMIT
        ):
            from vllm_ascend.ops.tilelang.two_bank_mla import two_bank_mla_tilelang

            attention = two_bank_mla_tilelang
        latent_output = attention(
            q_latent[:num_tokens],
            q_rope[:num_tokens],
            main_cache,
            self.kv_cache,
            self.saved_indices[:num_tokens],
            metadata.block_table,
            metadata.query_start_loc,
            metadata.seq_lens,
            self.window,
            impl.scale,
            **kwargs,
        )
        if input_tokens > num_tokens:
            latent_output = torch.nn.functional.pad(latent_output, (0, 0, 0, 0, 0, input_tokens - num_tokens))
        impl._finalize_o_proj(impl._v_up_proj(latent_output), output[:input_tokens])
        output[input_tokens:].zero_()
        return output
