# SPDX-License-Identifier: Apache-2.0

import weakref
from copy import copy

import torch
from torch import nn
from vllm.config import CUDAGraphMode
from vllm.distributed import get_pcp_group
from vllm.forward_context import get_forward_context
from vllm.model_executor.models.utils import extract_layer_index

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.attention.context_parallel.sfa_cp import AscendSFADCPImpl, sfa_softmax_lse
from vllm_ascend.attention.mla_v1 import AscendMLAAttention
from vllm_ascend.attention.sfa_hisparse import AscendHiSparseImpl
from vllm_ascend.attention.sfa_v1 import (
    AscendSFABackend,
    AscendSFAImpl,
    AscendSFAMetadata,
    AscendSFAMetadataBuilder,
    needs_pcp_kv_gather,
)
from vllm_ascend.attention.utils import SFA_QSFA_TILE_SIZE, get_cann_sfa_lse_op, merge_prefill_chunks
from vllm_ascend.device.device_config import AscendDeviceType, get_ascend_device_type
from vllm_ascend.device.device_op import DeviceOperator
from vllm_ascend.hisparse import cache_ops
from vllm_ascend.hisparse.c8 import C8_ROW_BYTES, c8_storage_view, map_c8_physical_indices, pack_c8_components
from vllm_ascend.models.glm54.cache_config import Glm54WindowCacheSpec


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
    # Ascend MLA groups interleaved input pairs into real/imaginary halves;
    # its Q/K kernels need the same frequency vector in both halves. The
    # indexer's interleaved rotation consumes the first half of this cache.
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
_FUSED_LATENT_DIM = 512
_FUSED_ROPE_DIM = 64
_CANN_SWA_WINDOW = 128


def _merge_bank_lse(
    main: torch.Tensor, main_lse: torch.Tensor, window: torch.Tensor, window_lse: torch.Tensor
) -> torch.Tensor:
    # Update needs a finite LSE on fully padded rows. Give the main bank unit
    # weight there to preserve the reference merge's both-empty behavior.
    both_empty = (main_lse == -torch.inf) & (window_lse == -torch.inf)
    main_lse = main_lse.masked_fill(both_empty, 0)
    merged, _, _ = merge_prefill_chunks(
        [main.flatten(0, -2).float(), window.flatten(0, -2).float()],
        [main_lse.flatten(), window_lse.flatten()],
        None,
        return_lse=False,
    )
    return merged.view_as(main).to(main.dtype)


def sliding_window_indices(positions: torch.Tensor, window: int) -> torch.Tensor:
    offsets = torch.arange(window, dtype=torch.int32, device=positions.device)
    return (positions.to(torch.int32)[:, None] - offsets).clamp_min(-1).unsqueeze(1)


def merge_bank_attention(first_output, first_lse, window_output, window_lse):
    first_valid = torch.isfinite(first_lse)
    window_valid = torch.isfinite(window_lse)
    first_weight = (first_lse - window_lse).sigmoid().masked_fill(~window_valid, 1).masked_fill(~first_valid, 0)
    first_output = first_output.float().masked_fill(~first_valid, 0)
    window_output_fp32 = window_output.float().masked_fill(~window_valid, 0)
    return torch.lerp(window_output_fp32, first_output, first_weight).to(window_output.dtype)


def _torch_bank_scores(q_latent, q_rope, latent, rope, mask, scale):
    latent = latent.float().masked_fill(~mask[:, :, None], 0)
    scores = torch.einsum("thd,tkd->thk", q_latent.float(), latent)
    if q_rope.shape[-1]:
        rope = rope.float().masked_fill(~mask[:, :, None], 0)
        scores += torch.einsum("thd,tkd->thk", q_rope.float(), rope)
    return (scores * scale).masked_fill(~mask[:, None, :], -torch.inf), latent


def _torch_bank_state(q_latent, q_rope, latent, rope, mask, scale):
    scores, latent = _torch_bank_scores(q_latent, q_rope, latent, rope, mask, scale)
    if scores.shape[-1] == 0:
        return torch.zeros_like(q_latent), scores.new_full(scores.shape[:2], -torch.inf)
    empty = ~mask.any(dim=-1)[:, None, None]
    scores = scores.masked_fill(empty, 0)
    output = torch.einsum("thk,tkd->thd", scores.softmax(dim=-1), latent)
    return output.to(q_latent.dtype), scores.logsumexp(dim=-1).masked_fill(empty.squeeze(-1), -torch.inf)


def _cann_window_state(q_latent, q_rope, cache, block_table, query_ends, seq_lens, positions, sinks, scale):
    packed = len(cache) == 1
    op = get_cann_sfa_lse_op(packed)
    if op is None:
        return None
    window_start = (positions + 1 - _CANN_SWA_WINDOW).clamp_min(0)
    indices = window_start[:, None] + torch.arange(_CANN_SWA_WINDOW, device=positions.device)
    indices = indices.masked_fill(indices > positions[:, None], -1).to(torch.int32).unsqueeze(1)
    kwargs = dict(
        block_table=block_table,
        actual_seq_lengths_query=query_ends.to(torch.int32),
        actual_seq_lengths_kv=seq_lens.to(torch.int32),
        layout_query="TND",
        layout_kv="PA_BSND",
        sparse_mode=3,
        attention_mode=2,
        sinks=sinks,
        return_softmax_lse=True,
    )
    if packed:
        output, maximum, mass = op(
            torch.cat((q_latent, q_rope), dim=-1), cache[0], cache[0], indices, scale, 2, 2, **kwargs
        )
    else:
        output, maximum, mass = op(
            q_latent.contiguous(),
            cache[0],
            cache[0],
            indices,
            scale,
            query_rope=q_rope.contiguous(),
            key_rope=cache[1],
            **kwargs,
        )
    padding = positions < 0
    lse = maximum.squeeze(0) + mass.squeeze(0).log()
    return output.masked_fill(padding[:, None, None], 0), lse.masked_fill(padding[:, None], -torch.inf)


def _c8_hisparse_loop_attention(
    impl, q_latent, q_rope, logical, metadata, window_cache, window_table, window, *, use_tilelang=False
):
    states = []
    num_tokens = q_latent.shape[0]
    num_decode = min(metadata.num_decode_tokens, num_tokens)
    if num_decode:
        if impl._loop_decode_kv is None:
            raise RuntimeError("GLM-5.4 Loop2 requires Loop1's physical decode rows")
        packed, physical = impl._loop_decode_kv
        impl._loop_decode_kv = None
        indices_are_mapped = impl.hisparse_cache.runtime.cache_ops.attention_capacity > 0
        if use_tilelang and num_decode == num_tokens:
            from vllm_ascend.ops.tilelang.two_bank_mla import two_bank_mla_tilelang

            history, block, stride, capacity = c8_storage_view(packed)
            if not indices_are_mapped:
                physical = map_c8_physical_indices(physical, block, stride, capacity)
            return two_bank_mla_tilelang(
                q_latent,
                q_rope,
                (history.unsqueeze(1),),
                (window_cache.unsqueeze(2),),
                physical[:num_decode],
                window_table,
                metadata.query_start_loc,
                metadata.seq_lens,
                window,
                impl.scale,
                quant_block_size=impl.sfa_qsfa_tile_size,
                query_positions=metadata.positions[:num_tokens] if metadata.uses_pcp_sharded_layout else None,
                physical_history=True,
            )
        states.append(
            impl._c8_physical_attention(
                q_latent[:num_decode],
                q_rope[:num_decode],
                packed,
                physical[:num_decode],
                indices_are_mapped=indices_are_mapped,
                return_lse=True,
            )
        )
    if num_decode < num_tokens:
        query, rope, topk = q_latent[num_decode:], q_rope[num_decode:], logical[num_decode:]
        state = impl._try_c8_resident_prefill(
            query, rope, topk, metadata, metadata.cum_query_lens, metadata.seq_lens, return_lse=True
        )
        if state is None:
            staged, physical = impl._stage_prefill_topk(topk, metadata)
            state = impl._c8_physical_attention(query, rope, staged, physical, return_lse=True)
        states.append(state)
    main, main_lse = states[0] if len(states) == 1 else tuple(torch.cat(parts) for parts in zip(*states, strict=True))

    assert metadata.req_id_per_token is not None
    requests = metadata.req_id_per_token[:num_tokens].long()
    rows = torch.arange(num_tokens, device=q_latent.device)
    if metadata.uses_pcp_sharded_layout:
        positions = metadata.positions[:num_tokens]
    else:
        query_ends = metadata.query_start_loc[requests + 1]
        positions = metadata.seq_lens[requests] - query_ends + rows
    valid_rows = None
    if getattr(metadata, "hisparse_for_capture", False):
        # A replay can have fewer live rows than the captured batch.
        valid_rows = rows < metadata.query_start_loc[-1]
        positions = positions.masked_fill(~valid_rows, -1)
    ages = torch.arange((window + 127) // 128 * 128, device=q_latent.device)
    positions = positions[:, None] - ages
    safe = positions.clamp_min(0)
    block = window_cache.shape[1]
    pages = window_table[requests[:, None], safe // block]
    physical = (pages * block + safe % block).int().masked_fill((positions < 0) | (ages >= window), -1)
    local, local_lse = impl._c8_physical_attention(q_latent, q_rope, window_cache, physical, return_lse=True)
    result = _merge_bank_lse(main, main_lse, local, local_lse)
    if valid_rows is not None:
        result = result.masked_fill(~valid_rows[:, None, None], 0)
    return result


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
    separate_banks: bool = False,
    window_sinks: torch.Tensor | None = None,
    query_positions: torch.Tensor | None = None,
) -> torch.Tensor:
    """Torch MLA over indexed first-pass KV and causal second-pass KV.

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
    if query_positions is None:
        query_positions = (
            seq_lens[request_ids]
            - query_lens[request_ids]
            + torch.arange(num_tokens, device=q_latent.device)
            - query_start_loc[request_ids]
        )
    sparse_positions = first_indices.reshape(num_tokens, -1).long()
    sparse_mask = (sparse_positions >= 0) & (sparse_positions <= query_positions[:, None])

    def gather(cache, positions, table, valid, requests):
        page_size = cache[0].shape[1]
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
    window_state = None
    if separate_banks and window_sinks is not None:
        window_state = _cann_window_state(
            q_latent,
            q_rope,
            local_cache,
            local_block_table,
            query_start_loc[1:],
            seq_lens,
            query_positions,
            window_sinks,
            scale,
        )
    if window_state is None:
        local_positions = query_positions[:, None] - torch.arange(window - 1, -1, -1, device=q_latent.device)
        local_mask = local_positions >= 0
    output = torch.empty_like(q_latent)
    # The gathered KV workspace is bounded independently of the prefill chunk.
    for start in range(0, num_tokens, _REFERENCE_QUERY_TILE):
        tile = slice(start, start + _REFERENCE_QUERY_TILE)
        requests = request_ids[tile]
        sparse_latent, sparse_rope = gather(
            first_cache, sparse_positions[tile], block_table, sparse_mask[tile], requests
        )
        if window_state is None:
            local_latent, local_rope = gather(
                local_cache, local_positions[tile], local_block_table, local_mask[tile], requests
            )
        if separate_banks:
            main, main_lse = _torch_bank_state(
                q_latent[tile], q_rope[tile], sparse_latent, sparse_rope, sparse_mask[tile], scale
            )
            if window_state is None:
                local, local_lse = _torch_bank_state(
                    q_latent[tile], q_rope[tile], local_latent, local_rope, local_mask[tile], scale
                )
            else:
                local, local_lse = window_state[0][tile], window_state[1][tile]
            output[tile] = _merge_bank_lse(main, main_lse, local, local_lse)
        else:
            scores, latent = _torch_bank_scores(
                q_latent[tile],
                q_rope[tile],
                torch.cat((sparse_latent, local_latent), dim=1),
                torch.cat((sparse_rope, local_rope), dim=1),
                torch.cat((sparse_mask[tile], local_mask[tile]), dim=1),
                scale,
            )
            # Same-position entries from different passes are separate softmax terms.
            output[tile] = torch.einsum("thk,tkd->thd", scores.softmax(dim=-1), latent)
    return output


class LoopAttentionImpl:
    """Slot-local execution with projections prepared by the first-cycle owner."""

    forward = AscendSFAImpl.forward

    def __init__(self, cache):
        self._cache_ref = weakref.ref(cache)
        self.layer_name = cache.layer_name
        self.position_rope = None
        self.skip_topk = True
        self.has_indexer = False
        self.indexer = None

    def __getattr__(self, name):
        return getattr(self._cache_ref()._source_ref().impl, name)

    def _forward_impl(self, layer_name, hidden_states, kv_cache, attn_metadata, output):
        if attn_metadata is None:
            return output.zero_()
        cache = self._cache_ref()
        source = cache._source_ref()
        metadata = copy(get_forward_context().attn_metadata[source.layer_name])
        metadata.cos, metadata.sin = attn_metadata.cos, attn_metadata.sin
        return cache.attend(hidden_states, source.kv_cache, metadata, output)


class LoopAttention(nn.Module):
    def __init__(self, source, prefix, window, vllm_config):
        super().__init__()
        original = source.mla_attn
        wrapper = type(original).__new__(type(original))
        nn.Module.__init__(wrapper)
        wrapper.hidden_size = original.hidden_size
        wrapper.output_token_shard_size = original.output_token_shard_size
        wrapper.prefix = prefix
        wrapper.mla_attn = LoopKVCache(original.mla_attn, f"{prefix}.attn", window, vllm_config)
        wrapper.skip_topk = True
        self.mla_attn = wrapper
        context = vllm_config.compilation_config.static_forward_context
        if prefix in context:
            raise ValueError(f"Duplicate loop attention: {prefix}")
        context[prefix] = wrapper

    def forward(self, positions, hidden_states, llama_4_scaling=None):
        return self.mla_attn(positions, hidden_states)


class Glm54WindowSFABackend(AscendSFABackend):
    @staticmethod
    def get_builder_cls():
        # The replicated window uses global page IDs and slots on every rank.
        return AscendSFAMetadataBuilder


class LoopKVCache(AscendMLAAttention):
    """An independently managed window cache for the second loop pass."""

    def __init__(self, source: AscendMLAAttention, prefix: str, window: int, vllm_config):
        nn.Module.__init__(self)
        self._source_ref = weakref.ref(source)
        self.layer_name = prefix
        self.kv_cache = torch.tensor([])
        self.hisparse_cache = None
        if isinstance(source.impl, AscendHiSparseImpl) and (
            not source.impl.enable_sparse_sfa_c8
            or (
                not vllm_config.model_config.enforce_eager
                and vllm_config.compilation_config.cudagraph_mode != CUDAGraphMode.FULL_DECODE_ONLY
            )
        ):
            raise ValueError("GLM-5.4 HiSparse loop attention requires C8 KV and eager or FULL_DECODE_ONLY")
        source.impl.has_kv_reuse_cache = True
        self.impl = LoopAttentionImpl(self)
        self.window = window
        self.window_sinks: torch.Tensor | None = None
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
        source = self._source_ref()
        if isinstance(source.impl, (AscendSFADCPImpl, AscendHiSparseImpl)):
            return Glm54WindowSFABackend
        return source.get_attn_backend()

    def get_kv_cache_spec(self, vllm_config):
        layer = self._source_ref()
        source = layer.get_kv_cache_spec(vllm_config)
        hisparse = isinstance(layer.impl, AscendHiSparseImpl)
        return Glm54WindowCacheSpec(
            block_size=source.block_size,
            num_kv_heads=source.num_kv_heads,
            head_size=C8_ROW_BYTES if hisparse else source.head_size,
            dtype=layer.impl.c8_cache_dtype if hisparse else source.dtype,
            cache_dtype_str=source.cache_dtype_str,
            sliding_window=self.window,
            uses_packed_sfa_main_cache=hisparse or getattr(source, "uses_packed_sfa_main_cache", False),
            block_stride_alignment=C8_ROW_BYTES if hisparse else None,
            dcp_sharded=False,
            source_layer_index=extract_layer_index(layer.layer_name),
        )

    def process_weights_after_loading(self, act_dtype=None):
        # The physical layer owns projection weights and their postprocessing.
        pass

    def _attend_dcp(self, impl, q_latent, q_rope, main_cache, metadata, window_metadata):
        num_tokens = q_latent.shape[0]
        first_output, first_lse = impl._execute_sparse_flash_attention_process(
            q_latent,
            q_rope,
            main_cache,
            impl._get_indexcache_topk_indices(num_tokens),
            metadata,
            metadata.cum_query_lens,
            metadata.seq_lens,
            return_lse=True,
        )
        # Derive window indices inside the graph from the live positions buffer.
        window_indices = sliding_window_indices(window_metadata.positions[:num_tokens], self.window)
        window_output, softmax_max, softmax_sum = DeviceOperator.execute_sparse_flash_attention_process(
            impl,
            q_latent,
            q_rope,
            self.kv_cache,
            window_indices,
            window_metadata,
            window_metadata.cum_query_lens,
            window_metadata.seq_lens,
            sparse_mode=0,
            return_lse=True,
        )
        return merge_bank_attention(first_output, first_lse, window_output, sfa_softmax_lse(softmax_max, softmax_sum))

    def _use_fused_attention(self, metadata: AscendSFAMetadata, q_latent: torch.Tensor, q_rope: torch.Tensor) -> bool:
        return (
            get_ascend_config().ascend_fusion_config.fusion_ops_two_bank_mla
            and self.impl.enable_sparse_sfa_c8
            and q_latent.shape[-1] == _FUSED_LATENT_DIM
            and q_rope.shape[-1] == _FUSED_ROPE_DIM
        )

    def _get_window_sinks(self, q_latent, q_rope, quant_block_size):
        packed = len(self.kv_cache) == 1
        if (
            q_latent.device.type != "npu"
            or get_ascend_device_type() != AscendDeviceType.A5
            or self.window != _CANN_SWA_WINDOW
            or self.kv_cache[0].shape[1] != _CANN_SWA_WINDOW
            or q_latent.shape[-1] != _FUSED_LATENT_DIM
            or q_rope.shape[-1] != _FUSED_ROPE_DIM
            or (packed and (self.kv_cache[0].dtype != torch.float8_e4m3fn or quant_block_size != SFA_QSFA_TILE_SIZE))
            or get_cann_sfa_lse_op(packed) is None
        ):
            return None
        if self.window_sinks is None:
            # A noncontributing sink selects ACLNN V2 for packed KV. Keep it alive across ACLGraph replays.
            self.window_sinks = q_latent.new_full((q_latent.shape[1],), -torch.inf, dtype=torch.float32)
        return self.window_sinks

    def attend(self, hidden_states, main_cache, metadata, output):
        impl = self._source_ref().impl
        hisparse = isinstance(impl, AscendHiSparseImpl)
        num_tokens = metadata.num_actual_tokens
        gather_kv = impl.pcp_enabled and needs_pcp_kv_gather(metadata, impl.is_pcp_decode_sharded)
        input_tokens = metadata.num_input_tokens if gather_kv else num_tokens
        if input_tokens == 0:
            return output.zero_()
        local_metadata = get_forward_context().attn_metadata[self.layer_name]
        slots = (
            impl._get_sfa_kv_slot_mapping(local_metadata) if gather_kv else local_metadata.slot_mapping[:input_tokens]
        )
        cos, sin = metadata.cos[:input_tokens], metadata.sin[:input_tokens]
        local_cache = self.kv_cache
        if hisparse:
            # Core allocates [blocks, heads, tokens, width]. The window owns
            # ordinary slots and must never write through the source handle.
            packed_window = local_cache.squeeze(1) if local_cache.ndim == 4 else local_cache
            local_cache = (packed_window,)
            q_c, kv = impl._project_native_qkv(hidden_states[:input_tokens])
            rope, latent, scales = AscendSFAImpl._exec_kv_local(impl, kv, cos, sin, local_cache, slots, local_metadata)
            payload = pack_c8_components(latent.contiguous(), rope.contiguous(), scales.contiguous())
            valid_rows = metadata.query_start_loc[-1:] if getattr(metadata, "hisparse_for_capture", False) else None
            if gather_kv:
                payload = get_pcp_group().all_gather(payload, dim=0)
                slots = slots[: payload.shape[0]]
                # PCP slot mappings already mark padding and duplicate decode rows with -1.
                valid_rows = None
            cache_ops.scatter_packed_kv(payload, payload[:, :0], packed_window.view(torch.uint8), slots, valid_rows)
            q_latent, q_rope = impl._finish_native_qkv(
                q_c, (rope, latent, scales), cos, sin, local_cache, slots, local_metadata, notify_hooks=False
            )
        else:
            q_latent, q_rope = impl.preprocess_kv_reuse(
                hidden_states[:input_tokens],
                cos,
                sin,
                target_cache=local_cache,
                slot_mapping=slots,
                attn_metadata=local_metadata,
            )
        impl._start_o_proj_weight_gather()
        if gather_kv and isinstance(impl, AscendSFADCPImpl):
            # Pass 1 consumed its gather. Supply the main history again on every
            # PCP rank, including ranks that will skip local window attention.
            impl._record_dcp_kv_gather_context(main_cache, metadata)
        if num_tokens == 0:
            latent_output = torch.zeros_like(q_latent)
            impl._finalize_o_proj(impl._v_up_proj(latent_output), output[:input_tokens])
            output[input_tokens:].zero_()
            return output
        indices = impl.topk_indices_buffer
        assert indices is not None
        q_latent, q_rope = q_latent[:num_tokens], q_rope[:num_tokens]
        first_indices = indices[:num_tokens]
        quant_block_size = impl.sfa_qsfa_tile_size if impl.uses_packed_sfa_main_cache else None
        if hisparse:
            use_tilelang = (
                metadata.num_decode_tokens == num_tokens
                and metadata.num_prefills == 0
                and not metadata.pcp_has_global_prefill
                and self._use_fused_attention(metadata, q_latent, q_rope)
                and impl.c8_cache_dtype == torch.float8_e4m3fn
                and impl.vllm_config.attention_config.indexer_kv_dtype == "fp8"
                and get_ascend_device_type() == AscendDeviceType.A5
            )
            latent_output = _c8_hisparse_loop_attention(
                impl,
                q_latent,
                q_rope,
                first_indices,
                metadata,
                local_cache[0],
                local_metadata.block_table,
                self.window,
                use_tilelang=use_tilelang,
            )
        elif isinstance(impl, AscendSFADCPImpl):
            latent_output = self._attend_dcp(impl, q_latent, q_rope, main_cache, metadata, local_metadata)
        elif self._use_fused_attention(metadata, q_latent, q_rope):
            from vllm_ascend.ops.tilelang.two_bank_mla import two_bank_mla_tilelang

            latent_output = two_bank_mla_tilelang(
                q_latent,
                q_rope,
                main_cache,
                local_cache,
                first_indices,
                metadata.block_table,
                metadata.query_start_loc,
                metadata.seq_lens,
                self.window,
                impl.scale,
                local_block_table=local_metadata.block_table,
                quant_block_size=quant_block_size,
                query_positions=metadata.positions[:num_tokens] if gather_kv else None,
            )
        else:
            latent_output = two_bank_mla(
                q_latent,
                q_rope,
                main_cache,
                local_cache,
                first_indices,
                metadata.block_table,
                metadata.query_start_loc,
                metadata.seq_lens,
                self.window,
                impl.scale,
                local_block_table=local_metadata.block_table,
                quant_block_size=quant_block_size,
                separate_banks=True,
                window_sinks=None if gather_kv else self._get_window_sinks(q_latent, q_rope, quant_block_size),
                # PCP assigns noncontiguous absolute positions to each rank.
                query_positions=metadata.positions[:num_tokens] if gather_kv else None,
            )
        if input_tokens > num_tokens:
            latent_output = torch.nn.functional.pad(latent_output, (0, 0, 0, 0, 0, input_tokens - num_tokens))
        impl._finalize_o_proj(impl._v_up_proj(latent_output), output[:input_tokens])
        output[input_tokens:].zero_()
        return output
