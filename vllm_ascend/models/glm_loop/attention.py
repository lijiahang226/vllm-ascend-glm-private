# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from copy import copy

import torch
from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.mla import MLAModules
from vllm.model_executor.models.deepseek_v2 import DeepseekV2MLAAttention
from vllm.utils.torch_utils import direct_register_custom_op

from vllm_ascend.attention.sfa_v1 import AscendSFAImpl
from vllm_ascend.attention.utils import PreprocessType
from vllm_ascend.device.device_op import DeviceOperator
from vllm_ascend.ops.mla import AscendMultiHeadLatentAttention
from vllm_ascend.ops.rotary_embedding import _record_cos_and_sin_cache

from .ops import causal_window_indices, loop_rope, merge_attention_banks, mrope_axis_map


class GlmLoopSFAImpl(AscendSFAImpl):
    """SFA with independently cached loop slots and shared physical projections."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.loop_source_name = None
        if self.indexer is not None:
            self.indexer.is_rope_neox_style = False
        config = self.vllm_config.model_config.hf_text_config
        self.loop_window = config.loop_swa_window
        self.loop_axes = None
        self.loop_inverse_frequency = None

    def _resolve_preprocess_type(self, act_dtype):
        # Each physical layer owns projection packing. Later slots reuse it.
        quant_method = self._get_layer_quant_method(self.fused_qkv_a_proj)
        self._quant_type = type(quant_method) if quant_method is not None else None
        return PreprocessType.NATIVE

    def process_weights_after_loading(self, act_dtype):
        if self.loop_source_name is None:
            return super().process_weights_after_loading(act_dtype)
        source = self.vllm_config.compilation_config.static_forward_context[self.loop_source_name].impl
        self.W_UK_T = source.W_UK_T
        self.W_UV = source.W_UV
        self.preprocess_type = source.preprocess_type
        self._quant_type = source._quant_type

    def _prepare_indexer_metadata(self, indexer_metadata, attn_metadata):
        indexer_metadata.cos = attn_metadata.cos
        indexer_metadata.sin = attn_metadata.sin

    def _execute_sparse_flash_attention_process(
        self,
        ql_nope,
        q_pe,
        kv_cache,
        topk_indices,
        attn_metadata,
        actual_seq_lengths_query,
        actual_seq_lengths_key,
        block_table=None,
    ):
        if self.loop_source_name is None:
            return super()._execute_sparse_flash_attention_process(
                ql_nope,
                q_pe,
                kv_cache,
                topk_indices,
                attn_metadata,
                actual_seq_lengths_query,
                actual_seq_lengths_key,
                block_table,
            )
        context = get_forward_context()
        source = context.no_compile_layers[self.loop_source_name]
        source_metadata = context.attn_metadata[self.loop_source_name]
        source_cache = source.impl._compose_sfa_kv_cache(source.kv_cache)
        # Both index lists are already causal. Mode 0 consumes their valid
        # prefix and excludes trailing -1 entries from the softmax statistics.
        first = DeviceOperator.execute_sparse_flash_attention_process(
            self,
            ql_nope,
            q_pe,
            source_cache,
            topk_indices,
            source_metadata,
            actual_seq_lengths_query,
            actual_seq_lengths_key,
            block_table=source_metadata.block_table,
            sparse_mode=0,
            return_lse=True,
        )
        window_indices = causal_window_indices(attn_metadata.positions[: ql_nope.shape[0]], self.loop_window)
        second = DeviceOperator.execute_sparse_flash_attention_process(
            self,
            ql_nope,
            q_pe,
            kv_cache,
            window_indices,
            attn_metadata,
            actual_seq_lengths_query,
            actual_seq_lengths_key,
            block_table=block_table,
            sparse_mode=0,
            return_lse=True,
        )
        return merge_attention_banks(first, second)


class GlmLoopAttention(DeepseekV2MLAAttention):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Metadata builders require a 1-D table before forward replaces it
        # with the request's three-axis positions. Own the derived tables on
        # the shared rotary module so sleep/wake restores their storage.
        rope = self.rotary_emb
        if not hasattr(rope, "_glm_loop_cos"):
            cos, sin = rope.cos_sin_cache.chunk(2, dim=-1)
            rope.register_buffer("_glm_loop_cos", cos.repeat_interleave(2, dim=-1), persistent=False)
            rope.register_buffer("_glm_loop_sin", sin.repeat_interleave(2, dim=-1), persistent=False)
            config = self.mla_attn.mla_attn.impl.vllm_config.model_config.hf_text_config
            axes = torch.tensor(mrope_axis_map(config.rope_parameters["mrope_section"]), device=cos.device)
            theta = config.rope_parameters.get("rope_theta", 1000000)
            inverse_frequency = theta ** (
                -torch.arange(0, config.qk_rope_head_dim, 2, device=cos.device, dtype=torch.float32)
                / config.qk_rope_head_dim
            )
            rope.register_buffer("_glm_loop_axes", axes, persistent=False)
            rope.register_buffer("_glm_loop_inverse_frequency", inverse_frequency, persistent=False)
        _record_cos_and_sin_cache(rope._glm_loop_cos, rope._glm_loop_sin)
        self._bind_rope_buffers()

    def _bind_rope_buffers(self):
        impl = self.mla_attn.mla_attn.impl
        impl.loop_axes = self.rotary_emb._glm_loop_axes
        impl.loop_inverse_frequency = self.rotary_emb._glm_loop_inverse_frequency

    def forward(self, positions, hidden_states, llama_4_scaling=None):
        output = torch.empty_like(hidden_states)
        torch.ops.vllm.glm_loop_mla_forward(positions, hidden_states, output, self.mla_attn.prefix)
        return output

    @classmethod
    def shared_slot(cls, source, vllm_config, prefix, topk_indices_buffer):
        attention = copy(source)
        attention._modules = source._modules.copy()
        attention.indexer = None
        attention.indexer_rope_emb = None
        modules = MLAModules(
            kv_a_layernorm=source.kv_a_layernorm,
            kv_b_proj=source.kv_b_proj,
            rotary_emb=source.rotary_emb,
            o_proj=source.o_proj,
            fused_qkv_a_proj=source.fused_qkv_a_proj,
            q_a_layernorm=source.q_a_layernorm,
            q_b_proj=source.q_b_proj,
            kv_a_proj_with_mqa=None,
            q_proj=None,
            indexer=None,
            is_sparse=True,
            topk_indices_buffer=topk_indices_buffer,
        )
        attention.mla_attn = AscendMultiHeadLatentAttention(
            source.hidden_size,
            source.num_local_heads,
            source.scaling,
            source.qk_nope_head_dim,
            source.qk_rope_head_dim,
            source.v_head_dim,
            source.q_lora_rank,
            source.kv_lora_rank,
            modules,
            vllm_config.cache_config,
            vllm_config.quant_config,
            prefix,
            skip_topk=True,
        )
        attention.mla_attn.mla_attn.impl.loop_source_name = source.mla_attn.mla_attn.layer_name
        attention._bind_rope_buffers()
        return attention


@eager_break_during_capture
def glm_loop_mla_forward(
    positions: torch.Tensor,
    hidden_states: torch.Tensor,
    output: torch.Tensor,
    layer_name: str,
) -> None:
    context = get_forward_context()
    wrapper = context.no_compile_layers[layer_name]
    layer = wrapper.mla_attn
    metadata = context.attn_metadata[layer.layer_name] if context.attn_metadata else None
    if metadata is not None:
        metadata = copy(metadata)
        metadata.cos, metadata.sin = loop_rope(
            positions[..., : metadata.num_input_tokens],
            layer.impl.loop_inverse_frequency,
            layer.impl.loop_axes,
            hidden_states.dtype,
        )
    layer.impl.forward(layer.layer_name, hidden_states, layer.kv_cache, metadata, output)


def glm_loop_mla_forward_fake(
    positions: torch.Tensor,
    hidden_states: torch.Tensor,
    output: torch.Tensor,
    layer_name: str,
) -> None:
    return


direct_register_custom_op(
    op_name="glm_loop_mla_forward",
    op_func=glm_loop_mla_forward,
    mutates_args=["output"],
    fake_impl=glm_loop_mla_forward_fake,
    dispatch_key="PrivateUse1",
)
