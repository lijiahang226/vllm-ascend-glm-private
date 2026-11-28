# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from copy import copy

import torch
import torch_npu
from torch import nn
from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.model_executor.layers.attention.attention import get_attention_context
from vllm.model_executor.layers.mla import MLAModules
from vllm.model_executor.models.deepseek_v2 import DeepseekV2MLAAttention
from vllm.triton_utils import HAS_TRITON
from vllm.utils.torch_utils import direct_register_custom_op

from vllm_ascend.attention.dsa_attn_kv_plan import write_dsa_cache
from vllm_ascend.attention.sfa_v1 import AscendSFAImpl
from vllm_ascend.device.device_op import DeviceOperator
from vllm_ascend.device.hardware_profile import DeviceAdaptorFamily, get_current_hardware_profile
from vllm_ascend.models.glm_loop.attention_ops import (
    causal_window_indices,
    merge_attention_banks,
    mrope_axes,
    paged_glm_attention,
    rotary_tables,
)
from vllm_ascend.ops.mla import AscendMultiHeadLatentAttention


class GlmLoopSFAImpl(AscendSFAImpl):
    """GLM's first-pass indexed KV and second-pass sliding-window KV."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.source_layer_name: str | None = None
        self.rotary_emb = kwargs["rotary_emb"]
        config = self.vllm_config.model_config.hf_text_config
        self.window = config.loop_swa_window
        # The 950DT CANN paged sparse API does not return valid max/sum
        # statistics for merging two banks. Use selected rows on this family.
        self.use_selected_pages = (
            get_current_hardware_profile().device_adaptor_family is DeviceAdaptorFamily.FP8_OPTIMIZED
        )
        if self.window < 1:
            raise ValueError("GLM loop requires a positive loop_swa_window")
        if (
            self.uses_packed_sfa_main_cache
            or self.enable_sparse_sfa_hif8
            or self.pcp_enabled
            or self.vllm_config.parallel_config.decode_context_parallel_size > 1
        ):
            raise NotImplementedError("GLM loop attention requires plain latent KV and local context parallel size 1")
        if self.indexer is not None:
            # The backend consumes the flag for both Q and K, including
            # contexts whose outer HF type is a multimodal container.
            self.indexer.impl.is_rope_neox_style = False
            self.indexer.impl._interleaved_native_rope = True

    def _exec_kv_local(self, kv_no_split, cos, sin, kv_cache, slots, attn_metadata):
        latent, rope = kv_cache[:2]
        if not self.use_selected_pages or (latent.is_contiguous() and rope.is_contiguous()):
            return super()._exec_kv_local(kv_no_split, cos, sin, kv_cache, slots, attn_metadata)
        # CANN materializes noncontiguous output planes before writing them.
        # Normalize and rotate only this step's tokens, then scatter directly
        # into physical pages without copying the persistent pool.
        tokens = kv_no_split.shape[0]
        if tokens:
            page_size = latent.shape[1]
            blocks = (tokens + page_size - 1) // page_size
            staging = tuple(view.new_empty((blocks, page_size, 1, view.shape[-1])) for view in (latent, rope))
            local_slots = torch.arange(tokens, device=slots.device, dtype=torch.int64)
            torch_npu.npu_kv_rmsnorm_rope_cache(
                kv_no_split.view(tokens, 1, 1, self.kv_lora_rank + self.qk_rope_head_dim),
                self.kv_a_layernorm.weight,
                cos,
                sin,
                local_slots,
                staging[1],
                staging[0],
                epsilon=self.kv_a_layernorm.variance_epsilon,
                cache_mode="PA",
            )
            for dest, current in zip((latent, rope), staging):
                write_dsa_cache(dest, current.flatten(0, 1)[:tokens], slots[:tokens])
        return None, None

    def _fused_preprocess_type(self):
        # Retain the physical weights for subsequent calls using a distinct
        # KV owner. This also keeps mark_fused_preprocess_weights consistent.
        return None

    def process_weights_after_loading(self, act_dtype: torch.dtype):
        if self.source_layer_name is None:
            return super().process_weights_after_loading(act_dtype)
        layers = self.vllm_config.compilation_config.static_forward_context
        source = layers[self.source_layer_name].impl
        self.W_UK_T = source.W_UK_T
        self.W_UV = source.W_UV
        self._quant_type = source._quant_type
        self.preprocess_type = source.preprocess_type

    def _get_indexer_attn_metadata(self):
        metadata = super()._get_indexer_attn_metadata()
        return copy(metadata) if metadata is not None else None

    def _prepare_indexer_metadata(self, indexer_metadata, attn_metadata):
        tables = attn_metadata.glm_loop_rotary_tables
        if HAS_TRITON:
            indexer_metadata.cos, indexer_metadata.sin = tables.indexer_cos, tables.indexer_sin
        else:
            indexer_metadata.cos, indexer_metadata.sin = tables.mla_cos, tables.mla_sin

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
        current_table = attn_metadata.block_table if block_table is None else block_table
        if self.source_layer_name is None:
            if self.use_selected_pages:
                return paged_glm_attention(
                    ql_nope,
                    q_pe,
                    [(kv_cache, topk_indices, current_table, actual_seq_lengths_query, actual_seq_lengths_key)],
                    self.scale,
                    attn_metadata.num_actual_tokens,
                    causal_positions=attn_metadata.positions,
                )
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
        source_metadata, _, source_kv, _ = get_attention_context(self.source_layer_name)
        if source_metadata is None:
            raise RuntimeError(f"Missing first-pass KV metadata for {self.source_layer_name}")
        rows = ql_nope.shape[0]
        window_indices = causal_window_indices(
            attn_metadata.positions[:rows], self.window, attn_metadata.num_actual_tokens
        )
        if self.use_selected_pages:
            return paged_glm_attention(
                ql_nope,
                q_pe,
                [
                    (
                        source_kv,
                        topk_indices,
                        source_metadata.block_table,
                        source_metadata.cum_query_lens,
                        source_metadata.seq_lens,
                    ),
                    (kv_cache, window_indices, current_table, actual_seq_lengths_query, actual_seq_lengths_key),
                ],
                self.scale,
                attn_metadata.num_actual_tokens,
            )
        first = DeviceOperator.execute_sparse_flash_attention_process(
            self,
            ql_nope,
            q_pe,
            source_kv,
            topk_indices,
            source_metadata,
            source_metadata.cum_query_lens,
            source_metadata.seq_lens,
            block_table=source_metadata.block_table,
            sparse_mode=0,
            return_lse=True,
        )
        # These are scheduler positions within each sequence. Multimodal
        # time/height/width coordinates do not address KV pages.
        second = DeviceOperator.execute_sparse_flash_attention_process(
            self,
            ql_nope,
            q_pe,
            kv_cache,
            window_indices,
            attn_metadata,
            actual_seq_lengths_query,
            actual_seq_lengths_key,
            block_table=attn_metadata.block_table if block_table is None else block_table,
            sparse_mode=0,
            return_lse=True,
        )
        live = torch.arange(rows, device=ql_nope.device) < attn_metadata.num_actual_tokens
        return merge_attention_banks(
            first, second, (topk_indices[..., 0] >= 0) & live[:, None], window_indices[..., 0] >= 0
        )


class GlmLoopAttention(DeepseekV2MLAAttention):
    def __init__(self, *, config, **kwargs):
        # DeepSeek's Ascend layer indexes the checkpoint descriptor using its
        # execution layer ID. Keep the shared HF descriptor physical and give
        # the attention constructor its own logical-slot view.
        config = copy(config)
        config.indexer_types = ["full" if kind == "F" else "shared" for kind in config.index_topk_pattern]
        super().__init__(config=config, **kwargs)
        owner = self.mla_attn.mla_attn
        if not isinstance(owner.impl, GlmLoopSFAImpl):
            raise NotImplementedError(
                f"GLM loop requires its sparse attention backend, got {type(owner.impl).__name__}"
            )
        self._bind_rotary_tables(owner)

    def _bind_rotary_tables(self, owner):
        rope = self.rotary_emb
        if not hasattr(rope, "glm_loop_axes"):
            config = owner.impl.vllm_config.model_config.hf_text_config
            params = config.rope_parameters
            dim = config.qk_rope_head_dim
            axes = mrope_axes(params["mrope_section"], dim, interleaved=params.get("mrope_interleaved", False))
            device = rope.cos_sin_cache.device
            frequencies = torch.arange(0, dim, 2, device=device, dtype=torch.float32) / dim
            rope.register_buffer("glm_loop_axes", torch.tensor(axes, device=device), persistent=False)
            rope.register_buffer("glm_loop_inv_freq", params["rope_theta"] ** (-frequencies), persistent=False)

    @classmethod
    def shared_slot(cls, source, vllm_config, prefix, topk_indices_buffer):
        """Build a logical invocation around existing projections, and register fresh KV."""
        if topk_indices_buffer is None or source.q_lora_rank is None:
            raise ValueError("A repeated GLM layer needs the first-pass Top-K buffer and low-rank Q")
        attention = cls.__new__(cls)
        nn.Module.__init__(attention)
        attention.indexer = None
        attention.indexer_rope_emb = None
        attention.rotary_emb = source.rotary_emb
        attention.topk_indices_buffer = topk_indices_buffer
        modules = MLAModules(
            kv_a_layernorm=source.kv_a_layernorm,
            kv_b_proj=source.kv_b_proj,
            rotary_emb=source.rotary_emb,
            o_proj=source.o_proj,
            fused_qkv_a_proj=source.fused_qkv_a_proj,
            kv_a_proj_with_mqa=None,
            q_a_layernorm=source.q_a_layernorm,
            q_b_proj=source.q_b_proj,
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
        impl = attention.mla_attn.mla_attn.impl
        if not isinstance(impl, GlmLoopSFAImpl):
            raise RuntimeError("A repeated GLM layer was assigned the wrong attention implementation")
        impl.source_layer_name = source.mla_attn.mla_attn.layer_name
        return attention

    def forward(self, positions, hidden_states, llama_4_scaling=None):
        if llama_4_scaling is not None:
            raise ValueError("GLM loop attention does not use Llama-4 scaling")
        output = torch.empty_like(hidden_states)
        torch.ops.vllm.glm_loop_mla_forward(positions, hidden_states, output, self.mla_attn.mla_attn.layer_name)
        return output


@eager_break_during_capture
def glm_loop_mla_forward(
    positions: torch.Tensor, hidden_states: torch.Tensor, output: torch.Tensor, layer_name: str
) -> None:
    metadata, owner, kv_cache, slot_mapping = get_attention_context(layer_name)
    if metadata is not None:
        metadata = copy(metadata)
        if slot_mapping is not None:
            metadata.slot_mapping = slot_mapping
        rope = owner.impl.rotary_emb
        tables = rotary_tables(
            positions[..., : metadata.num_input_tokens], rope.glm_loop_axes, rope.glm_loop_inv_freq, hidden_states.dtype
        )
        metadata.glm_loop_rotary_tables = tables
        metadata.cos, metadata.sin = tables.mla_cos, tables.mla_sin
    owner.impl.forward(owner.layer_name, hidden_states, kv_cache, metadata, output)


def _glm_loop_mla_forward_fake(
    positions: torch.Tensor, hidden_states: torch.Tensor, output: torch.Tensor, layer_name: str
) -> None:
    pass


direct_register_custom_op(
    op_name="glm_loop_mla_forward",
    op_func=glm_loop_mla_forward,
    mutates_args=["output"],
    fake_impl=_glm_loop_mla_forward_fake,
    dispatch_key="PrivateUse1",
)
