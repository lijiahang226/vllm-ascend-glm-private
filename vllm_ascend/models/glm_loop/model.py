# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from copy import copy

import torch
from torch import nn
from vllm.compilation.decorators import support_torch_compile
from vllm.model_executor.layers.fused_moe import RoutedScaleMode
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding
from vllm.model_executor.models.deepseek_v2 import (
    DeepseekV2DecoderLayer,
    DeepseekV2ForCausalLM,
    DeepseekV2MLP,
    DeepseekV2Model,
    DeepseekV2MoE,
)
from vllm.model_executor.models.interfaces import SupportsMRoPE
from vllm.model_executor.models.utils import make_empty_intermediate_tensors_factory
from vllm.platforms import current_platform
from vllm.sequence import IntermediateTensors

from .attention import GlmLoopAttention
from .layout import (
    check_glm_loop_gate_weights,
    compute_glm_loop_damp_beta,
    remap_glm_loop_weight_name,
    resolve_glm_loop_layout,
)


class GlmLoopDecoderLayer(DeepseekV2DecoderLayer):
    def __init__(self, vllm_config, prefix, topk_indices_buffer):
        nn.Module.__init__(self)
        config = vllm_config.model_config.hf_text_config
        self.layer_idx = int(prefix.rsplit(".", 1)[-1])
        self.hidden_size = config.hidden_size
        self.use_mha = False
        self.use_sequence_parallel_moe = False
        self.routed_scaling_factor = config.routed_scaling_factor
        self.self_attn = GlmLoopAttention(
            vllm_config,
            config,
            config.hidden_size,
            config.num_attention_heads,
            config.qk_nope_head_dim,
            config.qk_rope_head_dim,
            config.v_head_dim,
            config.q_lora_rank,
            config.kv_lora_rank,
            max_position_embeddings=config.max_position_embeddings,
            cache_config=vllm_config.cache_config,
            quant_config=vllm_config.quant_config,
            prefix=f"{prefix}.self_attn",
            topk_indices_buffer=topk_indices_buffer,
        )
        if self.layer_idx < config.first_k_dense_replace:
            self.mlp = DeepseekV2MLP(
                config.hidden_size,
                config.intermediate_size,
                config.hidden_act,
                quant_config=vllm_config.quant_config,
                prefix=f"{prefix}.mlp",
            )
        else:
            self.mlp = DeepseekV2MoE(
                config=config,
                parallel_config=vllm_config.parallel_config,
                quant_config=vllm_config.quant_config,
                prefix=f"{prefix}.mlp",
                routed_scale_mode=RoutedScaleMode.OUTPUT_FP16_GUARD,
            )
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)


@support_torch_compile
class GlmLoopModel(DeepseekV2Model):
    def __init__(self, *, vllm_config, prefix=""):
        nn.Module.__init__(self)
        config = vllm_config.model_config.hf_text_config
        if vllm_config.parallel_config.use_sequence_parallel_moe:
            raise ValueError("Ascend GLM Loop does not yet support FlashComm1 sequence parallelism")
        self.config = config
        self.hidden_size = config.hidden_size
        self.vocab_size = config.vocab_size
        self.device = current_platform.device_type
        self.is_v32 = True
        self.use_mha = False
        self.aux_hidden_state_layers = ()
        self.fused_shared_expert_layers = set()
        self.num_redundant_experts = vllm_config.parallel_config.eplb_config.num_redundant_experts
        self.loop_layout = layout = resolve_glm_loop_layout(config)
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            quant_config=vllm_config.quant_config,
            prefix=f"{prefix}.embed_tokens",
        )
        layers = []
        aliases = dict(layout.alias_pairs)
        topk_buffer = None
        moe_call_order = vllm_config.compilation_config.static_all_moe_layers
        for slot in range(layout.effective_layers):
            layer_prefix = f"{prefix}.layers.{slot}"
            if slot in aliases:
                source = layers[aliases[slot]]
                layer = copy(source)
                layer._modules = source._modules.copy()
                layer.layer_idx = slot
                layer.self_attn = GlmLoopAttention.shared_slot(
                    source.self_attn,
                    vllm_config,
                    f"{layer_prefix}.self_attn",
                    source.self_attn.mla_attn.topk_indices_buffer,
                )
                moe_call_order.extend(source._moe_forward_names)
            else:
                if config.index_topk_pattern[slot] == "F":
                    # An anchor's Top-K must survive every subsequent loop slot.
                    topk_buffer = torch.empty(
                        vllm_config.scheduler_config.max_num_batched_tokens,
                        config.index_topk,
                        device=self.device,
                        dtype=torch.int32,
                    )
                before = len(moe_call_order)
                layer = GlmLoopDecoderLayer(vllm_config, layer_prefix, topk_buffer)
                layer._moe_forward_names = tuple(moe_call_order[before:])
            layers.append(layer)
        self.layers = nn.ModuleList(layers)
        self.start_layer, self.end_layer = 0, layout.effective_layers
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.loop_damp_gates = nn.ModuleList(nn.Linear(config.hidden_size, 1) for _ in range(layout.cycles))
        self.make_empty_intermediate_tensors = make_empty_intermediate_tensors_factory(
            ["hidden_states", "residual"],
            config.hidden_size,
        )

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        hidden_states = self.embed_input_ids(input_ids) if inputs_embeds is None else inputs_embeds
        residual = None
        cycle_input = None
        beta = None
        layout = self.loop_layout
        for slot, layer in enumerate(self.layers):
            if slot in layout.region_boundaries:
                if residual is not None:
                    hidden_states = hidden_states + residual
                if cycle_input is not None:
                    hidden_states = cycle_input + beta * (hidden_states - cycle_input)
                residual = None
                if slot < layout.first_coda_slot:
                    beta = compute_glm_loop_damp_beta(self.loop_damp_gates[layout.cycle_index(slot)], hidden_states)
                    cycle_input = hidden_states
                    hidden_states = hidden_states.clone()
            hidden_states, residual = layer(positions, hidden_states, residual)
        if residual is not None:
            hidden_states = hidden_states + residual
        if layout.coda_layers == 0:
            hidden_states = cycle_input + beta * (hidden_states - cycle_input)
        return self.norm(hidden_states)


class GlmLoopForCausalLM(DeepseekV2ForCausalLM, SupportsMRoPE):
    model_cls = GlmLoopModel

    def set_moe_parameters(self):
        self.num_expert_groups = self.config.n_group
        self.moe_mlp_layers = list(
            {id(layer.mlp): layer.mlp for layer in self.model.layers if isinstance(layer.mlp, DeepseekV2MoE)}.values()
        )
        self.moe_layers = [layer.experts for layer in self.moe_mlp_layers]
        self.extract_moe_parameters(self.moe_mlp_layers[-1] if self.moe_mlp_layers else None)
        self.num_moe_layers = len(self.moe_layers)

    def get_mrope_input_positions(self, input_tokens, mm_features):
        if mm_features:
            raise ValueError("The text-only GLM Loop architecture does not accept media")
        return torch.arange(len(input_tokens), dtype=torch.long).repeat(3, 1), 0

    def load_weights(self, weights):
        layout = self.model.loop_layout
        remapped = (
            (new_name, tensor)
            for name, tensor in weights
            if (new_name := remap_glm_loop_weight_name(name, layout)) is not None
        )
        loaded = super().load_weights(remapped)
        check_glm_loop_gate_weights(layout, loaded)
        return loaded
