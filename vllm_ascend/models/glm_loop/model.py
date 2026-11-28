# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Iterable
from copy import copy

import torch
import torch.nn.functional as F
from torch import nn
from vllm.compilation.decorators import support_torch_compile
from vllm.config import VllmConfig
from vllm.distributed import get_pp_group
from vllm.distributed.utils import get_pp_indices
from vllm.model_executor.layers.fused_moe.config import RoutedScaleMode
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.quantization.utils.quant_utils import GroupShape, scaled_dequantize
from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding
from vllm.model_executor.models.deepseek_v2 import (
    DeepseekV2DecoderLayer,
    DeepseekV2ForCausalLM,
    DeepseekV2MLP,
    DeepseekV2Model,
    DeepseekV2MoE,
    get_fused_shared_expert_layers,
)
from vllm.model_executor.models.interfaces import SupportsMRoPE
from vllm.model_executor.models.utils import PPMissingLayer, make_empty_intermediate_tensors_factory, make_layers
from vllm.platforms import current_platform
from vllm.sequence import IntermediateTensors

from .layout import GlmLoopLayout


class GlmLoopDecoderLayer(DeepseekV2DecoderLayer):
    def __init__(self, vllm_config: VllmConfig, prefix: str, topk_indices_buffer: torch.Tensor, physical_layer: int):
        # Isolate worker attention registration from the registry's CPU-only class inspection.
        from .attention import GlmLoopAttention

        nn.Module.__init__(self)
        config = vllm_config.model_config.hf_text_config
        self.layer_idx = int(prefix.rsplit(".", 1)[-1])
        self.hidden_size = config.hidden_size
        self.use_mha = False
        self.use_sequence_parallel_moe = False
        self.routed_scaling_factor = config.routed_scaling_factor
        quant_config = vllm_config.quant_config
        attention_quant = quant_config
        if quant_config is not None and quant_config.get_name() == "fp8":
            # The sparse MLA implementation absorbs this projection as a dense
            # BF16 matrix. All other FP8 projections keep the checkpoint scheme.
            attention_quant = copy(quant_config)
            attention_quant.ignored_layers = [*(quant_config.ignored_layers or ()), f"{prefix}.self_attn.kv_b_proj"]
        self.self_attn = GlmLoopAttention(
            vllm_config=vllm_config,
            config=config,
            hidden_size=config.hidden_size,
            num_heads=config.num_attention_heads,
            qk_nope_head_dim=config.qk_nope_head_dim,
            qk_rope_head_dim=config.qk_rope_head_dim,
            v_head_dim=config.v_head_dim,
            q_lora_rank=config.q_lora_rank,
            kv_lora_rank=config.kv_lora_rank,
            max_position_embeddings=config.max_position_embeddings,
            cache_config=vllm_config.cache_config,
            quant_config=attention_quant,
            prefix=f"{prefix}.self_attn",
            topk_indices_buffer=topk_indices_buffer,
        )
        layer_type = config.mlp_layer_types[physical_layer]
        if layer_type == "dense":
            self.mlp = DeepseekV2MLP(
                hidden_size=config.hidden_size,
                intermediate_size=config.intermediate_size,
                hidden_act=config.hidden_act,
                quant_config=quant_config,
                prefix=f"{prefix}.mlp",
            )
        elif layer_type == "sparse":
            self.mlp = DeepseekV2MoE(
                config=config,
                parallel_config=vllm_config.parallel_config,
                quant_config=quant_config,
                routed_scale_mode=RoutedScaleMode.ROUTER,
                prefix=f"{prefix}.mlp",
            )
        else:
            raise ValueError(f"Unknown GLM loop MLP type {layer_type!r}")
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def shared_slot(self, vllm_config: VllmConfig, prefix: str, topk_indices_buffer: torch.Tensor):
        # Share the trained projections, MLP and norms, while replacing the
        # attention child with an independently registered execution/cache slot.
        layer = copy(self)
        layer._modules = self._modules.copy()
        layer.layer_idx = int(prefix.rsplit(".", 1)[-1])
        layer.self_attn = self.self_attn.shared_slot(
            self.self_attn, vllm_config, f"{prefix}.self_attn", topk_indices_buffer
        )
        return layer


def compute_damp_beta(gate: nn.Linear, hidden: torch.Tensor) -> torch.Tensor:
    # The checkpoint's parameter-free gate norm uses the activation dtype's
    # default epsilon. Accumulate both the normalization and sigmoid in FP32.
    normalized = F.rms_norm(hidden.float(), (hidden.size(-1),), eps=torch.finfo(hidden.dtype).eps)
    return torch.sigmoid(F.linear(normalized, gate.weight.float(), gate.bias.float()))


@support_torch_compile(
    dynamic_arg_dims={"input_ids": 0, "positions": -1, "intermediate_tensors": 0, "inputs_embeds": 0}
)
class GlmLoopModel(DeepseekV2Model):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        nn.Module.__init__(self)
        self.config = config = vllm_config.model_config.hf_text_config
        self.loop_layout = layout = GlmLoopLayout.from_config(config)
        self.device = current_platform.device_type
        self.hidden_size = config.hidden_size
        self.vocab_size = config.vocab_size
        self.use_mha = False
        self.is_v32 = True
        self.aux_hidden_state_layers = ()
        self.num_redundant_experts = vllm_config.parallel_config.eplb_config.num_redundant_experts
        pp = get_pp_group()
        start, end = get_pp_indices(layout.executed_layers, pp.rank_in_group, pp.world_size)
        layout.validate_stage(start, end, config.indexer_types)
        self.embed_tokens = (
            VocabParallelEmbedding(
                config.vocab_size,
                config.hidden_size,
                quant_config=vllm_config.quant_config,
                prefix=f"{prefix}.embed_tokens",
            )
            if pp.is_first_rank
            else PPMissingLayer()
        )
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps) if pp.is_last_rank else PPMissingLayer()
        self.loop_damp_gates = nn.ModuleList(
            nn.Linear(config.hidden_size, 1, bias=True) if start <= layout.prelude < end else PPMissingLayer()
            for _ in range(layout.cycles)
        )
        sources = {}
        active_topk = None
        ordinary_topk = None
        moe_order = vllm_config.compilation_config.static_all_moe_layers

        def make_layer(prefix: str):
            nonlocal active_topk, ordinary_topk
            slot = int(prefix.rsplit(".", 1)[-1])
            physical = layout.physical_layer(slot)
            if layout.prelude + layout.loop <= slot < layout.coda_start:
                owner, anchor_buffer, call_names = sources[physical]
                moe_order.extend(call_names)
                return owner.shared_slot(vllm_config, prefix, anchor_buffer)
            in_loop = layout.prelude <= slot < layout.prelude + layout.loop
            if layout.has_full_indexer(slot, config.indexer_types):
                if in_loop or ordinary_topk is None:
                    active_topk = torch.empty(
                        vllm_config.scheduler_config.max_num_batched_tokens,
                        config.index_topk,
                        device=self.device,
                        dtype=torch.int32,
                    )
                    if not in_loop:
                        ordinary_topk = active_topk
                else:
                    active_topk = ordinary_topk
            before = len(moe_order)
            layer = GlmLoopDecoderLayer(vllm_config, prefix, active_topk, physical_layer=physical)
            if in_loop:
                sources[physical] = (layer, active_topk, tuple(moe_order[before:]))
            return layer

        self.start_layer, self.end_layer, self.layers = make_layers(
            layout.executed_layers, make_layer, prefix=f"{prefix}.layers"
        )
        self.fused_shared_expert_layers = get_fused_shared_expert_layers(
            self, DeepseekV2MoE, enable_eplb=vllm_config.parallel_config.enable_eplb
        )
        self.make_empty_intermediate_tensors = make_empty_intermediate_tensors_factory(
            ["hidden_states", "residual"], config.hidden_size
        )
        quant = vllm_config.quant_config
        self.block_shape = tuple(quant.weight_block_size) if quant is not None and quant.get_name() == "fp8" else None
        self.pending_kv_b: dict[str, dict[str, torch.Tensor]] = {}
        self.loaded_kv_b: set[str] = set()
        self.loaded_indexer_inputs: set[str] = set()

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        pp = get_pp_group()
        if pp.is_first_rank:
            hidden = self.embed_input_ids(input_ids) if inputs_embeds is None else inputs_embeds
            residual = None
        else:
            assert intermediate_tensors is not None
            hidden, residual = intermediate_tensors["hidden_states"], intermediate_tensors["residual"]
        layout = self.loop_layout
        cycle_input = beta = None
        for slot in range(self.start_layer, self.end_layer):
            offset = slot - layout.prelude
            in_loop = 0 <= offset < layout.cycles * layout.loop
            if in_loop and offset % layout.loop == 0:
                cycle_input = hidden if residual is None else hidden + residual
                beta = compute_damp_beta(self.loop_damp_gates[offset // layout.loop], cycle_input)
                # Decoder kernels may reuse the input allocation as their residual.
                hidden, residual = cycle_input.clone(), None
            hidden, residual = self.layers[slot](positions, hidden, residual)
            if in_loop and (offset + 1) % layout.loop == 0:
                assert cycle_input is not None and beta is not None
                output = hidden if residual is None else hidden + residual
                hidden = torch.lerp(cycle_input.float(), output.float(), beta).to(output.dtype)
                residual = None
        if not pp.is_last_rank:
            if residual is None:
                residual = torch.zeros_like(hidden)
            return IntermediateTensors({"hidden_states": hidden, "residual": residual})
        return self.norm(hidden if residual is None else hidden + residual)

    def _weights_for_mla(self, weights: Iterable[tuple[str, torch.Tensor]]):
        if self.block_shape is None:
            yield from weights
            return
        for name, tensor in weights:
            prefix, _, component = name.rpartition(".")
            if prefix.endswith((".self_attn.indexer.wk", ".self_attn.indexer.weights_proj")):
                slot = int(prefix.split(".")[1])
                if self.start_layer <= slot < self.end_layer and self.loop_layout.has_full_indexer(
                    slot, self.config.indexer_types
                ):
                    self.loaded_indexer_inputs.add(name)
            if not prefix.endswith(".self_attn.kv_b_proj") or component not in ("weight", "weight_scale_inv"):
                yield name, tensor
                continue
            slot = int(prefix.split(".")[1])
            if not self.start_layer <= slot < self.end_layer:
                continue
            pair = self.pending_kv_b.setdefault(prefix, {})
            if component in pair:
                raise ValueError(f"Duplicate GLM loop FP8 tensor {name}")
            pair[component] = tensor
            if len(pair) == 2:
                weight, scales = pair["weight"], pair["weight_scale_inv"]
                rows, cols = self.block_shape
                if weight.ndim != 2 or scales.shape != (
                    (weight.size(0) + rows - 1) // rows,
                    (weight.size(1) + cols - 1) // cols,
                ):
                    raise ValueError(f"Invalid GLM loop FP8 weight/scale tile geometry for {prefix}")
                if weight.dtype != torch.float8_e4m3fn or scales.dtype != torch.float32:
                    raise ValueError(f"GLM loop {prefix} requires E4M3 weights and FP32 inverse scales")
                dense = scaled_dequantize(weight, scales, group_shape=GroupShape(rows, cols), out_dtype=torch.bfloat16)
                del self.pending_kv_b[prefix]
                self.loaded_kv_b.add(prefix)
                yield f"{prefix}.weight", dense

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        return super().load_weights(self._weights_for_mla(weights))


class GlmLoopForCausalLM(DeepseekV2ForCausalLM, SupportsMRoPE):
    model_cls = GlmLoopModel

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        # The upstream constructor adjusts this mapping for the chosen projections.
        self.packed_modules_mapping = dict(type(self).packed_modules_mapping)
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        self._nested_loader = vllm_config.model_config.is_submodel_config
        self._loaded_gates: set[str] = set()

    def set_moe_parameters(self):
        self.num_expert_groups = self.config.n_group
        self.expert_weights = []
        self.moe_mlp_layers = list(
            dict.fromkeys(
                layer.mlp
                for layer in self.model.layers
                if not isinstance(layer, PPMissingLayer) and isinstance(layer.mlp, DeepseekV2MoE)
            )
        )
        self.moe_layers = [mlp.experts for mlp in self.moe_mlp_layers]
        self.num_moe_layers = len(self.moe_layers)
        self.extract_moe_parameters(self.moe_mlp_layers[-1] if self.moe_mlp_layers else None)

    def get_mrope_input_positions(self, input_tokens, mm_features):
        if mm_features:
            raise ValueError("GLM loop text-only model does not accept media features")
        return torch.arange(len(input_tokens), dtype=torch.long).repeat(3, 1), 0

    def _local_weights(self, weights: Iterable[tuple[str, torch.Tensor]]):
        layout = self.model.loop_layout
        for name, tensor in weights:
            target = layout.remap_weight(name)
            if target is None:
                continue
            if target.startswith("model.layers."):
                slot = int(target.split(".", 3)[2])
                if not self.model.start_layer <= slot < self.model.end_layer:
                    continue
            elif target.startswith("model.loop_damp_gates."):
                cycle = int(target.split(".", 3)[2])
                if isinstance(self.model.loop_damp_gates[cycle], PPMissingLayer):
                    continue
            yield target, tensor

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loaded = super().load_weights(self._local_weights(weights))
        self._loaded_gates.update(name for name in loaded if name.startswith("model.loop_damp_gates."))
        if not self._nested_loader:
            self.verify_glm_loop_weights_loaded()
        return loaded

    def verify_glm_loop_weights_loaded(self) -> None:
        model = self.model
        missing = {
            f"model.loop_damp_gates.{index}.{name}"
            for index, gate in enumerate(model.loop_damp_gates)
            if not isinstance(gate, PPMissingLayer)
            for name, _ in gate.named_parameters()
        } - self._loaded_gates
        if model.block_shape is not None:
            layout = model.loop_layout
            expected = {
                f"layers.{slot}.self_attn.kv_b_proj"
                for slot in range(model.start_layer, model.end_layer)
                if not layout.prelude + layout.loop <= slot < layout.coda_start
            }
            missing.update(expected - model.loaded_kv_b)
            indexer_inputs = {
                f"layers.{slot}.self_attn.indexer.{component}"
                for slot in range(model.start_layer, model.end_layer)
                if layout.has_full_indexer(slot, model.config.indexer_types)
                for component in ("wk.weight", "wk.weight_scale_inv", "weights_proj.weight")
            }
            missing.update(indexer_inputs - model.loaded_indexer_inputs)
        missing.update(model.pending_kv_b)
        missing.update(getattr(model, "_pending_indexer_wk_fp8", {}))
        if missing:
            raise ValueError(f"GLM loop checkpoint is missing local gates or FP8 projection tensors: {sorted(missing)}")
        self._loaded_gates.clear()
        model.loaded_kv_b.clear()
        model.loaded_indexer_inputs.clear()
