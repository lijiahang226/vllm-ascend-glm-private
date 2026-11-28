# SPDX-License-Identifier: Apache-2.0

import torch
from torch import nn
from vllm.compilation.decorators import ignore_torch_compile
from vllm.distributed import tensor_model_parallel_all_gather
from vllm.model_executor.models.deepseek_v2 import DeepseekV2Model
from vllm.model_executor.models.interfaces import SupportsMRoPE
from vllm.model_executor.models.utils import extract_layer_index

from vllm_ascend.attention.sfa_v1 import AscendSFAImpl
from vllm_ascend.models.deepseek_mtp import AscendGlmMoeDsaForCausalLM
from vllm_ascend.models.glm54.config import validate_glm54_config
from vllm_ascend.models.glm54.loop import DampGate, LoopKVCache, interleaved_rope, register_mrope


def expand_loop_moe_calls(compilation_config, first_owned_entry, loop):
    registered = compilation_config.static_all_moe_layers
    owned = registered[first_owned_entry:]
    prelude = [name for name in owned if extract_layer_index(name) < loop.start]
    repeated = [name for name in owned if loop.start <= extract_layer_index(name) < loop.end]
    coda = [name for name in owned if extract_layer_index(name) >= loop.end]
    # The dispatcher consumes an entry per invocation, including reused layers.
    registered[first_owned_entry:] = prelude + repeated + repeated + coda


@ignore_torch_compile
class Glm54Model(DeepseekV2Model):
    # The opaque attention operators consume Python state changed between loop
    # passes. Dynamo cannot represent those changes; ACLGraph still captures
    # the resulting device operations when FULL_DECODE_ONLY is enabled.
    def __init__(self, *, vllm_config, prefix=""):
        self.loop_config = validate_glm54_config(vllm_config)
        first_moe_entry = len(vllm_config.compilation_config.static_all_moe_layers)
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        expand_loop_moe_calls(vllm_config.compilation_config, first_moe_entry, self.loop_config)
        self.damp_gates = nn.ModuleList(DampGate(self.hidden_size) for _ in range(2))
        self.attention_impls = [layer.self_attn.mla_attn.mla_attn.impl for layer in self.layers]
        register_mrope(self, self.config, self.device)
        self.loop_caches = nn.ModuleList()
        for idx in range(self.loop_config.start, self.loop_config.end):
            attention = self.layers[idx].self_attn.mla_attn.mla_attn
            impl = attention.impl
            if not isinstance(impl, AscendSFAImpl):
                raise ValueError("GLM-5.4 requires the Ascend SFA backend")
            cache = LoopKVCache(attention, f"{prefix}.layers.{idx}.loop_kv", self.loop_config.window, vllm_config)
            self.loop_caches.append(cache)
            impl.on_topk_selected = cache.save_topk

    def _run_layers(self, positions, hidden_states, residual, start, end):
        single_token = positions.shape[0] == 1
        for idx in range(start, end):
            layer = self.layers[idx]
            hidden_states, residual = layer(positions, hidden_states, residual, None)
            if single_token and layer.use_sequence_parallel_moe:
                # A one-row shard looks like the full input to the next decoder layer.
                states = torch.cat((hidden_states, residual), dim=-1)
                states = tensor_model_parallel_all_gather(states, 0)[:1]
                hidden_states, residual = states.chunk(2, dim=-1)
        return hidden_states, residual

    @staticmethod
    def _finish_region(hidden_states, residual, num_tokens):
        if residual is not None:
            hidden_states = hidden_states + residual
        if hidden_states.shape[0] != num_tokens:
            hidden_states = tensor_model_parallel_all_gather(hidden_states, 0)[:num_tokens]
        return hidden_states

    def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None):
        if intermediate_tensors is not None:
            raise ValueError("GLM-5.4 does not support pipeline intermediate tensors")
        hidden_states = self.embed_input_ids(input_ids) if inputs_embeds is None else inputs_embeds
        implementations = getattr(self, "attention_impls", ())
        if getattr(self, "rope_frequency", None) is not None:
            rope = interleaved_rope(positions, self.rope_frequency, self.rope_axes, hidden_states.dtype)
            for impl in implementations:
                impl.position_rope = rope
        positions = positions[0] if positions.ndim == 2 else positions
        num_tokens = positions.shape[0]
        start, end = self.loop_config.start, self.loop_config.end
        try:
            hidden_states, residual = self._run_layers(positions, hidden_states, None, 0, start)
            hidden_states = self._finish_region(hidden_states, residual, num_tokens)
            for pass_idx, gate in enumerate(self.damp_gates):
                if pass_idx == 1:
                    for cache in self.loop_caches:
                        cache.impl.kv_reuse_forward = cache.attend
                inputs = hidden_states
                candidate, residual = self._run_layers(positions, inputs.clone(), None, start, end)
                candidate = self._finish_region(candidate, residual, num_tokens)
                hidden_states = gate(inputs, candidate)
            hidden_states, residual = self._run_layers(positions, hidden_states, None, end, self.end_layer)
            hidden_states = self.norm(hidden_states) if residual is None else self.norm(hidden_states, residual)[0]
            return self._finish_region(hidden_states, None, num_tokens)
        finally:
            for cache in self.loop_caches:
                cache.impl.kv_reuse_forward = None
                cache.saved_indices = None
            for impl in implementations:
                impl.position_rope = None


def check_cycle_gate_weights(loaded: set[str], prefix: str = "") -> None:
    required = {
        f"{prefix}model.damp_gates.{cycle}.proj.{parameter}" for cycle in range(2) for parameter in ("weight", "bias")
    }
    if missing := required - loaded:
        raise ValueError(f"GLM-5.4 checkpoint is missing cycle gate tensors: {sorted(missing)}")


class Glm54ForCausalLM(AscendGlmMoeDsaForCausalLM, SupportsMRoPE):
    model_cls = Glm54Model
    validate_gate_weights_on_load = True

    def get_mrope_input_positions(self, input_tokens, mm_features):
        if mm_features:
            raise ValueError("Use the multimodal GLM-5.4 wrapper for media inputs")
        return torch.arange(len(input_tokens)).repeat(3, 1), 0

    def load_weights(self, weights):
        def physical_weights():
            for name, tensor in weights:
                if name.startswith("model.language_model."):
                    name = "model." + name[len("model.language_model.") :]
                if name.startswith("model.layers.") and int(name.split(".")[2]) >= self.config.num_hidden_layers:
                    continue
                if name.startswith("loop_region_gate_1_"):
                    gate, parameter = name.split(".", 1)
                    cycle = int(gate.rsplit("_", 1)[1])
                    name = f"model.damp_gates.{cycle}.proj.{parameter}"
                yield name.replace(".self_attn.indexers_proj.", ".self_attn.indexer.weights_proj."), tensor

        loaded = super().load_weights(physical_weights())
        if self.validate_gate_weights_on_load:
            check_cycle_gate_weights(loaded)
        return loaded


Glm54DummyModel = Glm54Model
Glm54DummyForCausalLM = Glm54ForCausalLM
