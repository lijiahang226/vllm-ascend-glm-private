# SPDX-License-Identifier: Apache-2.0

from contextlib import contextmanager, nullcontext
from copy import copy

from vllm.config import set_current_vllm_config
from vllm.model_executor.model_loader.utils import configure_quant_config
from vllm.model_executor.models.utils import WeightsMapper, get_draft_quant_config
from vllm.platforms import current_platform

from vllm_ascend.models.deepseek_mtp import AscendDeepSeekMTP
from vllm_ascend.models.glm54.loop import interleaved_rope, register_mrope
from vllm_ascend.models.glm54.model import map_glm54_checkpoint_weight
from vllm_ascend.ops.layernorm import AscendRMSNorm


class Glm54MTP(AscendDeepSeekMTP):
    packed_modules_mapping = {
        "gate_up_proj": ["gate_proj", "up_proj"],
        "fused_qkv_a_proj": ["q_a_proj", "kv_a_proj_with_mqa"],
    }
    weights_mapper = WeightsMapper(
        orig_to_new_prefix={"model.language_model.": "model."},
        orig_to_new_substr={".self_attn.indexers_proj.": ".self_attn.indexer.weights_proj."},
    )

    def __init__(self, *, vllm_config, prefix=""):
        # Target-dependent MTP loading passes the target's multimodal config.
        draft = copy(vllm_config)
        draft.model_config = vllm_config.speculative_config.draft_model_config
        # The target's quantization keys may already use its multimodal prefix.
        draft.quant_config = get_draft_quant_config(vllm_config)
        if draft.quant_config is not None:
            configure_quant_config(draft.quant_config, type(self))
            draft.quant_config.apply_vllm_mapper(self.weights_mapper.get_rename_mapper())
        with set_current_vllm_config(draft):
            super().__init__(vllm_config=draft, prefix=prefix)
        register_mrope(self, self.config, current_platform.device_type)
        self.attention_impls = [
            layer.mtp_block.self_attn.mla_attn.mla_attn.impl for layer in self.model.layers.values()
        ]

    @contextmanager
    def position_rope_context(self, positions, dtype):
        if self.rope_frequency is None:
            yield
            return

        previous = [impl.position_rope for impl in self.attention_impls]
        rope = interleaved_rope(positions, self.rope_frequency, self.rope_axes, dtype)
        for impl in self.attention_impls:
            impl.position_rope = rope
        try:
            yield
        finally:
            for impl, original in zip(self.attention_impls, previous):
                impl.position_rope = original

    def forward(
        self, input_ids, positions, hidden_states, intermediate_tensors=None, inputs_embeds=None, spec_step_idx=0
    ):
        # During piecewise replay the attention break runs without re-entering
        # model.forward, so the graph manager also uses this context.
        rope_staged = all(impl.position_rope is not None for impl in self.attention_impls)
        with nullcontext() if rope_staged else self.position_rope_context(positions, hidden_states.dtype):
            return super().forward(
                input_ids,
                positions[0] if positions.ndim == 2 else positions,
                hidden_states,
                intermediate_tensors,
                inputs_embeds,
                spec_step_idx,
            )

    def load_weights(self, weights):
        def draft_weights():
            for name, tensor in weights:
                yield map_glm54_checkpoint_weight(name, tensor, self.quant_config)

        loaded = super().load_weights(draft_weights())
        quant_description = getattr(self.quant_config, "quant_description", None)
        prefix_mapper = getattr(self.quant_config, "quant_prefix_mapper", None)
        if quant_description and prefix_mapper is not None:
            # Whole-model bias detection also sees indexer/vision LayerNorm
            # biases. Remove only unused RMSNorm defaults whose own weight is
            # declared without a bias; keep real missing checkpoint tensors
            # visible to upstream's strict loading check.
            for name, module in self.named_modules():
                if isinstance(module, AscendRMSNorm) and module.bias is not None and not module.bias_loaded:
                    prefix = prefix_mapper(self.config.model_type, name)
                    if f"{prefix}.weight" in quant_description and f"{prefix}.bias" not in quant_description:
                        module.register_parameter("bias", None)
        return loaded
