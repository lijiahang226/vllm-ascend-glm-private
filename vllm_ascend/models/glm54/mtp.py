# SPDX-License-Identifier: Apache-2.0

from copy import copy

from vllm.config import set_current_vllm_config
from vllm.model_executor.models.utils import get_spec_layer_idx_from_weight_name
from vllm.platforms import current_platform

from vllm_ascend.models.deepseek_mtp import AscendDeepSeekMTP
from vllm_ascend.models.glm54.checkpoint import check_unquantized_glm54_weight
from vllm_ascend.models.glm54.loop import interleaved_rope, register_mrope


class Glm54MTP(AscendDeepSeekMTP):
    def __init__(self, *, vllm_config, prefix=""):
        # Target-dependent MTP loading passes the target's multimodal config.
        draft = copy(vllm_config)
        draft.model_config = vllm_config.speculative_config.draft_model_config
        with set_current_vllm_config(draft):
            super().__init__(vllm_config=draft, prefix=prefix)
        register_mrope(self, self.config, current_platform.device_type)
        self.attention_impls = [
            layer.mtp_block.self_attn.mla_attn.mla_attn.impl for layer in self.model.layers.values()
        ]

    def forward(
        self, input_ids, positions, hidden_states, intermediate_tensors=None, inputs_embeds=None, spec_step_idx=0
    ):
        if self.rope_frequency is not None:
            rope = interleaved_rope(positions, self.rope_frequency, self.rope_axes, hidden_states.dtype)
            for impl in self.attention_impls:
                impl.position_rope = rope
        try:
            return super().forward(
                input_ids,
                positions[0] if positions.ndim == 2 else positions,
                hidden_states,
                intermediate_tensors,
                inputs_embeds,
                spec_step_idx,
            )
        finally:
            for impl in self.attention_impls:
                impl.position_rope = None

    def load_weights(self, weights):
        unquantized = self.quant_config is None

        def draft_weights():
            for checkpoint_name, tensor in weights:
                name = checkpoint_name
                if name.startswith("model.language_model."):
                    name = "model." + name[len("model.language_model.") :]
                if unquantized and get_spec_layer_idx_from_weight_name(self.config, name) is not None:
                    check_unquantized_glm54_weight(checkpoint_name, tensor)
                yield name.replace(".self_attn.indexers_proj.", ".self_attn.indexer.weights_proj."), tensor

        return super().load_weights(draft_weights())
