# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM-5.4 multimodal generation on Ascend."""

from collections.abc import Iterable

from torch import Tensor, nn
from vllm import envs
from vllm.config import VllmConfig
from vllm.model_executor.layers.fusion.mm_input_norm import build_mm_input_norm
from vllm.model_executor.models.glm4_1v import Glm4vDummyInputsBuilder, Glm4vMultiModalProcessor
from vllm.model_executor.models.utils import StageMissingLayer, init_vllm_registered_model, maybe_prefix
from vllm.models.glm5next.common.multimodal import Glm5NextProfilingInputsBuilder, Glm5NextProfilingProcessor
from vllm.models.glm_loop.common.multimodal import (
    GlmLoopForConditionalGeneration as UpstreamGlmLoopForConditionalGeneration,
)
from vllm.models.glm_loop.common.multimodal import GlmLoopProcessingInfo
from vllm.multimodal import MULTIMODAL_REGISTRY

from vllm_ascend.models.glm5next.multimodal import Glm5NextVisionTransformer


class GlmLoopVisionTransformer(Glm5NextVisionTransformer):
    @staticmethod
    def _get_swiglu_limit(text_config, vision_config) -> None:
        if vision_config.hidden_act != "silu":
            raise ValueError(f"Unsupported GLM-5.4 vision activation: {vision_config.hidden_act!r}")
        if any(getattr(config, "swiglu_limit", None) is not None for config in (text_config, vision_config)):
            raise ValueError("GLM-5.4 vision requires unclamped SwiGLU.")
        return None


@MULTIMODAL_REGISTRY.register_processor(
    Glm5NextProfilingProcessor if envs.VLLM_USE_RUST_FRONTEND else Glm4vMultiModalProcessor,
    info=GlmLoopProcessingInfo,
    dummy_inputs=Glm5NextProfilingInputsBuilder if envs.VLLM_USE_RUST_FRONTEND else Glm4vDummyInputsBuilder,
)
class GlmLoopForConditionalGeneration(UpstreamGlmLoopForConditionalGeneration):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        nn.Module.__init__(self)
        self.model_config = vllm_config.model_config
        self.config = self.model_config.hf_config
        self.multimodal_config = self.model_config.get_multimodal_config()
        self.use_data_parallel = self.multimodal_config.mm_encoder_tp_mode == "data"
        self.is_multimodal_pruning_enabled = self.multimodal_config.is_multimodal_pruning_enabled()

        with self._mark_tower_model(vllm_config, {"image", "video"}):
            self.visual = GlmLoopVisionTransformer(
                self.config.text_config,
                self.config.vision_config,
                norm_eps=self.config.vision_config.rms_norm_eps,
                quant_config=None,  # All vision weights in the FP8 checkpoint are BF16.
                input_norm=build_mm_input_norm(self.model_config),
                prefix=maybe_prefix(prefix, "visual"),
            )

        with self._mark_language_model(vllm_config):
            self.language_model = init_vllm_registered_model(
                vllm_config=vllm_config,
                hf_config=self.config.text_config,
                prefix=maybe_prefix(prefix, "language_model"),
                architectures=["GlmLoopForCausalLM"],
            )
        self.make_empty_intermediate_tensors = self.language_model.make_empty_intermediate_tensors
        self.set_moe_parameters()

    def load_weights(self, weights: Iterable[tuple[str, Tensor]]) -> set[str]:
        loaded = super().load_weights(weights)
        # The recursive loader invokes the text model for each contiguous prefix
        # group. Gates and both halves of an FP8 projection can arrive in different groups.
        if not isinstance(self.language_model, StageMissingLayer):
            self.language_model.verify_glm_loop_weights_loaded()
        return loaded
