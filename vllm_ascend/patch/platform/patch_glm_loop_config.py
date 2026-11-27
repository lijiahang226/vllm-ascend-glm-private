# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Register the supplied GLM Loop config until upstream ships native support."""

from vllm.model_executor.models.config import MODELS_CONFIG_MAP
from vllm.transformers_utils.config import _CONFIG_REGISTRY
from vllm.transformers_utils.model_arch_config_convertor import MODEL_ARCH_CONFIG_CONVERTORS

from vllm_ascend.models.glm_loop.config import GlmLoopConfig, GlmLoopTextConfig, GlmLoopVisionConfig
from vllm_ascend.models.glm_loop.model_config import GlmLoopArchConfigConvertor, GlmLoopModelConfig

_CONFIG_REGISTRY.update(glm_loop=GlmLoopConfig, glm_loop_text=GlmLoopTextConfig, glm_loop_vision=GlmLoopVisionConfig)
for architecture in ("GlmLoopForCausalLM", "GlmLoopForConditionalGeneration"):
    MODELS_CONFIG_MAP[architecture] = GlmLoopModelConfig
for model_type in ("glm_loop", "glm_loop_text"):
    MODEL_ARCH_CONFIG_CONVERTORS[model_type] = GlmLoopArchConfigConvertor
