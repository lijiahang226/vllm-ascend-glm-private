# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Expose vLLM's native GLM loop configuration to Hugging Face AutoConfig."""

from transformers import AutoConfig
from transformers.models.auto.configuration_auto import CONFIG_MAPPING
from vllm.transformers_utils.configs.glm_loop import GlmLoopConfig, GlmLoopTextConfig, GlmLoopVisionConfig


def register_glm_loop_configs() -> None:
    """Expose the checkpoint schema to AutoConfig in each newly started process."""
    for config_cls in (GlmLoopTextConfig, GlmLoopVisionConfig, GlmLoopConfig):
        if config_cls.model_type not in CONFIG_MAPPING:
            AutoConfig.register(config_cls.model_type, config_cls)
