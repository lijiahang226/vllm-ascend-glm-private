# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from vllm.distributed.utils import get_pp_indices
from vllm.model_executor.models.config import MODELS_CONFIG_MAP, VerifyAndUpdateConfig

from .layout import GlmLoopLayout, expand_glm_loop_config


class GlmLoopModelConfig(VerifyAndUpdateConfig):
    @staticmethod
    def verify_and_update_model_config(model_config) -> None:
        expand_glm_loop_config(model_config)
        model_config.model_arch_config = model_config.get_model_arch_config()

    @staticmethod
    def verify_and_update_config(vllm_config) -> None:
        text = vllm_config.model_config.hf_text_config
        layout = GlmLoopLayout.from_config(text)
        parallel = vllm_config.parallel_config
        if parallel.prefill_context_parallel_size != 1 or parallel.decode_context_parallel_size != 1:
            raise ValueError("GLM loop dual-bank attention requires context parallel size 1")
        if parallel.use_sequence_parallel_moe or parallel.enable_dbo or parallel.enable_eplb:
            raise ValueError("GLM loop requires replicated token states and a stable physical expert assignment")
        if vllm_config.kv_transfer_config is not None:
            raise ValueError("GLM loop cannot transport recurrent KV banks to a separate decode instance")
        if vllm_config.speculative_config is not None:
            raise ValueError("The GLM loop base model requires a separately implemented draft model for speculation")
        if text.num_attention_heads % parallel.tensor_parallel_size:
            raise ValueError("GLM loop attention head count must be divisible by tensor parallel size")
        size = parallel.pipeline_parallel_size
        for rank in range(size):
            start, end = get_pp_indices(layout.executed_layers, rank, size)
            layout.validate_stage(start, end, text.indexer_types)


def register_glm_loop_model_configs() -> None:
    for architecture in ("GlmLoopForCausalLM", "GlmLoopForConditionalGeneration"):
        MODELS_CONFIG_MAP[architecture] = GlmLoopModelConfig
