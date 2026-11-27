# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from vllm.model_executor.models.config import VerifyAndUpdateConfig
from vllm.transformers_utils.model_arch_config_convertor import ModelArchConfigConvertorBase

from .layout import _expand_quantization_exclusions, expand_glm_loop_config


class GlmLoopArchConfigConvertor(ModelArchConfigConvertorBase):
    def is_deepseek_mla(self) -> bool:
        return True


class GlmLoopModelConfig(VerifyAndUpdateConfig):
    @staticmethod
    def verify_and_update_model_config(model_config):
        config = model_config.hf_text_config
        expanded = hasattr(config, "loop_physical_num_hidden_layers")
        layout = expand_glm_loop_config(config)
        config.use_index_cache = True
        if model_config.hf_config is not config and not expanded:
            _expand_quantization_exclusions(model_config.hf_config, layout)
        model_config.model_arch_config = model_config.get_model_arch_config()

    @staticmethod
    def verify_and_update_config(vllm_config):
        parallel = vllm_config.parallel_config
        for option in ("pipeline_parallel_size", "prefill_context_parallel_size", "decode_context_parallel_size"):
            if getattr(parallel, option, 1) != 1:
                raise ValueError(f"Ascend GLM Loop currently requires {option}=1")
        for option in ("enable_dbo", "enable_eplb"):
            if getattr(parallel, option, False):
                raise ValueError(f"Ascend GLM Loop does not yet support {option}")
        if vllm_config.kv_transfer_config is not None:
            raise ValueError("Ascend GLM Loop cross-slot KV dependencies are not supported by KV transfer")
        if vllm_config.speculative_config is not None:
            raise ValueError("Ascend GLM Loop MTP is not enabled in this adapter yet")
