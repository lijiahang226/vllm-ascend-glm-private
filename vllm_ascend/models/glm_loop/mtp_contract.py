# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Iterable
from pathlib import Path

DRAFT_ARCHITECTURE = "GlmLoopMTPModel"
DRAFT_MODEL_TYPE = "glm_loop_mtp"
DRAFT_ATTN_PREFIX = "mtp.layers"
DIRECT_WEIGHTS = {
    "eh_proj.weight",
    "enorm.weight",
    "hnorm.weight",
    "input_layernorm.weight",
    "post_attention_layernorm.weight",
    "shared_head.norm.weight",
    "mlp.gate.weight",
    "mlp.gate.e_score_correction_bias",
    "self_attn.indexer.k_norm.bias",
    "self_attn.indexer.k_norm.weight",
    "self_attn.indexer.weights_proj.weight",
    "self_attn.kv_a_layernorm.weight",
    "self_attn.q_a_layernorm.weight",
}
FP8_PROJECTIONS = {
    "mlp.shared_experts.down_proj",
    "mlp.shared_experts.gate_proj",
    "mlp.shared_experts.up_proj",
    "self_attn.indexer.wk",
    "self_attn.indexer.wq_b",
    "self_attn.kv_a_proj_with_mqa",
    "self_attn.kv_b_proj",
    "self_attn.o_proj",
    "self_attn.q_a_proj",
    "self_attn.q_b_proj",
}
EXPERT_PROJECTIONS = ("gate_proj", "down_proj", "up_proj")
FP8_COMPONENTS = ("weight", "weight_scale_inv")


def draft_weight_suffix(name: str, layer: int) -> str | None:
    # The serving checkpoint is a multimodal wrapper. The native text
    # namespace is also accepted without admitting target execution slots.
    for prefix in ("model.language_model.layers.", "model.layers."):
        if name.startswith(physical_prefix := f"{prefix}{layer}."):
            return name[len(physical_prefix) :]
    return None


def draft_weight_names(expert_ids: Iterable[int]) -> set[str]:
    fp8_projections = FP8_PROJECTIONS | {
        f"mlp.experts.{expert}.{projection}" for expert in expert_ids for projection in EXPERT_PROJECTIONS
    }
    return DIRECT_WEIGHTS | {
        f"{projection}.{component}" for projection in fp8_projections for component in FP8_COMPONENTS
    }


def validate_native_mtp(vllm_config, physical_layers: int) -> None:
    spec = vllm_config.speculative_config
    target = vllm_config.model_config
    draft = spec.draft_model_config
    if spec.method != "mtp" or spec.num_speculative_tokens != 1 or getattr(spec, "custom_method", None) is not None:
        raise ValueError("GLM loop supports only native MTP with one speculative token")
    if (
        draft is None
        or Path(draft.model).resolve() != Path(target.model).resolve()
        or Path(draft.model_weights or draft.model).resolve() != Path(target.model_weights or target.model).resolve()
        or (spec.model is not None and Path(spec.model).resolve() != Path(target.model).resolve())
        or draft.revision != target.revision
        or draft.code_revision != target.code_revision
    ):
        raise ValueError("GLM loop MTP requires the identical target checkpoint")
    text = draft.hf_text_config
    if (
        text.model_type != DRAFT_MODEL_TYPE
        or tuple(draft.architectures) != (DRAFT_ARCHITECTURE,)
        or text.num_hidden_layers != physical_layers
        or getattr(text, "n_predict", None) != 1
        or getattr(target.hf_text_config, "num_nextn_predict_layers", None) != 1
    ):
        raise ValueError("GLM loop MTP requires its native single physical draft layer")
    parallel = vllm_config.parallel_config
    if (
        (parallel.tensor_parallel_size, parallel.data_parallel_size, parallel.pipeline_parallel_size) != (8, 2, 1)
        or not parallel.enable_expert_parallel
        or spec.draft_parallel_config is None
        or spec.draft_parallel_config.tensor_parallel_size != parallel.tensor_parallel_size
        or not vllm_config.use_v2_model_runner
    ):
        raise ValueError("GLM loop MTP requires the v2 runner with TP8/DP2/EP16/PP1 and equal target and draft TP")
    if spec.draft_lm_head_quantization is not None or vllm_config.lora_config is not None:
        raise ValueError("GLM loop MTP requires the original shared embedding and LM head")
    if (
        draft.quantization != "fp8"
        or draft.dtype != target.dtype
        or any(getattr(spec, name, None) is not None for name in ("draft_load_config", "attention_backend", "moe_backend"))
        or getattr(spec, "prefill_context_kv_only", False)
        or getattr(spec, "enable_adaptive_verification", False)
        or getattr(spec, "num_speculative_tokens_per_batch_size", None) is not None
        or getattr(spec, "rejection_sample_method", "standard") != "standard"
    ):
        raise ValueError("GLM loop MTP requires the checkpoint FP8 path and a fixed one-step proposal")
