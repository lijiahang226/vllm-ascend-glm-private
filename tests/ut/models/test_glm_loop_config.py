# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json

import pytest
from transformers import AutoConfig
from transformers.models.auto.configuration_auto import CONFIG_MAPPING
from vllm.engine.arg_utils import EngineArgs
from vllm.transformers_utils.config import get_config, get_hf_text_config

from vllm_ascend import register
from vllm_ascend.model_executor.glm_loop_config import GlmLoopConfig, GlmLoopTextConfig, GlmLoopVisionConfig


def test_glm_loop_checkpoint_config(tmp_path):
    rope = {"rope_type": "default", "rope_theta": 8000000, "mrope_section": [8, 12, 12]}
    quantization = {"quant_method": "fp8", "weight_block_size": [128, 128]}
    text = {
        "model_type": "glm_loop_text",
        "num_hidden_layers": 4,
        "num_attention_heads": 8,
        "loop_prelude_layers": 1,
        "loop_layers": 2,
        "loop_cycles": 2,
        "loop_coda_layers": 1,
        "first_k_dense_replace": 1,
        "qk_rope_head_dim": 64,
        "qk_head_dim": 256,
        "indexer_types": ["full", "full", "shared", "full"],
        "rope_parameters": rope,
        "n_routed_experts": 8,
    }
    vision = {"model_type": "glm_loop_vision", "num_heads": 2, "patch_size": 14}
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "model_type": "glm_loop",
                "architectures": ["GlmLoopForConditionalGeneration"],
                "text_config": text,
                "vision_config": vision,
                "quantization_config": quantization,
            }
        ),
        encoding="utf-8",
    )
    assert register() == "vllm_ascend.platform.NPUPlatform"
    root = get_config(str(tmp_path), trust_remote_code=False)
    assert isinstance(root, GlmLoopConfig)
    resolved = get_hf_text_config(root)
    assert isinstance(resolved, GlmLoopTextConfig)
    assert isinstance(root.vision_config, GlmLoopVisionConfig)
    assert resolved.num_hidden_layers == 4
    assert resolved.loop_layers == 2
    assert resolved.indexer_types == text["indexer_types"]
    assert resolved.rope_parameters == rope
    assert (resolved.head_dim, resolved.qk_head_dim) == (64, 256)
    assert resolved.num_local_experts == 8
    assert root.vision_config.num_attention_heads == 2
    assert not hasattr(root.vision_config, "swiglu_limit")
    assert root.quantization_config == quantization
    round_trip = GlmLoopConfig.from_dict(root.to_dict())
    assert round_trip.get_text_config().indexer_types == resolved.indexer_types
    assert round_trip.vision_config.patch_size == 14


def test_glm_loop_registration_is_idempotent():
    other_config = CONFIG_MAPPING["llama"]
    register()
    register()
    assert CONFIG_MAPPING["llama"] is other_config
    assert isinstance(AutoConfig.for_model("glm_loop_text", qk_rope_head_dim=64), GlmLoopTextConfig)
    assert isinstance(AutoConfig.for_model("glm_loop_vision", num_heads=4), GlmLoopVisionConfig)


def test_glm_loop_rejects_crossed_subconfigs():
    with pytest.raises(ValueError, match="Expected glm_loop_text"):
        GlmLoopConfig(text_config={"model_type": "glm_loop_vision"})


@pytest.mark.parametrize("index_topk", [8, 2048])
def test_model_config_enforces_native_index_topk(tmp_path, index_topk):
    config = GlmLoopConfig(architectures=["GlmLoopForConditionalGeneration"], text_config={"index_topk": index_topk})
    config.save_pretrained(tmp_path)
    args = EngineArgs(model=str(tmp_path), skip_tokenizer_init=True, max_model_len=128, load_format="dummy")
    if index_topk == 2048:
        resolved = args.create_model_config()
        assert resolved.hf_text_config.index_topk == 2048
        assert resolved.hf_text_config.num_hidden_layers == 106
    else:
        with pytest.raises(ValueError, match="requires index_topk=2048, got 8"):
            args.create_model_config()
