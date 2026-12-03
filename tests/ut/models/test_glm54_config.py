# SPDX-License-Identifier: Apache-2.0

from contextlib import nullcontext
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch import nn

from vllm_ascend.ascend_config import AscendConfig
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.models.glm54 import multimodal
from vllm_ascend.models.glm54.config import (
    Glm54Architecture,
    Glm54Config,
    Glm54ModelConfig,
    Glm54MTPArchitecture,
    LoopConfig,
    draft_hf_config,
)
from vllm_ascend.models.glm54.layout import Glm54Layout
from vllm_ascend.models.glm54.model import Glm54ForCausalLM
from vllm_ascend.quantization.configs import modelslim_config


def test_config_expands_execution_slots_and_preserves_checkpoint_hyperparameters():
    values = {
        "num_hidden_layers": 78,
        "num_nextn_predict_layers": 1,
        "hidden_size": 6144,
        "q_lora_rank": 2048,
        "kv_lora_rank": 512,
        "qk_nope_head_dim": 192,
        "qk_rope_head_dim": 64,
        "v_head_dim": 256,
        "num_attention_heads": 64,
        "index_topk": 2048,
        "indexer_types": ["full" if i < 3 or i % 4 == 2 else "shared" for i in range(78)],
        "loop_prelude_layers": 26,
        "loop_layers": 28,
        "loop_coda_layers": 24,
        "loop_cycles": 2,
        "loop_swa_window": 128,
        "rope_parameters": {"rope_type": "default", "rope_theta": 8000000, "mrope_section": [8, 12, 12]},
    }
    quant = {
        "quant_method": "fp8",
        "weight_block_size": [128, 128],
        "modules_to_not_convert": [
            "model.language_model.layers.54.self_attn.q_b_proj",
            "model.visual.blocks.0.attn.qkv",
        ],
    }
    original_quant = deepcopy(quant)
    config = Glm54Config(
        text_config=deepcopy(values), vision_config={"depth": 24, "hidden_size": 1024}, quantization_config=quant
    )
    model_config = SimpleNamespace(hf_config=config, hf_text_config=config.text_config, get_model_arch_config=Mock())
    Glm54ModelConfig.verify_and_update_model_config(model_config)
    assert config.get_text_config() is config.text_config
    assert all(getattr(config.text_config, key) == value for key, value in values.items() if key != "num_hidden_layers")
    assert config.text_config.num_hidden_layers == 106
    assert config.text_config.loop_physical_num_hidden_layers == 78
    assert config.text_config.index_topk_pattern.count("F") == 21
    assert config.vision_config.depth == 24
    assert config.quantization_config["modules_to_not_convert"] == [
        "language_model.model.layers.82.self_attn.q_b_proj",
        "model.visual.blocks.0.attn.qkv",
    ]
    assert quant == original_quant
    Glm54ModelConfig.verify_and_update_model_config(model_config)
    assert config.quantization_config["weight_block_size"] == [128, 128]
    assert Glm54Architecture(config, config.text_config).is_deepseek_mla()
    draft = draft_hf_config(config)
    assert draft.architectures == ["GlmLoopMTPModel"]
    assert draft.num_hidden_layers == 78
    assert Glm54MTPArchitecture(draft, draft).get_num_hidden_layers() == 1
    assert draft.quantization_config["modules_to_not_convert"][0] == "model.layers.54.self_attn.q_b_proj"
    assert config.text_config.model_type == "glm_loop_text"


def test_checkpoint_defaults_and_physical_mtp_exclusions():
    config = Glm54Config(
        text_config={
            "num_hidden_layers": 3,
            "loop_prelude_layers": 1,
            "loop_layers": 1,
            "loop_coda_layers": 1,
            "loop_cycles": 3,
            "loop_swa_window": 128,
            "mlp_layer_types": ["dense", "sparse", "sparse"],
            "swiglu_limit": 7.0,
            "num_nextn_predict_layers": 1,
            "quantization_config": {"quant_method": "mxfp8", "modules_to_not_convert": ["model.layers.3.eh_proj"]},
        }
    )
    text = config.text_config
    assert text.index_topk_pattern == "FFF"
    assert text.position_embedding_type == "mrope-interleave"
    assert text.rope_interleave and text.indexer_rope_interleave
    assert text.rope_parameters["mrope_section"] == [8, 12, 12]
    assert text.first_k_dense_replace == 1
    assert not hasattr(text, "swiglu_limit")
    assert LoopConfig.from_hf_config(text).cycles == 3
    model_config = SimpleNamespace(hf_config=config, hf_text_config=text, get_model_arch_config=Mock())
    Glm54ModelConfig.verify_and_update_model_config(model_config)
    assert text.num_hidden_layers == 5
    assert text.index_topk_pattern == "FFSSF"
    assert text.quantization_config["modules_to_not_convert"] == ["model.layers.5.eh_proj"]
    draft = draft_hf_config(config)
    assert draft.num_hidden_layers == 3
    assert draft.quantization_config["modules_to_not_convert"] == ["model.layers.3.eh_proj"]


def test_mtp_requires_a_trained_predictor():
    config = Glm54Config(text_config={"num_nextn_predict_layers": 0})
    with pytest.raises(ValueError, match="num_nextn_predict_layers > 0"):
        draft_hf_config(config)


def test_modelslim_looks_up_physical_checkpoint_layers_for_expanded_slots(monkeypatch):
    quant = modelslim_config.AscendModelSlimConfig(
        {
            "model.language_model.layers.26.self_attn.q_b_proj.weight": "W8A8_DYNAMIC",
            "model.language_model.layers.54.self_attn.q_b_proj.weight": "W8A8_DYNAMIC",
        }
    )
    text = SimpleNamespace(
        num_hidden_layers=106,
        loop_physical_num_hidden_layers=78,
        loop_prelude_layers=26,
        loop_layers=28,
        loop_cycles=2,
    )
    current = SimpleNamespace(model_config=SimpleNamespace(hf_text_config=text))
    monkeypatch.setattr(modelslim_config, "get_current_vllm_config_or_none", lambda: current)
    assert quant.quant_prefix_mapper("glm_loop", "language_model.model.layers.54.self_attn.q_b_proj") == (
        "model.language_model.layers.26.self_attn.q_b_proj"
    )
    assert quant.quant_prefix_mapper("glm_loop", "language_model.model.layers.82.self_attn.q_b_proj") == (
        "model.language_model.layers.54.self_attn.q_b_proj"
    )


@pytest.mark.parametrize("runtime_root", ["model", "language_model.model"])
@pytest.mark.parametrize("rollback_layer", [None, 26, 54])
@pytest.mark.parametrize("model_type", ["glm_loop", "glm_loop_text", "glm_loop_mtp", "glm_moe_dsa"])
def test_indexer_cache_filter_uses_modelslim_physical_layer_mapping(
    monkeypatch, runtime_root, rollback_layer, model_type
):
    if model_type in ("glm_loop", "glm_loop_text"):
        owners = [(26, 26), (26, 54), (54, 82), (58, 86), (62, 90), (66, 94), (70, 98), (74, 102)]
    else:
        owners = [(26, 26), (54, 54), (78, 78)]
    description = {
        f"model.language_model.layers.{physical}.self_attn.indexer.wq_b.weight": "W8A8_DYNAMIC"
        for physical, _ in owners
    }
    if rollback_layer is not None:
        description[f"model.language_model.layers.{rollback_layer}.self_attn.indexer.quant_type"] = "FLOAT"
    quant = modelslim_config.AscendModelSlimConfig(description)
    text = SimpleNamespace(
        model_type="glm_loop_text",
        num_hidden_layers=106,
        loop_physical_num_hidden_layers=78,
        loop_prelude_layers=26,
        loop_layers=28,
        loop_cycles=2,
    )
    current = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type=model_type), hf_text_config=text),
        quant_config=quant,
    )
    monkeypatch.setattr(modelslim_config, "get_current_vllm_config_or_none", lambda: current)
    monkeypatch.setattr("vllm.config.get_current_vllm_config_or_none", lambda: current)
    monkeypatch.setattr(
        "vllm_ascend.ascend_config.get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A3)
    )
    selection = object.__new__(AscendConfig)
    selection.enable_sparse_li_c8 = True
    selection._sparse_li_c8_layer_ids, selection._sparse_li_c8_layer_names = (
        AscendConfig._parse_sparse_li_layers_from_quant_config(quant, ("INT8_DYNAMIC", "W8A8_DYNAMIC"))
    )
    selection._sparse_li_layer_filter_enabled = AscendConfig._has_sparse_li_layer_config(quant)
    for physical, runtime in owners:
        prefix = f"{runtime_root}.layers.{runtime}.self_attn.indexer.k_cache"
        assert selection.is_sparse_li_c8_layer(prefix) == (physical != rollback_layer)


@pytest.fixture
def checkpoint_language_model():
    model = Glm54ForCausalLM.__new__(Glm54ForCausalLM)
    nn.Module.__init__(model)
    model.config = SimpleNamespace(num_hidden_layers=3)
    model.model = nn.Module()
    model.model.loop_layout = Glm54Layout(1, 1, 2, 3)
    model.model.damp_gates = nn.ModuleList(nn.Module() for _ in range(2))
    for gate in model.model.damp_gates:
        gate.proj = nn.Linear(4, 1)
    model.model.layers = nn.ModuleList(nn.Linear(4, 4, bias=False) for _ in range(4))
    model.make_empty_intermediate_tensors = Mock()
    return model


def test_checkpoint_loader_maps_cycle_gates_and_coda_without_loading_mtp_as_target(checkpoint_language_model):
    model = checkpoint_language_model
    weights = [
        ("model.language_model.layers.2.weight", torch.full((4, 4), 7.0)),
        ("model.language_model.layers.3.enorm.weight", torch.ones(4)),
    ]
    for cycle in range(2):
        weights += [
            (f"loop_region_gate_1_{cycle}.weight", torch.full((1, 4), cycle + 2.0)),
            (f"loop_region_gate_1_{cycle}.bias", torch.tensor([cycle + 0.25])),
        ]
    loaded = model.load_weights(iter(weights))
    assert loaded == {
        "model.layers.3.weight",
        *(f"model.damp_gates.{cycle}.proj.{param}" for cycle in range(2) for param in ("weight", "bias")),
    }
    assert torch.all(model.model.layers[3].weight == 7)
    for cycle in range(2):
        assert torch.all(model.model.damp_gates[cycle].proj.weight == cycle + 2)
        assert model.model.damp_gates[cycle].proj.bias[0] == cycle + 0.25
    with pytest.raises(ValueError, match="missing cycle gate tensors"):
        model.load_weights(iter(weights[:-1]))


@pytest.fixture
def checkpoint_multimodal_model(monkeypatch, checkpoint_language_model):
    config = Glm54Config(
        text_config={"hidden_size": 6144}, vision_config={"depth": 24, "hidden_size": 1024, "rms_norm_eps": 1e-5}
    )
    cls = multimodal.Glm54ForConditionalGeneration
    monkeypatch.setattr(cls, "_mark_tower_model", lambda *args: nullcontext())
    monkeypatch.setattr(cls, "_mark_language_model", lambda *args: nullcontext())
    monkeypatch.setattr(cls, "set_moe_parameters", lambda self: None)
    tower = Mock(return_value=nn.Linear(4, 1, bias=False))
    monkeypatch.setattr(multimodal, "Glm5NextVisionTransformer", tower)
    monkeypatch.setattr(multimodal, "build_mm_input_norm", lambda _: nn.Identity())
    monkeypatch.setattr(multimodal, "init_vllm_registered_model", lambda **kwargs: checkpoint_language_model)
    value = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=config,
            multimodal_config=SimpleNamespace(
                mm_encoder_tp_mode="weights",
                is_multimodal_pruning_enabled=lambda: False,
            ),
        )
    )
    return cls(vllm_config=value), tower, config


def test_multimodal_wrapper_keeps_vision_dimensions_and_disables_clamping(checkpoint_multimodal_model):
    _, tower, config = checkpoint_multimodal_model
    assert tower.call_args.args == (config.text_config, config.vision_config)
    assert tower.call_args.kwargs["apply_swiglu_limit"] is False
    assert tower.call_args.kwargs["norm_eps"] == 1e-5
    assert config.vision_config.depth == 24


def test_multimodal_loader_checks_cycle_gates_after_interleaved_weight_groups(checkpoint_multimodal_model):
    model, _, _ = checkpoint_multimodal_model
    weights = [
        ("loop_region_gate_1_0.weight", torch.full((1, 4), 2.0)),
        ("loop_region_gate_1_0.bias", torch.tensor([0.25])),
        ("model.visual.weight", torch.full((1, 4), 4.0)),
        ("loop_region_gate_1_1.weight", torch.full((1, 4), 3.0)),
        ("loop_region_gate_1_1.bias", torch.tensor([1.25])),
    ]
    loaded = model.load_weights(iter(weights))
    assert loaded == {
        "visual.weight",
        *(
            f"language_model.model.damp_gates.{cycle}.proj.{parameter}"
            for cycle in range(2)
            for parameter in ("weight", "bias")
        ),
    }
    assert torch.all(model.visual.weight == 4)
    for cycle, gate in enumerate(model.language_model.model.damp_gates):
        assert torch.all(gate.proj.weight == cycle + 2)
        assert gate.proj.bias[0] == cycle + 0.25
    with pytest.raises(ValueError, match=r"missing cycle gate tensors.*damp_gates\.1\.proj\.bias"):
        model.load_weights(iter(weights[:-1]))


def test_config_registration_loads_nested_checkpoint_types(tmp_path):
    from transformers import AutoConfig

    from vllm_ascend.patch.platform import patch_glm54_config

    config = Glm54Config(
        text_config={"num_hidden_layers": 3, "indexer_types": ["full", "shared", "full"]},
        vision_config={"depth": 24, "hidden_size": 1024},
    )
    config.save_pretrained(tmp_path)
    loaded = AutoConfig.from_pretrained(tmp_path)
    assert isinstance(loaded, Glm54Config)
    assert loaded.text_config.index_topk_pattern == "FSF"
    assert loaded.text_config.num_hidden_layers == 3
    assert loaded.vision_config.depth == 24
    assert patch_glm54_config.MODELS_CONFIG_MAP["GlmLoopForConditionalGeneration"] is Glm54ModelConfig
