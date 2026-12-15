# SPDX-License-Identifier: Apache-2.0

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from torch import nn
from vllm.config import set_current_vllm_config
from vllm.model_executor.model_loader.default_loader import DefaultModelLoader
from vllm.model_executor.model_loader.utils import configure_quant_config
from vllm.model_executor.model_loader.weight_utils import default_weight_loader

from vllm_ascend.models.deepseek_mtp import AscendDeepSeekMTP
from vllm_ascend.models.glm54 import mtp as glm54_mtp
from vllm_ascend.models.glm54.mtp import Glm54MTP
from vllm_ascend.ops.layernorm import AscendRMSNorm
from vllm_ascend.quantization.configs.modelslim_config import AscendModelSlimConfig, get_quant_type_for_layer

NORM_NAMES = (
    "enorm",
    "hnorm",
    "input_layernorm",
    "post_attention_layernorm",
    "self_attn.kv_a_layernorm",
    "self_attn.q_a_layernorm",
    "shared_head.norm",
)


def build_draft(monkeypatch, layer=78, metadata_prefix="model.language_model.", declared_bias=False):
    checkpoint_prefix = f"model.language_model.layers.{layer}."
    weights = [(checkpoint_prefix + name + ".weight", torch.ones(4)) for name in NORM_NAMES]
    weights += [
        (checkpoint_prefix + "self_attn.indexer.k_norm.weight", torch.ones(4)),
        (checkpoint_prefix + "self_attn.indexer.k_norm.bias", torch.zeros(4)),
    ]
    description = {name.replace("model.language_model.", metadata_prefix, 1): "FLOAT" for name, _ in weights}
    if declared_bias:
        description[f"{metadata_prefix}layers.{layer}.input_layernorm.bias"] = "FLOAT"

    model = Glm54MTP.__new__(Glm54MTP)
    nn.Module.__init__(model)
    model.config = SimpleNamespace(model_type="glm_loop_mtp")
    model.quant_config = AscendModelSlimConfig(description)
    config = MagicMock()
    config.compilation_config.custom_ops = ["all"]
    config.quant_config = model.quant_config

    with set_current_vllm_config(config):
        for checkpoint_name in [*NORM_NAMES, "self_attn.indexer.k_norm"]:
            module_name = model._rewrite_spec_layer_name(layer, f"model.layers.{layer}.{checkpoint_name}")
            parent = model
            parts = module_name.split(".")
            for part in parts[:-1]:
                if not hasattr(parent, part):
                    parent.add_module(part, nn.Module())
                parent = getattr(parent, part)
            norm = nn.LayerNorm(4) if checkpoint_name.endswith("k_norm") else AscendRMSNorm(4)
            parent.add_module(parts[-1], norm)

    def load_parameters(self, checkpoint_weights):
        loaded = set()
        parameters = dict(self.named_parameters())
        for name, tensor in checkpoint_weights:
            name = self._rewrite_spec_layer_name(layer, name)
            parameter = parameters[name]
            getattr(parameter, "weight_loader", default_weight_loader)(parameter, tensor)
            loaded.add(name)
        return loaded

    monkeypatch.setattr(AscendDeepSeekMTP, "load_weights", load_parameters)
    return model, weights


def validate_loaded(model, loaded):
    loader = DefaultModelLoader.__new__(DefaultModelLoader)
    loader.track_weights_loading(model, loaded, quantized=True)


@pytest.mark.parametrize("layer", [19, 78])
@pytest.mark.parametrize("metadata_prefix", ["model.", "model.language_model.", "language_model.model."])
def test_mtp_discards_only_checkpoint_absent_rmsnorm_biases(monkeypatch, layer, metadata_prefix):
    model, weights = build_draft(monkeypatch, layer, metadata_prefix)
    norms = [module for module in model.modules() if isinstance(module, AscendRMSNorm)]
    assert len(norms) == 7
    assert all(module.bias is not None for module in norms)

    loaded = model.load_weights(iter(weights))

    assert all(module.bias is None for module in norms)
    assert len(loaded) == len(weights)
    assert isinstance(
        model.get_submodule(f"model.layers.{layer}.mtp_block.self_attn.indexer.k_norm").bias, nn.Parameter
    )
    validate_loaded(model, loaded)


@pytest.mark.parametrize("metadata_prefix", ["model.", "model.language_model.", "language_model.model."])
@pytest.mark.parametrize("provided", [False, True])
def test_mtp_keeps_declared_bias_and_checks_missing_tensor(monkeypatch, metadata_prefix, provided):
    model, weights = build_draft(monkeypatch, metadata_prefix=metadata_prefix, declared_bias=True)
    if provided:
        weights.append(("model.language_model.layers.78.input_layernorm.bias", torch.full((4,), 3.0)))
    loaded = model.load_weights(iter(weights))
    norm = model.get_submodule("model.layers.78.mtp_block.input_layernorm")
    assert norm.bias is not None
    if provided:
        torch.testing.assert_close(norm.bias, torch.full((4,), 3.0))
        validate_loaded(model, loaded)
    else:
        with pytest.raises(ValueError, match=r"input_layernorm\.bias"):
            validate_loaded(model, loaded)


def test_mtp_preserves_loaded_bias_even_when_description_omits_it(monkeypatch):
    model, weights = build_draft(monkeypatch)
    weights.append(("model.language_model.layers.78.hnorm.bias", torch.full((4,), 2.0)))
    loaded = model.load_weights(iter(weights))
    torch.testing.assert_close(model.get_submodule("model.layers.78.hnorm").bias, torch.full((4,), 2.0))
    validate_loaded(model, loaded)


@pytest.mark.parametrize("missing", ["enorm.weight", "self_attn.indexer.k_norm.bias"])
def test_mtp_still_rejects_missing_real_weights(monkeypatch, missing):
    model, weights = build_draft(monkeypatch)
    loaded = model.load_weights((name, tensor) for name, tensor in weights if not name.endswith(missing))
    with pytest.raises(ValueError, match=missing):
        validate_loaded(model, loaded)


def test_mtp_leaves_unmapped_norm_bias_visible_to_validation(monkeypatch):
    model, weights = build_draft(monkeypatch)
    del model.quant_config.quant_description["model.language_model.layers.78.enorm.weight"]
    loaded = model.load_weights(iter(weights))
    assert model.get_submodule("model.layers.78.enorm").bias is not None
    with pytest.raises(ValueError, match=r"enorm\.bias"):
        validate_loaded(model, loaded)


def test_mtp_keeps_declared_bias_across_partial_loads(monkeypatch):
    model, weights = build_draft(monkeypatch, declared_bias=True)
    loaded = model.load_weights(iter(weights))
    loaded.update(model.load_weights(iter([("model.language_model.layers.78.input_layernorm.bias", torch.ones(4))])))
    validate_loaded(model, loaded)


@pytest.mark.parametrize("prefix", ["model.language_model.", "model."])
def test_mtp_quant_description_resolves_packed_attention(prefix):
    description = {
        f"{prefix}layers.6.self_attn.{projection}.weight": "W8A8_DYNAMIC"
        for projection in ("q_a_proj", "kv_a_proj_with_mqa")
    }
    description[f"{prefix}layers.6.self_attn.indexers_proj.weight"] = "FLOAT"
    quant_config = AscendModelSlimConfig(description.copy())
    configure_quant_config(quant_config, Glm54MTP)
    quant_config.apply_vllm_mapper(Glm54MTP.weights_mapper.get_rename_mapper())

    assert (
        get_quant_type_for_layer(
            quant_config.quant_description,
            "model.layers.6.self_attn.fused_qkv_a_proj",
            quant_config.packed_modules_mapping,
        )
        == "W8A8_DYNAMIC"
    )
    assert (
        get_quant_type_for_layer(quant_config.quant_description, "model.layers.6.self_attn.indexer.weights_proj")
        is None
    )
    assert f"{prefix}layers.6.self_attn.q_a_proj.weight" in description


@pytest.mark.parametrize("quantized", [False, True])
def test_mtp_initialization_keeps_target_quant_config(monkeypatch, quantized):
    target_quant = AscendModelSlimConfig({"language_model.model.layers.6.self_attn.q_a_proj.weight": "W8A8_DYNAMIC"})
    original = target_quant.quant_description.copy()
    draft_quant = (
        AscendModelSlimConfig({"model.language_model.layers.6.self_attn.q_a_proj.weight": "W8A8_DYNAMIC"})
        if quantized
        else None
    )
    draft_model_config = object()
    config = SimpleNamespace(
        quant_config=target_quant,
        model_config=object(),
        speculative_config=SimpleNamespace(draft_model_config=draft_model_config),
    )
    captured = {}

    def initialize(self, *, vllm_config, prefix):
        torch.nn.Module.__init__(self)
        captured["config"] = vllm_config
        self.config = object()
        self.model = SimpleNamespace(layers={})

    monkeypatch.setattr(AscendDeepSeekMTP, "__init__", initialize)
    monkeypatch.setattr(glm54_mtp, "get_draft_quant_config", lambda value: draft_quant)
    monkeypatch.setattr(glm54_mtp, "set_current_vllm_config", lambda value: nullcontext())
    monkeypatch.setattr(glm54_mtp, "register_mrope", lambda *args: None)
    Glm54MTP(vllm_config=config)
    assert captured["config"] is not config
    assert captured["config"].model_config is draft_model_config
    assert captured["config"].quant_config is draft_quant
    assert config.quant_config is target_quant
    assert target_quant.quant_description == original
    assert target_quant.hf_to_vllm_mapper is None
    if quantized:
        assert draft_quant.quant_description == {"model.layers.6.self_attn.q_a_proj.weight": "W8A8_DYNAMIC"}
        assert draft_quant.packed_modules_mapping == Glm54MTP.packed_modules_mapping


def test_glm54_mtp_loads_top_level_rotation():
    model = Glm54MTP.__new__(Glm54MTP)
    nn.Module.__init__(model)
    model.config = SimpleNamespace(num_hidden_layers=78, num_nextn_predict_layers=1, n_routed_experts=1)
    model.model = SimpleNamespace(mtp_start_layer_idx=78)
    model.fused_shared_expert_layers = set()
    model.quant_config = None
    model.rot = nn.Linear(2, 2, bias=False)
    rotation = torch.tensor([[0.0, 1.0], [-1.0, 0.0]])

    assert model.load_weights([("rot.weight", rotation)]) == {"rot.weight"}
    torch.testing.assert_close(model.rot.weight, rotation)


@pytest.mark.parametrize("prefix", ["model.language_model.", "model."])
def test_mtp_weight_mapping_preserves_tensors(monkeypatch, prefix):
    tensor = torch.randn(2, 3)
    captured = {}

    def load_weights(self, weights):
        captured.update(weights)
        return set(captured)

    monkeypatch.setattr(AscendDeepSeekMTP, "load_weights", load_weights)
    model = Glm54MTP.__new__(Glm54MTP)
    nn.Module.__init__(model)
    model.quant_config = None
    loaded = model.load_weights(
        [
            (f"{prefix}layers.6.self_attn.q_a_proj.weight", tensor),
            (f"{prefix}layers.6.self_attn.indexers_proj.weight", tensor),
            ("lm_head.weight", tensor),
        ]
    )
    assert loaded == {
        "model.layers.6.self_attn.q_a_proj.weight",
        "model.layers.6.self_attn.indexer.weights_proj.weight",
        "lm_head.weight",
    }
    assert all(value is tensor for value in captured.values())
