# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from vllm_ascend.models.glm_loop.config import GlmLoopConfig, GlmLoopTextConfig, GlmLoopVisionConfig
from vllm_ascend.models.glm_loop.layout import (
    _expand_quantization_exclusions,
    check_glm_loop_gate_weights,
    compute_glm_loop_damp_beta,
    expand_glm_loop_config,
    remap_glm_loop_weight_name,
)
from vllm_ascend.models.glm_loop.ops import causal_window_indices, loop_rope, merge_attention_banks, mrope_axis_map


def _config(cycles=2):
    return SimpleNamespace(
        loop_prelude_layers=1,
        loop_layers=2,
        loop_cycles=cycles,
        loop_coda_layers=1,
        num_hidden_layers=4,
        indexer_types=["full", "full", "shared", "full"],
        index_topk=2048,
        loop_swa_window=128,
    )


@pytest.mark.parametrize("cycles", [2, 3])
def test_physical_weights_map_to_reused_slots_and_coda_without_loading_mtp(cycles):
    config = _config(cycles)
    layout = expand_glm_loop_config(config)
    assert layout.effective_to_physical == (0,) + (1, 2) * cycles + (3,)
    assert config.num_hidden_layers == 2 + 2 * cycles
    assert config.indexer_types == ["full", "full", "shared"] + ["shared"] * (2 * (cycles - 1)) + ["full"]
    assert expand_glm_loop_config(config) == layout
    assert len(config.indexer_types) == layout.effective_layers
    assert remap_glm_loop_weight_name("model.layers.3.mlp.gate.weight", layout) == (
        f"model.layers.{1 + 2 * cycles}.mlp.gate.weight"
    )
    assert remap_glm_loop_weight_name("model.layers.4.eh_proj.weight", layout) is None
    assert remap_glm_loop_weight_name("loop_region_gate_1_0.weight", layout) == "model.loop_damp_gates.0.weight"


def test_missing_gate_bias_fails_instead_of_silently_using_uninitialized_parameters():
    layout = expand_glm_loop_config(_config())
    names = {f"model.loop_damp_gates.{i}.{kind}" for i in range(2) for kind in ("weight", "bias")}
    check_glm_loop_gate_weights(layout, names)
    names.remove("model.loop_damp_gates.1.bias")
    with pytest.raises(RuntimeError, match="1.bias"):
        check_glm_loop_gate_weights(layout, names)


@pytest.mark.parametrize("offset", [0.0, 500.0, -500.0])
def test_dual_bank_attention_matches_one_softmax_and_keeps_duplicate_tokens(offset):
    torch.manual_seed(7)
    query = torch.randn(3, 2, 4)
    keys = torch.randn(3, 7, 4)
    values = torch.randn(3, 7, 5)
    # Positions 2 and 3 deliberately appear in both independently normalized banks.
    a = torch.tensor([0, 2, 3, 5])
    b = torch.tensor([2, 3, 6])
    scores_a = torch.einsum("thd,tkd->thk", query, keys[:, a])
    scores_b = torch.einsum("thd,tkd->thk", query, keys[:, b]) + offset

    def bank(scores, selected):
        maximum = scores.amax(-1)
        total = (scores - maximum[..., None]).exp().sum(-1)
        output = torch.einsum("thk,tkv->thv", scores.softmax(-1), values[:, selected])
        return output, maximum.unsqueeze(0), total.unsqueeze(0)

    expected = torch.einsum(
        "thk,tkv->thv",
        torch.cat((scores_a, scores_b), -1).softmax(-1),
        torch.cat((values[:, a], values[:, b]), 1),
    )
    torch.testing.assert_close(merge_attention_banks(bank(scores_a, a), bank(scores_b, b)), expected)


def test_empty_attention_bank_does_not_poison_valid_bank():
    valid = torch.randn(2, 3, 4)
    stats = torch.zeros(1, 2, 3)
    result = merge_attention_banks(
        (valid, stats, torch.ones_like(stats)),
        (torch.zeros_like(valid), torch.full_like(stats, -torch.inf), torch.zeros_like(stats)),
    )
    torch.testing.assert_close(result, valid)


def test_window_is_causal_and_clips_at_request_start():
    assert causal_window_indices(torch.tensor([0, 2, 7]), 4).tolist() == [
        [[0, -1, -1, -1]],
        [[0, 1, 2, -1]],
        [[4, 5, 6, 7]],
    ]


def test_glm_mrope_round_robins_axes_until_each_section_is_exhausted():
    axes = mrope_axis_map([1, 2, 3])
    assert axes == [0, 1, 2, 1, 2, 2]
    positions = torch.tensor([[2, 3], [5, 7], [11, 13]])
    inv = torch.tensor([1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125])
    cos, sin = loop_rope(positions, inv, torch.tensor(axes), torch.float32)
    expected = torch.tensor([[2, 2.5, 2.75, 0.625, 0.6875, 0.34375], [3, 3.5, 3.25, 0.875, 0.8125, 0.40625]])
    torch.testing.assert_close(cos[:, 0, 0, ::2], expected.cos())
    torch.testing.assert_close(sin[:, 0, 0, ::2], expected.sin())


def test_cycle_gate_uses_parameter_free_rmsnorm_with_dtype_epsilon():
    gate = nn.Linear(4, 1, dtype=torch.float32)
    with torch.no_grad():
        gate.weight.copy_(torch.tensor([[0.1, 0.2, 0.3, 0.4]]))
        gate.bias.fill_(-0.3)
    x = torch.tensor([[1.0, -2.0, 3.0, -4.0]])
    normalized = x / (x.square().mean(-1, keepdim=True) + torch.finfo(x.dtype).eps).sqrt()
    expected = (normalized @ gate.weight.T + gate.bias).sigmoid()
    torch.testing.assert_close(compute_glm_loop_damp_beta(gate, x), expected)


def test_nested_config_roundtrip_materializes_text_and_vision_configs():
    config = GlmLoopConfig(text_config=GlmLoopTextConfig().to_dict(), vision_config=GlmLoopVisionConfig().to_dict())
    restored = GlmLoopConfig.from_dict(config.to_dict())
    assert isinstance(restored.get_text_config(), GlmLoopTextConfig)
    assert isinstance(restored.vision_config, GlmLoopVisionConfig)
    assert restored.get_text_config().num_hidden_layers == 78
    assert restored.get_text_config().num_attention_heads == 64


def test_nested_checkpoint_quantization_exclusions_follow_shared_slots_and_coda():
    config = _config()
    config.quantization_config = {
        "weight_block_size": [128, 128],
        "modules_to_not_convert": [
            "model.language_model.layers.1.mlp.gate",
            "model.language_model.layers.3.mlp.gate",
            "model.language_model.layers.4.eh_proj",
            "model.language_model.loop_damp_gates.0",
            "visual",
        ],
    }
    layout = expand_glm_loop_config(config)
    assert config.quantization_config["modules_to_not_convert"] == [
        "language_model.model.layers.1.mlp.gate",
        "language_model.model.layers.3.mlp.gate",
        "language_model.model.layers.5.mlp.gate",
        "language_model.model.loop_damp_gates.0",
        "visual",
    ]
    assert config.quantization_config["weight_block_size"] == [128, 128]
    assert expand_glm_loop_config(config) == layout


def test_multimodal_root_exclusions_expand_without_changing_quantization_recipe():
    config = _config()
    layout = expand_glm_loop_config(config)
    root = SimpleNamespace(
        quantization_config={
            "quant_method": "fp8",
            "activation_scheme": "dynamic",
            "fmt": "e4m3",
            "weight_block_size": [128, 128],
            "modules_to_not_convert": ["model.language_model.layers.3.self_attn.indexer.weights_proj", "lm_head"],
        }
    )
    _expand_quantization_exclusions(root, layout)
    assert root.quantization_config == {
        "quant_method": "fp8",
        "activation_scheme": "dynamic",
        "fmt": "e4m3",
        "weight_block_size": [128, 128],
        "modules_to_not_convert": ["language_model.model.layers.5.self_attn.indexer.weights_proj", "lm_head"],
    }
