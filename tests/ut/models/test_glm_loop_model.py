# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F
from torch import nn
from vllm.model_executor.layers.fused_moe.config import RoutedScaleMode
from vllm.model_executor.layers.fused_moe.router.grouped_topk_router import grouped_topk
from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner
from vllm.model_executor.layers.quantization.dequant_linear import DequantLinearMethod
from vllm.model_executor.layers.sparse_attn_indexer import fuse_indexer_wk_weights_proj
from vllm.model_executor.models.utils import PPMissingLayer
from vllm.models.glm_loop.common.layout import compute_glm_loop_damp_beta
from vllm.sequence import IntermediateTensors

from vllm_ascend.models.glm_loop.layout import GlmLoopLayout, expand_glm_loop_config
from vllm_ascend.models.glm_loop.model import GlmLoopDecoderLayer, GlmLoopForCausalLM, GlmLoopModel, compute_damp_beta


def raw_model_config():
    text = SimpleNamespace(
        num_hidden_layers=6,
        loop_prelude_layers=2,
        loop_layers=2,
        loop_cycles=2,
        loop_coda_layers=2,
        layer_types=["indexed_attention"] * 6,
        mlp_layer_types=["dense"] + ["sparse"] * 5,
        indexer_types=["full", "shared", "full", "shared", "full", "shared"],
        index_topk=2048,
        hidden_act="silu",
        scoring_func="sigmoid",
        topk_method="noaux_tc",
        n_group=1,
        topk_group=1,
        norm_topk_prob=True,
        loop_swa_window=128,
        quantization_config=None,
    )
    quant = {
        "modules_to_not_convert": [
            "model.language_model.layers.2.self_attn.indexer.weights_proj",
            "model.language_model.layers.4.mlp.gate",
            "model.language_model.layers.6.foo",
            "model.visual.merger",
        ]
    }
    return SimpleNamespace(hf_text_config=text, hf_config=SimpleNamespace(quantization_config=quant))


def test_physical_remapping_and_fp8_exclusions_are_idempotent():
    config = raw_model_config()
    original = config.hf_config.quantization_config
    layout = expand_glm_loop_config(config)
    text = config.hf_text_config
    assert text.loop_physical_num_hidden_layers == 6 and text.num_hidden_layers == 8
    assert text.indexer_types == ["full", "shared", "full", "shared", "full", "shared"]
    assert len(text.layer_types) == len(text.mlp_layer_types) == layout.physical_layers
    assert text.index_topk_pattern == "FSFSSSFS" and text.use_index_cache
    assert [layout.physical_layer(i) for i in range(8)] == [0, 1, 2, 3, 2, 3, 4, 5]
    assert config.hf_config.quantization_config["modules_to_not_convert"] == [
        "model.language_model.layers.2.self_attn.indexer.weights_proj",
        "model.language_model.layers.4.self_attn.indexer.weights_proj",
        "model.language_model.layers.6.mlp.gate",
        "model.language_model.layers.8.foo",
        "model.visual.merger",
    ]
    assert len(original["modules_to_not_convert"]) == 4
    exclusions = config.hf_config.quantization_config
    assert expand_glm_loop_config(config) == layout and config.hf_config.quantization_config is exclusions
    assert layout.remap_weight("model.layers.4.mlp.gate.weight") == "model.layers.6.mlp.gate.weight"
    assert layout.remap_weight("model.layers.6.mlp.eh_proj.weight") is None
    assert layout.remap_weight("loop_region_gate_1_1.bias") == "model.loop_damp_gates.1.bias"
    with pytest.raises(ValueError, match="Unknown GLM loop gate"):
        layout.remap_weight("loop_region_gate_1_5.weight")
    with pytest.raises(ValueError, match="both recurrent"):
        layout.validate_stage(0, 4, text.indexer_types)
    with pytest.raises(ValueError, match="full Top-K"):
        layout.validate_stage(1, 8, text.indexer_types)
    for start, end in [(0, 2), (2, 8), (0, 8)]:
        layout.validate_stage(start, end, text.indexer_types)
    with pytest.raises(ValueError, match="prelude or coda"):
        layout.validate_stage(0, 1, text.indexer_types)


@pytest.mark.parametrize(
    "field,bad",
    [
        ("num_hidden_layers", 5),
        ("loop_cycles", 3),
        ("hidden_act", "gelu"),
        ("scoring_func", "softmax"),
        ("norm_topk_prob", False),
        ("indexer_types", ["shared"] * 6),
        ("mlp_layer_types", ["other"] * 6),
    ],
)
def test_unsupported_execution_and_moe_inputs_raise_before_dispatch(field, bad):
    cfg = raw_model_config()
    setattr(cfg.hf_text_config, field, bad)
    with pytest.raises(ValueError):
        expand_glm_loop_config(cfg)
    assert not hasattr(cfg.hf_text_config, "loop_physical_num_hidden_layers")


class ToyDecoder(nn.Module):
    def __init__(self, weight):
        super().__init__()
        self.weight = weight
        self.calls = 0

    def forward(self, positions, hidden, residual):
        self.calls += 1
        combined = hidden if residual is None else hidden + residual
        return torch.tanh(combined @ self.weight), combined


def new_decoder(layout, weights, gates, start, end):
    model = GlmLoopModel.__new__(GlmLoopModel)
    nn.Module.__init__(model)
    model.start_layer, model.end_layer, model.loop_layout = start, end, layout
    model.layers = nn.ModuleList(
        [
            ToyDecoder(weights[layout.physical_layer(slot)]) if start <= slot < end else PPMissingLayer()
            for slot in range(layout.executed_layers)
        ]
    )
    model.loop_damp_gates = (
        gates if start <= layout.prelude < end else nn.ModuleList([PPMissingLayer()] * layout.cycles)
    )
    model.norm = nn.Identity()
    model.block_shape = (128, 128)
    model.pending_kv_b = {}
    model.loaded_kv_b = set()
    model.loaded_indexer_inputs = set()
    model.config = SimpleNamespace(indexer_types=["shared"] * layout.physical_layers)
    return model


def run_stage(model, hidden, positions, first, last, intermediate=None):
    with patch(
        "vllm_ascend.models.glm_loop.model.get_pp_group",
        return_value=SimpleNamespace(is_first_rank=first, is_last_rank=last),
    ):
        return model.forward(None, positions, intermediate_tensors=intermediate, inputs_embeds=hidden)


@pytest.mark.parametrize("cut", [2, 6])
@pytest.mark.parametrize("coda", [0, 2])
def test_two_pass_forward_and_pp_match_independent_dense_oracle(cut, coda):
    gen = torch.Generator().manual_seed(835)
    layout = GlmLoopLayout(2, 2, 2, coda)
    x = torch.randn(3, 8, generator=gen)
    positions = torch.arange(3).repeat(3, 1)
    weights = [nn.Parameter(torch.randn(8, 8, generator=gen) / 4) for _ in range(layout.physical_layers)]
    gates = nn.ModuleList([nn.Linear(8, 1) for _ in range(2)])
    with torch.no_grad():
        for gate in gates:
            gate.weight.copy_(torch.randn(1, 8, generator=gen))
            gate.bias.copy_(torch.randn(1, generator=gen))
    expected = x

    def apply_layers(h, indices):
        for index in indices:
            h = h + torch.tanh(h @ weights[index])
        return h

    expected = apply_layers(expected, range(2))
    for gate in gates:
        norm = expected / torch.sqrt(expected.square().mean(-1, keepdim=True) + torch.finfo(expected.dtype).eps)
        beta = (norm @ gate.weight.T + gate.bias).sigmoid()
        body = apply_layers(expected, (2, 3))
        expected = expected + beta * (body - expected)
    expected = apply_layers(expected, range(4, 4 + coda))
    whole = new_decoder(layout, weights, gates, 0, layout.executed_layers)
    actual = run_stage(whole, x, positions, True, True)
    torch.testing.assert_close(actual, expected)
    assert all(layer.calls == 1 for layer in whole.layers)
    assert whole.layers[2] is not whole.layers[4] and whole.layers[2].weight is whole.layers[4].weight
    if cut < layout.executed_layers:
        stage0 = new_decoder(layout, weights, gates, 0, cut)
        stage1 = new_decoder(layout, weights, gates, cut, layout.executed_layers)
        it = run_stage(stage0, x, positions, True, False)
        assert isinstance(it, IntermediateTensors) and set(it.tensors) == {"hidden_states", "residual"}
        torch.testing.assert_close(run_stage(stage1, None, positions, False, True, it), expected)


@pytest.mark.parametrize("use_bias", [False, True])
def test_gate_bf16_matches_native_activation_and_projection_dtype(use_bias):
    gate = nn.Linear(4, 1, bias=use_bias, dtype=torch.bfloat16)
    with torch.no_grad():
        gate.weight.copy_(torch.tensor([[1.0, -2.0, 1.0, 0.5]]))
        if use_bias:
            gate.bias.fill_(0.125)
    x = torch.tensor([[0.001, 0.003, 0.005, -0.1], [0.2, -0.3, 1.5, 2.0]], dtype=torch.bfloat16)
    normalized = F.rms_norm(x, (x.size(-1),))
    expected = torch.sigmoid(F.linear(normalized, gate.weight, gate.bias))
    torch.testing.assert_close(compute_damp_beta(gate, x), expected, rtol=0, atol=0)


def test_bf16_two_cycle_forward_matches_native_operation_order():
    gen = torch.Generator().manual_seed(8475)
    width = 32
    layout = GlmLoopLayout(0, 1, 2, 0)
    x = torch.randn(16, width, generator=gen).bfloat16()
    weight = nn.Parameter((torch.randn(width, width, generator=gen) / width**0.5).bfloat16())
    gates = nn.ModuleList([nn.Linear(width, 1, dtype=torch.bfloat16) for _ in range(layout.cycles)])
    with torch.no_grad():
        for gate in gates:
            gate.weight.copy_(torch.randn(1, width, generator=gen) / width**0.5)
            gate.bias.copy_(torch.randn(1, generator=gen))
        expected = x
        for gate in gates:
            beta = compute_glm_loop_damp_beta(gate, expected)
            cycle_output = torch.tanh(expected @ weight) + expected
            expected = expected + beta * (cycle_output - expected)
        model = new_decoder(layout, [weight], gates, 0, layout.executed_layers)
        actual = run_stage(model, x, torch.arange(len(x)).repeat(3, 1), True, True)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_glm_moe_uses_normalized_sigmoid_and_scales_only_routed_output(monkeypatch):
    from vllm_ascend.models.glm_loop import attention, model

    called = {}

    def moe(**kwargs):
        called.update(kwargs)
        return nn.Identity()

    monkeypatch.setattr(attention, "GlmLoopAttention", lambda **kwargs: nn.Identity())
    monkeypatch.setattr(model, "DeepseekV2MoE", moe)
    monkeypatch.setattr(model, "RMSNorm", lambda *args, **kwargs: nn.Identity())
    cfg = SimpleNamespace(
        hidden_size=16,
        num_attention_heads=2,
        qk_nope_head_dim=8,
        qk_rope_head_dim=8,
        v_head_dim=8,
        q_lora_rank=16,
        kv_lora_rank=16,
        max_position_embeddings=128,
        rms_norm_eps=1e-5,
        mlp_layer_types=["sparse"],
        routed_scaling_factor=2.5,
    )
    vllm_cfg = SimpleNamespace(
        model_config=SimpleNamespace(hf_text_config=cfg), quant_config=None, cache_config=None, parallel_config=None
    )
    GlmLoopDecoderLayer(vllm_cfg, "model.layers.0", torch.empty(2, 16, dtype=torch.int32), physical_layer=0)
    assert called["routed_scale_mode"] is RoutedScaleMode.ROUTER
    gen = torch.Generator().manual_seed(179)
    logits, bias = torch.randn(3, 16, generator=gen), torch.randn(16, generator=gen) / 5
    experts, shared = torch.randn(16, 4, generator=gen), torch.randn(3, 4, generator=gen)
    # Use the incumbent router's tensor math directly, without compiling an accelerator kernel.
    select = getattr(grouped_topk, "_torchdynamo_orig_callable", grouped_topk)
    probs, ids = select(
        hidden_states=shared,
        gating_output=logits,
        topk=8,
        renormalize=True,
        num_expert_group=1,
        topk_group=1,
        scoring_func="sigmoid",
        routed_scaling_factor=cfg.routed_scaling_factor,
        e_score_correction_bias=bias,
    )
    raw = logits.sigmoid()
    reference_ids = (raw + bias).argsort(-1, descending=True)[:, :8]
    reference_probs = raw.gather(1, reference_ids)
    reference_probs /= reference_probs.sum(-1, keepdim=True)
    torch.testing.assert_close(ids.long().sort(-1).values, reference_ids.sort(-1).values)
    ordered = probs.gather(1, ids.long().argsort(-1))
    torch.testing.assert_close(
        ordered, reference_probs.gather(1, reference_ids.argsort(-1)) * cfg.routed_scaling_factor
    )
    routed = (experts[ids.long()] * probs.unsqueeze(-1)).sum(1)
    runner = SimpleNamespace(
        # make_fused_moe_layer gives the runner a unit scale once the
        # router owns the checkpoint scale.
        routed_scaling_factor=cfg.routed_scaling_factor if called["routed_scale_mode"].scales_output else 1.0,
        routed_scale_mode=called["routed_scale_mode"],
    )
    shared_out, routed_out = MoERunner._maybe_apply_routed_scale_to_output(runner, shared.clone(), routed)
    torch.testing.assert_close(shared_out, shared)
    expected = shared + (experts[reference_ids] * reference_probs.unsqueeze(-1)).sum(1) * 2.5
    torch.testing.assert_close(shared_out + routed_out, expected)


def test_recurrent_slot_shares_parameters_and_owns_an_attention_child():
    class Attention(nn.Module):
        def __init__(self, projection, owner):
            super().__init__()
            self.projection, self.owner = projection, owner

        def shared_slot(self, source, config, prefix, buffer):
            assert source is self and buffer is active
            return Attention(self.projection, prefix)

    active = torch.empty(2, 128, dtype=torch.int32)
    source = GlmLoopDecoderLayer.__new__(GlmLoopDecoderLayer)
    nn.Module.__init__(source)
    source.layer_idx, source.mlp = 2, nn.Linear(4, 4)
    source.self_attn = Attention(nn.Linear(4, 4), "model.layers.2.self_attn")
    new = source.shared_slot(None, "model.layers.4", active)
    assert (source.layer_idx, new.layer_idx) == (2, 4)
    assert new.mlp is source.mlp and new.self_attn.projection is source.self_attn.projection
    assert new.self_attn is not source.self_attn and new.self_attn.owner != source.self_attn.owner


def test_fp8_kv_b_loads_once_over_separate_batches_and_rejects_missing_inputs():
    layout = GlmLoopLayout(1, 1, 2, 1)
    model = new_decoder(layout, [nn.Parameter(torch.zeros(2, 2))] * 3, nn.ModuleList([nn.Linear(2, 1)] * 2), 0, 1)
    name = "layers.0.self_attn.kv_b_proj"
    w = torch.arange(256, dtype=torch.float32).remainder(8).expand(128, -1).to(torch.float8_e4m3fn)
    scales = torch.tensor([[0.5, 2.0]])
    assert list(model._weights_for_mla([(name + ".weight_scale_inv", scales)])) == []
    assert name in model.pending_kv_b
    only = list(model._weights_for_mla([(name + ".weight", w)]))
    assert only[0][0] == name + ".weight" and model.loaded_kv_b == {name}
    torch.testing.assert_close(only[0][1], (w.float() * scales.repeat_interleave(128, dim=-1)).bfloat16())
    text = GlmLoopForCausalLM.__new__(GlmLoopForCausalLM)
    nn.Module.__init__(text)
    text.model, text._loaded_gates = model, set()
    text.verify_glm_loop_weights_loaded()
    with pytest.raises(ValueError, match="kv_b_proj"):
        text.verify_glm_loop_weights_loaded()
    assert list(model._weights_for_mla([("layers.3.self_attn.kv_b_proj.weight", w)])) == []
    assert not model.pending_kv_b
    with pytest.raises(ValueError, match="tile geometry"):
        list(model._weights_for_mla([(name + ".weight", w), (name + ".weight_scale_inv", torch.ones(1, 3))]))


def test_gate_completeness_is_local_and_checks_weight_and_bias():
    layout = GlmLoopLayout(0, 1, 2, 0)
    model = new_decoder(layout, [nn.Parameter(torch.eye(2))], nn.ModuleList([nn.Linear(2, 1), nn.Linear(2, 1)]), 0, 2)
    model.block_shape = None
    text = GlmLoopForCausalLM.__new__(GlmLoopForCausalLM)
    nn.Module.__init__(text)
    text.model = model
    text._loaded_gates = {
        "model.loop_damp_gates.0.weight",
        "model.loop_damp_gates.0.bias",
        "model.loop_damp_gates.1.weight",
    }
    with pytest.raises(ValueError, match=r"loop_damp_gates\.1\.bias"):
        text.verify_glm_loop_weights_loaded()
    text._loaded_gates.add("model.loop_damp_gates.1.bias")
    text.verify_glm_loop_weights_loaded()


def test_native_text_loader_pairs_indexer_wk_and_preserves_pp_ownership():
    layout = GlmLoopLayout(1, 1, 2, 1)
    model = GlmLoopModel.__new__(GlmLoopModel)
    nn.Module.__init__(model)
    model.start_layer, model.end_layer = 0, 1
    model.loop_layout, model.block_shape = layout, (128, 128)
    model.pending_kv_b, model.loaded_kv_b = {}, set()
    model.loaded_indexer_inputs = set()
    model.use_mha, model.num_redundant_experts = False, 0
    model.fused_shared_expert_layers = set()
    model.config = SimpleNamespace(
        num_hidden_layers=4,
        num_nextn_predict_layers=1,
        n_routed_experts=0,
        n_shared_experts=0,
        indexer_types=["full", "full", "full"],
    )
    model.loop_damp_gates = nn.ModuleList([PPMissingLayer(), PPMissingLayer()])
    layer = nn.Module()
    layer.self_attn = nn.Module()
    layer.self_attn.kv_b_proj = nn.Linear(128, 128, bias=False, dtype=torch.bfloat16)
    idx = layer.self_attn.indexer = nn.Module()
    idx.wk_weights_proj = nn.Module()
    fused = idx.wk_weights_proj.weight = torch.empty(130, 128, dtype=torch.bfloat16)
    # The upstream layer loads checkpoint names separately. Its FP8 view and
    # weights_proj share the running BF16 projection's backing storage.
    idx.wk = nn.Module()
    idx.wk.weight = nn.Parameter(
        fused[:128].view(torch.float8_e4m3fn).flatten()[: 128 * 128].view(128, 128), requires_grad=False
    )
    idx.wk.weight_scale_inv = nn.Parameter(torch.empty(1, 1), requires_grad=False)
    idx.wk.weight_block_size = (128, 128)
    idx.wk.params_dtype = torch.bfloat16
    idx.wk.quant_method = DequantLinearMethod(None)
    idx.weights_proj = nn.Module()
    idx.weights_proj.weight = nn.Parameter(fused[128:], requires_grad=False)
    idx.weights_proj.quant_method = None
    model.layers = nn.ModuleList([layer, PPMissingLayer(), PPMissingLayer(), PPMissingLayer()])
    text = GlmLoopForCausalLM.__new__(GlmLoopForCausalLM)
    nn.Module.__init__(text)
    text.model, text._loaded_gates, text._nested_loader = model, set(), True
    prefix = "model.layers.0.self_attn."
    weights = torch.full((128, 128), 2, dtype=torch.float8_e4m3fn)
    projections = torch.full((2, 128), 3, dtype=torch.bfloat16)
    # Three independent iterator calls mirror the recursive multimodal loader.
    loaded = text.load_weights(
        [
            (prefix + "indexer.wk.weight", weights),
            (prefix + "kv_b_proj.weight_scale_inv", torch.tensor([[0.25]])),
            ("model.layers.1.self_attn.indexer.wk.weight", weights),
            ("model.layers.3.fake_ignored_draft.weight", weights),
        ]
    )
    assert loaded == {prefix + "indexer.wk.weight"}
    loaded |= text.load_weights([(prefix + "indexer.weights_proj.weight", projections)])
    loaded |= text.load_weights(
        [
            (prefix + "indexer.wk.weight_scale_inv", torch.tensor([[0.5]])),
            (prefix + "kv_b_proj.weight", weights),
            ("loop_region_gate_1_0.bias", torch.ones(1)),
        ]
    )
    text.verify_glm_loop_weights_loaded()
    assert loaded == {
        prefix + "kv_b_proj.weight",
        prefix + "indexer.wk.weight",
        prefix + "indexer.wk.weight_scale_inv",
        prefix + "indexer.weights_proj.weight",
    }
    idx.wk.quant_method.process_weights_after_loading(idx.wk)
    fuse_indexer_wk_weights_proj(idx)
    torch.testing.assert_close(fused[:128], torch.ones_like(fused[:128]))
    torch.testing.assert_close(fused[128:], projections)
    torch.testing.assert_close(layer.self_attn.kv_b_proj.weight, torch.full_like(layer.self_attn.kv_b_proj.weight, 0.5))
    model.loaded_kv_b.add("layers.0.self_attn.kv_b_proj")
    text.load_weights([(prefix + "indexer.weights_proj.weight", projections)])
    with pytest.raises(ValueError, match="wk.weight_scale_inv"):
        text.verify_glm_loop_weights_loaded()
