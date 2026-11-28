# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch import nn
from vllm import ModelRegistry, distributed, envs
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.config.multimodal import MultiModalConfig
from vllm.model_executor.models import interfaces
from vllm.model_executor.models.deepseek_v2 import DeepseekV2ForCausalLM
from vllm.model_executor.models.glm4_1v import Glm4vDummyInputsBuilder, Glm4vMultiModalProcessor
from vllm.model_executor.models.utils import StageMissingLayer
from vllm.models.glm5next.common.multimodal import Glm5NextProfilingInputsBuilder, Glm5NextProfilingProcessor
from vllm.models.glm_loop.common.multimodal import GlmLoopProcessingInfo
from vllm.multimodal.processing.context import InputProcessingContext

from vllm_ascend.model_executor.glm_loop_config import GlmLoopConfig
from vllm_ascend.models import register_model
from vllm_ascend.models.glm5next import multimodal as vision
from vllm_ascend.models.glm_loop import multimodal as loop


def test_registry_and_checkpoint_namespaces():
    register_model()
    name = "GlmLoopForConditionalGeneration"
    cls, resolved_name = ModelRegistry.resolve_model_cls(name, SimpleNamespace(model_impl="vllm"))
    assert (cls, resolved_name) == (loop.GlmLoopForConditionalGeneration, name)
    assert interfaces.supports_pp(cls) and interfaces.supports_mrope(cls)
    assert "GlmLoopForCausalLM" in ModelRegistry.get_supported_archs()
    mapper = cls.hf_to_vllm_mapper
    assert mapper.map_name("model.visual.merger.gate_proj.weight") == "visual.merger.gate_proj.weight"
    assert (
        mapper.map_name("model.language_model.layers.26.mlp.gate.weight")
        == "language_model.model.layers.26.mlp.gate.weight"
    )
    assert mapper.map_name("lm_head.weight") == "language_model.lm_head.weight"
    assert mapper.map_name("loop_region_gate_1_1.bias") == "language_model.loop_region_gate_1_1.bias"

    config = GlmLoopConfig(vision_config={"patch_size": 14, "spatial_merge_size": 2})
    ctx = InputProcessingContext(model_config=SimpleNamespace(hf_config=config), tokenizer=None)
    factories = cls._processor_factory
    assert factories.processor is (
        Glm5NextProfilingProcessor if envs.VLLM_USE_RUST_FRONTEND else Glm4vMultiModalProcessor
    )
    assert factories.dummy_inputs is (
        Glm5NextProfilingInputsBuilder if envs.VLLM_USE_RUST_FRONTEND else Glm4vDummyInputsBuilder
    )
    assert factories.info is GlmLoopProcessingInfo
    assert factories.info(ctx).get_hf_config() is config
    assert cls.get_placeholder_str("image", 0) == "<|begin_of_image|><|image|><|end_of_image|>"
    assert cls.get_placeholder_str("video", 0) == "<|begin_of_video|><|video|><|end_of_video|>"


@pytest.mark.parametrize("legacy", [False, True])
def test_block_and_merger_activation(monkeypatch, legacy):
    monkeypatch.setattr(vision, "is_vit_use_data_parallel", lambda: False)
    monkeypatch.setattr(vision, "_requires_2d_nz_input", lambda layer: False)
    for name in ("MergedColumnParallelLinear", "ColumnParallelLinear", "RowParallelLinear", "RMSNorm"):
        monkeypatch.setattr(vision, name, lambda *args, **kwargs: nn.Identity())

    if legacy:
        limit = vision.Glm5NextVisionTransformer._get_swiglu_limit(
            SimpleNamespace(swiglu_limit=2.0), SimpleNamespace(swiglu_limit=None)
        )
    else:
        limit = loop.GlmLoopVisionTransformer._get_swiglu_limit(SimpleNamespace(), SimpleNamespace(hidden_act="silu"))
    gate_up = torch.tensor([[10.0, -4.0, 5.0, -7.0]])
    gate, up = gate_up.chunk(2, dim=-1)
    if legacy:
        gate, up = gate.clamp(max=2.0), up.clamp(min=-2.0, max=2.0)
    expected = torch.nn.functional.silu(gate) * up
    with set_current_vllm_config(VllmConfig()):
        mlp = vision.Glm5NextVisionMLP(2, 2, swiglu_limit=limit)
        merger = vision.Glm5NextPatchMerger(2, 2, swiglu_limit=limit)
        for layer in (mlp, merger):
            torch.testing.assert_close(layer.act_fn.forward_native(gate_up), expected)


@pytest.mark.parametrize(
    ("text", "visual", "error"),
    [
        ({}, {"hidden_act": "gelu"}, "activation"),
        ({"swiglu_limit": 3.0}, {"hidden_act": "silu"}, "unclamped"),
        ({}, {"hidden_act": "silu", "swiglu_limit": 3.0}, "unclamped"),
    ],
)
def test_reject_unrecognized_loop_activation(text, visual, error):
    with pytest.raises(ValueError, match=error):
        loop.GlmLoopVisionTransformer._get_swiglu_limit(SimpleNamespace(**text), SimpleNamespace(**visual))


def test_gate_verification_runs_after_interleaved_weight_groups():
    class TextWeights(nn.Module):
        def __init__(self):
            super().__init__()
            self.groups = []
            self.verified = False

        def load_weights(self, weights):
            names = [name for name, _ in weights]
            self.groups.append(names)
            return set(names)

        def verify_glm_loop_weights_loaded(self):
            assert self.groups == [["loop_region_gate_1_0.bias"], ["loop_region_gate_1_1.bias"]]
            self.verified = True

    root = loop.GlmLoopForConditionalGeneration.__new__(loop.GlmLoopForConditionalGeneration)
    nn.Module.__init__(root)
    root.language_model = TextWeights()
    root.visual = nn.Linear(1, 1, bias=False)
    root.load_weights(
        [
            ("loop_region_gate_1_0.bias", torch.zeros(1)),
            ("model.visual.weight", torch.ones(1, 1)),
            ("loop_region_gate_1_1.bias", torch.zeros(1)),
        ]
    )
    assert root.language_model.verified
    torch.testing.assert_close(root.visual.weight, torch.ones(1, 1))


@pytest.mark.parametrize("first_stage", [False, True])
def test_root_stage_ownership_and_moe_delegation(monkeypatch, first_stage):
    monkeypatch.setattr(distributed, "get_pp_group", lambda: SimpleNamespace(is_first_rank=first_stage))
    monkeypatch.setattr(loop, "GlmLoopVisionTransformer", lambda *args, **kwargs: nn.Linear(2, 2, bias=False))
    inner = DeepseekV2ForCausalLM.__new__(DeepseekV2ForCausalLM)
    nn.Module.__init__(inner)
    inner.num_moe_layers, inner.num_expert_groups = 1, 1
    inner.expert_weights, inner.moe_layers, inner.moe_mlp_layers = [], [], []
    inner.extract_moe_parameters(
        SimpleNamespace(
            n_logical_experts=8,
            n_physical_experts=8,
            n_local_physical_experts=4,
            n_routed_experts=8,
            n_shared_experts=1,
            n_redundant_experts=0,
        )
    )
    inner.make_empty_intermediate_tensors = Mock()
    inner.model = Mock(return_value=torch.tensor([3.0]))
    make_text = Mock(return_value=inner)
    monkeypatch.setattr(loop, "init_vllm_registered_model", make_text)
    hf = GlmLoopConfig(vision_config={"rms_norm_eps": 1e-5})
    mm = MultiModalConfig(mm_device_do_normalize=loop.GlmLoopForConditionalGeneration.supports_mm_device_do_normalize)
    model_config = SimpleNamespace(hf_config=hf, multimodal_config=mm, get_multimodal_config=lambda: mm)
    config = SimpleNamespace(model_config=model_config)
    root = loop.GlmLoopForConditionalGeneration(vllm_config=config)
    assert isinstance(root.visual, StageMissingLayer) is (not first_stage)
    assert root.make_empty_intermediate_tensors is inner.make_empty_intermediate_tensors
    assert interfaces.get_mixture_of_experts_model(root) is root
    assert root.moe_layers is inner.moe_layers
    assert root.num_physical_experts == 8 and root.num_local_physical_experts == 4
    make_text.assert_called_once_with(
        vllm_config=config, hf_config=hf.text_config, prefix="language_model", architectures=["GlmLoopForCausalLM"]
    )
    inputs_embeds = torch.tensor([2.0])
    intermediate = None if first_stage else {"hidden_states": torch.tensor([1.0])}
    root(input_ids=None, positions=torch.tensor([0]), intermediate_tensors=intermediate, inputs_embeds=inputs_embeds)
    forwarded = inner.model.call_args.kwargs
    assert forwarded["intermediate_tensors"] is intermediate
    assert forwarded["inputs_embeds"] is (inputs_embeds if first_stage else None)
