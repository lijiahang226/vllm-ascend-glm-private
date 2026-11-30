# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch import nn
from vllm.distributed.eplb.eplb_state import EplbLayerState
from vllm.model_executor.models.deepseek_v2 import DeepseekV2DecoderLayer, DeepseekV2MoE

from vllm_ascend.models.glm54.model import Glm54ForCausalLM
from vllm_ascend.models.glm54.multimodal import Glm54ForConditionalGeneration


class Experts(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(3, 4), requires_grad=False)
        self.eplb_state = EplbLayerState()
        self.set_eplb_state = Mock(side_effect=self.eplb_state.set_layer_state)
        self.update_expert_map = Mock()

    def get_expert_weights(self):
        return [self.weight]


def make_model(multimodal):
    moes = []
    for _ in range(3):
        moe = DeepseekV2MoE.__new__(DeepseekV2MoE)
        nn.Module.__init__(moe)
        moe.n_logical_experts = moe.n_routed_experts = 4
        moe.n_physical_experts = 6
        moe.n_local_physical_experts = 3
        moe.n_shared_experts = 1
        moe.n_redundant_experts = 2
        moe.experts = Experts()
        moes.append(moe)
    layers = []
    for mlp in (nn.Identity(), moes[0], moes[1], moes[0], moes[1], moes[2]):
        layer = DeepseekV2DecoderLayer.__new__(DeepseekV2DecoderLayer)
        nn.Module.__init__(layer)
        layer.mlp = mlp
        layers.append(layer)
    target = Glm54ForCausalLM.__new__(Glm54ForCausalLM)
    nn.Module.__init__(target)
    target.config = SimpleNamespace(n_group=1)
    target.model = nn.Module()
    target.model.layers = nn.ModuleList(layers)
    target.set_moe_parameters()
    served = target
    if multimodal:
        served = Glm54ForConditionalGeneration.__new__(Glm54ForConditionalGeneration)
        nn.Module.__init__(served)
        served.language_model = target
        served.set_moe_parameters()
    return served, target, moes


@pytest.mark.parametrize("multimodal", [False, True])
def test_eplb_registers_each_physical_moe_once_and_preserves_loop_aliases(multimodal):
    served, target, moes = make_model(multimodal)
    target.set_moe_parameters()
    assert served.num_moe_layers == 3
    assert served.moe_mlp_layers == moes
    load = torch.zeros(3, 6, dtype=torch.int64)
    mapping = torch.arange(4).reshape(1, 4, 1).repeat(3, 1, 1)
    replicas = torch.ones(3, 4, dtype=torch.int64)
    served.set_eplb_state(load, mapping, replicas)
    assert len(served.expert_weights) == 3
    for index, moe in enumerate(moes):
        moe.experts.set_eplb_state.assert_called_once()
        assert moe.experts.eplb_state.expert_load_view.data_ptr() == load[index].data_ptr()
        assert served.expert_weights[index][0] is moe.experts.weight
    served.expert_weights[0][0].fill_(7)
    for slot in (1, 3):
        assert target.model.layers[slot].mlp is moes[0]
        torch.testing.assert_close(target.model.layers[slot].mlp.experts.weight, torch.full((3, 4), 7.0))


@pytest.mark.parametrize("multimodal", [False, True])
def test_expert_metadata_updates_each_physical_moe_once(multimodal):
    served, target, moes = make_model(multimodal)
    served.update_physical_experts_metadata(8, 3)
    assert served.num_physical_experts == target.num_physical_experts == 8
    assert served.num_redundant_experts == target.num_redundant_experts == 4
    for moe in moes:
        assert moe.n_physical_experts == 8
        assert moe.n_redundant_experts == 4
        moe.experts.update_expert_map.assert_called_once()
