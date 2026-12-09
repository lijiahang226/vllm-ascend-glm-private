# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from test_glm54_eplb import Experts
from test_glm54_model import config
from torch import nn
from vllm.model_executor.models.deepseek_v2 import DeepseekV2DecoderLayer, DeepseekV2MoE

from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.models.glm54 import config as glm54_config
from vllm_ascend.models.glm54.config import LoopConfig, validate_glm54_config
from vllm_ascend.models.glm54.layout import Glm54Layout
from vllm_ascend.models.glm54.model import Glm54ForCausalLM, expand_loop_moe_calls
from vllm_ascend.ops.fused_moe.eplb import record_expert_tokens


@pytest.mark.parametrize(
    ("connector", "cache_dtype", "dbo", "error"),
    [
        (None, "auto", True, "does not support DBO"),
        ("OtherConnector", "auto", False, "PD requires MooncakePullConnector or MooncakeConnectorV2"),
        ("MooncakePullConnector", "fp8", False, None),
        ("MooncakePullConnector", "float16", False, "two-bank attention supports BF16, FP8 and INT8 KV"),
        ("MooncakePullConnector", "int8", False, None),
        ("MooncakeConnectorV2", "int8", False, None),
        ("MooncakePullConnector", "auto", False, None),
        ("MooncakePullConnector", "bfloat16", False, None),
    ],
)
def test_eplb_respects_pd_and_dbo_constraints(monkeypatch, connector, cache_dtype, dbo, error):
    monkeypatch.setattr(glm54_config, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A3))
    value = config()
    value.parallel_config.enable_expert_parallel = True
    value.parallel_config.enable_eplb = True
    value.parallel_config.enable_dbo = dbo
    value.cache_config.cache_dtype = cache_dtype
    if connector:
        value.kv_transfer_config = SimpleNamespace(
            kv_connector=connector,
            kv_connector_extra_config={"use_layerwise": False},
            is_kv_producer=True,
            is_kv_consumer=False,
        )
    if error is None:
        assert validate_glm54_config(value) == LoopConfig(2, 4, 128)
    else:
        with pytest.raises(ValueError, match=error):
            validate_glm54_config(value)


def test_loop_dispatch_records_103_invocations_in_75_physical_load_rows():
    layout = Glm54Layout(start=26, loop_layers=28, cycles=2, physical_layers=78)
    first_moe = 3  # The checkpoint starts with three dense MLPs.
    target = Glm54ForCausalLM.__new__(Glm54ForCausalLM)
    nn.Module.__init__(target)
    target.config = SimpleNamespace(n_group=1)
    target.model = nn.Module()
    target.model.layers = nn.ModuleList()
    # We only need actual discovery, deduplication and state binding, not EP setup.
    target.extract_moe_parameters = Mock()
    mlps = {}
    experts_by_name = {}
    for slot in range(layout.effective_layers):
        physical = layout.physical_layer(slot)
        if physical not in mlps:
            if physical < first_moe:
                mlps[physical] = nn.Identity()
            else:
                moe = DeepseekV2MoE.__new__(DeepseekV2MoE)
                nn.Module.__init__(moe)
                moe.experts = Experts()
                mlps[physical] = moe
                experts_by_name[f"model.layers.{slot}.mlp.experts"] = moe.experts
        layer = DeepseekV2DecoderLayer.__new__(DeepseekV2DecoderLayer)
        nn.Module.__init__(layer)
        layer.mlp = mlps[physical]
        target.model.layers.append(layer)

    target.set_moe_parameters()
    assert target.num_moe_layers == len(target.moe_layers) == 75
    load = torch.zeros(75, 3, dtype=torch.int64)
    target.set_eplb_state(load, torch.arange(3).expand(75, 3).unsqueeze(-1), torch.ones_like(load))
    compilation = SimpleNamespace(static_all_moe_layers=list(experts_by_name))
    expand_loop_moe_calls(compilation, 0, LoopConfig(layout.start, layout.first_loop_end, 128))
    assert len(compilation.static_all_moe_layers) == 103

    enabled = torch.tensor(True)
    for slot, name in enumerate(compilation.static_all_moe_layers, start=first_moe):
        expert = experts_by_name[name]
        assert expert is target.model.layers[slot].mlp.experts
        record_expert_tokens(torch.tensor([1, slot]), expert.eplb_state.expert_load_view, enabled, 1, 1)

    # Each effective slot contributes a distinct payload. Check every row, including
    # coda slot 82, which must not land in a spurious second-cycle physical layer.
    slots = torch.arange(first_moe, layout.physical_layers)
    expected = torch.zeros_like(load)
    expected[:, 1] = 1
    expected[:, 2] = slots
    loop_rows = (slots >= layout.start) & (slots < layout.first_loop_end)
    expected[loop_rows, 1] += 1
    expected[loop_rows, 2] += slots[loop_rows] + layout.loop_layers
    expected[slots >= layout.first_loop_end, 2] += layout.loop_layers
    torch.testing.assert_close(load, expected)
