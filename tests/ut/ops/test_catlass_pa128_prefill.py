# SPDX-License-Identifier: Apache-2.0
"""CPU checks for the PA128 prefill grid on different NPU configurations."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.ops.cutlass.quant_lightning_indexer_v2.kernels.launch import prefill_block_limit


@pytest.fixture
def properties(monkeypatch):
    get_properties = Mock()
    monkeypatch.setattr(torch, "npu", SimpleNamespace(get_device_properties=get_properties), raising=False)
    prefill_block_limit.cache_clear()
    yield get_properties
    prefill_block_limit.cache_clear()


def test_prefill_block_limit_cached_per_device(properties):
    properties.side_effect = [SimpleNamespace(cube_core_num=n) for n in (28, 24, 36)]
    for _ in range(2):
        assert [prefill_block_limit(torch.device("cpu", i)) for i in range(3)] == [28, 24, 32]
    assert properties.call_count == 3


@pytest.mark.parametrize("props", [SimpleNamespace(), SimpleNamespace(cube_core_num=0), RuntimeError()])
def test_prefill_block_limit_without_core_count(properties, props):
    properties.side_effect = [props]
    assert prefill_block_limit(torch.device("cpu", 0)) == 32
