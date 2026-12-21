# SPDX-License-Identifier: Apache-2.0
"""CPU checks for the PA128 prefill grid on different NPU configurations."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.ops.cutlass.quant_lightning_indexer_v2.kernels.launch import prefill_block_limit
from vllm_ascend.ops.cutlass.quant_lightning_indexer_v2.kernels.pa128 import use_split_m_prefill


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


@pytest.mark.parametrize(
    "offsets,bound,expected",
    [
        ((0, 640, 1280), 81920, True),
        ((0, 112), 81920, False),
        ((0, 120), 81920, True),
        ((0, 224), 8192, True),
        ((0, 224), 8191, False),
        ((0, 256), 16385, False),
        ((0, 128, 256), 131072, True),
        ((0, 132, 256), 81920, False),
        ((0, 248), 81920, True),
        ((0, 256), 16384, False),
        ((0, 256), 131073, True),
        ((0, 1280), 524288, True),
        ((0, 1280), 524289, False),
    ],
)
def test_split_m_dispatch(offsets, bound, expected):
    assert use_split_m_prefill(offsets, bound, 28) is expected
