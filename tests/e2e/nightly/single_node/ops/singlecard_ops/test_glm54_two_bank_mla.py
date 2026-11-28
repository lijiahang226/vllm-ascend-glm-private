# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.models.glm54.loop import two_bank_mla
from vllm_ascend.ops.tilelang.two_bank_mla import two_bank_mla_tilelang

pytestmark = pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="Requires Ascend 950")


@pytest.mark.parametrize("tokens", [1, 6])
def test_pcp_full_heads_match_reference_and_replay_graph(tokens):
    torch.manual_seed(123)
    q = torch.randn(tokens, 64, 512, device="npu", dtype=torch.bfloat16) * 0.2
    rope = torch.randn(tokens, 64, 64, device="npu", dtype=torch.bfloat16) * 0.2
    first = tuple(torch.randn(24, 128, 1, dim, device="npu", dtype=torch.bfloat16) * 0.2 for dim in (512, 64))
    local = tuple(torch.randn_like(component) for component in first)
    indices = torch.arange(2048, device="npu", dtype=torch.int32).expand(tokens, -1).contiguous()
    indices[:, 0] = -1
    table = torch.arange(24, device="npu", dtype=torch.int32).view(1, -1)
    local_table = table.flip(-1).contiguous()
    starts = torch.tensor([0, tokens], device="npu", dtype=torch.int32)
    lengths = torch.tensor([2060], device="npu", dtype=torch.int32)
    args = (q, rope, first, local, indices, table, starts, lengths, 128, 0.0625)
    expected = two_bank_mla(*args, local_block_table=local_table)
    actual = two_bank_mla_tilelang(*args, local_block_table=local_table)
    torch.npu.synchronize()
    torch.testing.assert_close(actual.float(), expected.float(), rtol=0.03, atol=0.003)

    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, capture_error_mode="thread_local", auto_dispatch_capture=True):
        captured = two_bank_mla_tilelang(*args, local_block_table=local_table)
    # Replaying with changed query and KV checks that captured head slices
    # continue reading live buffers instead of their warmup values.
    q.mul_(-1)
    local[0].add_(0.1)
    expected = two_bank_mla(*args, local_block_table=local_table)
    graph.replay()
    torch.npu.synchronize()
    torch.testing.assert_close(captured.float(), expected.float(), rtol=0.03, atol=0.003)
