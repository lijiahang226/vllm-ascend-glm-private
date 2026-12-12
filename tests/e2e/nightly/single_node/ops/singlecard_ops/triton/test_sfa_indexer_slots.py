# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.ops.triton.sfa_indexer_store import build_indexer_scatter_indices


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("capacity", [4, 360, 1025])
@torch.inference_mode()
def test_indexer_slot_graph_replay(dtype, capacity):
    # The slot mapping is already in write order. Mix block boundaries,
    # padding and values that would lose precision in a float conversion.
    slots = torch.zeros(capacity, dtype=dtype, device="npu")
    out = torch.empty((capacity, 2), dtype=dtype, device="npu")
    launchers = {}
    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        build_indexer_scatter_indices(slots, 128, out, launchers=launchers)
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            indices = build_indexer_scatter_indices(slots, 128, out, launchers=launchers)
        assert indices.data_ptr() == out.data_ptr()
        for live in (capacity, 1, 0, capacity):
            data = torch.arange(capacity, dtype=dtype) + 127
            data[2] = torch.iinfo(dtype).max
            data[3::4] = -1
            data[live:] = -1
            slots.copy_(data)
            out.fill_(42)
            graph.replay()
            expected = torch.stack((data // 128, data % 128), dim=1)
            torch.testing.assert_close(out.cpu(), expected, atol=0, rtol=0)


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("page_size", [64, 128, 256])
@torch.inference_mode()
def test_indexer_slot_draft_prefix(dtype, page_size):
    # MTP3 / MTP5 batch sizes, subsequent one-row drafts and a shrinking
    # replicated PCP prefix all refresh the same captured allocation.
    out = torch.empty((360, 2), dtype=dtype, device="npu")
    launchers = {}
    for step, count in enumerate((360, 240, 72, 48, 12, 6, 4, 1, 0, 360)):
        data = torch.arange(count, dtype=dtype) + page_size - 1
        data[2::3] = -1
        if count > 4:
            data[3] = torch.iinfo(dtype).max
            data[4] = torch.iinfo(dtype).min
        # Alternate aligned and offset views with the same cached launcher.
        slots = torch.empty(count + 1, dtype=dtype, device="npu")[step % 2 :][:count]
        slots.copy_(data)
        result = build_indexer_scatter_indices(slots, page_size, out, launchers=launchers)
        assert result.shape == (count, 2)
        padded = torch.full((360,), -1, dtype=dtype)
        padded[:count] = data
        expected = torch.stack((padded // page_size, padded % page_size), dim=1)
        torch.testing.assert_close(out.cpu(), expected, atol=0, rtol=0)
