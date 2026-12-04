# SPDX-License-Identifier: Apache-2.0

"""Adversarial score distributions for exact speculative QLI selection."""

import pytest
import torch


@pytest.fixture(autouse=True)
def require_950():
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available() or "950" not in torch.npu.get_device_name(0):
        pytest.skip("Requires Ascend 950")
    pytest.importorskip("tilelang.ascend.language")


@pytest.mark.parametrize("length", [65536, 131073, 262145, 921601, 1048576, 4194304])
@pytest.mark.parametrize(
    "mode",
    ["random", "negative", "ties", "empty", "partial", "underflow", "overflow", "clustered", "negative_overflow"],
)
def test_exact_candidate_fallback(length, mode):
    from vllm_ascend.ops.tilelang.qli.topk import PIVOT_WORKSPACE_FLOATS
    from vllm_ascend.ops.tilelang.qli.topk_pivot import PivotSelection

    rng = torch.Generator().manual_seed(54)
    capacity = (length + 16383) // 16384 * 16384
    scores = torch.randn(3, capacity, generator=rng)
    scores[:, length:] = -float("inf")
    if mode == "negative":
        scores = -scores.abs()
    elif mode == "ties":
        scores.zero_()
    elif mode == "empty":
        scores.fill_(-float("inf"))
    elif mode == "partial":
        scores[:, 129:] = -float("inf")
    elif mode == "underflow":
        scores[:, :16384] += 10
    elif mode == "overflow":
        scores[:, 16384:32768] += 10
    elif mode == "clustered":
        scores[:, ::2] += 5
    elif mode == "negative_overflow":
        scores.fill_(-100)
        scores[:, 16384:32768] = -1
    scores[1, 2047:] = -float("inf")
    scores[2, 2048:] = -float("inf")
    device_scores = scores.npu()
    workspace = torch.empty((3, PIVOT_WORKSPACE_FLOATS), device="npu")
    output = torch.empty((3, 1, 2048), device="npu", dtype=torch.int32)
    select = PivotSelection(device_scores, workspace)
    # Reuse all buffers; sentinel indices must never become gather addresses.
    for _ in range(2):
        select(output, 0)
        actual = output.cpu()
        for row in range(3):
            count = min(2048, int(torch.isfinite(scores[row]).sum()))
            indices = actual[row, 0, :count].long()
            assert (actual[row, 0, count:] == -1).all()
            assert indices.unique().numel() == count
            assert (indices >= 0).all() and (indices < capacity).all()
            torch.testing.assert_close(scores[row, indices], scores[row].topk(count).values, rtol=0, atol=0)


@pytest.mark.parametrize("candidate_count", [2048, 2049, 2176, 2561, 3073, 3584, 4096, 4097])
def test_partition_candidate_sort_boundaries(candidate_count):
    """Exercise partial 128/512-element merges and the exact overflow fallback."""
    from vllm_ascend.ops.tilelang.qli.topk_partition import compile_partition_topk

    scores = torch.full((1, 16384), -2.0)
    # Keep all three sample pivots at -1, with a known number of candidates
    # spread across the partition rather than confined to the first sort block.
    scores[:, :512] = -1
    positions = torch.randperm(16384 - 512, generator=torch.Generator().manual_seed(54)) + 512
    scores[0, positions[: candidate_count - 512]] = -1
    candidates = torch.empty((1, 1, 4096), device="npu")
    kernel = compile_partition_topk()
    for source in (scores, -scores):
        kernel(source.npu(), candidates)
        pairs = candidates.cpu().reshape(-1)
        values, indices = pairs[::2], pairs.view(torch.int32)[1::2].long()
        assert indices.unique().numel() == 2048
        assert (indices >= 0).all() and (indices < 16384).all()
        torch.testing.assert_close(values, source[0].topk(2048).values, rtol=0, atol=0)
        torch.testing.assert_close(values, source[0, indices], rtol=0, atol=0)


@pytest.mark.parametrize(
    "visible",
    [
        0,
        1,
        128,
        129,
        512,
        513,
        2047,
        2048,
        4095,
        4096,
        4097,
        8191,
        8192,
        8193,
        12288,
        12289,
        14335,
        14336,
        16384,
        16385,
        16512,
        16513,
        16896,
        16897,
        18432,
        18433,
        24575,
        24576,
        24577,
        32768,
    ],
)
def test_direct_sort_boundaries(visible):
    from vllm_ascend.ops.tilelang.qli.topk_direct import compile_direct_select

    scores = torch.randn((1, 32768), generator=torch.Generator().manual_seed(54))
    scores[:, visible:] = -float("inf")
    workspace = torch.empty((1, 2, 4096), device="npu")
    starts = torch.tensor([0, 1], dtype=torch.int32, device="npu")
    lengths = torch.tensor([visible], dtype=torch.int32, device="npu")
    output = torch.empty((1, 1, 2048), dtype=torch.int32, device="npu")
    compile_direct_select()(scores.npu(), workspace, starts, lengths, output, 0)
    actual = output.cpu().reshape(-1)
    count = min(2048, visible)
    indices = actual[:count].long()
    assert (actual[count:] == -1).all()
    assert indices.unique().numel() == count
    assert (indices >= 0).all() and (indices < visible).all()
    torch.testing.assert_close(scores[0, indices], scores[0].topk(count).values, rtol=0, atol=0)


def test_direct_short_tail_graph_workspace_reuse():
    """Reuse each vector core's UB across rows and replay changing short tails."""
    from vllm_ascend.ops.tilelang.qli.topk_direct import compile_direct_select

    rows, capacity = 128, 32768
    boundaries = [0, 1, 128, 129, 512, 513, 2048, 2049, 8191, 8192, 16385, 18432, 18433, 24575, 24576, 32768]
    rng = torch.Generator().manual_seed(544)
    base = torch.randn((rows, capacity), generator=rng)
    scores = torch.full_like(base, -float("inf"), device="npu")
    workspace = torch.full((rows, 1, 4096), float("nan"), device="npu")
    starts = torch.arange(rows + 1, dtype=torch.int32, device="npu")
    lengths = torch.zeros(rows, dtype=torch.int32, device="npu")
    output = torch.empty((rows, 1, 2048), dtype=torch.int32, device="npu")
    kernel = compile_direct_select()
    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        for _ in range(3):
            kernel(scores, workspace, starts, lengths, output, 0)
    stream.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        kernel(scores, workspace, starts, lengths, output, 0)

    for replay in range(3):
        visible = torch.tensor([boundaries[(row + 5 * replay) % len(boundaries)] for row in range(rows)])
        reference = base.clone() if replay == 0 else -base.abs() if replay == 1 else torch.zeros_like(base)
        reference.masked_fill_(torch.arange(capacity)[None, :] >= visible[:, None], -float("inf"))
        scores.copy_(reference)
        lengths.copy_(visible.int())
        workspace.fill_(float("nan"))
        graph.replay()
        actual = output.cpu()[:, 0]
        for row in range(rows):
            count = min(2048, int(visible[row]))
            indices = actual[row, :count].long()
            assert (actual[row, count:] == -1).all()
            assert indices.unique().numel() == count
            assert (indices >= 0).all() and (indices < visible[row]).all()
            torch.testing.assert_close(reference[row, indices], reference[row].topk(count).values, rtol=0, atol=0)
