# SPDX-License-Identifier: Apache-2.0

import pytest
import torch


@pytest.mark.parametrize(
    ("length", "lengths", "capacity"),
    [(16384, (1, 15, 1, 3), 15), (921600, (15, 1), 15), (16384, (1, 4, 8, 2, 15, 3, 9, 5, 14, 11), 320)],
)
def test_tilelang_qli_variable_queries(length, lengths, capacity, monkeypatch):
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available() or "950" not in torch.npu.get_device_name(0):
        pytest.skip("Requires Ascend 950")
    pytest.importorskip("tilelang.ascend.language")
    from vllm_ascend.ops.tilelang.qli import qli_tile

    # Exercise the chunk boundary without allocating the maximum-sized output.
    monkeypatch.setattr(qli_tile, "_MAX_SCORE_ROWS", capacity)
    rng = torch.Generator().manual_seed(165)
    rows = sum(lengths)
    q = torch.randn(rows, 32, 128, generator=rng).to(torch.float8_e4m3fn)
    k = torch.randn(19, 128, 1, 128, generator=rng).to(torch.float8_e4m3fn)
    qs = torch.rand(rows, 32, generator=rng)
    w = torch.rand(rows, 32, generator=rng)
    ks = torch.rand(19, 128, 1, generator=rng)
    table = torch.randint(19, (len(lengths), length // 128), generator=rng, dtype=torch.int32)
    operator = qli_tile.Indexer(10000, length)
    inputs = [x.npu() for x in (q, k, qs, w, ks, table)]
    result = operator(*inputs, query_lengths=lengths).cpu()
    assert result.shape == (rows, 1, 2048) and result.dtype == torch.int32
    assert operator.scores.shape == (capacity, length)
    if capacity == 320:
        assert operator._binned is not None
    start = 0
    for request, count in enumerate(lengths):
        for t in range(count):
            row = start + t
            selected = result[row, 0].long()
            limit = length - count + t + 1
            assert selected.unique().numel() == 2048
            assert selected.min() >= 0 and selected.max() < limit
            dots = q[row].float() @ k.float().reshape(-1, 128).T
            values = (dots.relu() * (w[row] * qs[row])[:, None]).sum(0) * ks.flatten()
            reference = values.view(-1, 128)[table[request].long()].flatten()[:limit]
            torch.testing.assert_close(reference[selected], reference.topk(2048).values, atol=3e-4, rtol=3e-5)
        start += count

    # A uniform group spanning more than one chunk writes to disjoint output rows.
    if length == 16384 and capacity == 15:
        same = (1,) * 16
        repeated = [inputs[0][:16], inputs[1], inputs[2][:16], inputs[3][:16], inputs[4], inputs[5][:1].repeat(16, 1)]
        whole = operator(*repeated, query_lengths=same).clone()
        for row in range(16):
            dots = q[row].float() @ k.float().reshape(-1, 128).T
            physical = (dots.relu() * (w[row] * qs[row])[:, None]).sum(0) * ks.flatten()
            reference = physical.view(-1, 128)[table[0].long()].flatten()
            indices = whole[row, 0].cpu().long()
            assert indices.unique().numel() == 2048
            torch.testing.assert_close(reference[indices], reference.topk(2048).values, atol=3e-4, rtol=3e-5)
