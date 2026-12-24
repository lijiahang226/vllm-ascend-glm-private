# SPDX-License-Identifier: Apache-2.0

import pytest
import torch


@pytest.mark.parametrize("offsets", [(0, 4, 12), (0, 12, 140)])
def test_qli_prefill_live_metadata(offsets):
    """Cover fewer tiles than cores and a partial second pass with live PCP lengths."""
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available() or "950" not in torch.npu.get_device_name(0):
        pytest.skip("Requires Ascend 950")
    pytest.importorskip("catlass.tla")
    pytest.importorskip("flashinfer.attention")
    from vllm_ascend.attention import glm54_public_qli as qli

    rows = offsets[-1]
    pages = 18
    generator = torch.Generator().manual_seed(29)
    q = torch.randint(-2, 3, (rows, 32, 128), generator=generator).float()
    k = torch.randint(-2, 3, (pages, 128, 1, 128), generator=generator).float()
    weights = torch.zeros(rows, 32)
    weights[:, 0] = 1
    starts = torch.tensor(offsets, device="npu", dtype=torch.int32)
    lengths = torch.empty(2, device="npu", dtype=torch.int32)
    table = torch.empty(2, pages, device="npu", dtype=torch.int32)

    def fp8(tensor):
        return tensor.to(torch.float8_e4m3fn).npu()

    def unit_scale(tensor):
        return torch.full((*tensor.shape[:-1], 2, 2), 127, dtype=torch.uint8, device="npu").view(torch.float8_e8m0fnu)

    args = (fp8(q), fp8(k), weights.npu(), unit_scale(q), unit_scale(k), starts, lengths, table)
    table.zero_()
    lengths.fill_(200)
    qli.run(*args)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        output = qli.run(*args)
    for ends in [(127, 2173), (259, 2065)]:
        mapping = torch.stack([torch.randperm(pages, generator=generator) for _ in ends])
        table.copy_(mapping.int())
        lengths.copy_(torch.tensor(ends, dtype=torch.int32))
        graph.replay()
        indices = output.cpu().squeeze(1)
        for batch, (lo, hi, end) in enumerate(zip(offsets, offsets[1:], ends)):
            keys = k[mapping[batch]].reshape(-1, 128)
            scores = (q[lo:hi, 0] @ keys.T).relu().bfloat16()
            for row in range(lo, hi):
                visible = end - (hi - 1 - row)
                take = min(2048, visible)
                ids = indices[row, :take].long()
                assert ((ids >= 0) & (ids < visible)).all() and ids.unique().numel() == take
                assert (indices[row, take:] == -1).all()
                expected = scores[row - lo, :visible]
                assert torch.equal(expected[ids].sort(descending=True).values, expected.topk(take).values)
