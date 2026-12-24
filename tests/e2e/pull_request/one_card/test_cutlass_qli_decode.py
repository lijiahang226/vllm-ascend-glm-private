# SPDX-License-Identifier: Apache-2.0
"""Check the PA128 compact TopK paths against a known cutoff on Ascend 950."""

import pytest
import torch


@pytest.mark.parametrize("span", [4, 6], ids=["mtp3", "mtp5"])
@pytest.mark.parametrize("batch", [1, 8])
@pytest.mark.parametrize("keys", [4096, 65536, 131072, 524288])
def test_qli_decode_selection_and_replay(batch, span, keys):
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available() or "950" not in torch.npu.get_device_name(0):
        pytest.skip("Requires Ascend 950")
    pytest.importorskip("catlass.tla")
    pytest.importorskip("flashinfer.attention")
    from vllm_ascend.attention import glm54_public_qli as qli

    page = 128
    pages, rows = keys // page, batch * span
    q = torch.zeros(rows, 32, 128)
    q[:, 0, 0] = 1
    k = torch.zeros(keys, 128)
    # Unique winning set. The public API returns the selected IDs in unspecified order.
    winners = torch.arange(qli.TOPK) * (keys // qli.TOPK - 1)
    k[winners, 0] = 4

    def fp8(t):
        return t.to(torch.float8_e4m3fn).npu()

    with torch.npu.stream(torch.npu.Stream()):
        lengths = torch.full((batch,), keys, dtype=torch.int32, device="npu")
        weights = torch.ones(rows, 32, device="npu")
        args = (
            fp8(q),
            fp8(k.view(pages, page, 1, 128)),
            weights,
            torch.full((rows, 32, 2, 2), 127, device="npu", dtype=torch.uint8).view(torch.float8_e8m0fnu),
            torch.full((pages, page, 1, 2, 2), 127, device="npu", dtype=torch.uint8).view(torch.float8_e8m0fnu),
            torch.arange(0, rows + 1, span, dtype=torch.int32, device="npu"),
            lengths,
            torch.arange(pages, dtype=torch.int32).repeat(batch, 1).npu(),
        )
        qli.run(*args)
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=torch.npu.current_stream()):
            out = qli.run(*args)
        graph.replay()
        assert torch.equal(out.cpu().long().sort().values, winners.expand(rows, 1, -1))
        lengths.fill_(span)
        graph.replay()
        for i, row in enumerate(out.cpu().view(rows, -1)):
            count = i % span + 1
            assert torch.equal(row[:count].sort().values, torch.arange(count))
            assert (row[count:] == -1).all()
