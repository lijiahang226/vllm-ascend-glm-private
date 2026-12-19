# SPDX-License-Identifier: Apache-2.0
"""Check the PA128 compact TopK paths against a known cutoff on Ascend 950."""

import pytest
import torch


@pytest.mark.parametrize("span", [4, 6], ids=["mtp3", "mtp5"])
@pytest.mark.parametrize("batch", [1, 8])
def test_qli_decode_tie_order_and_replay(batch, span):
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available() or "950" not in torch.npu.get_device_name(0):
        pytest.skip("Requires Ascend 950")
    pytest.importorskip("catlass.tla")
    from vllm_ascend.ops.cutlass.quant_lightning_indexer_v2.kernels.pa128 import operator

    keys, page = 65536, 128
    pages, rows = keys // page, batch * span
    # All query rows see 1,024 strict winners and 3,072 tied keys.
    # The last nonzero key is visible even in the first draft position.
    q = torch.zeros(rows, 32, 128)
    q[:, 0, 0] = 1
    k = torch.zeros(keys, 128)
    k[::16, 0] = 2
    k[::64, 0] = 4
    strict = torch.arange(0, keys, 64)
    ties = torch.arange(0, keys, 16)
    ties = ties[ties % 64 != 0][: operator.TOPK - strict.numel()]
    grouped = torch.cat((strict, ties))
    expected = grouped
    if batch == 1:
        # With eight shards, each shard emits its winners then its share of ties.
        width = keys // 8
        expected = torch.cat([ids[ids // width == part] for part in range(8) for ids in (strict, ties)])

    def fp8(t):
        return t.to(torch.float8_e4m3fn).view(torch.uint8).npu()

    with torch.npu.stream(torch.npu.Stream()):
        lengths = torch.full((batch,), keys, dtype=torch.int32, device="npu")
        weights = torch.ones(rows, 32, device="npu")
        args = (
            fp8(q),
            fp8(k.view(pages, page, 1, 128)),
            weights,
            torch.full((rows, 32, 4), 127, dtype=torch.uint8, device="npu"),
            torch.full((pages, page, 1, 4), 127, dtype=torch.uint8, device="npu"),
            torch.arange(pages, dtype=torch.int32).repeat(batch, 1).npu(),
            lengths,
        )
        operator.run_graph_decode(*args, plan_cache={})
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        plans = {}
        with torch.npu.graph(graph, stream=torch.npu.current_stream()):
            out = operator.run_graph_decode(*args, plan_cache=plans)
        assert len(plans) == 1
        graph.replay()
        assert torch.equal(out.cpu().long(), expected.expand(rows, 1, -1))

        if batch > 1:
            # Compact down to the last request. Re-sharding must keep grouped ties.
            lengths[:-1].zero_()
            graph.replay()
            actual = out.cpu().long()
            assert (actual[:-span] == -1).all()
            assert torch.equal(actual[-span:], grouped.expand(span, 1, -1))

        # Tied scores overflow the single-core candidate buffer. The exact
        # fallback must keep the first 2,048 visible keys in their original order.
        lengths.fill_(keys)
        weights.zero_()
        graph.replay()
        assert torch.equal(out.cpu().long(), torch.arange(operator.TOPK).expand(rows, 1, -1))
