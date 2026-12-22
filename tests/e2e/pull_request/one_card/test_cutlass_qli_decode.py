# SPDX-License-Identifier: Apache-2.0
"""Check the PA128 compact TopK paths against a known cutoff on Ascend 950."""

import pytest
import torch


@pytest.mark.parametrize("span", [4, 6], ids=["mtp3", "mtp5"])
@pytest.mark.parametrize("batch", [1, 8])
@pytest.mark.parametrize("fp32_qk", [False, True])
def test_qli_decode_tie_order_and_replay(batch, span, fp32_qk):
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
    if batch == 1 and not fp32_qk:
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
        operator.run_graph_decode(*args, fp32_qk=fp32_qk, plan_cache={})
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        plans = {}
        with torch.npu.graph(graph, stream=torch.npu.current_stream()):
            out = operator.run_graph_decode(*args, fp32_qk=fp32_qk, plan_cache=plans)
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


@pytest.mark.parametrize("span", [1, 4, 6])
@pytest.mark.parametrize("planned", [True, False])
def test_qli_decode_preserves_fp32_boundary_and_short_order(span, planned):
    """Rounding 257 to BF16 before the subtraction loses the winning key."""
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available() or "950" not in torch.npu.get_device_name(0):
        pytest.skip("Requires Ascend 950")
    pytest.importorskip("catlass.tla")
    from vllm_ascend.ops.cutlass.quant_lightning_indexer_v2.kernels.pa128 import operator

    pages = 64
    q = torch.zeros(span, 32, 128)
    q[:, 0, :2] = torch.tensor([16.0, 1.0])
    q[:, 1, 2] = 1
    k = torch.zeros(pages * 128, 128)
    k[:2047, 0] = 32
    k[2047, 1] = 1.5
    k[2048, :3] = torch.tensor([16.0, 1.0, 256.0])
    weights = torch.zeros(span, 32)
    weights[:, 0] = 1
    weights[:, 1] = -255 / 256
    with torch.npu.stream(torch.npu.Stream()):
        # Interleave K and its scales as in a HiSparse cache.
        raw = torch.full((pages, 16896), 127, dtype=torch.uint8)
        raw[:, :16384] = k.to(torch.float8_e4m3fn).view(torch.uint8).view(pages, -1)
        raw = raw.npu()
        lengths = torch.tensor([2048 + span], dtype=torch.int32, device="npu")
        args = (
            q.to(torch.float8_e4m3fn).view(torch.uint8).npu(),
            raw[:, :16384].view(pages, 128, 1, 128),
            weights.npu(),
            torch.full((span, 32, 4), 127, dtype=torch.uint8, device="npu"),
            raw[:, 16384:].view(pages, 128, 1, 4),
            torch.arange(pages, dtype=torch.int32).view(1, pages).npu(),
            lengths,
        )

        def execute():
            return operator.run_graph_decode(*args, plan_cache={} if planned else None, fp32_qk=True)

        execute()
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=torch.npu.current_stream()):
            out = execute()
        for end in (2048 + span, 128, 0, 2048, 8192):
            lengths.fill_(end)
            graph.replay()
            actual = out.cpu().view(span, 2048)
            for row in range(span):
                visible = max(0, end - span + row + 1)
                expected = torch.arange(2048, dtype=torch.int32)
                if visible > 2048:
                    expected[-1] = 2048
                else:
                    expected[visible:] = -1
                assert torch.equal(actual[row], expected)
