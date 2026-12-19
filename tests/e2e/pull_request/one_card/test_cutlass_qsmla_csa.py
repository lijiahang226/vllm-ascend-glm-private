# SPDX-License-Identifier: Apache-2.0

import math
from types import SimpleNamespace

import pytest
import torch


def _packed_values(values):
    packed = torch.zeros((len(values), 128, 1, 656), dtype=torch.uint8)
    for page, value in enumerate(values):
        packed[page, ..., :512] = torch.tensor(value, dtype=torch.float32).to(torch.float8_e4m3fn).view(torch.uint8)
    packed[..., 640:] = torch.ones(4, dtype=torch.float32).view(torch.uint8)
    return packed.npu()


@pytest.mark.parametrize("use_compile", [False, True])
@pytest.mark.parametrize("cmp_width", [1, 16])
def test_cutlass_csa_model_graph_replays_independent_kv_lengths(use_compile, cmp_width):
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available() or "950" not in torch.npu.get_device_name(0):
        pytest.skip("Requires Ascend 950")
    pytest.importorskip("catlass.tla")
    if use_compile:
        pytest.importorskip("npugraph_ex")
    from vllm_ascend.ops.cutlass.qsmla_csa_model_graph import attention

    q = torch.zeros((2, 64, 576), dtype=torch.bfloat16, device="npu")
    ori, cmp = _packed_values((2, 4)), _packed_values((6, 8))
    ori_table = torch.tensor([[0], [1]], dtype=torch.int32, device="npu")
    cmp_table = ori_table.expand(2, cmp_width).contiguous().clone()
    indices = torch.full((2, 2048), -1, dtype=torch.int32, device="npu")
    indices[:, 0] = 0
    ol = torch.ones(2, dtype=torch.int32, device="npu")
    cl = torch.tensor([1, 0], dtype=torch.int32, device="npu")
    inputs = (q, ori, cmp, ori_table, cmp_table, indices, ol, cl, True)
    # Keep capture state usable by later NPUGraph tests outside inference mode.
    with torch.no_grad():
        attention(*inputs)
        torch.npu.synchronize()
        if use_compile:
            replay = torch.compile(
                attention, backend="npugraph_ex", fullgraph=True, dynamic=False, options={"clone_input": False}
            )
        else:
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph):
                captured = attention(*inputs)

            def replay(*args):
                graph.replay()
                return captured

        output, lse = replay(*inputs)
        torch.testing.assert_close(output, torch.full_like(output, 4), rtol=0, atol=0)
        expected_lse = torch.zeros_like(lse)
        expected_lse[:, 0] = math.log(2)
        torch.testing.assert_close(lse, expected_lse, rtol=0, atol=1e-6)

        ol[0] = 0
        cl[1] = 1
        cmp_table.copy_(cmp_table.flip(0))
        ori_table[1] = -1
        output, lse = replay(*inputs)
        expected = torch.empty_like(output)
        expected[0].fill_(8)
        expected[1].fill_(6)
        torch.testing.assert_close(output, expected, rtol=0, atol=0)
        torch.testing.assert_close(lse, torch.zeros_like(lse), rtol=0, atol=1e-6)

        cl.zero_()
        output, lse = replay(*inputs)
        torch.testing.assert_close(output, torch.zeros_like(output), rtol=0, atol=0)
        torch.testing.assert_close(lse, torch.zeros_like(lse), rtol=0, atol=0)


def _decode_bank(pages, rng):
    latent = torch.randn(pages * 128, 512, generator=rng).to(torch.float8_e4m3fn)
    rope = torch.randn(pages * 128, 64, generator=rng).bfloat16()
    scales = 0.25 + torch.rand(pages * 128, 4, generator=rng)
    records = torch.cat([x.view(torch.uint8) for x in (latent, rope, scales)], dim=-1)
    values = (latent.float() * scales.repeat_interleave(128, dim=1)).bfloat16()
    keys = torch.cat((values, rope), dim=1).float()
    return records.view(torch.float8_e4m3fn).view(pages, 128, 656).npu(), keys


def _check_decode(actual, query, window, history, table, slots, length):
    count = len(query)
    for row in range(count):
        pos = length - count + row
        logical = torch.arange(pos - 127, pos + 1)
        pages = table[logical.clamp_min(0) // 128]
        physical = (pages * 128 + logical % 128).masked_fill(logical < 0, -1)
        sparse = slots[row]
        keys = torch.cat((window[physical[physical >= 0]], history[sparse[sparse >= 0].long()]))
        if not keys.numel():
            assert actual[row].count_nonzero() == 0
            continue
        weights = ((query[row].float() @ keys.T) * 0.0625).softmax(-1)
        expected = weights @ keys[:, :512]
        relative = (actual[row] - expected).norm(dim=-1) / expected.norm(dim=-1).clamp_min(1e-7)
        assert relative.max() < 0.01


@torch.no_grad()
def test_cutlass_csa_prebuilt_decode_eight_heads():
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available() or "950" not in torch.npu.get_device_name(0):
        pytest.skip("Requires Ascend 950")
    pytest.importorskip("catlass.tla")
    from vllm_ascend.models.glm54.qsmla_csa import _launch_prebuilt

    rng = torch.Generator().manual_seed(234)
    window, window_keys = _decode_bank(1, rng)
    history, history_keys = _decode_bank(16, rng)
    query = torch.randn(3, 8, 576, generator=rng).bfloat16()
    slots = torch.randperm(2048, generator=rng, dtype=torch.int32).repeat(3, 1)
    slots[0].fill_(-1)
    slots[1, 129:] = -1
    rows = torch.arange(128, dtype=torch.int32) + torch.arange(-2, 1, dtype=torch.int32)[:, None]
    desc = torch.cat((rows.clamp_min(-1), slots), dim=1)
    result = _launch_prebuilt(query.npu(), window, history, desc.npu(), 0.0625)
    _check_decode(result.cpu().float(), query, window_keys, history_keys, torch.tensor([0]), slots, 128)


@pytest.mark.parametrize(
    "mtp, width, batch", [(3, 128, 1), (5, 384, 1), (3, 2048, 1), (5, 2048, 1), (3, 2048, 8), (5, 2048, 10)]
)
@torch.no_grad()
def test_cutlass_csa_physical_decode_replays_both_banks(monkeypatch, mtp, width, batch):
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available() or "950" not in torch.npu.get_device_name(0):
        pytest.skip("Requires Ascend 950")
    pytest.importorskip("catlass.tla")
    from vllm_ascend.models.glm54 import qsmla_csa as csa

    rng = torch.Generator().manual_seed(3712)
    window, window_keys = _decode_bank(3, rng)
    history, history_keys = _decode_bank(17, rng)
    span = mtp + 1
    rows = batch * span
    requests = torch.arange(batch, dtype=torch.int32)
    pages = (torch.arange(8192, dtype=torch.int32)[None] + requests[:, None]) % 3
    table = pages.npu()
    metadata = SimpleNamespace(
        query_start_loc=(torch.arange(batch + 1, dtype=torch.int32) * span).npu(),
        seq_lens=torch.full((batch,), 130, dtype=torch.int32, device="npu"),
        req_id_per_token=requests.repeat_interleave(span).npu(),
        uses_pcp_sharded_layout=False,
    )
    impl = SimpleNamespace(
        sfa_qsfa_tile_size=128,
        scale=0.0625,
        hisparse_cache=SimpleNamespace(runtime=SimpleNamespace(cache_ops=SimpleNamespace(attention_capacity=2176))),
    )
    query = torch.randn(rows, 64, 576, generator=rng).bfloat16()
    query[0, :2].mul_(32)
    q, rope = [x.contiguous().npu() for x in query.split((512, 64), dim=-1)]
    slots = torch.full((rows, width), -1, dtype=torch.int32, device="npu")
    monkeypatch.setattr(csa, "_launch_prebuilt", lambda *args: pytest.fail("unexpected CSA fallback"))

    def run():
        impl._loop_decode_kv = history, slots
        out = csa.try_decode(impl, q, rope, metadata, window, table, 128, {})
        assert impl._loop_decode_kv is None
        return out

    run()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        output = run()
    assert output.shape == q.shape and output.dtype == q.dtype

    # Change KV length, the accepted suffix and the page table on the same graph.
    for length, suffix in ((131072, span), (span, span), (130, span), (2049, 3), (32, 0), (1048576, span)):
        # Interleave short and long requests across Cube waves.
        lengths = torch.full((batch,), length, dtype=torch.int32)
        lengths[1::2] = 65
        count = batch * suffix
        ids = torch.randint(0, 2176, (rows, width), generator=rng, dtype=torch.int32)
        used = lengths[:, None] - suffix + torch.arange(1, suffix + 1)
        ids[:count].masked_fill_(torch.arange(width) >= used.reshape(-1, 1), -1)
        if length == 130:
            # The last live ID is in a different half-tile on each of the first
            # two rows. Slot zero is a valid physical address. Preserve duplicates.
            ids.fill_(-1)
            ids[0, -128] = 0
            ids[1, -64] = 2175
            ids[2, :4] = torch.tensor([2175, 128, 128, -1])
        if count:
            ids[count - 1].fill_(-1)
        ids[count:] = 2**30
        data = query.clone()
        data[count:] = float("nan")
        q.copy_(data[..., :512].contiguous())
        rope.copy_(data[..., 512:].contiguous())
        slots.copy_(ids)
        physical = torch.full_like(pages, -1) if suffix == 3 else (pages + length) % 3
        table.copy_(physical)
        metadata.query_start_loc.copy_(torch.arange(batch + 1, dtype=torch.int32) * suffix)
        metadata.req_id_per_token[:count].copy_(requests.repeat_interleave(suffix))
        metadata.seq_lens.copy_(lengths)
        graph.replay()
        actual = output.cpu().float()
        assert torch.isfinite(actual).all()
        assert actual[count:].count_nonzero() == 0
        for request, kv_length in enumerate(lengths.tolist()):
            selection = slice(request * suffix, (request + 1) * suffix)
            _check_decode(
                actual[selection],
                data[selection],
                window_keys,
                history_keys,
                physical[request],
                ids[selection],
                kv_length,
            )
