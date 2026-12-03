# SPDX-License-Identifier: Apache-2.0

import pytest
import torch


@pytest.fixture(autouse=True)
def require_950():
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available() or "950" not in torch.npu.get_device_name(0):
        pytest.skip("Requires Ascend 950")
    pytest.importorskip("tilelang.ascend.language")


@pytest.mark.parametrize("batch", [1, 4, 5, 6, 7, 8, 12, 13, 16, 17, 18, 50])
def test_qsfa_packed_pages(batch):
    from vllm_ascend.ops.tilelang.qsfa import QSFA

    rng = torch.Generator().manual_seed(541)
    q = torch.randn(batch * 6, 64, 576, generator=rng).bfloat16()
    latent = torch.randn(32, 128, 512, generator=rng).to(torch.float8_e4m3fn)
    rope = torch.randn(32, 128, 64, generator=rng).bfloat16()
    scales = torch.rand(32, 128, 4, generator=rng) + 0.5
    packed = torch.cat([x.view(torch.uint8) for x in (latent, rope, scales)], dim=-1)
    cache = packed.view(32, 128, 1, 656).view(torch.float8_e4m3fn).npu()
    table = torch.randint(32, (batch, 1024), generator=rng, dtype=torch.int32)
    idx = torch.stack([torch.randperm(131072 - 5 + (i % 6), generator=rng)[:2048] for i in range(batch * 6)]).int()
    query, indices = q.npu(), idx[:, None, :].npu()
    op = QSFA(query, indices)
    lengths = torch.full((batch,), 131072, dtype=torch.int32, device="npu")
    result = op(query, cache, indices, table.npu(), lengths)
    assert result.shape == (batch * 6, 64, 512) and result.dtype == torch.bfloat16
    values = (latent.float().view(32, 128, 4, 128) * scales.unsqueeze(-1)).reshape(-1, 512).bfloat16().float()
    keys = torch.cat([values, rope.reshape(-1, 64).float()], dim=-1)
    for row in {0, batch * 6 - 1}:
        positions = idx[row].long()
        physical = table[row // 6, positions // 128].long() * 128 + positions % 128
        expected = ((q[row].float() @ keys[physical].T) * 0.0625).softmax(-1) @ values[physical]
        assert (result[row].cpu().float() - expected).norm() / expected.norm() < 0.008


@pytest.mark.parametrize(("batch", "length"), [(1, 16384), (2, 16384), (1, 921600)])
def test_qli_causal_topk(batch, length):
    from vllm_ascend.ops.tilelang.qli import Indexer

    rng = torch.Generator().manual_seed(542)
    q = torch.randn(batch * 5, 32, 128, generator=rng).to(torch.float8_e4m3fn)
    k = torch.randn(64, 128, 1, 128, generator=rng).to(torch.float8_e4m3fn)
    qs = torch.rand(batch * 5, 32, generator=rng)
    w = torch.rand(batch * 5, 32, generator=rng)
    ks = torch.rand(64, 128, 1, generator=rng)
    table = torch.randint(64, (batch, length // 128), generator=rng, dtype=torch.int32)
    indexer = Indexer(length)
    result = indexer(
        *(x.npu() for x in (q, k, qs, w, ks, table)),
        query_start_loc=torch.arange(batch + 1, dtype=torch.int32, device="npu") * 5,
        seq_lens=torch.full((batch,), length, dtype=torch.int32, device="npu"),
    ).cpu()
    assert result.shape == (batch * 5, 1, 2048) and result.dtype == torch.int32
    for row, indices in enumerate(result[:, 0].long()):
        assert indices.unique().numel() == 2048
        assert indices.min() >= 0 and indices.max() < length - 4 + row % 5
        logits = q[row].float() @ k.float().view(-1, 128).T
        physical = (logits.relu() * (qs[row] * w[row])[:, None]).sum(0) * ks.flatten()
        scores = physical.view(-1, 128)[table[row // 5].long()].flatten()
        scores[length - 4 + row % 5 :] = -torch.inf
        torch.testing.assert_close(scores[indices], scores.topk(2048).values, rtol=3e-5, atol=3e-4)


def test_unsupported_shapes():
    from vllm_ascend.ops.tilelang.qli import Indexer
    from vllm_ascend.ops.tilelang.qsfa import QSFA

    with pytest.raises(ValueError, match="KV length"):
        Indexer(-1)
    with pytest.raises(ValueError, match="six queries"):
        QSFA(torch.empty(5, 64, 576), torch.empty(5, 1, 2048))
