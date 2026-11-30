# SPDX-License-Identifier: Apache-2.0

import pytest
import torch


@pytest.mark.parametrize(
    ("counts", "wide_cache", "topk"),
    [
        ((1,), False, 2048),
        ((15,), False, 2048),
        ((1, 9, 3, 2), False, 2048),
        ((15, 1, 4, 12, 7), False, 2048),
        ((2,) * 51, False, 2048),
        ((6,), True, 2048),
        ((1, 15, 2, 15), True, 2048),
        ((1, 6, 2), True, 128),
        ((1, 6, 2), True, 511),
    ],
)
def test_qsfa_query_lengths(counts, wide_cache, topk):
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available() or "950" not in torch.npu.get_device_name(0):
        pytest.skip("Requires Ascend 950")
    pytest.importorskip("tilelang.ascend.language")
    from vllm_ascend.ops.tilelang.qsfa import QSFA

    gen = torch.Generator().manual_seed(1139)
    rows, pages = sum(counts), 32
    q = torch.randn(rows, 64, 576, generator=gen).bfloat16()
    # On these heads, unshifted exp(logit) is respectively infinity and zero.
    # Finite FP32-reference outputs require the online-max repair.
    q[0, :2] = 0
    q[0, 0, 512] = 2048
    q[0, 1, 512] = -2048
    latent = torch.randn(pages, 128, 512, generator=gen).to(torch.float8_e4m3fn)
    rope = torch.randn(pages, 128, 64, generator=gen).bfloat16()
    rope[..., 0] = 1.0
    scales = torch.rand(pages, 128, 4, generator=gen) + 0.5
    packed = torch.cat([x.view(torch.uint8) for x in (latent, rope, scales)], dim=-1).unsqueeze(2)
    table = torch.randint(pages, (len(counts), 1024), generator=gen, dtype=torch.int32)
    lengths = torch.arange(len(counts), dtype=torch.int32) + 2100
    # Repeated end-of-sequence keys expose even a one-query error in the causal
    # boundary. Every request also has a distinct page mapping and final length.
    req = torch.arange(len(counts)).repeat_interleave(torch.tensor(counts))
    idx = torch.randint(2000, (rows, 2048), generator=gen, dtype=torch.int32)
    idx[:, :256] = lengths[req, None] - 1
    idx[:, 256:272] = -1
    idx[:, 272:288] = lengths[req, None]
    if wide_cache:
        # Only two pages are live. Pairing positions 0–63 with 128–191
        # forces a DMA gap above 2**32 even for a single six-token request.
        n_pages = (1 << 32) // (128 * 656) + 2
        cache = torch.empty((n_pages, 128, 1, 656), dtype=torch.uint8, device="npu")
        cache[0].copy_(packed[0])
        cache[-1].copy_(packed[1])
        table.remainder_(2)
        table[:, 0] = 0
        table[:, 1] = 1
        dev_table = (table * (n_pages - 1)).npu()
        idx[:, :64] = torch.arange(64)
        idx[:, 64:128] = 128 + torch.arange(64)
    else:
        cache, dev_table = packed.npu(), table.npu()
    idx = idx[:, :topk]
    if rows > 1:
        idx[-1].fill_(-1)
    dev_q, dev_idx = q.npu(), idx[:, None].npu()
    op = QSFA(dev_q, dev_idx, query_lengths=counts)
    result = op(dev_q, cache, dev_idx, dev_table, lengths.npu())
    assert result.shape == (rows, 64, 512)
    if rows > 1:
        assert torch.count_nonzero(result[-1]).item() == 0
    v = (latent.float().reshape(pages, 128, 4, 128) * scales.unsqueeze(-1)).reshape(-1, 512).bfloat16().float()
    k = torch.cat([v, rope.float().reshape(-1, 64)], dim=-1)
    first = 0
    for b, n in enumerate(counts):
        if b in {0, 1, len(counts) - 1}:
            for pos in {0, n - 1}:
                t = first + pos
                logical = idx[t].long()
                valid = logical[(logical >= 0) & (logical < lengths[b] - n + pos + 1)]
                if valid.numel() == 0:
                    continue
                physical = table[b, valid // 128].long() * 128 + valid % 128
                ref = ((q[t].float() @ k[physical].T) * 0.0625).softmax(-1) @ v[physical]
                error = result[t].cpu().float() - ref
                assert error.norm() / ref.norm() < 0.008
                if t == 0:
                    assert (error[:2].norm(dim=-1) / ref[:2].norm(dim=-1)).max() < 0.008
        first += n


@pytest.mark.parametrize(
    ("counts", "topk"),
    [
        ((1,), 1),
        ((6,), 128),
        ((2, 3), 129),
        ((1, 3, 2), 257),
        ((6,), 512),
        ((6,), 513),
        ((1, 2, 1), 2048),
        ((128, 128), 2048),
    ],
)
def test_qsfa_matches_ascend_c(counts, topk):
    torch_npu = pytest.importorskip("torch_npu")
    if not torch.npu.is_available() or "950" not in torch.npu.get_device_name(0):
        pytest.skip("Requires Ascend 950")
    pytest.importorskip("tilelang.ascend.language")
    from vllm_ascend.ops.tilelang.qsfa import QSFA

    rng = torch.Generator().manual_seed(146)
    rows, pages = sum(counts), 18
    q = torch.randn(rows, 64, 576, generator=rng).bfloat16().npu()
    latent = torch.randn(pages, 128, 512, generator=rng).to(torch.float8_e4m3fn)
    rope = torch.randn(pages, 128, 64, generator=rng).bfloat16()
    scales = torch.rand(pages, 128, 4, generator=rng) + 0.5
    cache = torch.cat([x.view(torch.uint8) for x in (latent, rope, scales)], dim=-1)
    cache = cache.unsqueeze(2).view(torch.float8_e4m3fn).npu()
    lengths = [pages * 128 - 1 - 23 * i for i in range(len(counts))]
    lens = torch.tensor(lengths, dtype=torch.int32).npu()
    query_ends = torch.tensor(counts, dtype=torch.int32).cumsum(0, dtype=torch.int32).npu()
    indices = torch.empty((rows, 1, topk), dtype=torch.int32, device=q.device)
    table = torch.empty((len(counts), pages), dtype=torch.int32, device=q.device)
    prefill = counts[0] > 15
    op = QSFA(q, indices, query_lengths=counts[0] if prefill else counts, prefill=prefill)
    for _ in range(2):
        # Change both inputs in place to exercise reuse of the padded buffers across layers.
        table.copy_(torch.stack([torch.randperm(pages, generator=rng) for _ in counts]).int())
        chosen = [
            torch.randperm(length - n + pos + 1, generator=rng)[:topk]
            for n, length in zip(counts, lengths)
            for pos in range(n)
        ]
        indices.copy_(torch.stack(chosen).int().unsqueeze(1))
        actual = op(q, cache, indices, table, lens)
        expected = torch_npu.npu_kv_quant_sparse_flash_attention(
            query=q,
            key=cache,
            value=cache,
            sparse_indices=indices,
            block_table=table,
            actual_seq_lengths_query=query_ends,
            actual_seq_lengths_kv=lens,
            layout_query="TND",
            layout_kv="PA_BSND",
            scale_value=0.0625,
            sparse_block_size=1,
            sparse_mode=3,
            attention_mode=2,
            quant_scale_repo_mode=1,
            tile_size=128,
            key_quant_mode=2,
            value_quant_mode=2,
            rope_head_dim=64,
        )
        if isinstance(expected, (tuple, list)):
            expected = expected[0]
        assert actual.shape == expected.shape and actual.dtype == expected.dtype == torch.bfloat16
        ref, out = expected.cpu().float(), actual.cpu().float()
        assert torch.isfinite(out).all() and torch.isfinite(ref).all()
        assert ((out - ref).norm(dim=-1) / ref.norm(dim=-1).clamp_min(1e-12)).max() < 0.008


@pytest.mark.parametrize("topk", [129, 2048])
def test_qsfa_rank_local_output_and_lse(topk):
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available() or "950" not in torch.npu.get_device_name(0):
        pytest.skip("Requires Ascend 950")
    pytest.importorskip("tilelang.ascend.language")
    from vllm_ascend.ops.tilelang.qsfa import QSFA

    counts = (3, 1)
    rows = sum(counts)
    rng = torch.Generator().manual_seed(375)
    latent = torch.randn(3, 128, 512, generator=rng).to(torch.float8_e4m3fn)
    scale = torch.rand(3, 128, 4, generator=rng) + 0.5
    value = (latent.float().reshape(3, 128, 4, 128) * scale[..., None]).reshape(-1, 512).bfloat16().float()
    rope = torch.zeros(3, 128, 64, dtype=torch.bfloat16)
    rope[..., 0] = 1
    rope[..., 1] = torch.arange(128) % 7
    cache = torch.cat([part.view(torch.uint8) for part in (latent, rope, scale)], dim=-1).unsqueeze(2).npu()
    q = torch.zeros(rows, 64, 576, dtype=torch.bfloat16)
    q[..., 512] = (torch.arange(64) - 32) * 64  # Include large positive and negative LSEs.
    q[..., 513] = 8
    dev_q = q.npu()
    lens = torch.tensor([17, 131], dtype=torch.int32)
    table = torch.tensor([[2, 1], [1, 0]], dtype=torch.int32)
    dev_lens, dev_table = lens.npu(), table.npu()
    ids = torch.full((rows, 1, topk), -1, dtype=torch.int32)
    dev_ids = ids.npu()
    op = QSFA(dev_q, dev_ids, stats=True, query_lengths=counts, causal=False)
    stream = torch.npu.Stream()

    # Ownership remapping leaves holes anywhere in the list. A rank's last
    # local KV remains visible for every query when global causal masking is done.
    for empty_row in (0, rows - 1):
        ids[:, 0, 0] = 1
        ids[:, 0, 1] = lens.repeat_interleave(torch.tensor(counts))  # one past the local end
        ids[:, 0, -2:] = (lens.repeat_interleave(torch.tensor(counts)) - 1)[:, None]
        ids[empty_row].fill_(-1)
        stream.wait_stream(torch.npu.current_stream())
        with torch.npu.stream(stream):
            dev_ids.copy_(ids)
            out, lse = op(dev_q, cache, dev_ids, dev_table, dev_lens)
        torch.npu.current_stream().wait_stream(stream)
        assert out.shape == (rows, 64, 512) and out.dtype == torch.bfloat16
        assert lse.shape == (rows, 64, 1) and lse.dtype == torch.float32 and lse.is_contiguous()
        out, lse = out.cpu().float(), lse.cpu()
        assert torch.isneginf(lse[empty_row]).all() and torch.count_nonzero(out[empty_row]) == 0
        for row, request in enumerate((0, 0, 0, 1)):
            if row == empty_row:
                continue
            idx = ids[row, 0].long()
            valid = idx[(idx >= 0) & (idx < lens[request])]
            physical = table[request, valid // 128].long() * 128 + valid % 128
            scores = q[row, :, 512:].float() @ rope.view(-1, 64)[physical].float().T * 0.0625
            torch.testing.assert_close(lse[row], scores.logsumexp(-1, keepdim=True), atol=0.007, rtol=0)
            reference = scores.softmax(-1) @ value[physical]
            rel_l2 = (out[row] - reference).norm(dim=-1) / reference.norm(dim=-1)
            assert rel_l2.max() < 0.008
