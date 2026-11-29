# SPDX-License-Identifier: Apache-2.0

import pytest
import torch


def _require_950():
    torch_npu = pytest.importorskip("torch_npu")
    if not torch.npu.is_available() or "950" not in torch.npu.get_device_name(0):
        pytest.skip("Requires Ascend 950")
    pytest.importorskip("tilelang.ascend.language")
    return torch_npu


@pytest.mark.parametrize(
    ("length", "lengths", "capacity", "weight_dtype"),
    [
        (16384, (1, 15, 1, 3), 15, torch.float32),
        (921600, (15, 1), 15, torch.bfloat16),
        (16384, (1, 4, 8, 2, 15, 3, 9, 5, 14, 11), 320, torch.bfloat16),
    ],
)
def test_tilelang_qli_variable_queries(length, lengths, capacity, weight_dtype, monkeypatch):
    _require_950()
    from vllm_ascend.ops.tilelang.qli import qli_tile

    # Exercise the chunk boundary without allocating the maximum-sized output.
    monkeypatch.setattr(qli_tile, "_MAX_SCORE_ROWS", capacity)
    rng = torch.Generator().manual_seed(165)
    rows = sum(lengths)
    q = torch.randn(rows, 32, 128, generator=rng).to(torch.float8_e4m3fn)
    k = torch.randn(19, 128, 1, 128, generator=rng).to(torch.float8_e4m3fn)
    qs = torch.rand(rows, 32, generator=rng)
    w = torch.randn(rows, 32, generator=rng).to(weight_dtype)
    ks = torch.rand(19, 128, 1, generator=rng)
    table = torch.randint(19, (len(lengths), length // 128), generator=rng, dtype=torch.int32)
    operator = qli_tile.Indexer(10000, length)
    inputs = [x.npu() for x in (q, k, qs, w, ks, table)]
    check_reuse = length == 16384 and capacity == 15
    if check_reuse:
        operator(*inputs[:-1], inputs[-1].flip((1,)), query_lengths=lengths)
        mixed_chunks = operator._chunks
    result = operator(*inputs, query_lengths=lengths).cpu()
    if check_reuse:
        assert mixed_chunks is not None and operator._chunks is mixed_chunks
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
            values = (dots.relu() * (w[row].float() * qs[row])[:, None]).sum(0) * ks.flatten()
            reference = values.view(-1, 128)[table[request].long()].flatten()[:limit]
            torch.testing.assert_close(reference[selected], reference.topk(2048).values, atol=3e-4, rtol=3e-5)
        start += count

    # A uniform group spanning more than one chunk writes to disjoint output rows.
    if check_reuse:
        same = (1,) * 16
        repeated = [inputs[0][:16], inputs[1], inputs[2][:16], inputs[3][:16], inputs[4], inputs[5][:1].repeat(16, 1)]
        whole = operator(*repeated, query_lengths=same).clone()
        assert operator._chunks is not mixed_chunks
        for row in range(16):
            dots = q[row].float() @ k.float().reshape(-1, 128).T
            physical = (dots.relu() * (w[row].float() * qs[row])[:, None]).sum(0) * ks.flatten()
            reference = physical.view(-1, 128)[table[0].long()].flatten()
            indices = whole[row, 0].cpu().long()
            assert indices.unique().numel() == 2048
            torch.testing.assert_close(reference[indices], reference.topk(2048).values, atol=3e-4, rtol=3e-5)


@pytest.mark.parametrize("native_version", ["v1", "v2"])
@pytest.mark.parametrize("counts", [(5, 5), tuple(range(1, 16)) * 4], ids=["uniform", "chunked-ragged"])
def test_tilelang_qli_matches_ascend_c_with_bf16_weights(native_version, counts):
    torch_npu = _require_950()
    ops = pytest.importorskip("cann_ops_transformer.ops") if native_version == "v2" else None
    from vllm_ascend.ops.tilelang.qli import Indexer

    length, topk = 16384, 2048
    pages = length // 128
    batch, rows = len(counts), sum(counts)
    q = torch.zeros(rows, 32, 128)
    q[:, :2, 0] = 1
    k = torch.zeros(pages, 128, 1, 128)
    k[..., 0] = 1
    qs = torch.ones(rows, 32)
    w = torch.zeros(rows, 32, dtype=torch.bfloat16)
    w[:, 0] = 1.5
    w[:, 1] = -0.5
    w[1::2, 1] = -2.5
    ks = torch.full((length,), 3.0)
    ks[:topk] = 2
    ks[-topk:] = 4
    forward = torch.arange(pages, dtype=torch.int32)
    reversed_pages = forward.flip(0)
    table = torch.stack([reversed_pages if b % 2 else forward for b in range(batch)])
    device_table = table.npu()
    q, k = (x.to(torch.float8_e4m3fn).npu() for x in (q, k))
    qs, w, device_ks = (x.npu() for x in (qs, w, ks.view(pages, 128, 1)))

    tile = Indexer(batch, length)(q, k, qs, w, device_ks, device_table, query_lengths=counts).cpu()
    offsets = torch.tensor([0, *counts], dtype=torch.int32).cumsum(0, dtype=torch.int32).to(q.device)
    lengths = torch.full((batch,), length, dtype=torch.int32, device=q.device)
    native = _raw_qli_reference(torch_npu, ops, q, k, w, qs, device_ks, offsets, lengths, device_table, topk)
    native = native.cpu()
    assert tile.shape == native.shape == (rows, 1, topk)
    row = 0
    for request, tokens in enumerate(counts):
        ordered = ks.view(pages, 128)[table[request].long()].flatten()
        for position in range(tokens):
            limit = length - tokens + position + 1
            scores = ordered[:limit]
            scores = -scores if row % 2 else scores
            expected = scores.topk(topk).values
            for indices in (tile[row, 0].long(), native[row, 0].long()):
                assert indices.unique().numel() == topk
                assert indices.min() >= 0 and indices.max() < limit
                # The two implementations may choose different logical tokens inside a score tie.
                assert torch.equal(scores[indices].sort(descending=True).values, expected)
            row += 1


def _raw_qli_reference(torch_npu, ops, q, k, w, qs, device_ks, offsets, lengths, device_table, topk):
    if ops is None:
        native = torch_npu.npu_quant_lightning_indexer(
            q,
            k,
            w,
            qs,
            device_ks,
            0,
            0,
            actual_seq_lengths_query=offsets[1:],
            actual_seq_lengths_key=lengths,
            block_table=device_table,
            layout_query="TND",
            layout_key="PA_BSND",
            sparse_count=topk,
            sparse_mode=3,
        )
    else:
        metadata = ops.quant_lightning_indexer_metadata(
            num_heads_q=32,
            num_heads_k=1,
            head_dim=128,
            topk=topk,
            quant_mode=1,
            cu_seqlens_q=offsets,
            seqused_k=lengths,
            batch_size=lengths.numel(),
            max_seqlen_q=-1,
            max_seqlen_k=-1,
            layout_q="TND",
            layout_k="PA_BBND",
            mask_mode=3,
            cmp_ratio=1,
        )
        native = ops.quant_lightning_indexer(
            query=q,
            key=k,
            weights=w.float(),
            query_dequant_scale=qs,
            key_dequant_scale=device_ks,
            topk=topk,
            quant_mode=1,
            cu_seqlens_q=offsets,
            seqused_k=lengths,
            block_table=device_table,
            metadata=metadata,
            max_seqlen_q=-1,
            layout_q="TND",
            layout_k="PA_BBND",
            mask_mode=3,
            cmp_ratio=1,
            return_value=0,
        )[0]
    return native[0] if isinstance(native, (tuple, list)) else native


@pytest.mark.parametrize("rows", [6, 511, 512, 1024, 1025, 1537, 2047])
@pytest.mark.parametrize("native_version", ["v1", "v2"])
def test_tilelang_short_qli_prefill_updates_device_length(rows, native_version):
    torch_npu = _require_950()
    ops = pytest.importorskip("cann_ops_transformer.ops") if native_version == "v2" else None
    from vllm.forward_context import ForwardContext, override_forward_context

    from vllm_ascend.attention.attention_v1 import AscendAttentionState
    from vllm_ascend.attention.glm54_sparse_decode import get_short_qli_prefill_shape, try_short_qli_prefill
    from vllm_ascend.attention.utils import AscendCommonAttentionMetadata

    topk = 2048
    upper = min(rows + 128, topk - 1)
    pages = (upper + 127) // 128
    rng = torch.Generator().manual_seed(193)
    q = torch.randn(rows, 32, 128, generator=rng).to(torch.float8_e4m3fn).npu()
    k = torch.randn(pages, 128, 1, 128, generator=rng).to(q.dtype).npu()
    w = torch.randn(rows, 32, generator=rng).bfloat16().npu()
    qs = (0.1 + torch.rand(rows, 32, generator=rng)).npu()
    ks = (0.1 + torch.rand(pages, 128, 1, generator=rng)).npu()
    offsets_cpu = torch.tensor([0, rows], dtype=torch.int32)
    offsets = offsets_cpu.npu()
    table = torch.randperm(pages, generator=rng).int().view(1, -1).npu()
    length = torch.empty((1,), dtype=torch.int32, device=q.device)
    common = AscendCommonAttentionMetadata(
        query_start_loc=offsets,
        query_start_loc_cpu=offsets_cpu,
        seq_lens=length,
        seq_lens_cpu=None,
        seq_lens_cpu_is_exact=False,
        seq_lens_cpu_upper_bound=torch.tensor([upper], dtype=torch.int32),
        num_reqs=1,
        num_actual_tokens=rows,
        num_input_tokens=rows,
        max_query_len=rows,
        max_seq_len=upper,
        block_table_tensor=table,
        slot_mapping=torch.arange(rows, device=q.device, dtype=torch.int64),
        is_prefilling=torch.tensor([True]),
        causal=True,
        attn_state=AscendAttentionState.ChunkedPrefill,
    )
    shape = get_short_qli_prefill_shape(common)
    assert shape == (rows, upper)
    context = ForwardContext(no_compile_layers={}, attn_metadata={}, slot_mapping={}, additional_kwargs={})
    with override_forward_context(context):
        for actual in (min(rows + 125, upper), rows):
            length.fill_(actual)
            out = try_short_qli_prefill(q, length, table, shape)
            assert out is not None and out.shape == (rows, 1, topk) and out.dtype == torch.int32
            ref = _raw_qli_reference(torch_npu, ops, q, k, w, qs, ks, offsets, length, table, topk)
            torch.testing.assert_close(out, ref, atol=0, rtol=0)
            col = torch.arange(topk, dtype=torch.int32)
            visible = torch.arange(rows, dtype=torch.int32) + actual - rows + 1
            expected = torch.where(col[None, :] < visible[:, None], col, -1)
            torch.testing.assert_close(out[:, 0].cpu(), expected, atol=0, rtol=0)


@pytest.mark.parametrize(
    "counts",
    [(511, 513), (257, 508), (33, 109, 371, 511), (1, 2, 3, 5), (1, 7, 248)]
    + [tuple(range(1, batch + 1)) for batch in range(5, 9)]
    + [
        pytest.param((1,) * 31 + (975, 17), id="cross-chunk-tail"),
        pytest.param(tuple(1 + i % 7 for i in range(257)), id="near-1024-rows"),
        pytest.param((1,) * 8 + (1800, 153) + (1,) * 55, id="skewed-chunks"),
    ],
)
@pytest.mark.parametrize("native_version", ["v1", "v2"])
def test_tilelang_short_qli_prefill_ragged_batch(counts, native_version):
    torch_npu = _require_950()
    ops = pytest.importorskip("cann_ops_transformer.ops") if native_version == "v2" else None
    from vllm.forward_context import ForwardContext, override_forward_context

    from vllm_ascend.attention.attention_v1 import AscendAttentionState
    from vllm_ascend.attention.glm54_sparse_decode import get_short_qli_prefill_shape, try_short_qli_prefill
    from vllm_ascend.attention.utils import AscendCommonAttentionMetadata

    batch, rows, topk = len(counts), sum(counts), 2048
    bounds = [max(left, right) + 128 for left, right in zip(counts, reversed(counts))]
    pages = (max(bounds) + 127) // 128
    rng = torch.Generator().manual_seed(731)
    q = torch.randn(rows, 32, 128, generator=rng).to(torch.float8_e4m3fn).npu()
    k = torch.randn(batch * pages, 128, 1, 128, generator=rng).to(q.dtype).npu()
    w = torch.randn(rows, 32, generator=rng).bfloat16().npu()
    qs = (0.1 + torch.rand(rows, 32, generator=rng)).npu()
    ks = (0.1 + torch.rand(batch * pages, 128, 1, generator=rng)).npu()
    table = torch.randperm(batch * pages, generator=rng).int().view(batch, pages).npu()
    offsets_cpu = torch.zeros(batch + 1, dtype=torch.int32)
    offsets = offsets_cpu.npu()
    lengths = torch.empty(batch, dtype=torch.int32, device=q.device)
    common = AscendCommonAttentionMetadata(
        query_start_loc=offsets,
        query_start_loc_cpu=offsets_cpu,
        seq_lens=lengths,
        seq_lens_cpu=None,
        seq_lens_cpu_is_exact=False,
        seq_lens_cpu_upper_bound=torch.tensor(bounds, dtype=torch.int32),
        num_reqs=batch,
        num_actual_tokens=rows,
        num_input_tokens=rows,
        max_query_len=max(counts),
        max_seq_len=max(bounds),
        block_table_tensor=table,
        slot_mapping=torch.arange(rows, device=q.device, dtype=torch.int64),
        is_prefilling=torch.ones(batch, dtype=torch.bool),
        causal=True,
        attn_state=AscendAttentionState.ChunkedPrefill,
    )
    col = torch.arange(topk, dtype=torch.int32)
    context = ForwardContext(no_compile_layers={}, attn_metadata={}, slot_mapping={}, additional_kwargs={})
    with override_forward_context(context):
        for run, packed_counts in enumerate((counts, counts[::-1])):
            offsets_cpu[1:] = torch.tensor(packed_counts, dtype=torch.int32).cumsum(0)
            offsets.copy_(offsets_cpu)
            prefixes = [(31 * request + 67 * run) % 129 for request in range(batch)]
            lengths.copy_(torch.tensor([n + p for n, p in zip(packed_counts, prefixes)], dtype=torch.int32))
            shape = get_short_qli_prefill_shape(common)
            expected_bounds = (batch, max(bounds)) if batch > 8 else tuple(bounds)
            assert shape == (rows, expected_bounds)
            out = try_short_qli_prefill(q, lengths, table, shape, offsets)
            assert out is not None and out.shape == (rows, 1, topk) and out.dtype == torch.int32
            if batch > 8:
                capacity = 1 << (rows - 1).bit_length()
                assert 0 <= capacity - rows <= 32
                assert out.untyped_storage().nbytes() == capacity * topk * out.element_size()
            ref = _raw_qli_reference(torch_npu, ops, q, k, w, qs, ks, offsets, lengths, table, topk)
            torch.testing.assert_close(out, ref, atol=0, rtol=0)
            visible = torch.cat([torch.arange(n, dtype=torch.int32) + p + 1 for n, p in zip(packed_counts, prefixes)])
            expected = torch.where(col[None, :] < visible[:, None], col, -1)
            torch.testing.assert_close(out[:, 0].cpu(), expected, atol=0, rtol=0)


@pytest.mark.parametrize("batch,rows", [(33, 992), (257, 2043), (10000, 16383)])
def test_tilelang_grouped_short_qli_store_bounds(batch, rows):
    _require_950()
    from vllm_ascend.ops.tilelang.qli.short_prefill import _compile_ragged_indices

    counts = torch.full((batch,), rows // batch, dtype=torch.int32)
    counts[: rows % batch] += 1
    ends = counts.cumsum(0, dtype=torch.int32)
    offsets = torch.cat((counts.new_zeros(1), ends)).npu()
    prefixes = torch.arange(batch, dtype=torch.int32) % 128
    lengths = (prefixes + counts).npu()
    capacity = 1 << (rows - 1).bit_length()
    guard = torch.full((capacity + 2, 1, 2048), -91, dtype=torch.int32, device=lengths.device)
    _compile_ragged_indices(None, None, grouped=True)(offsets, lengths, guard[1:-1], batch, capacity)
    assert (guard[0] == -91).all().item()
    assert (guard[rows + 1:] == -91).all().item()
    owners = torch.repeat_interleave(torch.arange(batch), counts.long(), output_size=rows)
    limits = torch.arange(1, rows + 1, dtype=torch.int32) + (counts + prefixes - ends)[owners]
    columns = torch.arange(2048, dtype=torch.int32)
    for start in range(0, rows, 256):
        visible = limits[start:start + 256, None]
        expected = torch.where(columns < visible, columns, -1)
        actual = guard[1 + start:1 + start + visible.shape[0], 0].cpu()
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize("batch", [9, 1024, 10000])
def test_tilelang_short_qli_single_row_batch(batch):
    _require_950()
    from vllm.forward_context import ForwardContext, override_forward_context

    from vllm_ascend.attention.attention_v1 import AscendAttentionState
    from vllm_ascend.attention.glm54_sparse_decode import get_short_qli_prefill_shape, try_short_qli_prefill
    from vllm_ascend.attention.utils import AscendCommonAttentionMetadata

    starts = torch.arange(batch + 1, dtype=torch.int32)
    device_starts = starts.npu()
    bounds = torch.full((batch,), 2047, dtype=torch.int32)
    lengths = torch.empty_like(bounds, device=device_starts.device)
    hidden = torch.empty(batch, 1, device=lengths.device)
    table = torch.zeros(batch, 16, dtype=torch.int32, device=lengths.device)
    common = AscendCommonAttentionMetadata(
        query_start_loc=device_starts,
        query_start_loc_cpu=starts,
        seq_lens=lengths,
        seq_lens_cpu=None,
        seq_lens_cpu_is_exact=False,
        seq_lens_cpu_upper_bound=bounds,
        num_reqs=batch,
        num_actual_tokens=batch,
        num_input_tokens=batch,
        max_query_len=1,
        max_seq_len=2047,
        block_table_tensor=table,
        slot_mapping=torch.arange(batch, device=lengths.device),
        is_prefilling=torch.ones(batch, dtype=torch.bool),
        causal=True,
        attn_state=AscendAttentionState.ChunkedPrefill,
    )
    shape = get_short_qli_prefill_shape(common)
    assert shape is not None
    columns = torch.arange(2048, dtype=torch.int32)
    context = ForwardContext(no_compile_layers={}, attn_metadata={}, slot_mapping={}, additional_kwargs={})
    with override_forward_context(context):
        for shift in (0, 193):
            actual = (starts[:-1] + shift) % 2047 + 1
            lengths.copy_(actual)
            out = try_short_qli_prefill(hidden, lengths, table, shape, device_starts)
            assert out is not None and out.shape == (batch, 1, 2048)
            for begin in range(0, batch, 256):
                limits = actual[begin:begin + 256, None]
                expected = torch.where(columns < limits, columns, -1)
                torch.testing.assert_close(out[begin:begin + 256, 0].cpu(), expected, atol=0, rtol=0)
