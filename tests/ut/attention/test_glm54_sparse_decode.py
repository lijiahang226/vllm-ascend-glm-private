# SPDX-License-Identifier: Apache-2.0

import sys
from dataclasses import replace
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.ascend_config import AscendFusionConfig
from vllm_ascend.attention import glm54_sparse_decode as dispatch
from vllm_ascend.attention.attention_v1 import AscendAttentionState
from vllm_ascend.attention.glm54_sparse_decode import (
    get_catlass_qsfa_query_offsets,
    get_decode_query_lengths,
    get_qli_decode_shape,
    get_qsfa_query_lengths,
    qsfa_fits_page_table,
)
from vllm_ascend.attention.sfa_v1 import AscendSFAImpl
from vllm_ascend.attention.utils import AscendCommonAttentionMetadata


def _metadata(query_tokens: int, kv_length: int, batch: int = 2) -> AscendCommonAttentionMetadata:
    lengths = torch.full((batch,), kv_length, dtype=torch.int32)
    starts = torch.arange(batch + 1, dtype=torch.int32) * query_tokens
    return AscendCommonAttentionMetadata(
        query_start_loc=starts,
        query_start_loc_cpu=starts,
        seq_lens=lengths,
        seq_lens_cpu=lengths,
        seq_lens_cpu_is_exact=True,
        seq_lens_cpu_upper_bound=lengths,
        num_reqs=batch,
        num_actual_tokens=batch * query_tokens,
        num_input_tokens=batch * query_tokens,
        max_query_len=query_tokens,
        max_seq_len=kv_length,
        block_table_tensor=torch.empty((batch, 0), dtype=torch.int32),
        slot_mapping=torch.empty(batch * query_tokens, dtype=torch.int64),
        causal=True,
        attn_state=AscendAttentionState.SpecDecoding,
    )


def test_sparse_decode_switches_are_independent_and_opt_in():
    default = AscendFusionConfig()
    catlass = AscendFusionConfig(fusion_ops_catlass_qsfa=True)
    qsfa = AscendFusionConfig(fusion_ops_tilelang_qsfa=True)
    qli = AscendFusionConfig(fusion_ops_tilelang_qli=True)
    assert not (default.fusion_ops_tilelang_qsfa or default.fusion_ops_tilelang_qli)
    assert not default.fusion_ops_catlass_qsfa
    assert catlass.fusion_ops_catlass_qsfa and not catlass.fusion_ops_tilelang_qsfa
    assert qsfa.fusion_ops_tilelang_qsfa and not qsfa.fusion_ops_tilelang_qli
    assert qli.fusion_ops_tilelang_qli and not qli.fusion_ops_tilelang_qsfa
    assert not (qsfa.fusion_ops_two_bank_mla or qli.fusion_ops_two_bank_mla)


@pytest.mark.parametrize(
    ("tp", "pcp", "dcp", "plain_decode", "dcp_qsfa"),
    [(1, 1, 1, True, False), (2, 1, 2, False, True), (2, 2, 2, False, False), (2, 1, 1, False, False)],
)
def test_dcp_qsfa_support_keeps_qli_and_pcp_gates(monkeypatch, tp, pcp, dcp, plain_decode, dcp_qsfa):
    config = SimpleNamespace(
        model_config=SimpleNamespace(hf_text_config=SimpleNamespace(model_type="glm_loop_text")),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=tp, prefill_context_parallel_size=pcp, decode_context_parallel_size=dcp
        ),
    )
    monkeypatch.setattr(dispatch, "is_950", lambda: True)
    assert dispatch.supports_glm54_sparse_decode(config) is plain_decode
    assert dispatch.supports_glm54_sparse_decode(config, dcp_qsfa=True) is dcp_qsfa


@pytest.mark.parametrize("tokens", range(1, 16))
@pytest.mark.parametrize("batch", [1, 65, 10000])
def test_decode_shape_accepts_uniform_batches(batch, tokens):
    metadata = _metadata(tokens, 16384, batch)
    assert get_decode_query_lengths(metadata) == tokens
    assert get_qli_decode_shape(metadata) == (16384, tokens)


def test_decode_shape_checks_ragged_offsets():
    metadata = _metadata(8, 16384)
    ragged = replace(metadata, query_start_loc_cpu=torch.tensor([0, 1, 16]))
    assert get_decode_query_lengths(ragged) == (1, 15)
    assert get_qli_decode_shape(ragged) == (16384, (1, 15))
    for offsets in ([0, 0, 16], [1, 2, 16], [0, 15], [0, 15, 14]):
        assert get_decode_query_lengths(replace(metadata, query_start_loc_cpu=torch.tensor(offsets))) is None
    assert get_decode_query_lengths(_metadata(16, 16384)) is None
    assert get_decode_query_lengths(_metadata(1, 16384, batch=10001)) is None
    assert get_decode_query_lengths(replace(ragged, num_input_tokens=32)) is None


def test_short_prefill_requires_pure_causal_geometry_and_safe_host_bound():
    source = replace(
        _metadata(1024, 1536, batch=1),
        attn_state=AscendAttentionState.ChunkedPrefill,
        is_prefilling=torch.tensor([True]),
    )
    assert dispatch.get_short_qli_prefill_shape(source) == (1024, 1536)
    assert dispatch.get_short_qli_prefill_shape(
        replace(source, attn_state=AscendAttentionState.PrefillNoCache, seq_lens_cpu=torch.tensor([1024]))
    ) == (1024, 1024)
    optimistic = replace(source, seq_lens_cpu_is_exact=False, seq_lens_cpu=torch.tensor([8192]))
    assert dispatch.get_short_qli_prefill_shape(optimistic) == (1024, 1536)
    assert dispatch.get_short_qli_prefill_shape(replace(optimistic, seq_lens_cpu=None)) == (1024, 1536)
    for upper in (None, torch.tensor([2048]), torch.tensor([1023])):
        assert dispatch.get_short_qli_prefill_shape(replace(optimistic, seq_lens_cpu_upper_bound=upper)) is None
    for changes in (
        {"attn_state": AscendAttentionState.DecodeOnly},
        {"is_prefilling": torch.tensor([False])},
        {"is_prefilling": None},
        {"seq_lens_cpu": torch.tensor([1023])},
        {"seq_lens_cpu": torch.tensor([2048])},
        {"num_input_tokens": 1025},
        {"num_reqs": 2},
        {"query_start_loc_cpu": torch.tensor([1, 1024])},
        {"causal": False},
    ):
        assert dispatch.get_short_qli_prefill_shape(replace(source, **changes)) is None


def test_short_prefill_reads_updated_device_length_at_same_address(monkeypatch):
    def materialize(length, rows):
        positions = torch.arange(2048).expand(rows, -1)
        valid = positions < (length[0] - rows + 1 + torch.arange(rows))[:, None]
        return torch.where(valid, positions, -1).to(torch.int32).unsqueeze(1)

    kernel = Mock(side_effect=materialize)
    module = ModuleType("short_prefill")
    module.short_prefill_indices = kernel
    monkeypatch.setitem(sys.modules, "vllm_ascend.ops.tilelang.qli.short_prefill", module)
    monkeypatch.setattr(dispatch, "_is_eager_npu", lambda unused: True)
    hidden = torch.empty((4, 16))
    length = torch.tensor([7], dtype=torch.int32)
    table = torch.zeros((1, 1), dtype=torch.int32)
    first = dispatch.try_short_qli_prefill(hidden, length, table, (4, 9))
    length.fill_(8)
    second = dispatch.try_short_qli_prefill(hidden, length.view(1), table, (4, 9))
    assert first[0, 0, 4] == -1 and second[0, 0, 4] == 4
    assert dispatch.try_short_qli_prefill(hidden, length, table, (4, 129)) is None
    assert dispatch.try_short_qli_prefill(hidden, length.long(), table, (4, 9)) is None
    assert dispatch.try_short_qli_prefill(hidden, length, table, (4, 2048)) is None
    monkeypatch.setattr(dispatch, "_is_eager_npu", lambda unused: False)
    assert dispatch.try_short_qli_prefill(hidden, length, table, (4, 9)) is None
    assert kernel.call_count == 2


def test_short_prefill_ragged_host_bounds():
    for batch in range(2, 9):
        limits = torch.arange(batch, dtype=torch.int32) + 64
        source = replace(
            _metadata(4, 8192, batch=batch),
            attn_state=AscendAttentionState.ChunkedPrefill,
            is_prefilling=torch.ones(batch, dtype=torch.bool),
            seq_lens_cpu_is_exact=False,
            seq_lens_cpu_upper_bound=limits,
        )
        assert dispatch.get_short_qli_prefill_shape(source) == (4 * batch, tuple(limits.tolist()))
        assert dispatch.get_short_qli_prefill_shape(replace(source, seq_lens_cpu_is_exact=True)) is None
        empty_last = source.query_start_loc_cpu.clone()
        empty_last[-2] = empty_last[-1]
        for changes in (
            {"num_reqs": batch + 1},
            {"is_prefilling": torch.arange(batch) != 1},
            {"num_input_tokens": 4 * batch + 1},
            {"seq_lens_cpu_upper_bound": limits[:-1]},
            {"seq_lens_cpu_upper_bound": torch.where(torch.arange(batch) == 1, 2048, limits)},
            {"seq_lens_cpu_upper_bound": torch.where(torch.arange(batch) == 1, 3, limits)},
            {"query_start_loc_cpu": source.query_start_loc_cpu.clamp(min=4) - 4},
            {"query_start_loc_cpu": empty_last},
        ):
            assert dispatch.get_short_qli_prefill_shape(replace(source, **changes)) is None


@pytest.mark.parametrize("batch", [9, 63, 10000])
def test_large_single_row_short_prefill_checks_every_request(batch):
    source = replace(
        _metadata(1, 64, batch=batch),
        attn_state=AscendAttentionState.ChunkedPrefill,
        is_prefilling=torch.ones(batch, dtype=torch.bool),
    )
    source.seq_lens_cpu[-1] = 127
    shape = dispatch.get_short_qli_prefill_shape(source)
    assert isinstance(shape, dispatch.SingleRowPrefillShape) and shape == (batch, 127)
    empty_last = source.query_start_loc_cpu.clone()
    empty_last[-2] = batch
    for changes in (
        {"query_start_loc_cpu": empty_last},
        {"num_actual_tokens": batch + 1, "num_input_tokens": batch + 1},
        {"num_reqs": 10001},
        {"seq_lens_cpu": torch.where(torch.arange(batch) == batch - 1, 2048, source.seq_lens_cpu)},
    ):
        assert dispatch.get_short_qli_prefill_shape(replace(source, **changes)) is None


@pytest.mark.parametrize("batch", [9, 33, 257, 10000])
def test_large_ragged_short_prefill_bounds_and_dispatch(monkeypatch, batch):
    capacity = max(1024, 1 << batch.bit_length())
    counts = torch.full((batch,), (capacity - 1) // batch, dtype=torch.int32)
    counts[: (capacity - 1) % batch] += 1
    offsets = torch.cat((counts.new_zeros(1), counts.cumsum(0, dtype=torch.int32)))
    rows = int(offsets[-1])
    limits = counts + 128
    source = replace(
        _metadata(1, 8192, batch=batch),
        attn_state=AscendAttentionState.ChunkedPrefill,
        is_prefilling=torch.ones(batch, dtype=torch.bool),
        num_actual_tokens=rows,
        num_input_tokens=rows,
        query_start_loc_cpu=offsets,
        seq_lens_cpu_is_exact=False,
        seq_lens_cpu_upper_bound=limits,
    )
    shape = dispatch.get_short_qli_prefill_shape(source)
    assert shape == (rows, dispatch.PackedPrefillBounds(batch, int(limits.max())))
    assert isinstance(shape[1], dispatch.PackedPrefillBounds)
    assert dispatch.get_short_qli_prefill_shape(replace(source, seq_lens_cpu_is_exact=True)) is None
    empty = offsets.clone()
    empty[2] = empty[1]
    assert dispatch.get_short_qli_prefill_shape(replace(source, query_start_loc_cpu=empty)) is None
    for bad in (0, 2048):
        invalid = limits.clone()
        invalid[-1] = bad
        assert dispatch.get_short_qli_prefill_shape(replace(source, seq_lens_cpu_upper_bound=invalid)) is None

    kernel = Mock()
    monkeypatch.setitem(
        sys.modules, "vllm_ascend.ops.tilelang.qli.short_prefill", SimpleNamespace(short_prefill_indices=kernel)
    )
    monkeypatch.setattr(dispatch, "_is_eager_npu", lambda _: True)
    hidden = torch.empty(rows, 1)
    table = torch.zeros(batch, 2, dtype=torch.int32)
    assert dispatch.try_short_qli_prefill(hidden, limits, table, shape, offsets) is kernel.return_value
    kernel.assert_called_once_with(limits, rows, offsets)
    assert dispatch.try_short_qli_prefill(hidden, limits, table[:, :1], shape, offsets) is None
    assert dispatch.try_short_qli_prefill(hidden, limits, table, shape, offsets.long()) is None


@pytest.mark.parametrize(
    "rows,accepted",
    [(991, False), (992, True), (1023, True), (1024, True), (1025, False), (1063, False), (2015, False), (2016, True)],
)
def test_grouped_short_prefill_capacity_gate(rows, accepted):
    batch = 33
    counts = torch.ones(batch, dtype=torch.int32)
    counts[0] = rows - batch + 1
    offsets = torch.cat((counts.new_zeros(1), counts.cumsum(0, dtype=torch.int32)))
    source = replace(
        _metadata(1, 2047, batch=batch),
        attn_state=AscendAttentionState.ChunkedPrefill,
        is_prefilling=torch.ones(batch, dtype=torch.bool),
        num_actual_tokens=rows,
        num_input_tokens=rows,
        query_start_loc_cpu=offsets,
    )
    assert (dispatch.get_short_qli_prefill_shape(source) is not None) == accepted


def test_short_prefill_ragged_device_offsets(monkeypatch):
    kernel = Mock(return_value=torch.empty(5, 1, 2048, dtype=torch.int32))
    monkeypatch.setitem(
        sys.modules, "vllm_ascend.ops.tilelang.qli.short_prefill", SimpleNamespace(short_prefill_indices=kernel)
    )
    monkeypatch.setattr(dispatch, "_is_eager_npu", lambda _: True)
    hidden = torch.empty(5, 16)
    offsets = torch.tensor([0, 1, 5], dtype=torch.int32)
    lengths = torch.tensor([13, 46], dtype=torch.int32)
    table = torch.zeros(2, 1, dtype=torch.int32)
    shape = (5, (32, 64))
    assert dispatch.try_short_qli_prefill(hidden, lengths, table, shape, offsets) is kernel.return_value
    kernel.assert_called_once_with(lengths, 5, offsets)
    for bad_offsets in (None, offsets.long(), offsets[1:], torch.empty(6, dtype=torch.int32)[::2]):
        assert dispatch.try_short_qli_prefill(hidden, lengths, table, shape, bad_offsets) is None
    assert dispatch.try_short_qli_prefill(hidden, lengths, table[:1], shape, offsets) is None
    assert dispatch.try_short_qli_prefill(hidden, lengths, table, (5, (32, 129)), offsets) is None
    assert dispatch.try_short_qli_prefill(hidden, lengths[:1], table, shape, offsets) is None
    assert kernel.call_count == 1


def test_qsfa_rejects_page_table_overflow():
    metadata = _metadata(6, 131072)
    assert qsfa_fits_page_table(metadata, table_width=1024)
    assert not qsfa_fits_page_table(metadata, table_width=1023)
    assert not qsfa_fits_page_table(_metadata(6, 131073), table_width=1025)


def test_qsfa_separates_long_cached_prefill_from_initial_prompt_and_speculation():
    meta = replace(
        _metadata(256, 4352),
        is_prefilling=torch.tensor([True, True]),
        attn_state=AscendAttentionState.ChunkedPrefill,
    )
    assert get_qsfa_query_lengths(meta) == 256
    assert get_decode_query_lengths(meta) is None
    assert get_qsfa_query_lengths(_metadata(6, 4352)) == 6
    half_page = replace(
        meta, num_actual_tokens=128, num_input_tokens=128, query_start_loc_cpu=torch.tensor([0, 64, 128])
    )
    assert get_qsfa_query_lengths(half_page) == 64
    assert get_qsfa_query_lengths(replace(meta, seq_lens_cpu=torch.tensor([256, 4352]))) is None
    assert get_qsfa_query_lengths(replace(meta, is_prefilling=torch.tensor([True, False]))) is None
    assert get_qsfa_query_lengths(replace(meta, query_start_loc_cpu=torch.tensor([0, 128, 512]))) is None
    assert get_qsfa_query_lengths(replace(meta, num_input_tokens=513)) is None
    partial_page = replace(
        meta, num_actual_tokens=510, num_input_tokens=510, query_start_loc_cpu=torch.tensor([0, 255, 510])
    )
    assert get_qsfa_query_lengths(partial_page) is None
    optimistic = replace(meta, seq_lens_cpu_is_exact=False)
    assert get_qsfa_query_lengths(optimistic) is None
    assert get_qsfa_query_lengths(optimistic, no_speculation=True) == 256
    assert get_qsfa_query_lengths(replace(optimistic, seq_lens_cpu_upper_bound=None), no_speculation=True) is None


def test_catlass_qsfa_uses_unpadded_host_offsets_for_decode():
    metadata = _metadata(6, 131072)
    ragged = replace(metadata, query_start_loc_cpu=torch.tensor([0, 5, 12]))
    assert get_catlass_qsfa_query_offsets(ragged, 1024) == (0, 5, 12)
    assert get_catlass_qsfa_query_offsets(_metadata(1, 128), 1) == (0, 1, 2)
    assert get_catlass_qsfa_query_offsets(ragged, 1023) is None
    assert get_catlass_qsfa_query_offsets(ragged, 0) is None
    for changes in (
        {"num_input_tokens": 16},
        {"is_prefilling": torch.tensor([False, True])},
        {"attn_state": AscendAttentionState.ChunkedPrefill},
        {"seq_lens_cpu_upper_bound": None},
        {"query_start_loc_cpu": torch.tensor([0, 12, 12])},
    ):
        assert get_catlass_qsfa_query_offsets(replace(ragged, **changes), 1024) is None


@pytest.mark.parametrize(
    ("eager", "padded_offsets", "topk"),
    [(True, False, 2048), (False, False, 2048), (True, True, 2048), (True, False, 127), (True, False, 2049)],
)
def test_pass1_routes_qsfa_backends(monkeypatch, eager, padded_offsets, topk):
    monkeypatch.setattr(dispatch, "_is_eager_npu", lambda _: eager)
    output = torch.empty(3, 64, 512, dtype=torch.bfloat16)
    module_name = "vllm_ascend.ops.cutlass.mixed_quant_sparse_flash_mla_quant_mode2"
    kernel = ModuleType(module_name)
    kernel.run = Mock(return_value=(output, None))
    monkeypatch.setitem(sys.modules, module_name, kernel)
    tilelang_op = Mock(return_value=output)
    tilelang = Mock(return_value=tilelang_op)
    monkeypatch.setitem(sys.modules, "vllm_ascend.ops.tilelang.qsfa", SimpleNamespace(QSFA=tilelang))
    monkeypatch.setattr(torch.npu, "current_stream", lambda device: None)
    workspace = dispatch._SparseDecodeWorkspace()
    monkeypatch.setattr(dispatch, "_workspace", lambda stream: workspace)
    fallback = Mock(return_value=output)
    monkeypatch.setattr("vllm_ascend.attention.sfa_v1.DeviceOperator.execute_sparse_flash_attention_process", fallback)
    impl = SimpleNamespace(enable_sparse_sfa_turboquant=False, qk_rope_head_dim=64, scale=0.0625)
    q_latent = torch.randn_like(output)
    q_rope = torch.randn(3, 64, 64, dtype=torch.bfloat16)
    cache = torch.empty(2, 128, 1, 656, dtype=torch.float8_e4m3fn)
    indices = torch.zeros(3, 1, topk, dtype=torch.int32)
    lengths = torch.tensor([128, 256], dtype=torch.int32)
    offsets = (0, 1, 3)
    metadata = SimpleNamespace(
        block_table=torch.tensor([[0, 1], [1, 0]], dtype=torch.int32),
        query_start_loc=torch.tensor((*offsets, offsets[-1]) if padded_offsets else offsets, dtype=torch.int32),
        catlass_qsfa_query_offsets=offsets,
        tilelang_qsfa_query_lengths=(1, 2),
    )

    result = AscendSFAImpl._execute_sparse_flash_attention_process(
        impl, q_latent, q_rope, (cache,), indices, metadata, metadata.query_start_loc[1:], lengths
    )

    assert result is output
    if eager and not padded_offsets and topk == 2048:
        kernel.run.assert_called_once()
        args, kwargs = kernel.run.call_args
        torch.testing.assert_close(args[0], torch.cat((q_latent, q_rope), dim=-1))
        assert args[1] == 2
        assert kwargs["ori_kv"] is cache
        assert kwargs["ori_sparse_indices"] is indices
        assert kwargs["cu_seqlens_q"] is metadata.query_start_loc
        assert kwargs["seqused_ori_kv"] is lengths
        assert kwargs["query_offsets_cpu"] is offsets
        assert kwargs["ori_mask_mode"] == 3
        tilelang.assert_not_called()
        fallback.assert_not_called()
    elif eager and topk <= 2048:
        kernel.run.assert_not_called()
        tilelang.assert_called_once()
        assert tilelang.call_args.kwargs["query_lengths"] == (1, 2)
        tilelang_op.assert_called_once()
        fallback.assert_not_called()
    else:
        kernel.run.assert_not_called()
        tilelang.assert_not_called()
        fallback.assert_called_once()


@pytest.mark.parametrize("length", [16384, 921600])
def test_qli_requires_matching_exact_kv_lengths(length):
    metadata = _metadata(5, length)
    assert get_qli_decode_shape(metadata) == (length, 5)
    assert get_qli_decode_shape(replace(metadata, seq_lens_cpu_is_exact=False)) is None
    assert get_qli_decode_shape(replace(metadata, seq_lens_cpu=torch.tensor([length, length - 1]))) is None
    assert get_qli_decode_shape(replace(metadata, num_input_tokens=15)) is None
    assert get_qli_decode_shape(_metadata(6, length - 1)) is None


def test_qsfa_chunks_preserve_row_and_request_order(monkeypatch):
    counts = (1, 2, 1, 2)
    rows = sum(counts)
    q = torch.arange(rows, dtype=torch.bfloat16)[:, None, None].expand(-1, 64, 512)
    rope = q[:, :, :64]
    kv = torch.empty(1, 128, 1, 656, dtype=torch.float8_e4m3fn)
    indices = torch.arange(rows, dtype=torch.int32)[:, None, None].expand(-1, 1, 2048)
    table = torch.arange(4, dtype=torch.int32)[:, None]
    lens = torch.arange(4, dtype=torch.int32) + 16
    observed = []

    class QSFA:
        def __init__(self, query, ids, *, query_lengths, stats=False, causal=True):
            self.counts = query_lengths
            self.return_lse = stats
            assert causal is not stats
            self.buf = query.new_empty((query.shape[0], 64, 512))
            self.lse = self.buf.new_empty((query.shape[0], 64, 1), dtype=torch.float32)

        def __call__(self, query, kv, ids, pages, lengths):
            assert torch.equal(query[:, 0, 0].float(), ids[:, 0, 0].float())
            assert pages.shape == (2, 1)
            observed.append((self.counts, pages[:, 0].tolist(), lengths.tolist()))
            self.buf.copy_(query[..., :512])
            if self.return_lse:
                return self.buf, self.lse.copy_(query[..., :1] + 10)
            return self.buf

    monkeypatch.setitem(sys.modules, "vllm_ascend.ops.tilelang.qsfa", SimpleNamespace(QSFA=QSFA))
    monkeypatch.setattr(dispatch, "_is_eager_npu", lambda query: True)
    monkeypatch.setattr(torch.npu, "current_stream", lambda device: None)
    monkeypatch.setattr(dispatch, "QSFA_CHUNK_ROWS", 4)
    workspace = dispatch._SparseDecodeWorkspace()
    monkeypatch.setattr(dispatch, "_workspace", lambda stream: workspace)
    result = dispatch.try_qsfa(q, rope, kv, indices, table, lens, 0.0625, query_lengths=counts)
    assert torch.equal(result, q)
    assert observed == [((1, 2), [0, 1], [16, 17]), ((1, 2), [2, 3], [18, 19])]
    observed.clear()
    result, lse = dispatch.try_qsfa(q, rope, kv, indices, table, lens, 0.0625, query_lengths=counts, dcp_local=True)
    assert torch.equal(result, q)
    torch.testing.assert_close(lse, q[..., :1].float() + 10)
    assert observed == [((1, 2), [0, 1], [16, 17]), ((1, 2), [2, 3], [18, 19])]


def test_qli_reuses_capacity_when_batch_shrinks(monkeypatch):
    created = []
    workspace = dispatch._SparseDecodeWorkspace()

    class Indexer:
        def __init__(self, batch, length, query_tokens):
            self.batch, self.length = batch, length
            created.append((batch, length, query_tokens))

        def __call__(self, q, *args, query_lengths):
            return q

    monkeypatch.setitem(sys.modules, "vllm_ascend.ops.tilelang.qli", SimpleNamespace(Indexer=Indexer))
    monkeypatch.setattr(dispatch, "_is_eager_npu", lambda query: True)
    monkeypatch.setattr(torch.npu, "current_stream", lambda device: None)
    monkeypatch.setattr(dispatch, "_workspace", lambda stream: workspace)
    key = torch.empty((2, 128, 1, 128), dtype=torch.float8_e4m3fn)
    key_scales = torch.ones((2, 128, 1, 1))
    for batch, length, tokens in [(4, 16384, 1), (2, 16384, 9), (4, 16384, 5), (2, 921600, 2)]:
        q = torch.empty((batch * tokens, 32, 128), dtype=torch.float8_e4m3fn)
        scale = torch.ones(q.shape[:2])
        table = torch.zeros((batch, length // 128), dtype=torch.int32)
        assert dispatch.try_qli(q, scale, q.shape, scale, key, key_scales, table, length, 2048, tokens) is not None
    assert created == [(4, 16384, 1), (2, 921600, 2)]
