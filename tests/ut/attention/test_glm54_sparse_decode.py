# SPDX-License-Identifier: Apache-2.0

import sys
from copy import copy
from dataclasses import replace
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.ascend_config import AscendFusionConfig
from vllm_ascend.attention import glm54_sparse_decode
from vllm_ascend.attention.attention_v1 import AscendAttentionState
from vllm_ascend.attention.glm54_sparse_decode import (
    CATLASS_QSFA_TABLE_WIDTH,
    QSFA_TABLE_WIDTH,
    catlass_qsfa_prefill_fits_l2,
    get_catlass_qsfa_query_offsets,
    get_fixed_qli_length,
    is_uniform_decode,
    qsfa_fits_page_table,
    supports_glm54_sparse_decode,
)
from vllm_ascend.attention.sfa_v1 import AscendSFAImpl, AscendSFAMetadataBuilder
from vllm_ascend.attention.utils import AscendCommonAttentionMetadata


def _metadata(query_tokens: int, kv_length: int) -> AscendCommonAttentionMetadata:
    lengths = torch.full((2,), kv_length, dtype=torch.int32)
    starts = torch.arange(3, dtype=torch.int32) * query_tokens
    return AscendCommonAttentionMetadata(
        query_start_loc=starts,
        query_start_loc_cpu=starts,
        seq_lens=lengths,
        seq_lens_cpu=lengths,
        seq_lens_cpu_is_exact=True,
        seq_lens_cpu_upper_bound=lengths,
        num_reqs=2,
        num_actual_tokens=2 * query_tokens,
        num_input_tokens=2 * query_tokens,
        max_query_len=query_tokens,
        max_seq_len=kv_length,
        block_table_tensor=torch.empty((2, 0), dtype=torch.int32),
        slot_mapping=torch.empty(2 * query_tokens, dtype=torch.int64),
        causal=True,
        attn_state=AscendAttentionState.SpecDecoding,
    )


def test_sparse_decode_switches_are_independent_and_opt_in():
    default = AscendFusionConfig()
    catlass = AscendFusionConfig(fusion_ops_catlass_qsfa=True)
    catlass_qli = AscendFusionConfig(fusion_ops_catlass_qli=True)
    qsfa = AscendFusionConfig(fusion_ops_tilelang_qsfa=True)
    qli = AscendFusionConfig(fusion_ops_tilelang_qli=True)
    assert not (default.fusion_ops_tilelang_qsfa or default.fusion_ops_tilelang_qli)
    assert not default.fusion_ops_catlass_qsfa
    assert not default.fusion_ops_catlass_qli
    assert catlass_qli.fusion_ops_catlass_qli and not catlass_qli.fusion_ops_catlass_qsfa
    assert catlass.fusion_ops_catlass_qsfa and not catlass.fusion_ops_tilelang_qsfa
    assert qsfa.fusion_ops_tilelang_qsfa and not qsfa.fusion_ops_tilelang_qli
    assert qli.fusion_ops_tilelang_qli and not qli.fusion_ops_tilelang_qsfa
    assert not (qsfa.fusion_ops_two_bank_mla or qli.fusion_ops_two_bank_mla)


def test_qsfa_rejects_ragged_queries_and_page_table_overflow():
    metadata = _metadata(6, 131072)
    assert is_uniform_decode(metadata, query_tokens=6, max_batch=50)
    assert qsfa_fits_page_table(metadata, table_width=1024)
    assert not qsfa_fits_page_table(metadata, table_width=1023)
    assert not qsfa_fits_page_table(_metadata(6, 131073), table_width=1025)
    ragged = replace(metadata, query_start_loc_cpu=torch.tensor([0, 5, 12]))
    assert not is_uniform_decode(ragged, query_tokens=6, max_batch=50)


@pytest.mark.parametrize(
    ("key_length_bounds", "expected"),
    [
        ((), False),
        ((16384,), True),
        ((16385,), False),
        ((8192, 8192), True),
        ((12288, 2048, 2048), True),
        ((12288, 8192), False),
        ((8191, 8193), False),
    ],
)
def test_catlass_qsfa_prefill_cache_budget_counts_pages_across_requests(key_length_bounds, expected):
    assert catlass_qsfa_prefill_fits_l2(key_length_bounds) is expected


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


@pytest.mark.parametrize("pcp", [1, 8])
@pytest.mark.parametrize("dcp", [1, 2])
def test_catlass_supports_pcp_without_enabling_tilelang_or_dcp(monkeypatch, pcp, dcp):
    monkeypatch.setattr(glm54_sparse_decode, "is_950", lambda: True)
    config = SimpleNamespace(
        model_config=SimpleNamespace(hf_text_config=SimpleNamespace(model_type="glm_loop_text")),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1, prefill_context_parallel_size=pcp, decode_context_parallel_size=dcp
        ),
    )
    assert supports_glm54_sparse_decode(config, allow_pcp=True) == (dcp == 1)
    assert supports_glm54_sparse_decode(config) == (pcp == 1 and dcp == 1)


def test_catlass_accepts_135k_but_preserves_tilelang_capacity():
    metadata = _metadata(6, 135000)
    assert get_catlass_qsfa_query_offsets(metadata, 1055) == (0, 6, 12)
    assert not qsfa_fits_page_table(metadata, 1055)
    assert get_catlass_qsfa_query_offsets(_metadata(6, 163841), 1281) == (0, 6, 12)
    assert get_catlass_qsfa_query_offsets(_metadata(6, 1048577), 8193) is None


@pytest.mark.parametrize("width", [1055, CATLASS_QSFA_TABLE_WIDTH + 1])
def test_catlass_graph_capture_checks_full_table_capacity(width):
    metadata = SimpleNamespace(block_table=torch.empty(2, width), catlass_qsfa_query_offsets=(0, 6, 12))
    builder = SimpleNamespace(build=Mock(return_value=metadata), _use_catlass_csa=False)
    result = AscendSFAMetadataBuilder.build_for_cudagraph_capture(builder, _metadata(6, 1))
    assert result.catlass_qsfa_query_offsets == ((0, 6, 12) if width <= CATLASS_QSFA_TABLE_WIDTH else None)


@pytest.mark.parametrize("eager", [True, False])
@pytest.mark.parametrize("heads", [8, 64])
def test_pass1_routes_catlass_qsfa_in_eager_and_graph_modes(monkeypatch, eager, heads):
    monkeypatch.setattr(glm54_sparse_decode, "_is_npu", lambda _: True)
    monkeypatch.setattr(glm54_sparse_decode, "_is_eager_npu", lambda _: eager)
    output = torch.empty(3, 64, 512, dtype=torch.bfloat16)
    kernel = Mock(return_value=(output, None))
    monkeypatch.setitem(
        sys.modules, "flashinfer", SimpleNamespace(glm_v5=SimpleNamespace(quant_sparse_flash_attention=kernel))
    )
    fallback = Mock(return_value=output)
    monkeypatch.setattr("vllm_ascend.attention.sfa_v1.DeviceOperator.execute_sparse_flash_attention_process", fallback)
    impl = SimpleNamespace(enable_sparse_sfa_turboquant=False, qk_rope_head_dim=64, scale=0.0625)
    q_latent = torch.randn(3, heads, 512, dtype=torch.bfloat16)
    q_rope = torch.randn(3, heads, 64, dtype=torch.bfloat16)
    cache = torch.empty(2, 128, 1, 656, dtype=torch.float8_e4m3fn)
    indices = torch.zeros(3, 1, 2048, dtype=torch.int32)
    lengths = torch.tensor([128, 256], dtype=torch.int32)
    offsets = (0, 1, 3)
    metadata = SimpleNamespace(
        block_table=torch.tensor([[0, 1], [1, 0]], dtype=torch.int32),
        query_start_loc=torch.tensor(offsets, dtype=torch.int32),
        catlass_qsfa_query_offsets=offsets,
        use_tilelang_qsfa=True,
    )

    result = AscendSFAImpl._execute_sparse_flash_attention_process(
        impl, q_latent, q_rope, (cache,), indices, metadata, metadata.query_start_loc[1:], lengths
    )

    torch.testing.assert_close(result, output[:, :heads])
    kernel.assert_called_once()
    args, kwargs = kernel.call_args
    torch.testing.assert_close(args[0][:, :heads], torch.cat((q_latent, q_rope), dim=-1))
    assert args[0].shape == (3, 64, 576)
    assert not args[0][:, heads:].count_nonzero()
    assert args[1] is cache
    assert args[2] is indices
    assert args[3] is metadata.block_table
    assert args[4] is lengths
    assert kwargs == {
        "cu_seqlens_q": metadata.query_start_loc,
        "softmax_scale": impl.scale,
        "sparse_mode": 3,
        "return_softmax_lse": False,
        "backend": "catlass_dsl",
    }
    fallback.assert_not_called()

    if not eager:
        # The separate TileLang QSFA path must remain eager-only.
        metadata.catlass_qsfa_query_offsets = None
        AscendSFAImpl._execute_sparse_flash_attention_process(
            impl,
            torch.empty(12, 64, 512, dtype=torch.bfloat16),
            torch.empty(12, 64, 64, dtype=torch.bfloat16),
            (cache,),
            torch.zeros(12, 1, 2048, dtype=torch.int32),
            metadata,
            torch.tensor([6, 12], dtype=torch.int32),
            lengths,
        )
        kernel.assert_called_once()
        fallback.assert_called_once()


@pytest.mark.parametrize("length", [16384, 921600])
def test_qli_requires_matching_exact_kv_lengths(length):
    metadata = _metadata(5, length)
    assert get_fixed_qli_length(metadata) == length
    assert get_fixed_qli_length(replace(metadata, seq_lens_cpu_is_exact=False)) is None
    assert get_fixed_qli_length(replace(metadata, seq_lens_cpu=torch.tensor([length, length - 1]))) is None
    assert get_fixed_qli_length(replace(metadata, num_input_tokens=15)) is None
    assert get_fixed_qli_length(_metadata(6, length)) is None


@pytest.mark.parametrize(
    "decode_query_len,queries,keys,eligible",
    [
        (6, (2048,), (1_048_576,), True),
        (6, (6, 2048), (8192, 1_048_576), True),
        (6, (6, 2048), (8192, 1_048_577), False),
        (4, (4, 2048, 4), (8192, 1_048_576, 300), True),
        (4, (4, 6, 2048), (8192, 8192, 1_048_576), False),
        (4, (4, 4), (8192, 1_048_576), True),
        (4, (6, 6), (8192, 1_048_576), False),
    ],
)
def test_catlass_qli_1m_prefill_host_lengths(decode_query_len, queries, keys, eligible):
    metadata = SimpleNamespace(
        num_reqs=len(queries),
        causal=True,
        num_input_tokens=sum(queries),
        num_actual_tokens=sum(queries),
        seq_lens_cpu_is_exact=True,
        seq_lens_cpu=torch.tensor(keys),
        query_start_loc_cpu=torch.tensor((0, *queries)).cumsum(0),
    )
    result = glm54_sparse_decode.get_catlass_qli_host_lengths(metadata, decode_query_len=decode_query_len)
    assert result == ((queries, keys) if eligible else None)


def test_hisparse_physical_slots_require_catlass_opt_in(monkeypatch):
    from vllm_ascend.attention.sfa_hisparse import AscendHiSparseImpl

    monkeypatch.setattr(glm54_sparse_decode, "_is_npu", lambda _: True)
    kernel = Mock()
    monkeypatch.setitem(
        sys.modules, "flashinfer", SimpleNamespace(glm_v5=SimpleNamespace(quant_sparse_flash_attention=kernel))
    )
    impl = Mock(enable_sparse_sfa_c8=True, has_kv_reuse_cache=True, on_hisparse_decode_selected=None, scale=0.0625)
    query = torch.zeros(3, 64, 512, dtype=torch.bfloat16)
    cache = torch.empty(3, 128, 656, dtype=torch.float8_e4m3fn)
    impl.index_group.physical_kv_cache.return_value = cache
    ops = impl.hisparse_cache.runtime.cache_ops
    ops.attention_indices_are_physical = True
    ops.logical_attention_capacity = 0
    ops.attention_lengths = torch.arange(4, dtype=torch.int32), torch.tensor([384], dtype=torch.int32)
    logical = torch.zeros(3, 2048, dtype=torch.int32)
    slots = torch.full_like(logical, -1)
    slots[:2, 0] = 257
    impl.hisparse_cache.swap_in.return_value = slots
    impl._attention_physical.return_value = query
    metadata = SimpleNamespace(
        num_prefills=0,
        num_decode_tokens=3,
        block_size=128,
        req_id_per_token=torch.tensor([0, 1, 1]),
        query_start_loc=torch.tensor([0, 1, 3], dtype=torch.int32),
        catlass_qsfa_query_offsets=(0, 1, 3),
        use_tilelang_qsfa=False,
    )

    out = AscendHiSparseImpl._execute_sparse_flash_attention_process(
        impl, query, query[..., :64], (), logical, metadata, None, None
    )
    assert out is query and impl._loop_decode_kv[1] is slots
    impl._attention_physical.assert_called_once()
    kernel.assert_not_called()


def test_hisparse_qsfa_maps_physical_slots_to_independent_paged_queries(monkeypatch):
    monkeypatch.setattr(glm54_sparse_decode, "_is_npu", lambda _: True)
    query = torch.zeros(3, 64, 512, dtype=torch.bfloat16)
    cache = torch.empty(3, 128, 1, 656, dtype=torch.float8_e4m3fn)
    slots = torch.full((3, 1, 2048), -1, dtype=torch.int32)
    slots[0, 0, :4] = torch.tensor([257, -1, 127, 257])
    meta = SimpleNamespace(
        query_start_loc=torch.tensor([0, 1, 3], dtype=torch.int32),
        catlass_qsfa_requested=True,
        catlass_qsfa_query_offsets=(0, 1, 3),
    )
    run = Mock(return_value=(query, None))
    monkeypatch.setitem(
        sys.modules, "flashinfer", SimpleNamespace(glm_v5=SimpleNamespace(quant_sparse_flash_attention=run))
    )
    for offset in (1, 7):
        slots[1, 0, 0] = 128 + offset
        result = glm54_sparse_decode.try_qsfa(
            query, query[..., :64], cache, slots, None, torch.tensor([384], dtype=torch.int32), 0.0625, meta
        )
        assert result is query
        (_, pool, indices, pages, lengths), kwargs = run.call_args
        assert pool is cache and kwargs["backend"] == "catlass_dsl"
        assert kwargs["sparse_mode"] == 0 and kwargs["cu_seqlens_q"] is None
        assert lengths.tolist() == [2048 * 128] * 3
        assert pages[0, :4].tolist() == [2, -1, 0, 2]
        assert indices[0, :4].tolist() == [1, 255, 383, 385]
        assert indices[1, 0] == offset and pages[1, 0] == 1
        assert (pages[2] == -1).all()


def test_tilelang_qsfa_remains_available_when_catlass_has_no_plan():
    metadata = SimpleNamespace(use_tilelang_qsfa=True, catlass_qsfa_requested=True, catlass_qsfa_query_offsets=None)
    assert glm54_sparse_decode.qsfa_enabled(metadata)
    metadata.catlass_qsfa_query_offsets = (0, 1)
    assert glm54_sparse_decode.qsfa_enabled(metadata)


@pytest.mark.parametrize("physical", [False, True])
@pytest.mark.parametrize("eager", [False, True])
def test_tilelang_qsfa_switch_for_both_cache_layouts(monkeypatch, physical, eager):
    monkeypatch.setattr(glm54_sparse_decode, "_is_npu", lambda _: True)
    monkeypatch.setattr(glm54_sparse_decode, "_is_eager_npu", lambda _: eager)
    monkeypatch.setattr(torch, "npu", SimpleNamespace(current_stream=lambda _: None), raising=False)
    q = torch.zeros(6, 64, 512, dtype=torch.bfloat16)
    op = Mock(batch=1, return_value=q)
    monkeypatch.setattr(glm54_sparse_decode, "_workspace", lambda _: SimpleNamespace(qsfa=op))
    metadata = SimpleNamespace(use_tilelang_qsfa=True, query_start_loc=torch.tensor([0, 6], dtype=torch.int32))
    cache = torch.empty(1025, 128, 1, 656, dtype=torch.float8_e4m3fn)
    idx = torch.full((6, 1, 2048), -1, dtype=torch.int32)
    idx[:, 0, 0] = 1024 * 128 + 7 if physical else 7
    table = None if physical else torch.tensor([[1024]], dtype=torch.int32)
    lengths = torch.tensor([cache.shape[0] * 128 if physical else 16], dtype=torch.int32)
    out = glm54_sparse_decode.try_qsfa(q, q[..., :64], cache, idx, table, lengths, 0.0625, metadata)
    if not eager:
        assert out is None
        op.assert_not_called()
        return
    assert out is q
    _, kv, mapped, pages, lens = op.call_args.args
    assert kv.data_ptr() == cache.data_ptr() and pages.shape == (1, 1024)
    assert pages[0, 0] == 1024
    torch.testing.assert_close(mapped, torch.where(idx >= 0, idx % 128, -1))
    assert lens.item() == (2048 + 5 if physical else 16)


@pytest.mark.parametrize("extra_page", [False, True])
def test_tilelang_compaction_counts_distinct_pages_per_request(extra_page):
    width = QSFA_TABLE_WIDTH
    pages = torch.arange(width, dtype=torch.int32) + 7000
    slots = torch.full((4, 1, 2048), -1, dtype=torch.int32)
    half = width // 2
    slots[0, 0, :half] = pages[:half] * 128 + 127
    slots[1, 0, :half] = pages[half:] * 128 + 3
    slots[1, 0, -2:] = slots[0, 0, 0]
    slots[2, 0, 0] = 5
    if extra_page:
        slots[1, 0, half] = (pages[-1] + 1) * 128
    result = glm54_sparse_decode._compact_qsfa_pages(slots, (0, 2, 3, 4), width)
    if extra_page:
        assert result is None
        return
    mapped, table = result
    assert table.shape == (3, width)
    reqs = torch.tensor([0, 0, 1, 2])[:, None, None]
    decoded = table[reqs, mapped.clamp_min(0).long() // 128] * 128 + mapped % 128
    torch.testing.assert_close(torch.where(mapped >= 0, decoded, -1), slots)


@pytest.mark.parametrize("span", [1, 4, 6])
@pytest.mark.parametrize("graph", [False, True])
@pytest.mark.parametrize("strided", [False, True])
def test_flashinfer_qli_forwards_live_metadata(monkeypatch, span, graph, strided):
    monkeypatch.setattr(glm54_sparse_decode, "_is_npu", lambda _: True)
    rows = 2 * span
    indices = torch.empty((rows, 1, 2048), dtype=torch.int32)
    runner = Mock(return_value=(indices, torch.empty(0, dtype=torch.bfloat16)))
    monkeypatch.setitem(sys.modules, "flashinfer.attention", SimpleNamespace(quant_lightning_indexer=runner))
    query = torch.empty((rows, 32, 128), dtype=torch.float8_e4m3fn)
    query_scale = torch.empty((rows, 32, 2, 2), dtype=torch.float8_e8m0fnu)
    weights = torch.empty((32, rows), dtype=torch.bfloat16).t()
    stride = 2 if strided else 1
    key = torch.empty((8, 128, 1, 128), dtype=query.dtype)[::stride]
    key_scale = torch.empty((8, 128, 1, 2, 2), dtype=query_scale.dtype)[::stride]
    table = torch.arange(8, dtype=torch.int32).view(2, 4)
    starts = torch.tensor([0, span, rows], dtype=torch.int32)
    lengths = torch.tensor([253, 129], dtype=torch.int32)
    inputs = (query, query_scale, weights, key, key_scale, table, starts, lengths)
    result = glm54_sparse_decode.try_catlass_qli(*inputs, 2048, pa128_graph_decode=graph, pa128_eager_pages=2)
    args, kwargs = runner.call_args
    assert result is indices and len(args) == 8
    assert args[1] is key and args[4] is key_scale
    assert args[2].dtype == torch.float32 and args[2].is_contiguous()
    assert args[5] is starts and args[6] is lengths
    assert args[7].shape == (2, 4 if graph else 2)
    assert kwargs == {"topk": 2048, "backend": "catlass_dsl"}
    assert glm54_sparse_decode.try_catlass_qli(*inputs, 8192) is None
    assert glm54_sparse_decode.try_catlass_qli(*inputs[:3], key[:, :64], key_scale[:, :64], *inputs[5:], 2048) is None
    runner.assert_called_once()


def test_qli_chunking_preserves_causal_ends(monkeypatch):
    monkeypatch.setattr(glm54_sparse_decode, "_is_npu", lambda _: True)
    qli = glm54_sparse_decode.qli
    monkeypatch.setattr(qli, "MAX_ROWS", 4)
    runner = Mock(side_effect=lambda q, *args, **kwargs: (q.new_empty((len(q), 1, 2048), dtype=torch.int32), None))
    monkeypatch.setitem(sys.modules, "flashinfer.attention", SimpleNamespace(quant_lightning_indexer=runner))
    fp8, scale = torch.float8_e4m3fn, torch.float8_e8m0fnu
    result = glm54_sparse_decode.try_catlass_qli(
        torch.empty(11, 32, 128, dtype=fp8),
        torch.empty(11, 32, 2, 2, dtype=scale),
        torch.empty(11, 32),
        torch.empty(8, 128, 1, 128, dtype=fp8),
        torch.empty(8, 128, 1, 2, 2, dtype=scale),
        torch.arange(12, dtype=torch.int32).view(3, 4),
        torch.tensor([0, 6, 6, 11]),
        torch.tensor([250, 0, 312]),
        2048,
        prefill_layout=((0, 6, 6, 11), 312),
    )
    assert result.shape == (11, 1, 2048)
    assert [
        (call.args[5].tolist(), call.args[6].tolist(), call.args[7].tolist()) for call in runner.call_args_list
    ] == [
        ([0, 4], [248], [[0, 1, 2]]),
        ([0, 2], [250], [[0, 1, 2]]),
        ([0, 4], [311], [[8, 9, 10]]),
        ([0, 1], [312], [[8, 9, 10]]),
    ]


@pytest.mark.parametrize("width", [4, 6])
def test_qsfa_translation_lifetime(monkeypatch, width):
    from vllm_ascend.attention import sfa_v1

    monkeypatch.setattr(sfa_v1, "get_cos_and_sin_mla", lambda *args, **kwargs: (None, None))
    builder = SimpleNamespace(
        kernel_block_size=128,
        nope=False,
        use_rope=True,
        use_pcp=False,
        decode_threshold=width,
        _use_catlass_dcp=False,
        _use_catlass_csa=False,
        _use_catlass_qsfa=True,
        _use_catlass_pcp_prefill=False,
        _catlass_qsfa_requested=True,
        _catlass_csa_requested=False,
        model_config=Mock(),
        attn_mask_builder=Mock(),
        metadata_cls=sfa_v1.AscendSFAMetadata,
    )

    def build(span, draft_index=None):
        batch = _metadata(span, 131072)
        batch.block_table_tensor = torch.zeros((2, 1024), dtype=torch.int32)
        batch.positions = torch.arange(2 * span)
        return AscendSFAMetadataBuilder._build(builder, batch, draft_index).catlass_qsfa_translation

    first = build(width)
    assert first is not None and build(width) is not first
    assert build(width, draft_index=0) is None
    assert build(width + 1) is None
    builder._use_catlass_qsfa = False
    assert build(width) is None


@pytest.mark.parametrize("offsets", [(0, 1), (0, 4), (0, 6), (0, 4, 8), (0, 6, 12), (0, 1, 4, 9)])
def test_qsfa_fused_kernel_follows_logical_topk_writes(monkeypatch, offsets):
    monkeypatch.setattr(glm54_sparse_decode, "_is_npu", lambda _: True)
    monkeypatch.setattr(glm54_sparse_decode, "_is_eager_npu", lambda _: False)
    rows, batch = offsets[-1], len(offsets) - 1
    metadata = SimpleNamespace(
        block_table=torch.arange(2 * batch, dtype=torch.int32).view(batch, 2),
        query_start_loc=torch.tensor(offsets, dtype=torch.int32),
        catlass_qsfa_query_offsets=offsets,
        catlass_qsfa_translation=glm54_sparse_decode.QSFATranslation(),
        uses_pcp_sharded_layout=False,
    )
    lengths = torch.full((batch,), 256, dtype=torch.int32)
    q = torch.zeros(rows, 8, 576, dtype=torch.bfloat16)
    cache = torch.empty(2 * batch, 128, 1, 656, dtype=torch.float8_e4m3fn)
    buffer = torch.empty(rows + 1, 2048, dtype=torch.int32)
    impl = SimpleNamespace(
        use_index_cache=True,
        _is_mtp_layer=False,
        skip_topk=False,
        topk_indices_buffer=buffer,
        enable_sparse_sfa_turboquant=False,
        qk_rope_head_dim=64,
        scale=0.0625,
    )
    output = torch.zeros(rows, 64, 512, dtype=torch.bfloat16)
    kernel = Mock(return_value=(output, None))
    monkeypatch.setitem(
        sys.modules, "flashinfer", SimpleNamespace(glm_v5=SimpleNamespace(quant_sparse_flash_attention=kernel))
    )

    def attend(indices, kv=cache, meta=metadata, lens=lengths):
        # GLM mRoPE takes a fresh shallow metadata copy in every layer.
        result = AscendSFAImpl._execute_sparse_flash_attention_process(
            impl, q[..., :512], q[..., 512:], (kv,), indices, copy(meta), meta.query_start_loc[1:], lens
        )
        args, kwargs = kernel.call_args
        assert args[1] is kv and args[3] is meta.block_table and args[4] is lens
        assert kwargs["cu_seqlens_q"] is meta.query_start_loc
        torch.testing.assert_close(args[2], indices)
        return result

    other_kv = torch.empty_like(cache)
    for token in (7, 19):
        logical = torch.full((rows, 1, 2048), token, dtype=torch.int32)
        impl.skip_topk = False
        AscendSFAImpl._update_indexcache_topk_indices(impl, logical, metadata.catlass_qsfa_translation)
        assert metadata.catlass_qsfa_translation.slots is None
        attend(logical)
        assert metadata.catlass_qsfa_translation.slots is None
        impl.skip_topk = True
        for _ in range(3):
            attend(AscendSFAImpl._get_indexcache_topk_indices(impl, rows), other_kv)
            torch.testing.assert_close(kernel.call_args.args[2], logical)
        assert torch.equal(buffer[:rows], logical[:, 0])
    assert kernel.call_count == 8

    # Each new layout must reach the fused operator with its current inputs.
    reused = AscendSFAImpl._get_indexcache_topk_indices(impl, rows)
    attend(reused, cache[:-1])
    attend(reused, lens=lengths.clone())
    for attr in ("block_table", "query_start_loc"):
        changed = copy(metadata)
        setattr(changed, attr, getattr(changed, attr).clone())
        attend(reused, meta=changed)
    attend(reused.clone())
    impl.topk_indices_buffer = buffer.clone()
    attend(AscendSFAImpl._get_indexcache_topk_indices(impl, rows))
    impl.topk_indices_buffer = buffer
    AscendSFAImpl._update_indexcache_topk_indices(impl, logical, metadata.catlass_qsfa_translation)
    attend(reused)
    assert kernel.call_count == 15
    for call in kernel.call_args_list[8:]:
        assert torch.equal(call.args[2], logical)


def test_catlass_qsfa_model_attention_fake_dispatch():
    from torch.fx.experimental.proxy_tensor import make_fx

    from vllm_ascend.ops.cutlass.qsfa.model_attention import model_attention

    q = torch.empty((4, 64, 576), dtype=torch.bfloat16)
    kv = torch.empty((2, 128, 1, 656), dtype=torch.uint8)
    indices = torch.empty((4, 2048), dtype=torch.int32)
    table = torch.empty((2, 1), dtype=torch.int32)
    lengths = torch.empty((2,), dtype=torch.int32)
    inputs = (q, kv, indices, table, lengths)
    graph = make_fx(lambda *args: model_attention(*args, 0.0625), tracing_mode="fake")(*inputs)
    node = next(node for node in graph.graph.nodes if node.target == torch.ops.qsfa.model_attention.default)
    assert node.meta["val"].shape == (4, 64, 512)
    assert node.meta["val"].dtype == torch.bfloat16


def test_qsfa_shared_translation_is_explicit_in_graph():
    from torch.fx.experimental.proxy_tensor import make_fx

    from vllm_ascend.ops.cutlass.qsfa.model_attention import shared_model_attention

    def group(q, kv, indices, table, lengths, starts):
        args = table, lengths, 0.0625, starts, (0, 1, 4)
        a, slots = shared_model_attention(q, kv, indices, *args, mapped=False)
        b, _ = shared_model_attention(q, kv, slots, *args, mapped=True)
        return a, b

    graph = make_fx(group, tracing_mode="fake")(
        torch.empty((4, 64, 576), dtype=torch.bfloat16),
        torch.empty((2, 128, 1, 656), dtype=torch.uint8),
        torch.empty((4, 1, 2048), dtype=torch.int32),
        torch.empty((2, 1), dtype=torch.int32),
        torch.empty((2,), dtype=torch.int32),
        torch.empty((3,), dtype=torch.int32),
    )
    producer, reader = [n for n in graph.graph.nodes if n.target == torch.ops.qsfa._shared_model_attention.default]
    assert reader.args[2].args == (producer, 1)
    assert reader.args[2].meta["val"].shape == (4, 2056)
    assert reader.meta["val"][1] is None


@pytest.mark.parametrize("for_graph", [False, True])
def test_hisparse_qsfa_gather_fuses_the_deferred_refill(monkeypatch, for_graph):
    from vllm_ascend.attention.glm54_sparse_decode import try_hisparse_qsfa_gather

    module_name = "vllm_ascend.ops.cutlass.qsfa_gather_kernel"
    module = ModuleType(module_name)
    result = torch.empty((2, 8, 512), dtype=torch.bfloat16)
    module.run_full_miss_fused = Mock(return_value=result)
    monkeypatch.setitem(sys.modules, module_name, module)
    monkeypatch.setattr(glm54_sparse_decode, "_is_eager_npu", lambda query: not for_graph)
    monkeypatch.setattr(glm54_sparse_decode, "_is_npu", lambda query: True)
    slab = torch.empty((2, 2, 128, 656), dtype=torch.float8_e4m3fn)
    hot = slab[:, 1]
    physical = torch.full((2, 2048), -1, dtype=torch.int32)
    physical[:, 0] = 256  # Two queries read one cold row.
    host = torch.empty((512, 656), dtype=torch.float8_e4m3fn)
    source = torch.full_like(physical, -1)
    destination = torch.full_like(physical, -1)
    source[0, 0] = 71
    destination[0, 0] = 128
    plan = host, hot, source, destination, torch.tensor([1, 0], dtype=torch.int32)
    host_mapping = Mock()
    host_mapping.address_of.return_value = 12345
    packed_source = torch.full_like(physical, -1)
    packed_source[:, 0] = 71
    packed_target = torch.full_like(physical, -1)
    packed_target[0, 0] = 256
    packed_counts = torch.tensor([1, 1], dtype=torch.int32)
    valid_counts = torch.tensor([127, 2048], dtype=torch.int32) if for_graph else None
    ops = Mock(host_mapping=host_mapping)
    native_attention = Mock()
    query = torch.empty((2, 8, 512), dtype=torch.bfloat16)
    rope = torch.empty((2, 8, 64), dtype=torch.bfloat16)

    assert (
        try_hisparse_qsfa_gather(
            query,
            rope,
            hot,
            physical,
            plan,
            ops,
            native_attention,
            None,
            0.0625,
            refill_inputs=(packed_source, packed_target, packed_counts),
            for_graph=for_graph,
            valid_counts=valid_counts,
            num_valid_rows=torch.tensor([2], dtype=torch.int32),
        )
        is result
    )

    ops.hisparse_gather_compact.assert_not_called()
    native_attention.assert_not_called()
    args, kwargs = module.run_full_miss_fused.call_args
    assert args[1:3] == (12345, 512)
    host_mapping.address_of.assert_called_once_with(host)
    assert kwargs["fast_launch"] is not for_graph
    assert kwargs["valid_counts"] is valid_counts
    assert args[3].shape == (3, 128, 1, 656)
    assert args[3].is_contiguous() and args[3].data_ptr() == hot.data_ptr()
    assert args[4][:, 0].tolist() == [71, 71]
    assert args[5][:, 0].tolist() == [256, -1]
    assert kwargs["miss_counts"].tolist() == [1, 1]


@pytest.mark.parametrize("supported", [True, False])
def test_hisparse_qsfa_graph_masks_only_on_fallback(monkeypatch, supported):
    module_name = "vllm_ascend.ops.cutlass.qsfa_gather_kernel"
    module = ModuleType(module_name)
    result = torch.ones((2, 64, 512), dtype=torch.bfloat16)
    result[-1] = 0
    module.try_gather_qsfa_decode = Mock(return_value=result if supported else None)
    module.run_full_miss_fused = Mock(return_value=torch.ones_like(result))
    monkeypatch.setitem(sys.modules, module_name, module)
    monkeypatch.setattr(glm54_sparse_decode, "_is_npu", lambda query: True)
    q = torch.zeros((2, 64, 512), dtype=torch.bfloat16)
    rope = torch.zeros((2, 64, 64), dtype=torch.bfloat16)
    hot = torch.empty((1, 128, 656), dtype=torch.float8_e4m3fn)
    source = torch.zeros((2, 2048), dtype=torch.int32)
    dest = source.clone()
    misses = torch.zeros(2, dtype=torch.int32)
    live = torch.tensor([1], dtype=torch.int32)
    ops = Mock(host_mapping=Mock(address_of=Mock(return_value=1234)))
    actual = glm54_sparse_decode.try_hisparse_qsfa_gather(
        q,
        rope,
        hot,
        dest,
        (hot.view(-1, 656),),
        ops,
        None,
        None,
        0.0625,
        refill_inputs=(source, dest, misses),
        for_graph=True,
        num_valid_rows=live,
    )
    module.try_gather_qsfa_decode.assert_called_once()
    args = module.try_gather_qsfa_decode.call_args.args
    assert args[0] is q and args[1] is rope
    assert args[5] is source and args[6] is dest and args[7] is misses and args[8] is live
    if supported:
        assert actual is result
        module.run_full_miss_fused.assert_not_called()
    else:
        module.run_full_miss_fused.assert_called_once()
        assert module.run_full_miss_fused.call_args.args[0].shape == (2, 64, 576)
    torch.testing.assert_close(actual, result)


def test_hisparse_gather_pass_replaces_refill_and_attention():
    from torch.fx import symbolic_trace

    from vllm_ascend.attention import glm54_sparse_decode as sparse

    unfused = symbolic_trace(sparse._hisparse_refill_then_qsfa)
    targets = [node.target for node in unfused.graph.nodes if node.op == "call_function"]
    assert targets == [sparse._refill_hisparse_cache, sparse._native_hisparse_qsfa]

    compiled = sparse.compile_hisparse_gather_qsfa()
    targets = [node.target for node in compiled.graph.nodes if node.op == "call_function"]
    assert targets == [sparse._run_hisparse_gather_qsfa]
    assert sparse.compile_hisparse_gather_qsfa() is compiled
