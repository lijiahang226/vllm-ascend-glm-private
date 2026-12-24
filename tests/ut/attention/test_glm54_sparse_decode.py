# SPDX-License-Identifier: Apache-2.0

import sys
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
    get_catlass_qsfa_query_offsets,
    get_qli_capacity,
    is_uniform_decode,
    qsfa_fits_page_table,
    supports_glm54_sparse_decode,
)
from vllm_ascend.attention.sfa_v1 import AscendSFAImpl, AscendSFAMetadataBuilder
from vllm_ascend.attention.utils import AscendCommonAttentionMetadata
from vllm_ascend.utils import vllm_version_is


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
    qsfa = AscendFusionConfig(fusion_ops_tilelang_qsfa=True)
    qli = AscendFusionConfig(fusion_ops_tilelang_qli=True)
    assert not (default.fusion_ops_tilelang_qsfa or default.fusion_ops_tilelang_qli)
    assert not default.fusion_ops_catlass_qsfa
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
    assert get_catlass_qsfa_query_offsets(_metadata(6, 163841), 1281) is None


@pytest.mark.parametrize("width", [1055, CATLASS_QSFA_TABLE_WIDTH + 1])
def test_catlass_graph_capture_checks_full_table_capacity(width):
    metadata = SimpleNamespace(block_table=torch.empty(2, width), catlass_qsfa_query_offsets=(0, 6, 12))
    builder = SimpleNamespace(build=Mock(return_value=metadata))
    result = AscendSFAMetadataBuilder.build_for_cudagraph_capture(builder, _metadata(6, 1))
    assert result.catlass_qsfa_query_offsets == ((0, 6, 12) if width <= CATLASS_QSFA_TABLE_WIDTH else None)


@pytest.mark.parametrize("eager", [True, False])
def test_pass1_routes_catlass_qsfa_in_eager_and_graph_modes(monkeypatch, eager):
    monkeypatch.setattr(glm54_sparse_decode, "_is_npu", lambda _: True)
    monkeypatch.setattr(glm54_sparse_decode, "_is_eager_npu", lambda _: eager)
    output = torch.empty(3, 64, 512, dtype=torch.bfloat16)
    module_name = "vllm_ascend.ops.cutlass.mixed_quant_sparse_flash_mla_quant_mode2"
    kernel = ModuleType(module_name)
    kernel.run = Mock(return_value=(output, None))
    monkeypatch.setitem(sys.modules, module_name, kernel)
    fallback = Mock(return_value=output)
    monkeypatch.setattr("vllm_ascend.attention.sfa_v1.DeviceOperator.execute_sparse_flash_attention_process", fallback)
    impl = SimpleNamespace(enable_sparse_sfa_turboquant=False, qk_rope_head_dim=64, scale=0.0625)
    q_latent = torch.randn_like(output)
    q_rope = torch.randn(3, 64, 64, dtype=torch.bfloat16)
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

    assert result is output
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
        assert kernel.run.call_count == 1
        fallback.assert_called_once()


@pytest.mark.parametrize("length", [0, 1, 127, 2047, 2048, 16383, 16384, 16385, 921600, 921601])
@pytest.mark.parametrize("query_tokens", [1, 5, 6, 8])
def test_qli_accepts_variable_history_and_query_counts(length, query_tokens):
    metadata = _metadata(query_tokens, length)
    assert get_qli_capacity(metadata) == length
    # An async scheduler's CPU upper bound need not be the exact device length.
    assert get_qli_capacity(replace(metadata, seq_lens_cpu_is_exact=False)) == length
    assert get_qli_capacity(replace(metadata, seq_lens_cpu_upper_bound=torch.tensor([0, length]))) == length
    ragged = replace(metadata, query_start_loc_cpu=torch.tensor([0, 1, query_tokens * 2]))
    assert get_qli_capacity(ragged) == length


@pytest.mark.parametrize("batch", [1, 64, 65, 100, 101, 128, 256, 512])
def test_qli_batch_capacity(batch):
    metadata = replace(
        _metadata(1, 257),
        num_reqs=batch,
        num_actual_tokens=batch,
        num_input_tokens=batch,
        query_start_loc_cpu=torch.arange(batch + 1),
        seq_lens_cpu_upper_bound=torch.full((batch,), 257),
    )
    assert get_qli_capacity(metadata) == 257


@pytest.mark.parametrize(
    "changes",
    [
        {"num_input_tokens": 9},
        {"attn_state": AscendAttentionState.ChunkedPrefill},
        {"causal": False},
        {"is_prefilling": torch.tensor([True, False])},
        {"seq_lens_cpu_upper_bound": None, "seq_lens_cpu_is_exact": False},
        {"seq_lens_cpu_upper_bound": torch.tensor([1, -1])},
        {"query_start_loc_cpu": torch.tensor([0, 11, 10])},
        {"query_start_loc_cpu": torch.tensor([1, 5, 10])},
        {"query_start_loc_cpu": torch.tensor([0, 5, 9])},
    ],
)
def test_qli_rejects_incompatible_metadata(changes):
    assert get_qli_capacity(replace(_metadata(5, 2049), **changes)) is None


@pytest.mark.parametrize("batch", [2, 101, 256])
@pytest.mark.parametrize("graph_mode", [False, True])
def test_qli_routes_live_metadata_and_shrinks_active_capacity(monkeypatch, batch, graph_mode):
    monkeypatch.setattr(glm54_sparse_decode, "_is_npu", lambda _: True)
    monkeypatch.setattr(glm54_sparse_decode, "_is_eager_npu", lambda _: not graph_mode)
    monkeypatch.setattr(torch.npu, "current_stream", lambda _: None)
    workspace = SimpleNamespace(qli=None)
    monkeypatch.setattr(glm54_sparse_decode, "_workspace", lambda _: workspace)
    monkeypatch.setattr(glm54_sparse_decode, "_graph_workspace", lambda _: workspace)
    module_name = "vllm_ascend.ops.tilelang.qli"
    module = ModuleType(module_name)
    output = torch.empty(batch * 2, 1, 2048, dtype=torch.int32)
    module.Indexer = Mock(side_effect=lambda length: Mock(length=length, return_value=output))
    monkeypatch.setitem(sys.modules, module_name, module)
    q = torch.empty(batch * 2, 32, 128, dtype=torch.float8_e4m3fn)
    scales, weights = torch.ones(batch * 2, 32), torch.ones(batch * 2, 32)
    key = torch.empty(8, 128, 1, 128, dtype=torch.float8_e4m3fn)
    key_scale = torch.ones(8, 128, 1, 1)
    table = torch.zeros(batch, 129, dtype=torch.int32)
    starts = torch.arange(batch + 1, dtype=torch.int64) * 2
    for length in [16385, 129, 4097]:
        lengths = torch.full((batch,), length, dtype=torch.int64)
        result = glm54_sparse_decode.try_qli(
            q,
            scales,
            q.shape,
            weights,
            key,
            key_scale,
            table,
            length,
            2048,
            query_start_loc=starts,
            seq_lens=lengths,
        )
        assert result is output and workspace.qli.length == length
        _, kwargs = workspace.qli.call_args
        torch.testing.assert_close(kwargs["query_start_loc"], starts.int())
        torch.testing.assert_close(kwargs["seq_lens"], lengths.int())
    module.Indexer.assert_called_once_with(16385)


def test_qli_uses_exact_cpu_lengths_when_no_upper_bound_is_available():
    assert get_qli_capacity(replace(_metadata(1, 257), seq_lens_cpu_upper_bound=None)) == 257


@pytest.mark.parametrize("page_size", [64, 128, 256])
@pytest.mark.parametrize("padded_requests", [False, True])
def test_qli_capture_uses_full_capacity_and_accepts_padding(page_size, padded_requests):
    common = replace(
        _metadata(1, 1),
        num_input_tokens=4,
        block_table_tensor=torch.empty((2, 129), dtype=torch.int32),
        query_start_loc_cpu=torch.tensor([0, 1, 4 if padded_requests else 2]),
        seq_lens_cpu_upper_bound=None,
        seq_lens_cpu_is_exact=False,
    )
    assert get_qli_capacity(common, graph_capture=True, page_size=page_size) == 129 * page_size
    assert get_qli_capacity(common) is None


def test_qli_indexer_capture_builder_sets_replay_capacity():
    from vllm_ascend.attention.indexer import AscendSFAIndexerMetadataBuilder

    common = replace(_metadata(1, 1), block_table_tensor=torch.empty((2, 1024), dtype=torch.int32))
    built = SimpleNamespace(tilelang_qli_capacity=None)
    builder = SimpleNamespace(
        _use_tilelang_qli=True,
        kernel_block_size=128,
        _build=Mock(return_value=built),
        _metadata_buffer_key=Mock(return_value="capture"),
    )
    result = AscendSFAIndexerMetadataBuilder.build_for_graph_capture(builder, common)
    assert result.tilelang_qli_capacity == 131072
    builder.build = Mock(return_value=result)
    assert AscendSFAIndexerMetadataBuilder.build_for_cudagraph_capture(builder, common) is result
    builder.build.assert_called_once_with(0, common)


@pytest.mark.parametrize(
    "enabled,pages,eager,hits",
    [(True, 3, False, True), (False, 3, True, False), (True, 1281, False, False), (True, 1281, True, True)],
)
def test_hisparse_catlass_decode_uses_resolved_rows(monkeypatch, enabled, pages, eager, hits):
    from vllm_ascend.attention.sfa_hisparse import AscendHiSparseImpl

    monkeypatch.setattr(glm54_sparse_decode, "_is_npu", lambda _: True)
    monkeypatch.setattr(glm54_sparse_decode, "_is_eager_npu", lambda _: eager)
    name = "vllm_ascend.ops.cutlass.mixed_quant_sparse_flash_mla_quant_mode2"
    kernel = ModuleType(name)
    query = torch.zeros(3, 64, 512, dtype=torch.bfloat16)
    kernel.run = Mock(return_value=(query, None))
    monkeypatch.setitem(sys.modules, name, kernel)
    impl = Mock(enable_sparse_sfa_c8=True, has_kv_reuse_cache=True, on_hisparse_decode_selected=None, scale=0.0625)
    cache = torch.empty(pages, 128, 656, dtype=torch.float8_e4m3fn)
    impl.index_group.physical_kv_cache.return_value = cache
    ops = impl.hisparse_cache.runtime.cache_ops
    ops.attention_capacity = pages * 128
    ops.attention_lengths = torch.arange(4, dtype=torch.int32), torch.tensor([pages * 128], dtype=torch.int32)
    logical = torch.zeros(3, 2048, dtype=torch.int32)
    slots = torch.full_like(logical, -1)
    slots[:2, 0] = (pages - 1) * 128 + 1
    resolver = impl.hisparse_cache.swap_in if vllm_version_is("0.35.0") else impl.hisparse_cache.resolve_residency
    resolver.return_value = slots
    impl._attention_physical.return_value = query
    offsets = (0, 1, 3)
    metadata = SimpleNamespace(
        num_prefills=0,
        num_decode_tokens=3,
        block_size=128,
        req_id_per_token=torch.tensor([0, 1, 1]),
        query_start_loc=torch.tensor(offsets, dtype=torch.int32),
        catlass_qsfa_query_offsets=offsets if enabled else None,
        use_tilelang_qsfa=True,
    )
    out = AscendHiSparseImpl._execute_sparse_flash_attention_process(
        impl, query, query[..., :64], (), logical, metadata, None, None
    )
    assert out is query and impl._loop_decode_kv[1] is slots
    assert impl._attention_physical.call_count == int(not hits)
    assert kernel.run.call_count == int(hits)
    if hits:
        args = kernel.run.call_args.kwargs
        assert args["ori_kv"].data_ptr() == cache.data_ptr()
        if pages <= CATLASS_QSFA_TABLE_WIDTH:
            assert args["ori_sparse_indices"].data_ptr() == slots.data_ptr()
            torch.testing.assert_close(args["ori_block_table"], torch.arange(pages, dtype=torch.int32).repeat(2, 1))
        else:
            torch.testing.assert_close(args["ori_block_table"], torch.full((2, 1), pages - 1, dtype=torch.int32))
            torch.testing.assert_close(args["ori_sparse_indices"][:, 0], torch.where(slots >= 0, slots % 128, -1))
        torch.testing.assert_close(args["seqused_ori_kv"], ops.attention_lengths[1].expand(2))
        assert args["ori_mask_mode"] == 0 and args["query_offsets_cpu"] == offsets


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
def test_catlass_compaction_counts_distinct_pages_per_request(extra_page):
    width = CATLASS_QSFA_TABLE_WIDTH
    pages = torch.arange(width, dtype=torch.int32) + 7000
    slots = torch.full((4, 1, 2048), -1, dtype=torch.int32)
    slots[0, 0, :640] = pages[:640] * 128 + 127
    slots[1, 0, :640] = pages[640:] * 128 + 3
    slots[1, 0, -2:] = slots[0, 0, 0]
    slots[2, 0, 0] = 5
    if extra_page:
        slots[1, 0, 640] = (pages[-1] + 1) * 128
    result = glm54_sparse_decode._compact_qsfa_pages(slots, (0, 2, 3, 4), width)
    if extra_page:
        assert result is None
        return
    mapped, table = result
    assert table.shape == (3, width)
    reqs = torch.tensor([0, 0, 1, 2])[:, None, None]
    decoded = table[reqs, mapped.clamp_min(0).long() // 128] * 128 + mapped % 128
    torch.testing.assert_close(torch.where(mapped >= 0, decoded, -1), slots)
