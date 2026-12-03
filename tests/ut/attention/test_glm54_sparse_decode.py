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
    CATLASS_PHYSICAL_TABLE_WIDTH,
    CATLASS_QSFA_TABLE_WIDTH,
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
    builder = SimpleNamespace(build=Mock(return_value=metadata))
    result = AscendSFAMetadataBuilder.build_for_cudagraph_capture(builder, _metadata(6, 1))
    assert result.catlass_qsfa_query_offsets == ((0, 6, 12) if width <= CATLASS_QSFA_TABLE_WIDTH else None)


@pytest.mark.parametrize("eager", [True, False])
@pytest.mark.parametrize("heads", [8, 64])
def test_pass1_routes_catlass_qsfa_in_eager_and_graph_modes(monkeypatch, eager, heads):
    monkeypatch.setattr(glm54_sparse_decode, "_is_npu", lambda _: True)
    monkeypatch.setattr(glm54_sparse_decode, "_is_eager_npu", lambda _: eager)
    output = torch.empty(3, 64, 512, dtype=torch.bfloat16)
    module_name = "vllm_ascend.ops.cutlass.qsfa.qsfa"
    kernel = ModuleType(module_name)
    kernel.run = Mock(return_value=(output, None))
    monkeypatch.setitem(sys.modules, module_name, kernel)
    from vllm_ascend.ops.cutlass.qsfa import model_attention

    # Run the NPU implementation with a mocked kernel and CPU tensors.
    monkeypatch.setattr(model_attention, "model_attention", model_attention._npu)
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
    kernel.run.assert_called_once()
    args, kwargs = kernel.run.call_args
    torch.testing.assert_close(args[0][:, :heads], torch.cat((q_latent, q_rope), dim=-1))
    assert args[0].shape == (3, 64, 576)
    assert not args[0][:, heads:].count_nonzero()
    assert args[1] == 2
    assert kwargs["ori_kv"] is cache
    assert kwargs["ori_sparse_indices"] is indices
    assert kwargs["cu_seqlens_q"] is metadata.query_start_loc
    assert kwargs["seqused_ori_kv"] is lengths
    assert kwargs["query_offsets_cpu"] is offsets
    assert kwargs["ori_mask_mode"] == 3
    assert kwargs["sinks"] is None
    assert not kwargs["packed_causal_topk"]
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


@pytest.mark.parametrize("length", [16384, 921600])
def test_qli_requires_matching_exact_kv_lengths(length):
    metadata = _metadata(5, length)
    assert get_fixed_qli_length(metadata) == length
    assert get_fixed_qli_length(replace(metadata, seq_lens_cpu_is_exact=False)) is None
    assert get_fixed_qli_length(replace(metadata, seq_lens_cpu=torch.tensor([length, length - 1]))) is None
    assert get_fixed_qli_length(replace(metadata, num_input_tokens=15)) is None
    assert get_fixed_qli_length(_metadata(6, length)) is None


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
    impl.hisparse_cache.swap_in.return_value = slots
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
        if pages <= CATLASS_PHYSICAL_TABLE_WIDTH:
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
    width = CATLASS_PHYSICAL_TABLE_WIDTH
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


@pytest.mark.parametrize("page_size", [64, 128])
def test_catlass_qli_dispatch_during_graph_capture(monkeypatch, page_size):
    monkeypatch.setattr(glm54_sparse_decode, "_is_npu", lambda _: True)
    monkeypatch.setattr(glm54_sparse_decode, "_is_eager_npu", lambda _: False)
    module_name = "vllm_ascend.ops.cutlass.quant_lightning_indexer_v2.quant_lightning_indexer_v2_single"
    kernel = ModuleType(module_name)
    indices = torch.empty((6, 1, 2048), dtype=torch.int32)
    kernel.quant_lightning_indexer_v2_single = Mock(return_value=(indices, None))
    monkeypatch.setitem(sys.modules, module_name, kernel)
    query = torch.empty((6, 32, 128), dtype=torch.float8_e4m3fn)
    query_scale = torch.empty((6, 32, 2, 2), dtype=torch.float8_e8m0fnu)
    weights = torch.empty((32, 6), dtype=torch.bfloat16).t()
    key = torch.empty((2, page_size, 1, 128), dtype=torch.float8_e4m3fn)
    key_scale = torch.empty((2, page_size, 1, 2, 2), dtype=torch.float8_e8m0fnu)
    table = torch.tensor([[0, 1]], dtype=torch.int32)
    offsets = torch.tensor([0, 6], dtype=torch.int32)
    lengths = torch.tensor([253], dtype=torch.int32)
    result = glm54_sparse_decode.try_catlass_qli(
        query, query_scale, weights, key, key_scale, table, offsets, lengths, 2048
    )
    if page_size == 64:
        assert result is None
        kernel.quant_lightning_indexer_v2_single.assert_not_called()
        return
    assert result is indices
    kernel.quant_lightning_indexer_v2_single.assert_called_once()
    args, kwargs = kernel.quant_lightning_indexer_v2_single.call_args
    assert args[1] is key and args[4] is key_scale
    assert args[2].is_contiguous() and args[2].dtype == torch.float32
    assert kwargs["cu_seqlens_q"] is offsets and kwargs["seqused_k"] is lengths
    assert kwargs["quant_mode"] == 3 and kwargs["mask_mode"] == 3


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
