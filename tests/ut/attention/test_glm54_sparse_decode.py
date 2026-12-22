# SPDX-License-Identifier: Apache-2.0

import sys
from copy import copy
from dataclasses import replace
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.config.compilation import CUDAGraphMode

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
    module_name = "vllm_ascend.ops.cutlass.qsfa.updated.qsfa_group_wide"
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


def test_pa128_eager_accepts_1m_context():
    from vllm_ascend.ops.cutlass.quant_lightning_indexer_v2.kernels.pa128 import host_variant

    assert host_variant((2048,), (1_048_576,)) == "prefill"
    assert host_variant((6,), (1_048_576,)) == "decode"
    assert host_variant((4, 4), (512, 1_048_576)) == "decode"
    assert host_variant((3, 3), (3, 2048)) == "decode"
    assert host_variant((4, 6), (8192, 1_048_576)) is None
    assert host_variant((6, 2048), (8192, 1_048_576)) is None
    assert host_variant((2048,), (1_048_577,)) is None


def test_hisparse_physical_slots_do_not_dispatch_catlass(monkeypatch):
    from vllm_ascend.attention.sfa_hisparse import AscendHiSparseImpl

    monkeypatch.setattr(glm54_sparse_decode, "_is_npu", lambda _: True)
    module_name = "vllm_ascend.ops.cutlass.qsfa.model_attention"
    kernel = Mock()
    monkeypatch.setattr(module_name + ".model_attention", kernel)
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


@pytest.mark.parametrize("page_size", [64, 128])
@pytest.mark.parametrize("fp32_qk", [False, True])
def test_catlass_qli_device_dispatch_preserves_qk_precision(monkeypatch, page_size, fp32_qk):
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
        query, query_scale, weights, key, key_scale, table, offsets, lengths, 2048, fp32_qk=fp32_qk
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
    assert kwargs["fp32_qk"] is fp32_qk


@pytest.mark.parametrize("fp32", [True, False])
def test_catlass_qli_strided_eager_reads_live_pa128_lengths(monkeypatch, fp32):
    monkeypatch.setattr(glm54_sparse_decode, "_is_npu", lambda _: True)
    monkeypatch.setattr(glm54_sparse_decode, "_is_eager_npu", lambda _: True)
    monkeypatch.setattr(glm54_sparse_decode.torch.npu, "is_current_stream_capturing", lambda: False)
    module_name = "vllm_ascend.ops.cutlass.quant_lightning_indexer_v2.kernels.pa128.operator"
    kernel = ModuleType(module_name)
    indices = torch.empty((2, 1, 2048), dtype=torch.int32)
    kernel.run_graph_decode = Mock(return_value=indices)
    monkeypatch.setitem(sys.modules, module_name, kernel)

    query = torch.empty((2, 32, 128), dtype=torch.float8_e4m3fn)
    query_scale = torch.empty((2, 32, 2, 2), dtype=torch.float8_e8m0fnu)
    weights = torch.empty((2, 32), dtype=torch.float32)
    key = torch.empty((6, 128, 1, 128), dtype=torch.float8_e4m3fn)[::2]
    key_scale = torch.empty((6, 128, 1, 2, 2), dtype=torch.float8_e8m0fnu)[::2]
    table = torch.zeros((2, 5), dtype=torch.int32)
    starts = torch.tensor([0, 1, 2], dtype=torch.int32)
    lengths = torch.tensor([235, 97], dtype=torch.int32)
    result = glm54_sparse_decode.try_catlass_qli(
        query, query_scale, weights, key, key_scale, table, starts, lengths, 2048, pa128_eager_pages=2, fp32_qk=fp32
    )
    assert result is indices
    kernel.run_graph_decode.assert_called_once()
    assert kernel.run_graph_decode.call_args.kwargs["fp32_qk"] is fp32
    args = kernel.run_graph_decode.call_args.args
    assert args[1] is key and args[4] is key_scale
    torch.testing.assert_close(args[5], table[:, :2])
    assert args[6] is lengths


@pytest.mark.parametrize(
    "mode,draft,capturing,expected",
    [
        (CUDAGraphMode.NONE, False, False, True),
        (CUDAGraphMode.NONE, False, True, False),
        (CUDAGraphMode.PIECEWISE, True, False, True),
        (CUDAGraphMode.PIECEWISE, True, True, False),
        (CUDAGraphMode.PIECEWISE, False, False, False),
        (CUDAGraphMode.FULL, True, False, False),
    ],
)
def test_dynamic_qli_uses_only_uncaptured_eager_or_piecewise_draft(monkeypatch, mode, draft, capturing, expected):
    context = SimpleNamespace(
        cudagraph_runtime_mode=mode,
        additional_kwargs={"is_draft_model_prefill": draft},
    )
    monkeypatch.setattr(glm54_sparse_decode, "get_forward_context", lambda: context)
    monkeypatch.setattr(glm54_sparse_decode.torch.npu, "is_current_stream_capturing", lambda: capturing)
    query = Mock(device=SimpleNamespace(type="npu"))

    assert glm54_sparse_decode._can_run_dynamic_qli_prefill(query) is expected
    assert glm54_sparse_decode._can_run_dynamic_qli_prefill(Mock(device=SimpleNamespace(type="cpu"))) is False


@pytest.mark.parametrize("dynamic_supported", [False, True])
def test_catlass_qli_fp32_prefill_uses_local_pcp_layout(monkeypatch, dynamic_supported):
    monkeypatch.setattr(glm54_sparse_decode, "_is_npu", lambda _: True)
    monkeypatch.setattr(glm54_sparse_decode, "_is_eager_npu", lambda _: True)
    module_name = "vllm_ascend.ops.cutlass.quant_lightning_indexer_v2.quant_lightning_indexer_v2_single"
    kernel = ModuleType(module_name)
    indices = torch.empty((12, 1, 2048), dtype=torch.int32)
    launch = Mock(return_value=(indices, None))
    kernel.prepare_qli_v2_pcp_prefill = Mock(return_value=launch if dynamic_supported else None)
    kernel.quant_lightning_indexer_v2_single = Mock(return_value=(indices, None))
    monkeypatch.setitem(sys.modules, module_name, kernel)

    query = torch.empty((12, 32, 128), dtype=torch.float8_e4m3fn)
    query_scale = torch.empty((12, 32, 2, 2), dtype=torch.float8_e8m0fnu)
    weights = torch.empty((12, 32), dtype=torch.float32)
    key = torch.empty((5, 128, 1, 128), dtype=torch.float8_e4m3fn)
    key_scale = torch.empty((5, 128, 1, 2, 2), dtype=torch.float8_e8m0fnu)
    table = torch.zeros((2, 5), dtype=torch.int32)
    starts = torch.tensor([0, 8, 12], dtype=torch.int32)
    lengths = torch.tensor([137, 459], dtype=torch.int32)
    layout = ((0, 8, 12), 512)
    result = glm54_sparse_decode.try_catlass_qli(
        query,
        query_scale,
        weights,
        key,
        key_scale,
        table,
        starts,
        lengths,
        2048,
        prefill_layout=layout,
        fp32_qk=True,
    )

    assert result is indices
    args, _ = kernel.prepare_qli_v2_pcp_prefill.call_args
    assert args[5] is table and args[6] is starts and args[7] is lengths and args[8] == layout
    if dynamic_supported:
        launch.assert_called_once()
        kernel.quant_lightning_indexer_v2_single.assert_not_called()
    else:
        _, kwargs = kernel.quant_lightning_indexer_v2_single.call_args
        assert kwargs["fp32_qk"]
        assert kwargs["cu_seqlens_q"] is starts and kwargs["seqused_k"] is lengths


@pytest.mark.parametrize("query_len", [3, 4, 6])
@pytest.mark.parametrize(
    "pa128_graph,table_pages,context,eligible",
    [
        (True, 2, 253, True),
        (False, 2, 253, True),
        (True, 8192, 253, True),
        (True, 8193, 253, False),
        (False, 8192, 900000, True),
        (False, 8196, 1048576, True),
        (False, 8196, 1048577, False),
    ],
)
def test_catlass_qli_strided_cache_dispatch(monkeypatch, pa128_graph, table_pages, context, eligible, query_len):
    monkeypatch.setattr(glm54_sparse_decode, "_is_npu", lambda _: True)
    monkeypatch.setattr(glm54_sparse_decode, "_is_eager_npu", lambda _: not pa128_graph)
    prefix = "vllm_ascend.ops.cutlass.quant_lightning_indexer_v2"
    kernel_name = f"{prefix}.quant_lightning_indexer_v2_single"
    kernel = ModuleType(kernel_name)
    indices = torch.empty((query_len, 1, 2048), dtype=torch.int32)
    kernel.quant_lightning_indexer_v2_single = Mock(return_value=(indices, None))
    monkeypatch.setitem(sys.modules, kernel_name, kernel)
    operator_name = f"{prefix}.kernels.pa128.operator"
    operator = ModuleType(operator_name)
    operator.run_graph_decode = Mock(return_value=indices)
    monkeypatch.setitem(sys.modules, operator_name, operator)
    monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: pa128_graph)

    raw = torch.empty((2, 16896), dtype=torch.uint8)
    key = raw[:, :16384].view(torch.float8_e4m3fn).unflatten(1, (128, 1, 128))
    scale = raw[:, 16384:].view(torch.float8_e8m0fnu).unflatten(1, (128, 1, 2, 2))
    query = torch.empty((query_len, 32, 128), dtype=torch.float8_e4m3fn)
    query_scale = torch.empty((query_len, 32, 2, 2), dtype=torch.float8_e8m0fnu)
    weights = torch.empty((query_len, 32), dtype=torch.float32)
    table = torch.zeros((1, table_pages), dtype=torch.int32)
    lengths = torch.tensor([context], dtype=torch.int32)
    metadata = SimpleNamespace(
        num_reqs=1,
        causal=True,
        num_input_tokens=query_len,
        num_actual_tokens=query_len,
        seq_lens_cpu_is_exact=True,
        seq_lens_cpu=lengths,
        query_start_loc_cpu=torch.tensor([0, query_len], dtype=torch.int32),
    )
    host_lengths = glm54_sparse_decode.get_catlass_qli_host_lengths(metadata, decode_query_len=query_len)
    result = glm54_sparse_decode.try_catlass_qli(
        query,
        query_scale,
        weights,
        key,
        scale,
        table,
        None,
        lengths,
        2048,
        host_lengths=host_lengths,
        pa128_graph_decode=pa128_graph,
    )
    if not eligible:
        assert result is None
        operator.run_graph_decode.assert_not_called()
        kernel.quant_lightning_indexer_v2_single.assert_not_called()
    elif pa128_graph:
        assert result is indices
        args, _ = operator.run_graph_decode.call_args
        assert args[1] is key and args[4] is scale and args[6] is lengths
        assert args[5].shape[1] == table_pages
        kernel.quant_lightning_indexer_v2_single.assert_not_called()
    else:
        assert result is indices
        args, kwargs = kernel.quant_lightning_indexer_v2_single.call_args
        assert args[1] is key and args[4] is scale
        assert kwargs["block_table"].shape[1] == (context + 127) // 128
        assert kwargs["query_lengths"] == (query_len,) and kwargs["key_lengths"] == (context,)
        operator.run_graph_decode.assert_not_called()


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
def test_qsfa_translation_follows_topk_writes(monkeypatch, offsets):
    from vllm_ascend.ops.cutlass.qsfa import model_attention

    monkeypatch.setattr(glm54_sparse_decode, "_is_npu", lambda _: True)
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
    calls = []

    def shared(query, kv, indices, *args, mapped):
        calls.append((kv, indices, mapped))
        return output, None if mapped else indices + 128

    fallback = Mock(return_value=output)
    monkeypatch.setattr(model_attention, "shared_model_attention", shared)
    monkeypatch.setattr(model_attention, "model_attention", fallback)

    def attend(indices, kv=cache, meta=metadata, lens=lengths):
        # GLM mRoPE takes a fresh shallow metadata copy in every layer.
        return AscendSFAImpl._execute_sparse_flash_attention_process(
            impl, q[..., :512], q[..., 512:], (kv,), indices, copy(meta), meta.query_start_loc[1:], lens
        )

    other_kv = torch.empty_like(cache)
    for token in (7, 19):
        logical = torch.full((rows, 1, 2048), token, dtype=torch.int32)
        impl.skip_topk = False
        AscendSFAImpl._update_indexcache_topk_indices(impl, logical, metadata.catlass_qsfa_translation)
        assert metadata.catlass_qsfa_translation.slots is None
        attend(logical)
        slots = metadata.catlass_qsfa_translation.slots
        assert torch.equal(slots, logical + 128)
        impl.skip_topk = True
        for _ in range(3):
            attend(AscendSFAImpl._get_indexcache_topk_indices(impl, rows), other_kv)
            assert calls[-1][0] is other_kv and calls[-1][1] is slots
        assert torch.equal(buffer[:rows], logical[:, 0])
    assert [mapped for _, _, mapped in calls] == [False, True, True, True] * 2
    fallback.assert_not_called()

    # Changed layout, a non-aliasing TopK, and a producer falling back before
    # QSFA must all translate the logical indices through the original path.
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
    assert len(calls) == 8 and fallback.call_count == 7
    for call in fallback.call_args_list:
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
    assert reader.args[2].meta["val"].shape == (4, 1, 2048)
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
