# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.ascend_config import AscendFusionConfig
from vllm_ascend.attention import glm54_sparse_decode
from vllm_ascend.attention.attention_v1 import AscendAttentionState
from vllm_ascend.attention.glm54_sparse_decode import (
    get_fixed_qli_length,
    is_uniform_decode,
    qsfa_fits_page_table,
    supports_glm54_sparse_decode,
)
from vllm_ascend.attention.sfa_v1 import AscendSFAImpl
from vllm_ascend.attention.utils import AscendCommonAttentionMetadata
from vllm_ascend.hisparse.ascend_hisparse_cache_handle import get_residency_resolver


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
    qsfa = AscendFusionConfig(fusion_ops_tilelang_qsfa=True)
    qli = AscendFusionConfig(fusion_ops_tilelang_qli=True)
    assert not (default.fusion_ops_tilelang_qsfa or default.fusion_ops_tilelang_qli)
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


@pytest.mark.parametrize("pcp", [1, 8])
@pytest.mark.parametrize("dcp", [1, 2])
def test_tilelang_sparse_decode_requires_pcp1_dcp1(monkeypatch, pcp, dcp):
    monkeypatch.setattr(glm54_sparse_decode, "is_950", lambda: True)
    config = SimpleNamespace(
        model_config=SimpleNamespace(hf_text_config=SimpleNamespace(model_type="glm_loop_text")),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1, prefill_context_parallel_size=pcp, decode_context_parallel_size=dcp
        ),
    )
    assert supports_glm54_sparse_decode(config) == (pcp == 1 and dcp == 1)


@pytest.mark.parametrize("enabled,eager,rows", [(False, True, 12), (True, False, 12), (True, True, 3)])
def test_pass1_declined_qsfa_uses_original_attention_once(monkeypatch, enabled, eager, rows):
    monkeypatch.setattr(glm54_sparse_decode, "_is_eager_npu", lambda _: eager)
    output = torch.empty(rows, 64, 512, dtype=torch.bfloat16)
    fallback = Mock(return_value=output)
    monkeypatch.setattr("vllm_ascend.attention.sfa_v1.DeviceOperator.execute_sparse_flash_attention_process", fallback)
    impl = SimpleNamespace(enable_sparse_sfa_turboquant=False, qk_rope_head_dim=64, scale=0.0625)
    q_latent = torch.randn_like(output)
    q_rope = torch.randn(rows, 64, 64, dtype=torch.bfloat16)
    cache = torch.empty(2, 128, 1, 656, dtype=torch.float8_e4m3fn)
    indices = torch.zeros(rows, 1, 2048, dtype=torch.int32)
    lengths = torch.tensor([128, 256], dtype=torch.int32)
    metadata = SimpleNamespace(
        block_table=torch.tensor([[0, 1], [1, 0]], dtype=torch.int32),
        query_start_loc=torch.tensor([0, rows // 2, rows], dtype=torch.int32),
        use_tilelang_qsfa=enabled,
    )
    result = AscendSFAImpl._execute_sparse_flash_attention_process(
        impl, q_latent, q_rope, (cache,), indices, metadata, metadata.query_start_loc[1:], lengths
    )
    assert result is output
    fallback.assert_called_once()
    assert fallback.call_args.args[1] is q_latent
    assert fallback.call_args.args[4] is indices


@pytest.mark.parametrize("length", [16384, 921600])
def test_qli_requires_matching_exact_kv_lengths(length):
    metadata = _metadata(5, length)
    assert get_fixed_qli_length(metadata) == length
    assert get_fixed_qli_length(replace(metadata, seq_lens_cpu_is_exact=False)) is None
    assert get_fixed_qli_length(replace(metadata, seq_lens_cpu=torch.tensor([length, length - 1]))) is None
    assert get_fixed_qli_length(replace(metadata, num_input_tokens=15)) is None
    assert get_fixed_qli_length(_metadata(6, length)) is None


@pytest.mark.parametrize("enabled,eager", [(True, True), (True, False), (False, True)])
def test_hisparse_qsfa_preserves_resolved_slots(monkeypatch, enabled, eager):
    from vllm_ascend.attention.sfa_hisparse import AscendHiSparseImpl

    monkeypatch.setattr(glm54_sparse_decode, "_is_eager_npu", lambda _: eager)
    monkeypatch.setattr(torch, "npu", SimpleNamespace(current_stream=lambda _: None), raising=False)
    query = torch.zeros(6, 64, 512, dtype=torch.bfloat16)
    op = Mock(batch=1, return_value=query)
    monkeypatch.setattr(glm54_sparse_decode, "_workspace", lambda _: SimpleNamespace(qsfa=op))
    impl = Mock(
        enable_sparse_sfa_c8=True,
        has_kv_reuse_cache=True,
        on_hisparse_decode_selected=None,
        ascend_hisparse_cache_handle=None,
        scale=0.0625,
    )
    cache = torch.empty(3, 128, 656, dtype=torch.float8_e4m3fn)
    impl.index_group.physical_kv_cache.return_value = cache
    ops = impl.hisparse_cache.runtime.cache_ops
    ops.attention_capacity = 384
    ops.attention_lengths = torch.arange(7, dtype=torch.int32), torch.tensor([384], dtype=torch.int32)
    logical = torch.zeros(6, 2048, dtype=torch.int32)
    slots = torch.full_like(logical, -1)
    slots[:, 0] = 257
    resolver = get_residency_resolver(impl.hisparse_cache)
    resolver.return_value = slots
    impl._attention_physical.return_value = query
    metadata = SimpleNamespace(
        num_prefills=0,
        num_decode_tokens=6,
        block_size=128,
        req_id_per_token=torch.zeros(6, dtype=torch.int32),
        query_start_loc=torch.tensor([0, 6], dtype=torch.int32),
        use_tilelang_qsfa=enabled,
    )
    out = AscendHiSparseImpl._execute_sparse_flash_attention_process(
        impl, query, query[..., :64], (), logical, metadata, None, None
    )
    resolver.assert_called_once()
    assert out is query and impl._loop_decode_kv[1] is slots
    if enabled and eager:
        op.assert_called_once()
        impl._attention_physical.assert_not_called()
        assert op.call_args.args[2].data_ptr() == slots.data_ptr()
    else:
        op.assert_not_called()
        impl._attention_physical.assert_called_once()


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
def test_qsfa_compaction_counts_distinct_pages_per_request(extra_page):
    width = glm54_sparse_decode.QSFA_TABLE_WIDTH
    pages = torch.arange(width, dtype=torch.int32) + 7000
    slots = torch.full((4, 1, 2048), -1, dtype=torch.int32)
    slots[0, 0, :512] = pages[:512] * 128 + 127
    slots[1, 0, :512] = pages[512:] * 128 + 3
    slots[1, 0, -2:] = slots[0, 0, 0]
    slots[2, 0, 0] = 5
    if extra_page:
        slots[1, 0, 512] = (pages[-1] + 1) * 128
    result = glm54_sparse_decode._compact_qsfa_pages(slots, (0, 2, 3, 4), width)
    if extra_page:
        assert result is None
        return
    mapped, table = result
    assert table.shape == (3, width)
    reqs = torch.tensor([0, 0, 1, 2])[:, None, None]
    decoded = table[reqs, mapped.clamp_min(0).long() // 128] * 128 + mapped % 128
    torch.testing.assert_close(torch.where(mapped >= 0, decoded, -1), slots)
