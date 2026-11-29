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
    get_catlass_qsfa_query_offsets,
    get_fixed_qli_length,
    is_uniform_decode,
    qsfa_fits_page_table,
)
from vllm_ascend.attention.sfa_v1 import AscendSFAImpl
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


@pytest.mark.parametrize("eager", [True, False])
def test_pass1_routes_catlass_qsfa_only_in_eager_mode(monkeypatch, eager):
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
    if eager:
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
    else:
        kernel.run.assert_not_called()
        fallback.assert_called_once()


@pytest.mark.parametrize("length", [16384, 921600])
def test_qli_requires_matching_exact_kv_lengths(length):
    metadata = _metadata(5, length)
    assert get_fixed_qli_length(metadata) == length
    assert get_fixed_qli_length(replace(metadata, seq_lens_cpu_is_exact=False)) is None
    assert get_fixed_qli_length(replace(metadata, seq_lens_cpu=torch.tensor([length, length - 1]))) is None
    assert get_fixed_qli_length(replace(metadata, num_input_tokens=15)) is None
    assert get_fixed_qli_length(_metadata(6, length)) is None
