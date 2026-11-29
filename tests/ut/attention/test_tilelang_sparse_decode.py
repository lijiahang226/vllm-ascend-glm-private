# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

import pytest
import torch

from vllm_ascend.ascend_config import AscendFusionConfig
from vllm_ascend.attention.attention_v1 import AscendAttentionState
from vllm_ascend.attention.tilelang_sparse_decode import (
    get_fixed_qli_length,
    is_uniform_decode,
    qsfa_fits_page_table,
)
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


@pytest.mark.parametrize("length", [16384, 921600])
def test_qli_requires_matching_exact_kv_lengths(length):
    metadata = _metadata(5, length)
    assert get_fixed_qli_length(metadata) == length
    assert get_fixed_qli_length(replace(metadata, seq_lens_cpu_is_exact=False)) is None
    assert get_fixed_qli_length(replace(metadata, seq_lens_cpu=torch.tensor([length, length - 1]))) is None
    assert get_fixed_qli_length(replace(metadata, num_input_tokens=15)) is None
    assert get_fixed_qli_length(_metadata(6, length)) is None
