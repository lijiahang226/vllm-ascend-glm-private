# SPDX-License-Identifier: Apache-2.0

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.attention import glm54_qsmla_csa as csa
from vllm_ascend.attention.attention_v1 import AscendAttentionState
from vllm_ascend.attention.sfa_v1 import AscendSFAMetadataBuilder


@pytest.mark.parametrize(
    ("overrides", "width", "speculative", "expected"),
    [
        ({}, 8192, False, csa.CatlassCsaBatch((0, 1, 4), (1048576, 11))),
        ({"seq_lens_cpu_is_exact": False}, 8192, True, None),
        ({"seq_lens_cpu_is_exact": True}, 8192, True, csa.CatlassCsaBatch((0, 1, 4), (1048576, 11))),
        ({"num_input_tokens": 8}, 8192, False, None),
        ({"causal": False}, 8192, False, None),
        ({}, 8193, False, None),
        ({}, 8191, False, None),
        ({"query_start_loc_cpu": torch.tensor([0, 0, 4])}, 8192, False, None),
    ],
)
def test_catlass_csa_batch(overrides, width, speculative, expected):
    fields = {
        "causal": True,
        "num_reqs": 2,
        "num_actual_tokens": 4,
        "num_input_tokens": 4,
        "seq_lens_cpu": torch.tensor([1048576, 11], dtype=torch.int32),
        "seq_lens_cpu_is_exact": False,
        "query_start_loc_cpu": torch.tensor([0, 1, 4], dtype=torch.int32),
    }
    metadata = SimpleNamespace(**(fields | overrides))
    assert csa.get_catlass_csa_batch(metadata, width, speculative=speculative) == expected


@pytest.mark.parametrize("offsets", [(0, 2, 4), (0, 1, 4)])
def test_catlass_csa_capture_selects_uniform_queries_without_exact_cpu_lengths(offsets):
    common = SimpleNamespace(
        causal=True,
        attn_state=AscendAttentionState.SpecDecoding,
        is_prefilling=None,
        num_reqs=2,
        num_actual_tokens=4,
        num_input_tokens=4,
        seq_lens_cpu=None,
        seq_lens_cpu_upper_bound=torch.tensor([129, 235]),
        query_start_loc_cpu=torch.tensor(offsets),
    )
    meta = SimpleNamespace(block_table=torch.empty(2, 8192), catlass_csa_batch=None)
    builder = SimpleNamespace(_use_catlass_csa=True, build=Mock(return_value=meta))
    result = AscendSFAMetadataBuilder.build_for_cudagraph_capture(builder, common)
    expected = csa.CatlassCsaBatch(offsets, None) if offsets == (0, 2, 4) else None
    assert result.catlass_csa_batch == expected


def test_catlass_csa_uses_separate_banks_and_logical_indices(monkeypatch):
    q = torch.ones((2, 64, 512), dtype=torch.bfloat16)
    rope = torch.full((2, 64, 64), 2, dtype=torch.bfloat16)
    main_cache = (torch.empty((3, 128, 1, 656), dtype=torch.float8_e4m3fn),)
    window_cache = (torch.empty_like(main_cache[0]),)
    main_table = torch.tensor([[2, 0]], dtype=torch.int32)
    window_table = torch.tensor([[0, 1]], dtype=torch.int32)
    indices = torch.arange(4096, dtype=torch.int32).view(2, 1, 2048)
    main = SimpleNamespace(
        block_size=128,
        block_table=main_table,
        catlass_csa_batch=csa.CatlassCsaBatch((0, 2), (138,)),
    )
    window = SimpleNamespace(
        block_size=128,
        block_table=window_table,
        catlass_csa_batch=main.catlass_csa_batch,
    )
    run = Mock(return_value=q)
    monkeypatch.setattr(csa, "_is_eager_npu", lambda _: True)
    monkeypatch.setattr(csa, "_has_catlass_csa", lambda: True)
    monkeypatch.setitem(sys.modules, "vllm_ascend.ops.cutlass.qsmla_csa", SimpleNamespace(run_csa=run))
    assert csa.try_catlass_csa(q, rope, main_cache, window_cache, indices, main, window, 128, 0.0625, 128) is q
    combined, ori, ori_table, ori_lengths, cmp, cmp_table, cmp_lengths, topk, offsets, scale = run.call_args.args
    torch.testing.assert_close(combined, torch.cat((q, rope), dim=-1))
    assert ori is window_cache[0] and ori_table is window_table and ori_lengths == (138,)
    assert cmp is main_cache[0] and cmp_table is main_table and cmp_lengths == (138,)
    torch.testing.assert_close(topk, indices.view(2, 2048))
    assert offsets == (0, 2) and scale == 0.0625

    window.catlass_csa_batch = csa.CatlassCsaBatch((0, 2), (129,))
    assert csa.try_catlass_csa(q, rope, main_cache, window_cache, indices, main, window, 128, 0.0625, 128) is None

    window.catlass_csa_batch = main.catlass_csa_batch
    monkeypatch.setattr(csa, "_is_eager_npu", lambda _: False)
    assert csa.try_catlass_csa(q, rope, main_cache, window_cache, indices, main, window, 128, 0.0625, 128) is None
    run.assert_called_once()
