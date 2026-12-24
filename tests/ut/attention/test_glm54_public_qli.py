# SPDX-License-Identifier: Apache-2.0
"""Check the GLM public QLI warmup without a CATLASS installation."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import torch

from vllm_ascend.attention import glm54_public_qli as qli
from vllm_ascend.model_executor.warmup.catlass_decode import _prepare_decode


def test_decode_warmup_matches_pr206_query_spans(monkeypatch):
    runner = Mock(return_value=(object(), None))
    monkeypatch.setitem(sys.modules, "flashinfer.attention", SimpleNamespace(quant_lightning_indexer=runner))
    key = torch.empty((8, 128, 1, 128), dtype=torch.float8_e4m3fn)[::2]
    scale = torch.empty((8, 128, 1, 2, 2), dtype=torch.float8_e8m0fnu)[::2]
    assert _prepare_decode(key, scale, 4, 8, 131072) == 8
    layouts = set()
    for args, kwargs in runner.call_args_list:
        query, k, weights, qscale, ks, starts, lengths, table = args
        assert k is key and ks is scale
        assert kwargs == {"topk": 2048, "backend": "catlass_dsl"}
        batch, pages = table.shape
        span = query.shape[0] // batch
        layouts.add((batch, span, pages))
        assert starts.tolist() == list(range(0, query.shape[0] + 1, span))
        assert lengths.tolist() == [0] * batch
        assert not table.any()
        assert weights.dtype == torch.float32
        assert qscale.dtype == torch.float8_e8m0fnu
    assert layouts == {(b, span, pages) for b in (1, 8) for span in (1, 4) for pages in (127, 1024)}


def test_warmup_skips_invalid_and_duplicate_cases(monkeypatch):
    run = Mock()
    monkeypatch.setattr(qli, "run", run)
    key, scale = torch.empty(1, 128, 1, 128), torch.empty(1, 128, 1, 2, 2)
    shapes = [(1, 4), (0, 4), (1, 0), (1, 4), (257, 1), (2, 2049)]
    assert qli.warmup(key, scale, 0, shapes) == 0
    assert qli.warmup(key, scale, 1024, shapes) == 1
    run.assert_called_once()
