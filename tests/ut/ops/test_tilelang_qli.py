# SPDX-License-Identifier: Apache-2.0

"""CPU coverage for QLI planning and workspace lifetime; device math is tested on NPU."""

import sys
from types import ModuleType

import pytest
import torch


@pytest.mark.parametrize(
    "length,tokens,strategy",
    [
        (32768, 512, "direct"),
        (32769, 512, "partition"),
        (49152, 512, "partition"),
        (49153, 127, "partition"),
        (49153, 128, "pivot"),
        (262143, 1, "partition"),
        (262144, 1, "pivot"),
        (4194304, 512, "pivot"),
        (4194305, 512, "partition"),
    ],
)
def test_selection_boundaries_and_memory_budget(length, tokens, strategy):
    from vllm_ascend.ops.tilelang.qli.topk import selection_plan

    budget = 2 * 1024 * 1024
    plan = selection_plan(length, tokens, budget)
    assert plan.strategy == strategy
    assert plan.capacity >= length and plan.capacity % 4096 == 0
    assert 1 <= plan.rows <= tokens
    row_bytes = (plan.capacity + plan.candidate_words) * 4
    assert plan.rows * row_bytes <= budget or (plan.rows == 1 and row_bytes > budget)


def test_growing_batches_reuse_chunks_without_stale_outputs(monkeypatch):
    import vllm_ascend.ops.tilelang.qli.indexer as module

    # Keep the actual host pipeline and tensor views, replacing only device
    # kernels and device validation so CPU can verify row offsets and aliasing.
    monkeypatch.setattr(module, "SCORE_WORKSPACE_BYTES", 2 * 1024 * 1024)
    monkeypatch.setattr(module.Indexer, "_validate", staticmethod(lambda *args: None))
    name = "vllm_ascend.ops.tilelang.qli.scoring"
    scoring = ModuleType(name)

    def score(q, k, qs, w, ks, table, starts, lengths, scores, offset):
        scores[:, 0] = torch.arange(offset, offset + scores.shape[0])

    scoring.compile_scores = lambda *geometry: score
    monkeypatch.setitem(sys.modules, name, scoring)
    strategies = set()

    class Selection:
        def __init__(self, scores, workspace, strategy):
            self.scores = scores
            strategies.add(strategy)
            assert scores.untyped_storage().data_ptr() == workspace.untyped_storage().data_ptr()

        def __call__(self, starts, lengths, output, offset):
            output[offset : offset + self.scores.shape[0], 0, 0] = self.scores[:, 0].int()

    monkeypatch.setattr(module, "TopK", Selection)
    op = module.Indexer(16385)
    for tokens, length in [(7, 16385), (101, 32769), (128, 65537), (512, 129), (3, 129)]:
        op.length = length
        q = torch.empty(tokens, 32, 128)
        k = torch.empty(1, 128, 1, 128)
        starts = torch.arange(tokens + 1, dtype=torch.int32)
        lengths = torch.full((tokens,), length, dtype=torch.int32)
        result = op(q, k, None, None, None, None, query_start_loc=starts, seq_lens=lengths)
        assert result.shape == (tokens, 1, 2048)
        torch.testing.assert_close(result[:, 0, 0], torch.arange(tokens, dtype=torch.int32))
        chunks = op._chunks
        storage = op._storage
        again = op(q, k, None, None, None, None, query_start_loc=starts, seq_lens=lengths)
        assert op._chunks is chunks and op._storage is storage
        assert result is again
    assert strategies == {"direct", "partition", "pivot"}


@pytest.mark.parametrize("length", [-1, 2**31, True, 1.5])
def test_rejects_invalid_length_capacity(length):
    from vllm_ascend.ops.tilelang.qli import Indexer

    with pytest.raises(ValueError, match="KV length"):
        Indexer(length)


def test_requires_explicit_device_metadata():
    from vllm_ascend.ops.tilelang.qli import Indexer

    with pytest.raises(TypeError, match="query_start_loc.*seq_lens"):
        Indexer(16384)(None, None, None, None, None, None)
