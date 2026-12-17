# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.attention import indexer


def test_split_q_requires_uniform_replicated_dcp_decode():
    builder = indexer.AscendSFAIndexerMetadataBuilder.__new__(indexer.AscendSFAIndexerMetadataBuilder)
    builder._use_catlass_dcp = builder.use_dcp = True
    builder.use_pcp = False
    builder.dcp_size = 8
    builder.decode_threshold = 6
    builder.speculative_config = SimpleNamespace(enable_adaptive_verification=False)
    common = SimpleNamespace(
        causal=True,
        num_reqs=8,
        num_input_tokens=48,
        num_actual_tokens=48,
        max_query_len=6,
        query_start_loc_cpu=torch.arange(9) * 6,
    )
    assert builder._can_split_q(common, 48)
    assert not builder._can_split_q(common, 42)  # Mixed prefill and decode.
    for obj, attr, value in [
        (builder, "_use_catlass_dcp", False),
        (builder, "use_dcp", False),  # Sharded K.
        (builder, "use_pcp", True),
        (builder, "dcp_size", 4),
        (builder, "decode_threshold", 5),
        (builder.speculative_config, "enable_adaptive_verification", True),
        (common, "num_reqs", 7),
        (common, "causal", False),
        (common, "num_input_tokens", 54),
        (common, "num_actual_tokens", 42),
        (common, "max_query_len", 1),
    ]:
        previous = getattr(obj, attr)
        setattr(obj, attr, value)
        assert not builder._can_split_q(common, 48), attr
        setattr(obj, attr, previous)
    common.query_start_loc_cpu[4] -= 1
    assert not builder._can_split_q(common, 48)


@pytest.fixture
def split_q(monkeypatch):
    x = torch.arange(48).view(-1, 1)
    starts = torch.arange(9, dtype=torch.int32) * 6
    lengths = torch.arange(8, dtype=torch.int32) + 8192
    metadata = indexer.AscendSFAIndexerMetadata(
        num_actual_tokens=48,
        slot_mapping=x[:, 0],
        seq_lens=lengths,
        cum_query_lens=starts[1:],
        block_table=torch.arange(16, dtype=torch.int32).view(8, 2),
        cos=x + 1,
        sin=x + 2,
        actual_seq_lengths_key=lengths,
        actual_seq_lengths_query=starts[1:],
        query_start_loc=starts,
        use_catlass_qli=True,
        catlass_qli_split_q=True,
    )
    backend = indexer.AscendSFAIndexerBackend.__new__(indexer.AscendSFAIndexerBackend)
    torch.nn.Module.__init__(backend)
    backend.use_pcp = backend._sharded_dcp = backend._sort_native_topk = False
    backend.enable_sparse_li_c4 = backend.enable_sparse_li_c8 = False
    backend.enable_sparse_li_mxfp8 = backend.use_torch_npu_lightning_indexer = True
    backend.topk_tokens = 2048
    backend.k_cache = SimpleNamespace(kv_cache=(torch.empty(2, 2), torch.empty(2, 2)))
    backend.wk_weights_proj = backend.wq_b = Mock()
    backend.forward_k = Mock(return_value=(x, x, x + 3))
    backend._forward_q = Mock(side_effect=lambda h, *_: (h, h, h.shape))
    backend.write_cache = Mock()
    group = SimpleNamespace(world_size=8, rank_in_group=0)
    monkeypatch.setattr(indexer, "get_dcp_group", lambda: group)
    monkeypatch.setattr(indexer, "try_catlass_qli", Mock())
    monkeypatch.setattr(indexer, "all_gather_async", Mock())
    return backend, x, metadata, group


@pytest.mark.parametrize("rank", [0, 3, 7])
def test_split_q_scores_one_request_after_full_cache_write(split_q, rank):
    backend, x, metadata, group = split_q
    group.rank_in_group = rank
    rows = slice(rank * 6, rank * 6 + 6)
    if rank == 7:
        # A trailing slot can be empty during graph replay.
        metadata.query_start_loc[-1] = 42
    topk = torch.arange(48 * 2048, dtype=torch.int32).view(48, 1, 2048)
    indexer.try_catlass_qli.return_value = topk[rows]
    handle = Mock()
    indexer.all_gather_async.return_value = topk, handle
    assert backend.forward(x, (x, x + 4), x, metadata) is topk
    backend.forward_k.assert_called_once_with(x, metadata.cos, metadata.sin)
    backend.write_cache.assert_called_once_with(x, x, metadata.slot_mapping, None)
    hidden, (q, scale), cos, sin = backend._forward_q.call_args.args
    for local, full in zip((hidden, q, scale, cos, sin), (x, x, x + 4, metadata.cos, metadata.sin)):
        torch.testing.assert_close(local, full[rows])
    query, _, weights, k, sk, table, starts, lengths, _ = indexer.try_catlass_qli.call_args.args
    assert k is backend.k_cache.kv_cache[0] and sk is backend.k_cache.kv_cache[1]
    torch.testing.assert_close(query, x[rows])
    torch.testing.assert_close(weights, x[rows] + 3)
    torch.testing.assert_close(table, metadata.block_table[rank : rank + 1])
    torch.testing.assert_close(lengths, metadata.seq_lens[rank : rank + 1])
    assert starts.tolist() == [0, 0 if rank == 7 else 6]
    shard, dcp = indexer.all_gather_async.call_args.args
    assert dcp is group
    torch.testing.assert_close(shard, topk[rows])
    handle.wait.assert_called_once_with()


def test_split_q_strided_cache_preserves_full_native_fallback(split_q, monkeypatch):
    backend, x, metadata, _ = split_q
    key, scales = backend.k_cache.kv_cache
    backend.k_cache.kv_cache = (key.T, scales)
    indexer.try_catlass_qli.return_value = None
    native = Mock()
    monkeypatch.setattr(indexer.DeviceOperator, "indexer_select_post_process", native)
    assert backend.forward(x, x, x, metadata) is native.return_value
    backend._forward_q.assert_called_once_with(x, x, metadata.cos, metadata.sin)
    torch.testing.assert_close(native.call_args.args[0], x)
    backend.write_cache.assert_called_once()
    indexer.all_gather_async.assert_not_called()


def test_split_q_respects_topk_reuse_and_custom_selector(split_q):
    backend, x, metadata, _ = split_q
    assert backend.forward(x, x, x, metadata, compute_topk=False) is None
    backend.write_cache.assert_called_once()
    backend._forward_q.assert_not_called()
    metadata.topk_selector = Mock()
    assert backend.forward(x, x, x, metadata) is metadata.topk_selector.return_value
    torch.testing.assert_close(metadata.topk_selector.call_args.args[0], x)
    indexer.try_catlass_qli.assert_not_called()
    indexer.all_gather_async.assert_not_called()


@pytest.mark.parametrize("rows,dtype", [(0, None), (48, torch.int32), (6, torch.int64)])
def test_split_q_rejects_invalid_shard_before_gather(split_q, rows, dtype):
    backend, x, metadata, _ = split_q
    indexer.try_catlass_qli.return_value = torch.empty(rows, 1, 2048, dtype=dtype) if rows else None
    with pytest.raises(RuntimeError, match="TopK shard"):
        backend.forward(x, x, x, metadata)
    indexer.all_gather_async.assert_not_called()
