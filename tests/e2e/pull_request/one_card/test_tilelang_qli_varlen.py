# SPDX-License-Identifier: Apache-2.0

"""Real Ascend 950 tests: exact causal Top-K, ragged batches and live metadata."""

from types import SimpleNamespace

import pytest
import torch


@pytest.fixture(autouse=True)
def require_950():
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available() or "950" not in torch.npu.get_device_name(0):
        pytest.skip("Requires Ascend 950")
    pytest.importorskip("tilelang.ascend.language")
    torch.npu.set_device(0)


def check_case(lengths, query_counts, heads=32, dim=128, page_size=128, *, ties=False, indexer=None):
    from vllm_ascend.ops.tilelang.qli import Indexer

    rng = torch.Generator().manual_seed(542)
    batch = len(lengths)
    starts = torch.tensor([0, *torch.tensor(query_counts).cumsum(0).tolist()], dtype=torch.int32)
    tokens = int(starts[-1])
    width = (max(lengths) + page_size - 1) // page_size
    q = torch.randn(tokens, heads, dim, generator=rng).to(torch.float8_e4m3fn)
    k = torch.randn(17, page_size, 1, dim, generator=rng).to(torch.float8_e4m3fn)
    qs = torch.rand(tokens, heads, generator=rng)
    # Signed weights exercise the score formula, including negative selected scores.
    w = torch.randn(tokens, heads, generator=rng)
    ks = torch.rand(17, page_size, 1, generator=rng)
    if ties:
        w.zero_()
    table = torch.randint(16, (batch, width), generator=rng, dtype=torch.int32)
    for request, length in enumerate(lengths):
        # Unused page-table entries must not be accessed, even when they point to NaNs.
        table[request, (length + page_size - 1) // page_size :] = 16 if request % 2 else -1
    k[16] = float("nan")
    ks[16] = float("nan")
    op = indexer or Indexer(max(lengths))
    inputs = tuple(x.npu() for x in (q, k, qs, w, ks, table))
    result = op(*inputs, query_start_loc=starts.npu(), seq_lens=torch.tensor(lengths, dtype=torch.int32).npu()).cpu()
    assert result.shape == (tokens, 1, 2048) and result.dtype == torch.int32
    if tokens == 0:
        return op
    physical_keys = k[:16].float().reshape(-1, dim)
    # Compute all physical scores once; the reference uses no TileLang intermediates.
    logits = (q.float().reshape(-1, dim) @ physical_keys.T).reshape(tokens, heads, -1)
    physical_scores = (logits.relu() * (qs * w)[:, :, None]).sum(1) * ks[:16].flatten()
    for request, length in enumerate(lengths):
        for row in range(int(starts[request]), int(starts[request + 1])):
            visible = max(0, length - query_counts[request] + row - int(starts[request]) + 1)
            count = min(2048, visible)
            indices = result[row, 0, :count].long()
            assert (result[row, 0, count:] == -1).all()
            if not count:
                continue
            assert indices.min() >= 0 and indices.max() < visible
            assert indices.unique().numel() == count
            pages = (visible + page_size - 1) // page_size
            scores = physical_scores[row].view(16, page_size)[table[request, :pages].long()].flatten()[:visible]
            expected = scores.topk(count).values
            # Reduction order may differ. Ties may choose any valid logical indices.
            torch.testing.assert_close(scores[indices], expected, rtol=3e-5, atol=3e-4)
    return op


@pytest.mark.parametrize("batch", range(1, 101))
def test_every_batch_size(batch):
    lengths = [0, 1, 127, 128, 129, 2047, 2048, 2049, 4095, 4096, 4097, 16385]
    check_case([lengths[i % len(lengths)] for i in range(batch)], [1 + i % 6 for i in range(batch)])


@pytest.mark.parametrize("batch", [101, 128, 256, 512])
def test_batch_above_previous_limit(batch):
    lengths = [0, 129, 2049, 16385]
    check_case([lengths[i % len(lengths)] for i in range(batch)], [1 + i % 2 for i in range(batch)])


@pytest.mark.parametrize("batch,length", [(101, 32769), (128, 65537)])
def test_large_batch_partition_and_pivot(batch, length):
    # One query per request exercises both sides of the total-query threshold.
    check_case([length if i % 5 == 0 else 129 for i in range(batch)], [1] * batch)


@pytest.mark.parametrize(
    "length",
    [
        0,
        1,
        63,
        64,
        65,
        127,
        128,
        129,
        255,
        256,
        257,
        2047,
        2048,
        2049,
        4095,
        4096,
        4097,
        16383,
        16384,
        16385,
        32767,
        32768,
        32769,
        131071,
        131072,
        131073,
        921599,
        921600,
        921601,
        1048576,
    ],
)
def test_history_boundaries(length):
    check_case([length, max(0, length - 129)], [1, 6])


@pytest.mark.parametrize("heads", [1, 8, 16, 31, 32, 64, 128])
@pytest.mark.parametrize("dim", [64, 128, 256])
@pytest.mark.parametrize("page_size", [64, 128, 256])
def test_supported_geometry(heads, dim, page_size):
    check_case([2051, 4099], [1, 3], heads, dim, page_size)


@pytest.mark.parametrize("queries", [1, 2, 5, 6, 8, 16])
def test_query_counts_and_empty_requests(queries):
    check_case([16385, 0, 2048, 13], [queries, 0, 1, queries])


@pytest.mark.parametrize("length", [0, 129, 4097, 16385, 131073])
def test_equal_scores(length):
    check_case([length, max(length - 1, 0)], [1, 6], ties=True)


def test_reuses_workspace_with_changing_metadata():
    from vllm_ascend.ops.tilelang.qli import Indexer

    indexer = Indexer(32768)
    for lengths, queries in [
        ([1, 16385], [1, 6]),
        ([4097] * 101, [1] * 101),
        ([129] * 256, [1] * 256),
        ([32768, 129, 0], [6, 1, 2]),
        ([7], [1]),
        ([0, 0], [0, 0]),
    ]:
        indexer.length = max(lengths)
        check_case(lengths, queries, indexer=indexer)


@pytest.mark.parametrize("heads", [7, 33, 65, 127])
def test_partial_head_groups(heads):
    check_case([2049, 4097], [1, 2], heads=heads)


@pytest.mark.parametrize("batch", [1, 32, 64, 100])
def test_long_history_at_large_batch(batch):
    check_case([921601 - 137 * i for i in range(batch)], [1 + i % 6 for i in range(batch)])


def test_model_route_with_live_device_metadata(monkeypatch):
    from vllm.config.compilation import CUDAGraphMode

    from vllm_ascend.attention import glm54_sparse_decode

    monkeypatch.setattr(
        glm54_sparse_decode, "get_forward_context", lambda: SimpleNamespace(cudagraph_runtime_mode=CUDAGraphMode.NONE)
    )

    class DecodeRoute:
        length = 0

        def __call__(self, q, k, qs, w, ks, table, *, query_start_loc, seq_lens):
            return glm54_sparse_decode.try_qli(
                q.reshape(-1, q.shape[-1]),
                qs.flatten(),
                q.shape,
                w,
                k,
                ks.unsqueeze(-1),
                table,
                self.length,
                2048,
                query_start_loc=query_start_loc.long(),
                seq_lens=seq_lens.long(),
            )

    glm54_sparse_decode._workspace.cache_clear()
    route = DecodeRoute()
    try:
        for lengths, queries in [([1, 73], [1, 6]), ([32769, 2049], [2, 5]), ([7, 129], [1, 1])]:
            route.length = max(lengths)
            check_case(lengths, queries, indexer=route)
    finally:
        glm54_sparse_decode._workspace.cache_clear()


def test_live_metadata_on_distinct_streams():
    from vllm_ascend.ops.tilelang.qli import Indexer

    capacity = 262145
    width = (capacity + 127) // 128
    for stream in [torch.npu.current_stream(), torch.npu.Stream()]:
        with torch.npu.stream(stream):
            op = Indexer(capacity)
            q = torch.ones((6, 32, 128), device="npu").to(torch.float8_e4m3fn)
            k = torch.ones((width, 128, 1, 128), device="npu").to(torch.float8_e4m3fn)
            qs = torch.ones((6, 32), device="npu")
            scales = torch.arange(1, width * 128 + 1, dtype=torch.float32, device="npu").view(width, 128, 1)
            table = torch.arange(width, dtype=torch.int32, device="npu").repeat(2, 1)
            starts = torch.tensor([0, 5, 6], dtype=torch.int32, device="npu")
            lens = torch.tensor([capacity, 4097], dtype=torch.int32, device="npu")
            for counts, lengths in [([5, 1], [capacity, 4097]), ([1, 5], [2049, 131073]), ([3, 3], [0, 129])]:
                offsets = [0, counts[0], 6]
                starts.copy_(torch.tensor(offsets, dtype=torch.int32, device="npu"))
                lens.copy_(torch.tensor(lengths, dtype=torch.int32, device="npu"))
                result = op(q, k, qs, qs, scales, table, query_start_loc=starts, seq_lens=lens).cpu()
                for request in range(2):
                    for row in range(offsets[request], offsets[request + 1]):
                        visible = max(0, lengths[request] - offsets[request + 1] + row + 1)
                        n = min(2048, visible)
                        torch.testing.assert_close(
                            result[row, 0, :n], torch.arange(visible - 1, visible - n - 1, -1, dtype=torch.int32)
                        )
                        assert (result[row, 0, n:] == -1).all()


def test_chunk_workspace_aliasing(monkeypatch):
    import vllm_ascend.ops.tilelang.qli.indexer as module

    # Force multiple query chunks through the same score/selection storage.
    monkeypatch.setattr(module, "SCORE_WORKSPACE_BYTES", 3 * 1024 * 1024)
    check_case([262145, 129, 65537], [7, 3, 5])
