# SPDX-License-Identifier: Apache-2.0

"""Bounded-workspace TileLang QLI for variable-length, paged FP8 caches."""

import torch

MAX_BATCH = 100
TOPK = 2048
SCORE_WORKSPACE_BYTES = 512 * 1024 * 1024
PIVOT_WORKSPACE_FLOATS = 32 + 4096 + 16384 * 2 + 256
SUPPORTED_HEAD_DIMS = (64, 128, 256)
SUPPORTED_PAGE_SIZES = (64, 128, 256)


def selection_strategy(length: int, tokens: int) -> str:
    """Dispatch by amount of work, never by individual batch IDs."""
    if length <= 32768:
        return "direct"
    if 49152 < length <= 4194304 and (length >= 262144 or tokens >= 128):
        return "pivot"
    return "partition"


def workspace_shape(length: int, tokens: int) -> tuple[int, int, int]:
    """Return partition size, padded key capacity and bounded query-row capacity."""
    strategy = selection_strategy(length, tokens)
    partition = 4096 if strategy == "direct" else 16384
    capacity = max(partition, (length + partition - 1) // partition * partition)
    candidate_words = _candidate_words(strategy, capacity, partition)
    row_bytes = (capacity + candidate_words) * 4
    rows = min(max(tokens, 1), max(1, SCORE_WORKSPACE_BYTES // row_bytes))
    return partition, capacity, rows


def _candidate_words(strategy: str, capacity: int, partition: int) -> int:
    if strategy == "direct":
        return TOPK * 2
    if strategy == "pivot":
        return PIVOT_WORKSPACE_FLOATS
    return (capacity // partition) * TOPK * 2


class VarlenIndexer:
    """A stream-local workspace; callers must consume/copy output before reuse.

    ``length`` is a host-known upper bound, not an exact sequence length. Device
    ``seq_lens`` and ``query_start_loc`` determine each query's causal prefix.
    Geometry is specialized once; batch, token count and lengths remain dynamic.
    """

    def __init__(self, batch: int, length: int):
        if type(batch) is not int or not 1 <= batch <= MAX_BATCH:
            raise ValueError(f"Expected batch capacity 1..{MAX_BATCH}")
        if type(length) is not int or not 0 <= length < 2**31:
            raise ValueError("KV length capacity must be a nonnegative int32 token count")
        self.batch = batch
        self.length = length
        self._storage = None
        self._scores = None
        self._candidates = None
        self._output = None
        self._layout = None
        self._chunks = None
        self._chunk_shape = None
        self._active_output = None

    def __call__(self, q, k, qs, w, ks, table, *, query_start_loc, seq_lens):
        if q.ndim != 3 or not 1 <= q.shape[1] <= 128 or q.shape[2] not in SUPPORTED_HEAD_DIMS:
            raise ValueError("Expected query [tokens, 1..128 heads, 64/128/256 channels]")
        tokens, heads, head_dim = q.shape
        if k.ndim != 4 or k.shape[1] not in SUPPORTED_PAGE_SIZES or k.shape[2:] != (1, head_dim):
            raise ValueError("Expected paged key [pages, 64/128/256, 1, head_dim]")
        if q.dtype != torch.float8_e4m3fn or k.dtype != torch.float8_e4m3fn:
            raise ValueError("QLI query and key must use FP8 E4M3FN")
        if qs.shape != (tokens, heads) or w.shape != qs.shape or ks.shape != k.shape[:-1]:
            raise ValueError("Invalid query scales, head weights or key scales")
        if any(value.dtype != torch.float32 for value in (qs, w, ks)):
            raise ValueError("QLI scales and head weights must use float32")
        if table.ndim != 2 or not 1 <= table.shape[0] <= self.batch:
            raise ValueError("Page-table batch exceeds indexer capacity")
        requests = table.shape[0]
        if query_start_loc.shape != (requests + 1,) or seq_lens.shape != (requests,):
            raise ValueError("Expected query offsets [batch+1] and KV lengths [batch]")
        if any(value.dtype != torch.int32 for value in (table, query_start_loc, seq_lens)):
            raise ValueError("QLI page tables, query offsets and lengths must use int32")
        tensors = (q, k, qs, w, ks, table, query_start_loc, seq_lens)
        if any(value.device != q.device or not value.is_contiguous() for value in tensors):
            raise ValueError("QLI tensors must be contiguous and on the same device")
        if q.device.type != "npu":
            raise ValueError("TileLang QLI requires an Ascend 950 NPU")
        if tokens and not k.shape[0]:
            raise ValueError("Nonempty queries require an allocated key cache")
        if tokens == 0:
            return torch.empty((0, 1, TOPK), dtype=torch.int32, device=q.device)

        # Lazy loading keeps CPU metadata construction independent of TileLang.
        from .varlen_kernel import compile_merge_topk, compile_partition_topk, compile_scores

        partition, capacity, row_capacity = workspace_shape(self.length, tokens)
        score_elements = row_capacity * capacity
        strategy = selection_strategy(self.length, tokens)
        candidate_words = _candidate_words(strategy, capacity, partition)
        candidate_elements = row_capacity * candidate_words
        required = score_elements + candidate_elements
        if self._storage is None or self._storage.device != q.device or self._storage.numel() < required:
            self._storage = torch.empty(required, dtype=torch.float32, device=q.device)
            self._layout = None
        layout = (row_capacity, capacity, partition, strategy)
        if self._layout != layout:
            self._scores = self._storage[:score_elements].view(row_capacity, capacity)
            self._candidates = self._storage[score_elements:required].view(row_capacity, candidate_words)
            if strategy != "pivot":
                self._candidates = self._candidates.view(row_capacity, -1, TOPK * 2)
            self._layout = layout
            self._chunk_shape = None
        if self._output is None or self._output.device != q.device or self._output.shape[0] < tokens:
            self._output = torch.empty((tokens, 1, TOPK), dtype=torch.int32, device=q.device)
            self._active_output = None
        if self._active_output is None or self._active_output.shape[0] != tokens:
            self._active_output = self._output if self._output.shape[0] == tokens else self._output[:tokens]
        output = self._active_output
        if self._chunk_shape != (tokens, row_capacity):
            self._chunks = []
            for start in range(0, tokens, row_capacity):
                count = min(row_capacity, tokens - start)
                scores = self._scores if count == row_capacity else self._scores[:count]
                candidates = self._candidates if count == row_capacity else self._candidates[:count]
                if strategy == "pivot":
                    from .varlen_select import PivotSelection

                    selector = PivotSelection(scores, self._candidates)
                else:
                    selector = None
                self._chunks.append((start, scores, candidates, selector))
            self._chunk_shape = (tokens, row_capacity)
        score = compile_scores(heads, head_dim, k.shape[1])
        if strategy == "direct":
            from .varlen_direct import compile_direct_select

            direct = compile_direct_select()
        elif strategy == "partition":
            select = compile_partition_topk()
            merge = compile_merge_topk()
        for start, scores, candidates, selector in self._chunks:
            score(q, k, qs, w, ks, table, query_start_loc, seq_lens, scores, start)
            if strategy == "direct":
                direct(scores, candidates, query_start_loc, seq_lens, output, start)
            elif strategy == "pivot":
                selector(output, start)
            else:
                select(scores, candidates)
                merge(candidates, output, start)
        return output
