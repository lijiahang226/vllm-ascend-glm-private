# SPDX-License-Identifier: Apache-2.0

"""QLI entry point: validate live metadata, score paged keys, then select TopK."""

import torch

from .topk import TOPK, TopK, selection_plan

SCORE_WORKSPACE_BYTES = 512 * 1024 * 1024
# Ascend 950 L2 capacity, used only as a cache-policy crossover estimate.
L2_CACHE_BYTES = 128 * 1024 * 1024
SUPPORTED_HEAD_DIMS = (64, 128, 256)
SUPPORTED_PAGE_SIZES = (64, 128, 256)


class Indexer:
    """A stream-local QLI workspace with no fixed request-count capacity.

    ``length`` is the host-known KV upper bound for the current call. Update it
    when that bound changes; actual causal prefixes come from device metadata.
    Query rows are chunked to bound temporary memory. Returned indices alias
    reusable storage and must be consumed/copied before the next call.
    """

    def __init__(self, length: int):
        if type(length) is not int or not 0 <= length < 2**31:
            raise ValueError("KV length capacity must be a nonnegative int32 token count")
        self.length = length
        self._storage = None
        self._output = None
        self._active_output = None
        self._plan = None
        self._chunk_shape = None
        self._chunks = ()
        self._captured_buffers = []

    def __call__(self, q, k, qs, w, ks, table, *, query_start_loc, seq_lens):
        self._validate(q, k, qs, w, ks, table, query_start_loc, seq_lens)
        tokens, heads, head_dim = q.shape
        if tokens == 0:
            return torch.empty((0, 1, TOPK), dtype=torch.int32, device=q.device)

        from .scoring import compile_scores

        output = self._prepare_workspace(tokens, q.device)
        if torch.npu.is_current_stream_capturing():
            # A later capture may grow/replan this shared workspace. Keep each
            # captured allocation alive even after the active views change.
            buffers = (self._storage, self._output)
            if not any(storage is buffers[0] and result is buffers[1] for storage, result in self._captured_buffers):
                self._captured_buffers.append(buffers)
        # Read-only shape metadata selects one of two cache policies before
        # capture. Use the active KV capacity, not the allocated cache pool.
        # Single-query decoding streams KV with little reuse inside a call.
        requests = seq_lens.numel()
        stream_kv = tokens <= requests and requests * self._plan.capacity * head_dim > L2_CACHE_BYTES
        score = compile_scores(heads, head_dim, k.shape[1], stream_kv)
        for start, scores, topk in self._chunks:
            score(q, k, qs, w, ks, table, query_start_loc, seq_lens, scores, start)
            topk(query_start_loc, seq_lens, output, start)
        return output

    @staticmethod
    def _validate(q, k, qs, w, ks, table, query_start_loc, seq_lens):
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
        if table.ndim != 2 or table.shape[0] < 1:
            raise ValueError("Expected a nonempty request page table")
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

    def _prepare_workspace(self, tokens, device):
        plan = selection_plan(self.length, tokens, SCORE_WORKSPACE_BYTES)
        score_elements = plan.rows * plan.capacity
        required = score_elements + plan.rows * plan.candidate_words
        if self._storage is None or self._storage.device != device or self._storage.numel() < required:
            self._storage = torch.empty(required, dtype=torch.float32, device=device)
            self._plan = None
        if self._plan != plan:
            self._scores = self._storage[:score_elements].view(plan.rows, plan.capacity)
            self._candidates = self._storage[score_elements:required].view(plan.rows, plan.candidate_words)
            self._plan = plan
            self._chunk_shape = None
        if self._output is None or self._output.device != device or self._output.shape[0] < tokens:
            self._output = torch.empty((tokens, 1, TOPK), dtype=torch.int32, device=device)
            self._active_output = None
        if self._active_output is None or self._active_output.shape[0] != tokens:
            self._active_output = self._output if self._output.shape[0] == tokens else self._output[:tokens]
        if self._chunk_shape != (tokens, plan.rows):
            chunks = []
            for start in range(0, tokens, plan.rows):
                count = min(plan.rows, tokens - start)
                scores = self._scores if count == plan.rows else self._scores[:count]
                chunks.append((start, scores, TopK(scores, self._candidates, plan.strategy)))
            self._chunks = tuple(chunks)
            self._chunk_shape = (tokens, plan.rows)
        return self._active_output
