# SPDX-License-Identifier: Apache-2.0

from collections import defaultdict
from collections.abc import Sequence

import torch

from .qli_binned import BinnedQueries
from .qli_longnz import compile_longnz
from .qli_nz import compile_nz
from .qli_pivot import PivotSelect
from .qli_row import RowSelect
from .qli_row_small import RowSelect as SingleRequestSelect

# At the longer KV length this bounds the FP32 score matrix at 1.10 GiB,
# the workspace used by the measured B64, five-token schedule.
_MAX_SCORE_ROWS = 320
# The short-context, 15-token schedule benefits from up to 80 MiB of score storage.
_SHORT_15_SCORE_ROWS = 1280


def _request_groups(batch, rows, lengths):
    """Return (tokens, requests, row starts) groups without reading device metadata."""
    if lengths is None:
        tokens, tail = divmod(rows, batch)
        if tail:
            raise ValueError("Ragged query rows require query_lengths")
        lengths = tokens
    if type(lengths) is int:
        if not 1 <= lengths <= 15 or rows != batch * lengths:
            raise ValueError("Expected 1..15 query tokens per request and the matching total row count")
        return [(lengths, range(batch), range(0, rows, lengths))]
    if not isinstance(lengths, Sequence) or len(lengths) != batch:
        raise ValueError("Expected one host query length per request")
    groups = defaultdict(list)
    offset = 0
    for req, tokens in enumerate(lengths):
        if type(tokens) is not int or not 1 <= tokens <= 15:
            raise ValueError("Expected 1..15 query tokens per request")
        groups[tokens].append((req, offset))
        offset += tokens
    if offset != rows:
        raise ValueError("Query lengths must sum to the number of query rows")
    return [(tokens, *zip(*members)) for tokens, members in groups.items()]


def _request_chunks(groups, capacity, device):
    """Build request and query-row indices once for each score launch."""
    for tokens, requests, starts in groups:
        per_chunk = capacity // tokens
        for offset in range(0, len(requests), per_chunk):
            reqs = requests[offset : offset + per_chunk]
            positions = starts[offset : offset + per_chunk]
            if reqs[-1] - reqs[0] == len(reqs) - 1:
                yield tokens, slice(reqs[0], reqs[-1] + 1), slice(positions[0], positions[-1] + tokens)
            else:
                # Gather complete requests so each token keeps its original causal boundary.
                row_ids = [start + t for start in positions for t in range(tokens)]
                yield (
                    tokens,
                    torch.tensor(reqs, dtype=torch.long, device=device),
                    torch.tensor(row_ids, dtype=torch.long, device=device),
                )


class Indexer:
    """Single-stream FP8 decode indexer with reusable, bounded score workspace."""

    def __init__(self, batch, length, query_tokens=5):
        if length not in (16384, 921600) or type(batch) is not int or not 1 <= batch <= 10000:
            raise ValueError("Expected capacity 1..10000 and KV length 16384 or 921600")
        if type(query_tokens) is not int or not 1 <= query_tokens <= 15:
            raise ValueError("Expected 1..15 query tokens per request")
        self.batch = batch
        self.length = length
        self.per_task = 128 if length == 16384 else 240
        self._compile = compile_nz if length == 16384 else compile_longnz
        self.kernel = self._compile(length, self.per_task, 4, query_tokens)
        self._initial_tokens = query_tokens
        self._output = None
        self._geometry = None
        self._reserve(min(batch * query_tokens, _MAX_SCORE_ROWS))
        if length == 16384:
            self.single = SingleRequestSelect(15)

    def _reserve(self, rows):
        self.scores = torch.empty((rows, self.length), dtype=torch.float32, device="npu")
        self.select = RowSelect(rows) if self.length == 16384 else PivotSelect(rows)

    def _score_select(self, q, k, qs, w, ks, table, tokens, out=None):
        scores = self.scores[: q.shape[0]]
        kernel = self.kernel if tokens == self._initial_tokens else self._compile(self.length, self.per_task, 4, tokens)
        kernel(q.reshape(-1, 128), k, qs.reshape(-1), w.reshape(-1), ks, table, scores)
        if self.length == 16384:
            select = self.single if table.shape[0] == 1 else self.select
            return select(scores, tokens, out)
        return self.select(scores, out)

    def __call__(self, q, k, qs, w, ks, table, *, query_lengths=None):
        """Index FP8 keys with FP32 scales and floating-point head weights.

        Uniform batches infer the token count. Ragged batches supply host lengths in request order.
        """
        if table.ndim != 2 or not 1 <= table.shape[0] <= self.batch or table.shape[1] != self.length // 128:
            raise ValueError("Invalid request count or page table width")
        if q.ndim != 3 or q.shape[1:] != (32, 128) or k.ndim != 4 or k.shape[1:] != (128, 1, 128):
            raise ValueError("Expected [rows, 32, 128] queries and [pages, 128, 1, 128] keys")
        if qs.shape != q.shape[:2] or w.shape != qs.shape or ks.shape != k.shape[:-1]:
            raise ValueError("Invalid query scales, head weights or key scales")
        rows = q.shape[0]
        if isinstance(query_lengths, Sequence):
            query_lengths = tuple(query_lengths)
        elif query_lengths is not None and type(query_lengths) is not int:
            raise ValueError("Expected query_lengths to be an integer or a host sequence")
        geometry = (table.shape[0], rows, query_lengths)
        if geometry != self._geometry:
            self._groups = _request_groups(table.shape[0], rows, query_lengths)
            self._binned = None
            if self.length == 16384:
                self._binned = BinnedQueries.for_groups(self._groups, rows, _MAX_SCORE_ROWS, q.device)
            self._chunks = None
            self._geometry = geometry
        groups = self._groups
        cap = _MAX_SCORE_ROWS
        if self.length == 16384 and len(groups) == 1 and groups[0][0] == 15:
            cap = _SHORT_15_SCORE_ROWS
        needed = min(cap, max(tokens * len(requests) for tokens, requests, _ in groups))
        if self._binned is not None:
            needed = self._binned.score_rows
        if needed > self.scores.shape[0]:
            self._reserve(needed)
        # The V1 API accepts BF16 head weights. Widen once before gathering or chunking.
        w = w.float().contiguous()
        k = k.reshape(-1, 128)
        ks = ks.reshape(-1, 128)
        if len(groups) == 1 and rows <= needed:
            return self._score_select(q, k, qs, w, ks, table, groups[0][0])

        if self._output is None or self._output.shape[0] < rows:
            self._output = torch.empty((rows, 2048), dtype=torch.int32, device=q.device)
        out = self._output[:rows]
        if self._binned is not None:
            return self._binned.run(self, q, k, qs, w, ks, table, out)
        if self._chunks is None:
            self._chunks = tuple(_request_chunks(groups, needed, q.device))
        for tokens, req_ids, row_ids in self._chunks:
            if isinstance(req_ids, slice):
                self._score_select(q[row_ids], k, qs[row_ids], w[row_ids], ks, table[req_ids], tokens, out[row_ids])
            else:
                query = q.view(torch.uint8).index_select(0, row_ids).view(q.dtype)
                selected = self._score_select(
                    query,
                    k,
                    qs.index_select(0, row_ids),
                    w.index_select(0, row_ids),
                    ks,
                    table.index_select(0, req_ids),
                    tokens,
                )
                out.index_copy_(0, row_ids, selected.view(-1, 2048))
        return out.view(-1, 1, 2048)
