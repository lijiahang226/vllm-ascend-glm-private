# SPDX-License-Identifier: Apache-2.0

import torch

from .qli_longnz import compile_longnz
from .qli_nz import compile_nz
from .qli_pivot import PivotSelect
from .qli_row import RowSelect
from .qli_row_small import RowSelect as SingleRequestSelect


class Indexer:
    """Single-stream FP8 decode indexer. Returned indices alias the reusable output buffer."""

    def __init__(self, batch, length):
        if length not in (16384, 921600) or not 1 <= batch <= 64:
            raise ValueError("Expected capacity 1..64 and KV length 16384 or 921600")
        self.per_task = 128 if length == 16384 else 240
        self.scores = torch.empty((batch * 5, length), dtype=torch.float32, device="npu")
        if length == 16384:
            self.kernel = compile_nz(length, self.per_task, 4)
            self.select = RowSelect(batch * 5)
            self.single = SingleRequestSelect(5)
        else:
            self.kernel = compile_longnz(length, self.per_task, 4)
            self.select = PivotSelect(batch * 5)

    def __call__(self, q, k, qs, w, ks, table):
        rows = q.shape[0]
        batch, remainder = divmod(rows, 5)
        if remainder or not 1 <= rows <= self.scores.shape[0] or q.shape[1:] != (32, 128):
            raise ValueError("Expected five query tokens per request and 32 heads of dimension 128")
        if table.shape != (batch, self.scores.shape[1] // 128) or k.shape[1:] != (128, 1, 128):
            raise ValueError("Invalid page table or paged key dimensions")
        if qs.shape != q.shape[:2] or w.shape != qs.shape or ks.shape != k.shape[:-1]:
            raise ValueError("Invalid query scales, head weights or key scales")
        scores = self.scores[:rows]
        self.kernel(
            q.reshape(-1, 128), k.reshape(-1, 128), qs.reshape(-1), w.reshape(-1), ks.reshape(-1, 128), table, scores
        )
        if batch == 1 and self.scores.shape[1] == 16384:
            return self.single(scores)
        return self.select(scores)
