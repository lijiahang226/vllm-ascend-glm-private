# SPDX-License-Identifier: Apache-2.0
"""GLM paged MXFP8 indexer backed by FlashInfer Ascend PR 120."""

from functools import lru_cache

import torch

from .._launcher import compile_only

PAGE = 128
HEADS = 32
DIM = 128
TOPK = 2048
MAX_ROWS = 4096
MAX_BATCH = 256
MAX_CAPACITY = 4_194_304


@lru_cache(maxsize=1)
def _runner():
    from .runner import CatlassDslQuantLightningIndexerRunner

    return CatlassDslQuantLightningIndexerRunner(None)


def run(query, key, weights, query_scale, key_scale, starts, lengths, table):
    """Use the replicated GLM indexer. All causal ends and page IDs stay live."""
    rows = query.shape[0]
    indices = query.new_empty((rows, 1, TOPK), dtype=torch.int32)
    scores = query.new_empty((0,), dtype=torch.bfloat16)
    _runner()(
        query,
        key,
        weights,
        query_scale,
        key_scale,
        starts,
        lengths,
        table,
        None,
        indices,
        scores,
        cp_world=1,
        cp_rank=0,
        cp_kv_cache_interleave_size=PAGE,
        topk=TOPK,
        max_kv_len=None,
    )
    return indices


def warmup(key, scale, capacity, row_counts):
    if not 0 < capacity <= MAX_CAPACITY or key.shape[1:] != (PAGE, 1, DIM) or scale.shape != (*key.shape[:3], 2, 2):
        return 0
    pages = (capacity + PAGE - 1) // PAGE
    device = key.device
    cases = set()
    with compile_only():
        for rows in row_counts:
            rows = min(MAX_ROWS, rows)
            if rows < 1:
                continue
            # Include both score+TopK and fused specializations where applicable.
            for width in {pages, min(128, pages)}:
                if (rows, width) in cases:
                    continue
                cases.add((rows, width))
                run(
                    torch.empty((rows, HEADS, DIM), dtype=torch.float8_e4m3fn, device=device),
                    key,
                    torch.empty((rows, HEADS), dtype=torch.float32, device=device),
                    torch.empty((rows, HEADS, 2, 2), dtype=torch.float8_e8m0fnu, device=device),
                    scale,
                    torch.empty((2,), dtype=torch.int32, device=device),
                    torch.empty((1,), dtype=torch.int32, device=device),
                    torch.empty((1, width), dtype=torch.int32, device=device),
                )
    return len(cases)
