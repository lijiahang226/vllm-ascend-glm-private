# SPDX-License-Identifier: Apache-2.0
"""GLM query and page metadata for the public FlashInfer Ascend indexer."""

import torch

MAX_ROWS = 4096
MAX_BATCH = 256
TOPK = 2048
MAX_CAPACITY = 4_194_304
_PAGE = 128
_SHORT_PAGES = 127  # PR 206 uses fused prefill starting at 16K KV tokens.


def run(query, key, weights, query_scale, key_scale, starts, lengths, table):
    from flashinfer.attention import quant_lightning_indexer

    indices, _ = quant_lightning_indexer(
        query, key, weights, query_scale, key_scale, starts, lengths, table, topk=TOPK, backend="catlass_dsl"
    )
    return indices


def warmup(key, scale, capacity, shapes):
    """Use the same public API and query spans as runtime, with no visible model KV."""
    if not 0 < capacity <= MAX_CAPACITY or key.shape[1:] != (_PAGE, 1, 128) or scale.shape != (*key.shape[:3], 2, 2):
        return 0
    pages = (capacity + _PAGE - 1) // _PAGE
    device = key.device
    # PR 206 selects the query tiling using rows per request. In particular,
    # B requests with four queries each use a different path from one with 4B.
    cases = {
        (batch, span, width)
        for batch, span in shapes
        if 0 < batch <= MAX_BATCH and 0 < batch * span <= MAX_ROWS
        for width in (pages, min(_SHORT_PAGES, pages))
    }
    for batch, span, width in sorted(cases):
        rows = batch * span
        run(
            torch.zeros((rows, 32, 128), dtype=torch.uint8, device=device).view(torch.float8_e4m3fn),
            key,
            torch.zeros((rows, 32), dtype=torch.float32, device=device),
            torch.full((rows, 32, 2, 2), 127, dtype=torch.uint8, device=device).view(torch.float8_e8m0fnu),
            scale,
            torch.arange(0, rows + 1, span, dtype=torch.int32, device=device),
            torch.zeros((batch,), dtype=torch.int32, device=device),
            torch.zeros((batch, width), dtype=torch.int32, device=device),
        )
    return len(cases)
