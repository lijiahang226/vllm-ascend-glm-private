# SPDX-License-Identifier: Apache-2.0
"""GLM query and page metadata for the public FlashInfer Ascend indexer."""

import torch

MAX_ROWS = 4096
MAX_BATCH = 256
MAX_CAPACITY = 4_194_304
_PAGE = 128


def run(query, key, weights, query_scale, key_scale, starts, lengths, table):
    from flashinfer.attention import quant_lightning_indexer

    indices, _ = quant_lightning_indexer(
        query, key, weights, query_scale, key_scale, starts, lengths, table, backend="catlass_dsl"
    )
    return indices


def warmup(key, scale, capacity, row_counts):
    if not 0 < capacity <= MAX_CAPACITY or key.shape[1:] != (_PAGE, 1, 128) or scale.shape != (*key.shape[:3], 2, 2):
        return 0
    pages = (capacity + _PAGE - 1) // _PAGE
    device = key.device
    cases = {(min(MAX_ROWS, r), w) for r in row_counts if r > 0 for w in (pages, min(128, pages))}
    # No compile-only option. Use a zero visible prefix and valid offsets.
    for rows, width in sorted(cases):
        run(
            torch.zeros((rows, 32, 128), dtype=torch.uint8, device=device).view(torch.float8_e4m3fn),
            key,
            torch.zeros((rows, 32), dtype=torch.float32, device=device),
            torch.full((rows, 32, 2, 2), 127, dtype=torch.uint8, device=device).view(torch.float8_e8m0fnu),
            scale,
            torch.tensor([0, rows], dtype=torch.int32, device=device),
            torch.zeros((1,), dtype=torch.int32, device=device),
            torch.zeros((1, width), dtype=torch.int32, device=device),
        )
    return len(cases)
