# SPDX-License-Identifier: Apache-2.0

HEAD_TILE = 16
WIDE_HEAD_TILE = 32
REUSE_HEAD_TILE = 64
COMPENSATED_GEOMETRY = (512, 64)
KEY_TILE = 128
QUANT_KEY_TILE = 64
MAX_ACTIVE_BLOCKS = 32
MAX_PACKED_DMA_BYTES = 1024
PIPELINE_CHANNEL_TILE = 64
BF16_DMA_ALIGNMENT = 16
MIN_TP1_COMPENSATED_TOKENS = 3
MIN_TP1_COMPENSATED_TOPK = 512
MIN_TRIM_TOPK = 512
MAX_TRIM_TOPK = 8192
INDEX_LIMIT_BLOCKS = 64
ALL_ROWS = 0
COMPLETE_ROWS = 1
PARTIAL_ROWS = 2
LATENT_DIM_LIMIT = 512
ROPE_DIM_LIMIT = 128


def select_head_tile(tokens: int, heads: int, both_packed: bool) -> int:
    tasks = tokens * ((heads + WIDE_HEAD_TILE - 1) // WIDE_HEAD_TILE)
    if both_packed and heads > HEAD_TILE and tasks >= MAX_ACTIVE_BLOCKS:
        return WIDE_HEAD_TILE
    return HEAD_TILE


def select_split_count(tokens: int, heads: int, topk: int, window: int, packed: bool) -> int:
    if tokens == 0:
        return 1
    key_tile = QUANT_KEY_TILE if packed else KEY_TILE
    key_tiles = (topk + key_tile - 1) // key_tile + (window + key_tile - 1) // key_tile
    tasks = tokens * ((heads + HEAD_TILE - 1) // HEAD_TILE)
    desired = (MAX_ACTIVE_BLOCKS + tasks - 1) // tasks
    # Reuse split variants across ragged batches and reduce uneven worker waves.
    splits = 1 << (desired.bit_length() - 1)
    return min(key_tiles, splits)


DIRECT_FP8_PAGE_SIZE = 128
DIRECT_FP8_MIN_TOKENS = 2
DIRECT_FP8_QUANT_BLOCK = 128
DIRECT_FP8_ROW_BYTES = 656
DIRECT_FP8_TOPK = 2048
DIRECT_FP8_WINDOW = 128

FP8_SCALE_VECTOR_BYTES = 8
MIN_FP8_VECTOR_SCALE_TOKENS = 1024
