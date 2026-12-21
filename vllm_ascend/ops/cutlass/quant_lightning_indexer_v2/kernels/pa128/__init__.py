"""Paged MXFP8 score and TopK kernels shared by QLI V2."""

CONTEXT_BUCKETS = (16384, 131072, 262144, 1_048_576)
FP32_PREFILL_TILE_ROWS = 4
FP32_SPLIT_M_ROWS = 8
SPLIT_M_MIN_KEYS = 8192
SPLIT_M_THREE_WAVES_MIN_KEYS = 49152
# Limit the score ring to the existing maximum per block (4 rows x 1M).
SPLIT_M_MAX_KEYS = CONTEXT_BUCKETS[-1] * FP32_PREFILL_TILE_ROWS // FP32_SPLIT_M_ROWS
MIN_PREFILL_QUERY_LEN = 256


def supports_fp32_prefill_layout(offsets: tuple[int, ...], max_key_length: int) -> bool:
    return (
        2 <= len(offsets) <= 101
        and offsets[0] == 0
        and 1 <= max_key_length <= CONTEXT_BUCKETS[-1]
        and all(
            FP32_PREFILL_TILE_ROWS <= end - start <= max_key_length and (end - start) % FP32_PREFILL_TILE_ROWS == 0
            for start, end in zip(offsets, offsets[1:])
        )
    )


def use_split_m_prefill(offsets: tuple[int, ...], max_key_length: int, blocks: int) -> bool:
    """Choose the 8-row tile only for a validated, aligned PCP layout."""
    if not SPLIT_M_MIN_KEYS <= max_key_length <= SPLIT_M_MAX_KEYS:
        return False
    if any(offset % FP32_SPLIT_M_ROWS for offset in offsets):
        return False
    # One wave already fits. Three 4-row waves become two 8-row waves,
    # which does not amortize the larger tile at shorter KV lengths.
    rows_per_wave = blocks * FP32_PREFILL_TILE_ROWS
    waves = (offsets[-1] + rows_per_wave - 1) // rows_per_wave
    return waves > 1 and (waves != 3 or max_key_length >= SPLIT_M_THREE_WAVES_MIN_KEYS)


def is_uniform_short_decode(queries: tuple[int, ...]) -> bool:
    return bool(queries) and 0 < queries[0] < MIN_PREFILL_QUERY_LEN and all(q == queries[0] for q in queries)


def host_variant(queries: tuple[int, ...], keys: tuple[int, ...]) -> str | None:
    """Select the upstream host-length pipeline for a pure batch."""
    if not 1 <= len(queries) == len(keys) <= 100 or any(k < q for q, k in zip(queries, keys)):
        return None
    context = max(keys)
    if context > CONTEXT_BUCKETS[-1]:
        return None
    if len(queries) <= 20 and is_uniform_short_decode(queries):
        return "decode"
    if context >= CONTEXT_BUCKETS[0] and all(q >= MIN_PREFILL_QUERY_LEN and q % 8 == 0 for q in queries):
        return "prefill"
    return None
