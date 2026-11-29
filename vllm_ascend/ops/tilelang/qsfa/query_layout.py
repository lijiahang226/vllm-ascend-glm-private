# SPDX-License-Identifier: Apache-2.0
"""Row addressing shared by the fast and stable-softmax QSFA kernels."""

from numbers import Integral

MAX_BATCH = 10000
MAX_QUERY_TOKENS = 15
# Keep Q/output addressing inside the 32-bit vector addressing range.
MAX_LAUNCH_ROWS = 4096


def stream_group(rows):
    """Choose rows per block for a stream launch on 32 cube cores."""

    # A wave lasts for an entire group's serial work, even when the last
    # block is only partly occupied. Prefer a longer pipeline at equal work.
    def cost(group):
        wave_capacity = 32 * group
        waves = (rows + wave_capacity - 1) // wave_capacity
        return waves * group, -group

    return min(range(1, 11), key=cost)


def normalize_layout(rows, query_lengths):
    """Return the batch size, uniform query length (zero for ragged), and ragged counts."""
    if isinstance(query_lengths, Integral) and not isinstance(query_lengths, bool):
        tokens = int(query_lengths)
        if not 1 <= tokens <= MAX_QUERY_TOKENS or not 1 <= rows <= MAX_BATCH * tokens or rows % tokens:
            raise ValueError(
                "Expected 1–10000 requests with 1–15 query tokens each; six queries per request by default"
            )
        return rows // tokens, tokens, ()
    if not isinstance(query_lengths, (tuple, list)) or not 1 <= len(query_lengths) <= MAX_BATCH:
        raise ValueError("Pass a CPU list or tuple with one query token count per request")
    if any(isinstance(n, bool) or not isinstance(n, Integral) or not 1 <= n <= MAX_QUERY_TOKENS for n in query_lengths):
        raise ValueError("Each request must contain 1–15 queries")
    counts = tuple(int(n) for n in query_lengths)
    if sum(counts) != rows:
        raise ValueError("The sum of query token counts must match the packed query rows")
    if counts.count(counts[0]) == len(counts):
        return len(counts), counts[0], ()
    return len(counts), 0, counts


def request_index(row, metadata, tokens):
    if tokens:
        return row // tokens
    return metadata[row]


def length_index(row, rows, tokens):
    if tokens:
        return row // tokens
    return rows + row


def causal_offset(row, tokens):
    if tokens:
        return row % tokens - (tokens - 1)
    # The second half of the ragged metadata contains per-row visible KV lengths.
    return 0
