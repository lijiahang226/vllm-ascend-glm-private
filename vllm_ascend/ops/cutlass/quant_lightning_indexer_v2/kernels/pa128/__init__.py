"""Paged MXFP8 score and TopK kernels shared by QLI V2."""

CONTEXT_BUCKETS = (16384, 131072, 262144, 900 * 1024)


def host_variant(queries: tuple[int, ...], keys: tuple[int, ...]) -> str | None:
    """Select the upstream host-length pipeline for a pure batch."""
    if not 1 <= len(queries) == len(keys) <= 100 or any(k < q for q, k in zip(queries, keys)):
        return None
    context = max(keys)
    if context > CONTEXT_BUCKETS[-1]:
        return None
    if len(queries) <= 20 and all(q == 6 for q in queries):
        return "decode"
    if context >= CONTEXT_BUCKETS[0] and all(q >= 256 and q % 8 == 0 for q in queries):
        return "prefill"
    return None
