# ruff: noqa
# Distributed under the CANN Open Software License Agreement Version 2.0.
# See LICENSE in this directory.
"""QSFA for the measured 950DT model grid, with full-TopK tail streaming."""

from . import qsfa_page_dispatch as baseline
from . import qsfa_phased_stream as short
from . import qsfa_phased_stream_wide_address as large
from . import qsfa_cached_stream as cached_short
from . import qsfa_cached_stream_wide_address as cached_large

_MODE2_MAX_PAGES_PER_SEQ = baseline._MODE2_MAX_PAGES_PER_SEQ
_MODE2_SINGLE_LAUNCH_ROWS = baseline._MODE2_SINGLE_LAUNCH_ROWS
_LARGE_ROW_THRESHOLD = 1 + (2**31 - 1) // (64 * 576)


def run(q, quant_mode, *args, **kwargs):
    table = kwargs.get("ori_block_table", args[4] if len(args) > 4 else None)
    if table is None or table.ndim != 2:
        return baseline.run(q, quant_mode, *args, **kwargs)
    batch, pages = table.shape
    rows = q.shape[0]
    if pages not in (17, 32, 64) or not (2 <= batch <= 20) or rows % batch:
        return baseline.run(q, quant_mode, *args, **kwargs)
    span = rows // batch
    packed = kwargs.get("packed_causal_topk", args[28] if len(args) > 28 else False)
    mask = kwargs.get("ori_mask_mode", args[20] if len(args) > 20 else 0)
    caps = kwargs.get("ori_topk_length", args[13] if len(args) > 13 else None)
    sinks = kwargs.get("sinks", args[15] if len(args) > 15 else None)
    lse = kwargs.get("return_softmax_lse", args[27] if len(args) > 27 else False)
    if (
        span not in (1024, 4096, 8192)
        or pages * 128 >= span + 2048
        or not packed
        or mask != 3
        or caps is not None
        or sinks is not None
        or lse
    ):
        return baseline.run(q, quant_mode, *args, **kwargs)
    # The per-sequence loop reuses KV over many rows in a long full-TopK tail.
    if pages >= 32:
        op = cached_large if rows > _LARGE_ROW_THRESHOLD else cached_short
    else:
        op = large if rows > _LARGE_ROW_THRESHOLD else short
    return op.run(q, quant_mode, *args, **kwargs)
