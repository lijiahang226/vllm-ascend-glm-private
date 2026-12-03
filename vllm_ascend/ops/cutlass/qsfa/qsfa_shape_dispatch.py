# ruff: noqa
# Distributed under the CANN Open Software License Agreement Version 2.0.
# See LICENSE in this directory.
"""Public mode-2 entry point for the model matrix. No concatenation or retained KV needed."""

from . import qsfa_short_query_attention as original
from . import qsfa_regular_attention as short
from . import qsfa_large_attention as large
from . import qsfa_wide_table_attention as wide

_MODE2_MAX_PAGES_PER_SEQ = 8192
_MODE2_SINGLE_LAUNCH_ROWS = 1 << 19  # top-k element offsets remain within signed int32


def run(q, quant_mode, *args, **kwargs):
    table = kwargs.get("ori_block_table", args[4] if len(args) > 4 else None)
    if q.shape[0] > _MODE2_SINGLE_LAUNCH_ROWS:
        raise ValueError("mode 2: split calls above 524288 query rows")
    if table is not None and table.ndim == 2 and table.shape[1] > 1024:
        op = wide
    elif q.shape[0] > 1 + (2**31 - 1) // (64 * 576):
        op = large
    elif q.shape[0] < 32:
        op = original
    else:
        op = short
    return op.run(q, quant_mode, *args, **kwargs)
