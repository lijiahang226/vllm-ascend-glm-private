# ruff: noqa
# Distributed under the CANN Open Software License Agreement Version 2.0.
# See LICENSE in this directory.
"""QSFA model entry with direct or windowed lookup and batched translation."""

from . import qsfa_group_dispatch as baseline
from . import qsfa_s2_direct_kernel as direct
from . import qsfa_s2_window_kernel as windowed
from . import qsfa_group_wide as grouped

_MODE2_MAX_PAGES_PER_SEQ = baseline._MODE2_MAX_PAGES_PER_SEQ
_MODE2_SINGLE_LAUNCH_ROWS = baseline._MODE2_SINGLE_LAUNCH_ROWS


def run(q, quant_mode, *args, **kwargs):
    table = kwargs.get("ori_block_table", args[4] if len(args) > 4 else None)
    if table is not None and table.ndim == 2:
        width = table.shape[1]
        rows = q.shape[0]
        if 1024 < width <= 1536 and rows <= _MODE2_SINGLE_LAUNCH_ROWS:
            return direct.run(q, quant_mode, *args, **kwargs)
        if 1536 < width <= 8192 and 0 < rows <= 128:
            return windowed.run(q, quant_mode, *args, **kwargs)
        if 1536 < width < 8192 and 16384 <= rows <= _MODE2_SINGLE_LAUNCH_ROWS:
            return grouped.run(q, quant_mode, *args, **kwargs)
    return baseline.run(q, quant_mode, *args, **kwargs)
