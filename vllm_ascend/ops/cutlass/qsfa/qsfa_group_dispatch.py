# ruff: noqa
# Distributed under the CANN Open Software License Agreement Version 2.0.
# See LICENSE in this directory.
"""V5 host launch, with grouped translation on large 8192-page input tables."""

from . import qsfa_shape_dispatch as base
from . import qsfa_group_wide as large_wide

_MODE2_MAX_PAGES_PER_SEQ = base._MODE2_MAX_PAGES_PER_SEQ
_MODE2_SINGLE_LAUNCH_ROWS = base._MODE2_SINGLE_LAUNCH_ROWS


def run(q, quant_mode, *args, **kwargs):
    table = kwargs.get("ori_block_table", args[4] if len(args) > 4 else None)
    if (
        table is not None
        and table.ndim == 2
        and table.shape[1] == 8192
        and 65536 <= q.shape[0] <= _MODE2_SINGLE_LAUNCH_ROWS
    ):
        return large_wide.run(q, quant_mode, *args, **kwargs)
    return base.run(q, quant_mode, *args, **kwargs)
