# ruff: noqa
# Distributed under the CANN Open Software License Agreement Version 2.0.
# See LICENSE in this directory.
"""QSFA V10 uses consumed KV slots for intermediate probabilities and schedules paired PV panels."""

from . import qsfa_stream_dispatch as baseline
from . import qsfa_tile_attention as cached_gather

_MODE2_MAX_PAGES_PER_SEQ = baseline._MODE2_MAX_PAGES_PER_SEQ
_MODE2_SINGLE_LAUNCH_ROWS = baseline._MODE2_SINGLE_LAUNCH_ROWS
_MAX_I32_QUERY_ROWS = 1 + (2**31 - 1) // (64 * 576)


def run(q, quant_mode, *args, **kwargs):
    def argument(name, index, default=None):
        return kwargs.get(name, args[index] if len(args) > index else default)

    table = argument("ori_block_table", 4)
    if int(quant_mode) == 2 and table is not None and table.ndim == 2:
        batch, pages = table.shape
        rows = q.shape[0]
        if batch > 0 and rows % batch == 0 and rows <= _MAX_I32_QUERY_ROWS:
            span = rows // batch
            if (
                span in (1024, 4096, 8192)
                and 0 < pages <= 1024
                and pages * 128 >= span + 2048
                and argument("packed_causal_topk", 28, False)
                and argument("ori_mask_mode", 20, 0) == 3
                and argument("ori_topk_length", 13) is None
                and argument("sinks", 15) is None
                and not argument("return_softmax_lse", 27, False)
            ):
                return cached_gather.run(q, quant_mode, *args, **kwargs)
    return baseline.run(q, quant_mode, *args, **kwargs)
