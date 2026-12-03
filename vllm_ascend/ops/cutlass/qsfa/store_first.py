# ruff: noqa
# Distributed under the CANN Open Software License Agreement Version 2.0.
# See LICENSE in this directory.
"""QSFA with resident Q panels on the shared physical KV page path."""

from . import qsfa_tile_dispatch as baseline
from . import store_first_attention as decoded_attention

_MODE2_MAX_PAGES_PER_SEQ = baseline._MODE2_MAX_PAGES_PER_SEQ
_MODE2_SINGLE_LAUNCH_ROWS = baseline._MODE2_SINGLE_LAUNCH_ROWS
_MAX_QUERY_ROWS = 1 + (2**31 - 1) // (64 * 576)


def run(q, quant_mode, *args, **kwargs):
    def argument(name, index, default=None):
        return kwargs.get(name, args[index] if len(args) > index else default)

    table = argument("ori_block_table", 4)
    kv = argument("ori_kv", 0)
    if int(quant_mode) == 2 and table is not None and table.ndim == 2 and kv is not None and kv.ndim == 4:
        batch, width = table.shape
        rows = q.shape[0]
        if batch > 0 and 16384 <= rows <= _MAX_QUERY_ROWS and rows % batch == 0:
            span = rows // batch
            if (
                span in (4096, 8192)
                and width in (64, 80)
                and width * 128 >= span + 2048
                and 0 < kv.shape[0] <= batch * width
                and argument("packed_causal_topk", 28, False)
                and argument("ori_mask_mode", 20, 0) == 3
                and argument("ori_topk_length", 13) is None
                and argument("sinks", 15) is None
                and not argument("return_softmax_lse", 27, False)
            ):
                return decoded_attention.run(q, quant_mode, *args, **kwargs)
    result = baseline.run(q, quant_mode, *args, **kwargs)
    if int(quant_mode) == 2 and argument("return_softmax_lse", 27, False):
        from .qsfa_empty_lse import mask_empty_spans

        mask_empty_spans(
            result[1],
            argument("cu_seqlens_q", 5),
            argument("seqused_q", 8),
            argument("seqused_ori_kv", 9),
            table,
            argument("ori_mask_mode", 20, 0),
        )
    return result
