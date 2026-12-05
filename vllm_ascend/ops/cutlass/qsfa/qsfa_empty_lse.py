# ruff: noqa
# Distributed under the CANN Open Software License Agreement Version 2.0.
# See LICENSE in this directory.
"""Set the LSE sentinel emitted by AscendC for query rows with no visible KV span."""

import torch


def mask_empty_spans(lse, cu_q, lengths_q, lengths_kv, block_table, mask_mode):
    if lse.numel() == 0:
        return
    if block_table.shape[1] == 0:
        lse.fill_(-torch.inf)
        return
    ends = (
        (cu_q[1:] if cu_q is not None else lengths_q.cumsum(0))
        .to(torch.int64)
        .contiguous()
    )
    positions = torch.arange(lse.shape[1], device=lse.device, dtype=torch.int64)
    sequences = torch.bucketize(positions, ends, right=True)
    visible = lengths_kv.index_select(0, sequences).to(torch.int64)
    if mask_mode == 3:
        visible = visible + positions + 1 - ends.index_select(0, sequences)
    lse.masked_fill_((visible <= 0).view(1, -1, 1), -torch.inf)
