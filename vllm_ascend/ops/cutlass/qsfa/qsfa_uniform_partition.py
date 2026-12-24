# Adapted from aaaakai/QuantSparseFlashAttention@4de4acabfa10/operator/qsfa_uniform_partition.py.
"""Keep explicit query partitions live across ACL Graph replays."""

from itertools import pairwise

import torch


def model_offsets(batch, span, device):
    return torch.arange(0, (batch + 1) * span, span, device=device, dtype=torch.int32)


def query_partition(cu, batch, rows, device):
    if cu is None:
        span = rows // batch
        return model_offsets(batch, span, device), span

    # Eager keeps its value diagnostics. A captured graph cannot read back device
    # values, and the caller must supply valid offsets on every replay.
    if not torch.npu.is_current_stream_capturing():
        offsets = cu.tolist()
        if offsets[0] != 0 or offsets[-1] != rows or any(a > b for a, b in pairwise(offsets)):
            raise ValueError("query offsets must be nondecreasing and span all T rows")
    # Even initially uniform offsets may change in place. Zero selects the
    # device-side partition lookup in both the page resolver and attention.
    return cu, 0
