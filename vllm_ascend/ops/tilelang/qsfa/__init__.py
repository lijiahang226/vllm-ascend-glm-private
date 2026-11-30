# SPDX-License-Identifier: Apache-2.0

import torch

from .cq_fine2 import QSFA as CqFine2
from .general import GeneralQSFA
from .nov_anchor_qpingtail import QSFA as NovAnchorQpingtail
from .packed_tail_dma import QSFA as PackedTailDma
from .packedcast import QSFA as Packedcast
from .query_layout import MAX_BATCH, MAX_LAUNCH_ROWS, normalize_layout
from .sm15_buf_split import QSFA as Sm15BufSplit
from .sm15_pair_fine import QSFA as Sm15PairFine
from .sm15_pair_split import QSFA as Sm15PairSplit
from .sm15_small_best import QSFA as Sm15SmallBest
from .sm15_tail2 import QSFA as Sm15Tail2
from .small_dma_mask import QSFA as SmallDmaMask
from .stream import QSFA as Stream

_SCHEDULES = (
    SmallDmaMask,  # B1
    SmallDmaMask,  # B2
    SmallDmaMask,  # B3
    Sm15SmallBest,  # B4
    Packedcast,  # B5
    Sm15PairFine,  # B6
    PackedTailDma,  # B7
    Sm15Tail2,  # B8
    Packedcast,  # B9
    Packedcast,  # B10
    Sm15PairFine,  # B11
    Sm15BufSplit,  # B12
    Sm15PairSplit,  # B13
    Packedcast,  # B14
    Packedcast,  # B15
    Stream,  # B16
    CqFine2,  # B17
    NovAnchorQpingtail,  # B18
    Packedcast,  # B19
    Stream,  # B20
    Stream,  # B21
    CqFine2,  # B22
    NovAnchorQpingtail,  # B23
    Packedcast,  # B24
    Stream,  # B25
    Stream,  # B26
    CqFine2,  # B27
    NovAnchorQpingtail,  # B28
    NovAnchorQpingtail,  # B29
    Stream,  # B30
    Stream,  # B31
    Stream,  # B32
    CqFine2,  # B33
    Packedcast,  # B34
    Packedcast,  # B35
    Stream,  # B36
    Stream,  # B37
    CqFine2,  # B38
    NovAnchorQpingtail,  # B39
    Packedcast,  # B40
    Stream,  # B41
    Stream,  # B42
    CqFine2,  # B43
    Packedcast,  # B44
    Packedcast,  # B45
    Stream,  # B46
    Stream,  # B47
    Stream,  # B48
    CqFine2,  # B49
    Packedcast,  # B50
)


class QSFA:
    """Pass1 attention. With stats=True, also return FP32 logsumexp [tokens, heads, 1]."""

    def __init__(self, q, idx, stats=False, *, query_lengths=6, prefill=False, causal=True):
        self.rows = q.size(0)
        if prefill:
            if (
                type(query_lengths) is not int
                or not 1 <= query_lengths <= MAX_LAUNCH_ROWS
                or self.rows % query_lengths
                or not 1 <= self.rows // query_lengths <= MAX_BATCH
            ):
                raise ValueError("Expected uniform prompt chunks of up to 4096 query tokens")
            tokens, counts = query_lengths, ()
            self.batch = self.rows // tokens
        else:
            self.batch, tokens, counts = normalize_layout(self.rows, query_lengths)
        if q.shape != (self.rows, 64, 576) or idx.ndim != 3 or idx.shape[:2] != (self.rows, 1):
            raise ValueError("Expected query [T, 64, 576] and indices [T, 1, K]")
        if q.dtype != torch.bfloat16 or idx.dtype != torch.int32 or idx.device != q.device:
            raise ValueError("Expected a BF16 query and INT32 indices on the same device")
        self.device = q.device
        self.topk = idx.shape[-1]
        if not 1 <= self.topk <= 2048:
            raise ValueError("Expected between 1 and 2048 sparse indices per query")
        kernel_topk = (self.topk + 127) // 128 * 128 if self.topk <= 512 else 2048
        self.padded_indices = None
        if self.topk < kernel_topk:
            # All schedules mask negative indices. Preserve that sentinel between calls.
            self.padded_indices = idx.new_full((self.rows, 1, kernel_topk), -1)
            idx = self.padded_indices
        self.padded_table = None
        self.table_width = 0
        if stats or not causal or self.topk <= 512:
            # The stable kernel retains the maxima and masses for every head.
            self.op = GeneralQSFA(
                q,
                idx,
                tokens,
                counts,
                stable_only=kernel_topk not in (128, 512),
                return_lse=stats,
                causal=causal,
            )
        elif not prefill and tokens == 6 and self.batch <= len(_SCHEDULES):
            self.op = _SCHEDULES[self.batch - 1](q, idx, stats)
        else:
            self.op = GeneralQSFA(q, idx, tokens, counts)

    def __call__(self, q, kv, idx, table, lens):
        if q.shape != (self.rows, 64, 576) or idx.shape != (self.rows, 1, self.topk):
            raise ValueError("The query and index shapes must match the initialized layout")
        if q.dtype != torch.bfloat16 or any(x.dtype != torch.int32 for x in (idx, table, lens)):
            raise ValueError("Expected a BF16 query and INT32 indices, page table and KV lengths")
        if any(x.device != self.device for x in (q, kv, idx, table, lens)):
            raise ValueError("All inputs must be on the workspace device")
        if kv.ndim != 4 or kv.shape[1:] != (128, 1, 656) or kv.element_size() != 1:
            raise ValueError("Expected a packed KV cache with shape [P, 128, 1, 656] and byte elements")
        if not kv.is_contiguous():
            raise ValueError("The packed KV cache must be contiguous")
        if (
            table.ndim != 2
            or table.shape[0] != self.batch
            or not 1 <= table.shape[1] <= 1024
            or lens.shape != (self.batch,)
        ):
            raise ValueError("Expected a page table with 1–1024 columns per request and KV lengths [B]")
        if self.padded_indices is not None:
            self.padded_indices[:, :, : self.topk].copy_(idx)
            idx = self.padded_indices
        else:
            idx = idx.contiguous()
        if table.shape[1] < 1024:
            if self.table_width != table.shape[1]:
                self.padded_table = table.new_zeros((self.batch, 1024))
                self.table_width = table.shape[1]
            self.padded_table[:, : self.table_width].copy_(table)
            table = self.padded_table
        else:
            table = table.contiguous()
        return self.op(q.contiguous(), kv, idx, table, lens.contiguous())
