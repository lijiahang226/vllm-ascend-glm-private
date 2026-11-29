# SPDX-License-Identifier: Apache-2.0

from .cq_fine2 import QSFA as CqFine2
from .general import GeneralQSFA
from .nov_anchor_qpingtail import QSFA as NovAnchorQpingtail
from .packed_tail_dma import QSFA as PackedTailDma
from .packedcast import QSFA as Packedcast
from .query_layout import normalize_layout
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
    """Single-stream Pass1 operator for a fixed local batch on Ascend 950DT."""

    def __init__(self, q, idx, stats=False, *, query_lengths=6):
        self.rows = q.size(0)
        self.batch, tokens, counts = normalize_layout(self.rows, query_lengths)
        if stats:
            raise ValueError("Pass1 only produces attention output")
        if q.shape != (self.rows, 64, 576) or idx.shape != (self.rows, 1, 2048):
            raise ValueError("Expected query [T, 64, 576] and indices [T, 1, 2048]")
        if tokens == 6 and self.batch <= len(_SCHEDULES):
            self.op = _SCHEDULES[self.batch - 1](q, idx, stats)
        else:
            self.op = GeneralQSFA(q, idx, tokens, counts)

    def __call__(self, q, kv, idx, table, lens):
        if q.shape != (self.rows, 64, 576) or idx.shape != (self.rows, 1, 2048):
            raise ValueError("The query and index shapes must match the initialized layout")
        if kv.ndim != 4 or kv.shape[1:] != (128, 1, 656) or kv.element_size() != 1:
            raise ValueError("Expected a packed KV cache with shape [P, 128, 1, 656] and byte elements")
        if table.shape != (self.batch, 1024) or lens.shape != (self.batch,):
            raise ValueError("Expected page table [B, 1024] and KV lengths [B]")
        return self.op(q, kv, idx, table, lens)
