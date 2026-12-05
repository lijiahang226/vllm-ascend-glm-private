"""Use shape-derived host offsets only for the device tensor we constructed."""

from contextlib import contextmanager
from contextvars import ContextVar

import torch

_active = ContextVar("qsfa_uniform_offsets", default=None)


@contextmanager
def model_offsets(batch, span, device):
    end = (batch + 1) * span
    cu = torch.arange(0, end, span, device=device, dtype=torch.int32)
    token = _active.set((cu, tuple(range(0, end, span))))
    try:
        yield cu
    finally:
        _active.reset(token)


def known_offsets(cu):
    pair = _active.get()
    return pair if pair is not None and pair[0] is cu else None
