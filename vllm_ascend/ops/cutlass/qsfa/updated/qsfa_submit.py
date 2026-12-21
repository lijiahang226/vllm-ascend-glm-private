"""Reuse flat QSFA launch descriptors with the installed CATLASS executor."""

from copy import copy
from dataclasses import replace
from functools import lru_cache
from struct import Struct

import catlass.tla as tla

from .qsfa_launch import _SUPPORTS_PAYLOAD, FlatBinding
from .qsfa_launch import launch_args as ordinary_args

_POINTERS = Struct("<QQ")
_SCALE = Struct("<d")
_PLANS = {}
_MAX_PLANS = 16
_MAX_SHAPES = 16
_MAX_SCALARS = 32


@lru_cache(maxsize=_MAX_SCALARS)
def page_scalars(rows, q_span, width, pages):
    return tuple(map(tla.Int32, (rows, q_span, width, pages)))


def attention_scalars(scale, rows, batch, q_span, pages, width):
    # Preserve the bit pattern (including signed zero) in the cache key.
    return _attention_scalars(_SCALE.pack(scale), rows, batch, q_span, pages, width)


@lru_cache(maxsize=_MAX_SCALARS)
def _attention_scalars(scale_bytes, rows, batch, q_span, pages, width):
    return (tla.Float32(_SCALE.unpack(scale_bytes)[0]), *map(tla.Int32, (rows, batch, q_span, pages, width)))


class _PayloadArgument:
    @staticmethod
    def generate_launch_payload(args):
        return args[0]


class _Plan:
    def __init__(self, compiled, n_tensors):
        binder = compiled.execution_args
        runs = binder.abi_packer.memref_runs
        if (
            len(runs) != n_tensors
            or {r.logical_index for r in runs} != set(range(n_tensors))
            or any(r.value_indices is not None and tuple(r.value_indices[:2]) != (0, 1) for r in runs)
        ):
            raise ValueError("This specialization requires adjacent allocated and aligned pointers per input")
        self.offsets = tuple(r.start for r in sorted(runs, key=lambda r: r.logical_index))
        ordered = sorted(self.offsets)
        if not callable(getattr(binder, "generate_launch_payload", None)) or not ordered or ordered[0] < 0:
            raise ValueError("Missing launch packer or invalid memref offset")
        if any(b - a < _POINTERS.size for a, b in zip(ordered, ordered[1:])):
            raise ValueError("Overlapping memref pointers")
        self.native = compiled
        self.binder = binder
        self.shapes = {}
        # Scope the descriptor adapter to this executor. Catlass still owns the
        # loaded binary, device checks, current stream, debug handling and submission.
        native_executor = compiled._get_executor()
        self.executor = copy(native_executor)
        self.executor.jit_module = replace(native_executor.jit_module, execution_args=_PayloadArgument())

    def prepare(self, bindings, scalars):
        # Each view's data_ptr already contains its storage offset. Distinct
        # streams and concurrent calls get distinct immutable payloads.
        tensors = tuple(b.tensor for b in bindings)
        sizes = tuple(t.numel() for t in tensors)
        key = (id(scalars), sizes)
        entry = self.shapes.get(key)
        pointers = tuple(t.data_ptr() for t in tensors)
        if entry is None or entry[0] is not scalars:
            reference = self.binder.generate_launch_payload(bindings + scalars)
            if not isinstance(reference, bytes):
                return self.native, bindings + scalars
            template = bytearray(reference)
            for offset, ptr in zip(self.offsets, pointers):
                if offset + _POINTERS.size > len(reference) or _POINTERS.unpack_from(reference, offset) != (ptr, ptr):
                    return self.native, bindings + scalars
                _POINTERS.pack_into(template, offset, 0, 0)
            entry = (scalars, bytes(template))
            if len(self.shapes) >= _MAX_SHAPES:
                self.shapes.clear()
            self.shapes[key] = entry
            return self.executor, (reference,)
        payload = bytearray(entry[1])
        for offset, ptr in zip(self.offsets, pointers):
            _POINTERS.pack_into(payload, offset, ptr, ptr)
        return self.executor, (bytes(payload),)


def launch_args(cache, key, kernel, tensors, scalars, constants, arch, limit=None):
    compiled, args = ordinary_args(cache, key, kernel, tensors, scalars, constants, arch, limit)
    n = len(tensors)
    if not _SUPPORTS_PAYLOAD or not all(type(b) is FlatBinding for b in args[:n]):
        return compiled, args
    try:
        plan = _PLANS[compiled]
    except KeyError:
        if len(_PLANS) >= _MAX_PLANS:
            _PLANS.clear()
        try:
            plan = _Plan(compiled, n)
        except (AttributeError, TypeError, ValueError):
            plan = None
        _PLANS[compiled] = plan
    return plan.prepare(args[:n], scalars) if plan is not None else (compiled, args)
