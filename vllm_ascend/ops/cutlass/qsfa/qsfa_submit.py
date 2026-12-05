# ruff: noqa
# Distributed under the CANN Open Software License Agreement Version 2.0.
# See LICENSE in this directory.
"""Specialize flat QSFA launch descriptors on Catlass 2.2.1. All launches use its executor."""

from copy import copy
from dataclasses import replace
from struct import Struct

from .qsfa_launch import FlatBinding, _SUPPORTED, launch_args as ordinary_args

_POINTERS = Struct("<QQ")
_PLANS = {}
_MAX_SHAPES = 16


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
            template = bytearray(reference)
            for offset, ptr in zip(self.offsets, pointers):
                if _POINTERS.unpack_from(reference, offset) != (ptr, ptr):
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
    if not _SUPPORTED or not all(type(b) is FlatBinding for b in args[:n]):
        return compiled, args
    if compiled not in _PLANS:
        if len(_PLANS) >= 16:
            _PLANS.clear()
        try:
            plan = _Plan(compiled, n)
        except (AttributeError, TypeError, ValueError):
            plan = None
        _PLANS[compiled] = plan
    plan = _PLANS[compiled]
    return plan.prepare(args[:n], scalars) if plan is not None else (compiled, args)
