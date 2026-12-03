# SPDX-License-Identifier: Apache-2.0

"""Launch prepared, externally validated TileLang kernels without TIR lookups."""

import ctypes

import torch


class PreparedKernel:
    """Internal launcher for kernels whose tensor contract the indexer validates.

    Cache ABI and dynamic-dimension descriptors, never tensor addresses or streams.
    Keeping the compiled kernel alive also keeps its loaded device library alive.
    """

    def __init__(self, kernel):
        self.kernel = kernel
        self.call = None
        try:
            self._prepare(kernel)
        except (AttributeError, KeyError, TypeError):
            # A different TileLang adapter retains its normal, validated launcher.
            self.call = None

    def _prepare(self, kernel):
        adapter = kernel.adapter
        self.lib = adapter.lib
        self.dynamic = tuple(adapter.dynamic_symbolic_map.values())
        self.scalar = {i: param.torch_dtype() for i, param in enumerate(adapter.params) if param.is_scalar()}
        self.get_stream = adapter.get_current_stream_functor()
        scalar_types = {
            torch.int32: ctypes.c_int32,
            torch.int64: ctypes.c_int64,
            torch.float32: ctypes.c_float,
            torch.float64: ctypes.c_double,
        }
        if any(dtype not in scalar_types for dtype in self.scalar.values()):
            raise TypeError("Unsupported scalar ABI")
        if adapter.result_idx:
            raise TypeError("Prepared QLI kernels require explicit output buffers")
        self.argtypes = tuple(scalar_types.get(self.scalar.get(i), ctypes.c_void_p) for i in range(len(adapter.params)))
        prototype = ctypes.CFUNCTYPE(
            ctypes.c_int, *self.argtypes, *(ctypes.c_int64 for _ in self.dynamic), ctypes.c_void_p
        )
        # A private function pointer does not alter the adapter's own ctypes call.
        self.call = prototype(("call", self.lib))

    def __call__(self, *args, stream=None):
        if self.call is None:
            return self.kernel(*args) if stream is None else self.kernel(*args, stream=stream)
        if stream is None:
            stream = self.get_stream()
        pointers = [value.data_ptr() if isinstance(value, torch.Tensor) else value for value in args]
        dimensions = [
            args[buffer].shape[axis] if kind == 0 else args[buffer].stride(axis) * scale
            for kind, buffer, axis, scale in self.dynamic
        ]
        result = self.call(*pointers, *dimensions, stream)
        if result:
            raise RuntimeError(self.lib.get_last_error().decode("utf-8"))
