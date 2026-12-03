# SPDX-License-Identifier: Apache-2.0

"""Exact per-partition TopK followed by four-way merging."""

from functools import lru_cache

import tilelang
import tilelang.ascend.language as T
from tilelang.language.builtin import access_ptr
from tvm import tirx

from .fast_launch import PreparedKernel
from .topk_primitives import TOPK_CODE


@lru_cache(maxsize=1)
def compile_partition_topk():
    partition_size = 16384
    rows, partitions = T.dynamic("rows"), T.dynamic("partitions")

    @T.prim_func
    def qli_partition_topk(
        Scores: T.Tensor((rows, partitions * partition_size), "float32"),
        Candidates: T.Tensor((rows, partitions, 4096), "float32"),
    ):
        workers = 64
        with T.Kernel(workers, prelude=TOPK_CODE) as worker:
            s = T.alloc_shared((partition_size,), "float32")
            ids = T.alloc_shared((partition_size,), "int32")
            selected = T.alloc_shared((4096,), "float32")
            a = T.alloc_shared((8192,), "float32")
            b = T.alloc_shared((8192,), "float32")
            state = T.alloc_shared((7168,), "float32")
            count = T.alloc_shared((8,), "uint32")
            bits = T.view(state, (7168,), "int32")
            for task in T.serial(worker, rows * partitions, workers):
                row, part = task // partitions, task % partitions
                T.copy(Scores[row, part * partition_size : (part + 1) * partition_size], s)
                T.evaluate(
                    tirx.call_extern(
                        "void",
                        "row_top",
                        access_ptr(s, "rw"),
                        access_ptr(ids, "rw"),
                        access_ptr(selected, "rw"),
                        access_ptr(a, "rw"),
                        access_ptr(b, "rw"),
                        access_ptr(state, "rw"),
                        access_ptr(count, "rw"),
                    )
                )
                with T.SimdVF():
                    for i in T.serial(32):
                        value_bits, indices = T.simd.vdintlv(T.simd.vld(bits[i * 128]), T.simd.vld(bits[i * 128 + 64]))
                        indices = T.simd.vadds(indices, part * partition_size)
                        lower, upper = T.simd.vintlv(value_bits, indices)
                        T.simd.vsts(bits[i * 128], lower)
                        T.simd.vsts(bits[i * 128 + 64], upper)
                T.copy(state[:4096], Candidates[row, part, :])

    return PreparedKernel(tilelang.compile(qli_partition_topk, target="ascend", execution_backend="cython"))


@lru_cache(maxsize=1)
def compile_merge_topk():
    rows, partitions, tokens = [T.dynamic(name) for name in ("rows", "partitions", "tokens")]

    @T.prim_func
    def qli_merge_topk(
        Candidates: T.Tensor((rows, partitions, 4096), "float32"),
        Output: T.Tensor((tokens, 1, 2048), "int32"),
        row_offset: T.int32,
    ):
        with T.Kernel(64, prelude=TOPK_CODE) as worker:
            state = T.alloc_shared((4096,), "float32")
            incoming = T.alloc_shared((3, 4096), "float32")
            scratch = T.alloc_shared((16384,), "float32")
            indices = T.alloc_shared((2048,), "int32")
            bits = T.view(state, (4096,), "int32")
            for row in T.serial(worker, rows, 64):
                T.copy(Candidates[row, 0, :], state)
                for part in T.serial(1, partitions, 3):
                    for lane in T.unroll(3, explicit=True):
                        if part + lane < partitions:
                            T.copy(Candidates[row, part + lane, :], incoming[lane, :])
                        else:
                            with T.SimdVF():
                                for item in T.serial(64):
                                    T.simd.vsts(
                                        incoming[lane, item * 64], T.simd.vdup(-T.infinity("float32"), "float32")
                                    )
                    T.evaluate(
                        tirx.call_extern(
                            "void",
                            "qli_merge_quad",
                            access_ptr(state, "rw"),
                            access_ptr(incoming, "r"),
                            access_ptr(scratch, "rw"),
                        )
                    )
                with T.SimdVF():
                    for i in T.serial(32):
                        value_bits, ids = T.simd.vdintlv(T.simd.vld(bits[i * 128]), T.simd.vld(bits[i * 128 + 64]))
                        valid = T.simd.vcmps(
                            tirx.reinterpret("float32x64", value_bits), -T.infinity("float32"), op="gt"
                        )
                        T.simd.vsts(indices[i * 64], T.simd.vsel(ids, T.simd.vdup(-1, "int32"), valid))
                T.copy(indices, Output[row + row_offset, 0, :])

    return PreparedKernel(tilelang.compile(qli_merge_topk, target="ascend", execution_backend="cython"))
