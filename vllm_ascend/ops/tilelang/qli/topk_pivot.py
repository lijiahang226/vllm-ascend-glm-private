# SPDX-License-Identifier: Apache-2.0

"""Exact global selection with a speculative threshold and guarded fallback."""

from functools import lru_cache

import tilelang
import tilelang.ascend.language as T
import torch
from tvm import tirx

from .fast_launch import PreparedKernel
from .topk_primitives import (
    TOPK_CODE,
    bit_sort,
    filter_candidates,
    initialize_ids,
    merge_pair,
    merge_runs,
    select_candidates,
    select_partition,
)

# A 1024-score sample targets 1.25 * Top-2048 candidates before exact fallback.
GLOBAL_SAMPLE_RANK_NUMERATOR = 1024 * 2048 * 5 // 4


@lru_cache(None)
def compile_pivot(slots):
    rows, capacity, tokens = [T.dynamic(n) for n in ("rows", "capacity", "tokens")]

    @T.prim_func
    def qli_dynamic_pivot(S: T.Tensor((rows, capacity), "float32"), P: T.Tensor((rows, 32), "float32")):
        with T.Kernel(64, prelude=TOPK_CODE) as worker:
            s = T.alloc_shared((1024,), "float32")
            ids = T.alloc_shared((1024,), "int32")
            a = T.alloc_shared((8192,), "float32")
            b = T.alloc_shared((8192,), "float32")
            p = T.alloc_shared((8,), "float32")
            for task in T.serial(worker, rows * 4, 64):
                row, sample = task // 4, task % 4
                T.copy(S[row, sample * 4096 : sample * 4096 + 1024], s)
                initialize_ids(ids, 0, 1024)
                bit_sort(a, s, ids, 1024)
                merge_runs(b, a, 32, 8)
                merge_runs(a, b, 128, 2)
                merge_runs(b, a, 512, 1, 3)
                rank = T.min(1023, GLOBAL_SAMPLE_RANK_NUMERATOR // capacity)
                p[0] = b[2 * rank]
                T.copy(p, P[row, sample * 8 : (sample + 1) * 8])

    @T.prim_func
    def qli_dynamic_filter(
        S: T.Tensor((rows, capacity), "float32"),
        P: T.Tensor((rows, 32), "float32"),
        V: T.Tensor((rows, 16384), "float32"),
        Indices: T.Tensor((rows, 16384), "int32"),
        C: T.Tensor((rows, 256), "uint32"),
    ):
        parts = capacity // 16384
        with T.Kernel(64, prelude=TOPK_CODE) as worker:
            s = T.alloc_shared((16384,), "float32")
            ids = T.alloc_shared((16384,), "int32")
            p = T.alloc_shared((32,), "float32")
            count = T.alloc_shared((8,), "uint32")
            val = T.alloc_shared((slots,), "float32")
            indices = T.alloc_shared((slots,), "int32")
            for task in T.serial(worker, rows * parts, 64):
                row, part = task // parts, task % parts
                T.copy(S[row, part * 16384 : (part + 1) * 16384], s)
                T.copy(P[row, :], p)
                p[0] = T.min(T.min(p[0], p[8]), T.min(p[16], p[24]))
                if part == 0:
                    P[row, 31] = p[0]
                filter_candidates(s, ids, count, p[0])
                n = T.cast(count[0] // 4, "int32")
                kept = T.if_then_else(n <= slots, n, 0)
                with T.SimdVF():
                    for u in T.serial(slots // 64):
                        active = T.simd.vcmps(T.simd.vci(u * 64, "int32"), kept, op="lt")
                        ix = T.simd.vsel(T.simd.vld(ids[u * 64]), T.simd.vdup(0, "int32"), active)
                        value = T.simd.vgather2(s[0], tirx.reinterpret("uint32x64", ix))
                        T.simd.vsts(
                            val[u * 64], T.simd.vsel(value, T.simd.vdup(-T.infinity("float32"), "float32"), active)
                        )
                        T.simd.vsts(indices[u * 64], T.simd.vadds(ix, part * 16384))
                T.copy(val, V[row, part * slots : (part + 1) * slots])
                T.copy(indices, Indices[row, part * slots : (part + 1) * slots])
                C[row, part] = count[0]
                if part == 0:
                    # Capture buckets share scratch storage. Overwrite the unused
                    # candidate tail on every execution without a separate launch.
                    with T.SimdVF():
                        for u in T.serial(slots // 64):
                            T.simd.vsts(val[u * 64], T.simd.vdup(-T.infinity("float32"), "float32"))
                    for padding in T.serial(parts, 16384 // slots):
                        T.copy(val, V[row, padding * slots : (padding + 1) * slots])

    return tuple(
        PreparedKernel(tilelang.compile(f, target="ascend", execution_backend="cython"))
        for f in (qli_dynamic_pivot, qli_dynamic_filter)
    ) + (_compile_finish(),)


@lru_cache(maxsize=1)
def _compile_finish():
    # Only the filter has slot-sized buffers. Keep slots as a launch scalar here
    # so all six filter variants share one expensive selection/merge compilation.
    rows, capacity, tokens = [T.dynamic(n) for n in ("rows", "capacity", "tokens")]

    @T.prim_func
    def qli_dynamic_finish(
        S: T.Tensor((rows, capacity), "float32"),
        P: T.Tensor((rows, 32), "float32"),
        V: T.Tensor((rows, 16384), "float32"),
        Indices: T.Tensor((rows, 16384), "int32"),
        C: T.Tensor((rows, 256), "uint32"),
        Tmp: T.Tensor((rows, 4096), "float32"),
        Out: T.Tensor((tokens, 1, 2048), "int32"),
        offset: T.int32,
        slots: T.int32,
    ):
        parts = capacity // 16384
        with T.Kernel(64, prelude=TOPK_CODE) as worker:
            s = T.alloc_shared((16384,), "float32")
            ids = T.alloc_shared((16384,), "int32")
            selected = T.alloc_shared((4096,), "float32")
            a = T.alloc_shared((8192,), "float32")
            b = T.alloc_shared((8192,), "float32")
            state = T.alloc_shared((7168,), "float32")
            count = T.alloc_shared((8,), "uint32")
            counts = T.alloc_shared((256,), "uint32")
            bits = T.view(state, (7168,), "int32")
            mapping = T.view(s, (16384,), "int32")
            output = T.view(selected, (4096,), "int32")
            for row in T.serial(worker, rows, 64):
                T.copy(C[row, :], counts)
                total = T.alloc_var("uint32", init=0)
                overflow = T.alloc_var("uint32", init=0)
                for part in T.serial(parts):
                    n = counts[part] // 4
                    total += n
                    overflow = overflow | T.cast(n > slots, "uint32")
                if total >= 2048:
                    T.copy(V[row, :], s)
                    select_candidates(s, ids, selected, a, b, state, count, P[row, 31])
                    T.copy(Indices[row, :], mapping)
                    with T.SimdVF():
                        for u in T.serial(32):
                            value, position = T.simd.vdintlv(T.simd.vld(bits[u * 128]), T.simd.vld(bits[u * 128 + 64]))
                            # Sorting pads with -inf and unspecified index bits. Mask by
                            # score before gathering; signed garbage indices could
                            # otherwise pass a one-sided upper-bound check.
                            safe = T.simd.vsel(
                                position,
                                T.simd.vdup(0, "int32"),
                                T.simd.vcmps(tirx.reinterpret("float32x64", value), -T.infinity("float32"), op="gt"),
                            )
                            mapped = T.simd.vgather2(mapping[0], tirx.reinterpret("uint32x64", safe))
                            lo, hi = T.simd.vintlv(value, mapped)
                            T.simd.vsts(bits[u * 128], lo)
                            T.simd.vsts(bits[u * 128 + 64], hi)
                else:
                    with T.SimdVF():
                        for item in T.serial(64):
                            T.simd.vsts(state[item * 64], T.simd.vdup(-T.infinity("float32"), "float32"))
                if total < 2048 or overflow != 0:
                    for part in T.serial(parts):
                        if total < 2048 or counts[part] // 4 > slots:
                            T.copy(state[:4096], Tmp[row, :])
                            T.copy(S[row, part * 16384 : (part + 1) * 16384], s)
                            select_partition(s, ids, selected, a, b, state, count)
                            with T.SimdVF():
                                for u in T.serial(32):
                                    value, ix = T.simd.vdintlv(
                                        T.simd.vld(bits[u * 128]), T.simd.vld(bits[u * 128 + 64])
                                    )
                                    lo, hi = T.simd.vintlv(value, T.simd.vadds(ix, part * 16384))
                                    T.simd.vsts(bits[u * 128], lo)
                                    T.simd.vsts(bits[u * 128 + 64], hi)
                            T.copy(Tmp[row, :], selected)
                            merge_pair(state, selected, b)
                with T.SimdVF():
                    for u in T.serial(32):
                        value, ix = T.simd.vdintlv(T.simd.vld(bits[u * 128]), T.simd.vld(bits[u * 128 + 64]))
                        valid = T.simd.vcmps(tirx.reinterpret("float32x64", value), -T.infinity("float32"), op="gt")
                        T.simd.vsts(output[u * 64], T.simd.vsel(ix, T.simd.vdup(-1, "int32"), valid))
                T.copy(output[:2048], Out[row + offset, 0, :])

    return PreparedKernel(tilelang.compile(qli_dynamic_finish, target="ascend", execution_backend="cython"))


class PivotSelection:
    """Exact speculative selection; all buffers are views of the caller workspace.

    Underfilled samples fall back to all partitions. Overflowed partitions are
    sorted exactly and merged; no candidate truncation can discard a Top-K key.
    """

    def __init__(self, scores, workspace):
        rows, capacity = scores.shape
        parts = capacity // 16384
        # Six bounded variants, independent of exact request/history lengths.
        target = max(64, (8192 + parts - 1) // parts)
        slots = min(2048, 1 << (target - 1).bit_length())
        assert 4 <= parts <= 256 and parts * slots <= 16384
        self.scores = scores
        flat = workspace.reshape(-1)
        allocated_rows = workspace.shape[0]
        sizes = tuple(allocated_rows * width for width in (32, 4096, 16384, 16384, 256))
        views = []
        offset = 0
        for size in sizes:
            views.append(flat[offset : offset + size].view(allocated_rows, -1)[:rows])
            offset += size
        self.p, self.tmp, self.v, indices, counts = views
        self.i = indices.view(torch.int32)
        self.c = counts.view(torch.uint32)
        self.slots = slots
        self.sample, self.filter, self.finish = compile_pivot(slots)

    def __call__(self, output, offset):
        self.sample(self.scores, self.p)
        self.filter(self.scores, self.p, self.v, self.i, self.c)
        self.finish(self.scores, self.p, self.v, self.i, self.c, self.tmp, output, offset, self.slots)
