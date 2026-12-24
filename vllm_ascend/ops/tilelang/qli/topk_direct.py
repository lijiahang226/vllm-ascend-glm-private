# SPDX-License-Identifier: Apache-2.0

"""One-launch exact selection for short causal prefixes."""

from functools import lru_cache

import tilelang
import tilelang.ascend.language as T
from tvm import tirx

from .fast_launch import PreparedKernel
from .topk_primitives import (
    SAMPLED_SELECTION_MIN,
    TOP_K,
    TOPK_CODE,
    copy_pairs,
    merge_four,
    merge_pair,
    select_direct,
)


@lru_cache(None)
def compile_direct_select():
    rows, capacity, parts, tokens, requests = [
        T.dynamic(n) for n in ("rows", "capacity", "parts", "tokens", "requests")
    ]

    @T.prim_func
    def qli_direct_select(
        Scores: T.Tensor((rows, capacity), "float32"),
        Tmp: T.Tensor((rows, parts, 4096), "float32"),
        Starts: T.Tensor((requests + 1,), "int32"),
        Lengths: T.Tensor((requests,), "int32"),
        Out: T.Tensor((tokens, 1, 2048), "int32"),
        offset: T.int32,
    ):
        with T.Kernel(64, prelude=TOPK_CODE) as worker:
            s = T.alloc_shared((16384,), "float32")
            ids = T.alloc_shared((16384,), "int32")
            selected = T.alloc_shared((4096,), "float32")
            a = T.alloc_shared((8192,), "float32")
            b = T.alloc_shared((8192,), "float32")
            state = T.alloc_shared((7168,), "float32")
            count = T.alloc_shared((8,), "uint32")
            bits = T.view(state, (7168,), "int32")
            output = T.view(selected, (4096,), "int32")
            for row in T.serial(worker, rows, 64):
                logical_row = row + offset
                request = T.alloc_var("int32", init=0)
                high = T.alloc_var("int32", init=requests)
                while request + 1 < high:
                    middle = (request + high) // 2
                    if Starts[middle] <= logical_row:
                        request = middle
                    else:
                        high = middle
                visible = T.alloc_var("int32", init=0)
                if logical_row < Starts[requests]:
                    visible = T.max(0, Lengths[request] - Starts[request + 1] + logical_row + 1)
                if visible == 0:
                    with T.SimdVF():
                        for item in T.serial(64):
                            T.simd.vsts(state[item * 64], T.simd.vdup(-T.infinity("float32"), "float32"))
                for part in T.serial(T.ceildiv(visible, 16384)):
                    tail = T.min(16384, visible - part * 16384)
                    if part > 0:
                        if tail <= TOP_K:
                            # Small sorting networks leave selected untouched,
                            # so the previous TopK can stay in UB during sorting.
                            copy_pairs(selected, state)
                        else:
                            T.copy(state[:4096], Tmp[row, 0, :])
                    remaining = capacity - part * 16384
                    if tail <= 128:
                        T.copy(Scores[row, part * 16384 : part * 16384 + 128], s[:128])
                    elif tail <= 512:
                        T.copy(Scores[row, part * 16384 : part * 16384 + 512], s[:512])
                    elif tail <= TOP_K:
                        T.copy(Scores[row, part * 16384 : part * 16384 + TOP_K], s[:TOP_K])
                    elif remaining >= 16384:
                        T.copy(Scores[row, part * 16384 : (part + 1) * 16384], s)
                    elif remaining >= 12288:
                        T.copy(Scores[row, part * 16384 : part * 16384 + 12288], s[:12288])
                    elif remaining >= 8192:
                        T.copy(Scores[row, part * 16384 : part * 16384 + 8192], s[:8192])
                    else:
                        T.copy(Scores[row, part * 16384 : part * 16384 + 4096], s[:4096])
                    # Filtering scans a full partition even when the allocated
                    # score capacity ends at an 8192/12288-element prefix.
                    if tail >= SAMPLED_SELECTION_MIN and remaining < 16384:
                        with T.SimdVF():
                            for block in T.serial(remaining // 64, 16384 // 64):
                                T.simd.vsts(s[block * 64], T.simd.vdup(-T.infinity("float32"), "float32"))
                    select_direct(s, ids, selected, a, b, state, count, tail)
                    with T.SimdVF():
                        for u in T.serial(32):
                            value, ix = T.simd.vdintlv(T.simd.vld(bits[u * 128]), T.simd.vld(bits[u * 128 + 64]))
                            lo, hi = T.simd.vintlv(value, T.simd.vadds(ix, part * 16384))
                            T.simd.vsts(bits[u * 128], lo)
                            T.simd.vsts(bits[u * 128 + 64], hi)
                    if part > 0:
                        if tail <= TOP_K:
                            size = T.ceildiv(tail, 128) * 128
                            merge_four(b, selected, state, selected, state, TOP_K, size, TOP_K, size, 1, 3)
                            copy_pairs(state, b)
                        else:
                            T.copy(Tmp[row, 0, :], selected)
                            merge_pair(state, selected, b)
                with T.SimdVF():
                    for u in T.serial(32):
                        value, ix = T.simd.vdintlv(T.simd.vld(bits[u * 128]), T.simd.vld(bits[u * 128 + 64]))
                        valid = T.simd.vcmps(tirx.reinterpret("float32x64", value), -T.infinity("float32"), op="gt")
                        T.simd.vsts(output[u * 64], T.simd.vsel(ix, T.simd.vdup(-1, "int32"), valid))
                T.copy(output[:2048], Out[row + offset, 0, :])

    return PreparedKernel(tilelang.compile(qli_direct_select, target="ascend", execution_backend="cython"))
