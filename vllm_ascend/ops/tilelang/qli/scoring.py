# SPDX-License-Identifier: Apache-2.0

"""Paged FP8 scoring; specialize geometry while keeping request metadata dynamic."""

from functools import lru_cache

import tilelang
import tilelang.ascend.language as T

from .fast_launch import PreparedKernel
from .scoring_pipelined import compile_decode_scores


@lru_cache(maxsize=16)
def compile_scores(heads: int, head_dim: int, page_size: int, stream_kv: bool = False):
    """Specialize only geometry; token counts, page tables and lengths stay live."""
    if (heads, head_dim, page_size) == (32, 128, 128):
        return PreparedKernel(compile_decode_scores(stream_kv))
    tokens, pages, requests, table_width, rows, capacity = [
        T.dynamic(name) for name in ("tokens", "pages", "requests", "table_width", "rows", "capacity")
    ]
    padded_heads = max(16, 1 << (heads - 1).bit_length())
    reduction_heads = min(32, padded_heads)
    half = page_size // 2

    @T.prim_func
    def qli_paged_scores(
        Q: T.Tensor((tokens, heads, head_dim), "float8_e4m3fn"),
        K: T.Tensor((pages, page_size, 1, head_dim), "float8_e4m3fn"),
        QS: T.Tensor((tokens, heads), "float32"),
        W: T.Tensor((tokens, heads), "float32"),
        KS: T.Tensor((pages, page_size, 1), "float32"),
        Table: T.Tensor((requests, table_width), "int32"),
        Starts: T.Tensor((requests + 1,), "int32"),
        Lengths: T.Tensor((requests,), "int32"),
        Scores: T.Tensor((rows, capacity), "float32"),
        row_offset: T.int32,
    ):
        tiles = capacity // page_size
        workers = 32
        with T.MixedKernel(workers, sids=2) as (worker, sid):
            q_l1 = T.alloc_l1((padded_heads, head_dim), "float8_e4m3fn")
            k_l1 = T.alloc_l1((page_size, head_dim), "float8_e4m3fn")
            dot = T.alloc_l0c((page_size, padded_heads), "float32")
            values = T.alloc_shared((half, padded_heads), "float32")
            scales = T.alloc_shared((half,), "float32")
            scores = T.alloc_shared((half,), "float32")
            weights = T.alloc_shared((heads,), "float32")
            query_scales = T.alloc_shared((heads,), "float32")
            for task in T.serial(worker, rows * tiles, workers):
                local_row = task // tiles
                row = local_row + row_offset
                logical_page = task % tiles
                lo = T.alloc_var("int32", init=0)
                hi = T.alloc_var("int32", init=requests)
                while lo + 1 < hi:
                    mid = (lo + hi) // 2
                    if Starts[mid] <= row:
                        lo = mid
                    else:
                        hi = mid
                visible = T.max(0, Lengths[lo] - Starts[lo + 1] + row + 1)
                physical = T.alloc_var("int32", init=-1)
                if row < Starts[lo + 1] and logical_page < table_width and logical_page * page_size < visible:
                    physical = Table[lo, logical_page]
                if physical >= 0 and physical < pages:
                    T.fill(q_l1, 0)
                    T.copy(Q[row, :, :], q_l1[:heads, :])
                    T.copy(K[physical, :, 0, :], k_l1)
                    T.copy(W[row, :], weights)
                    T.copy(QS[row, :], query_scales)
                    T.copy(KS[physical, sid * half : (sid + 1) * half, 0], scales)
                    T.gemm(k_l1, q_l1, dot, transpose_B=True, clear_accum=True)
                    T.dual_copy(dot, values)
                    with T.SimtVF(threads=128):
                        weighted = T.alloc_fragment((half, reduction_heads), "float32")
                        reduced = T.alloc_fragment((half,), "float32")
                        # Fold head groups before a warp-local reduction. The Ascend
                        # backend's cross-warp reduction is not needed for this axis.
                        for key, lane in T.Parallel(half, reduction_heads):
                            accumulator = T.alloc_var("float32", init=0)
                            for group in T.unroll(padded_heads // reduction_heads):
                                head = group * reduction_heads + lane
                                if head < heads:
                                    accumulator += T.max(values[key, head], 0) * (query_scales[head] * weights[head])
                            weighted[key, lane] = accumulator
                        T.reduce_sum(weighted, reduced, dim=1)
                        for key in T.Parallel(half):
                            position = logical_page * page_size + sid * half + key
                            scores[key] = T.if_then_else(
                                position < visible, reduced[key] * scales[key], -T.infinity("float32")
                            )
                else:
                    T.fill(scores, -T.infinity("float32"))
                T.copy(
                    scores,
                    Scores[
                        local_row, logical_page * page_size + sid * half : logical_page * page_size + (sid + 1) * half
                    ],
                )

    return PreparedKernel(tilelang.compile(qli_paged_scores, target="ascend", execution_backend="cython"))
