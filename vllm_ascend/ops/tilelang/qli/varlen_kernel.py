# SPDX-License-Identifier: Apache-2.0

"""Paged FP8 scoring and exact partitioned Top-K for ragged QLI batches."""

from functools import lru_cache

import tilelang
import tilelang.ascend.language as T
from tilelang.language.builtin import access_ptr
from tvm import tirx

from .fast_launch import PreparedKernel
from .row_prelude import ROW_CODE
from .varlen_decode import compile_decode_scores

_MERGE_CODE = (
    ROW_CODE.replace("inline void row_top(", "inline void row_top_full(")
    + r"""
__aicore__ inline void qli_merge_pair(__ubuf__ float* state,
    __ubuf__ float* incoming, __ubuf__ float* scratch) {
    __ubuf__ float* lists[4]={state,incoming,state,incoming};
    asc_sync();
    asc_mrgsort4(scratch,lists,1,2048,2048,2048,2048,false,3);
    asc_sync();
    row_save(state,scratch);
    asc_sync();
}
__aicore__ inline void qli_merge_quad(__ubuf__ float* state,
    __ubuf__ float* incoming,__ubuf__ float* scratch) {
    __ubuf__ float* lists[4]={state,incoming,incoming+4096,incoming+8192};
    asc_sync();
    asc_mrgsort4(scratch,lists,1,2048,2048,2048,2048,false,15);
    asc_sync(); row_save(state,scratch); asc_sync();
}
__simd_vf__ inline void qli_tail_max(__ubuf__ float* s,__ubuf__ float* out) {
    auto all=asc_create_mask_b32(PAT_ALL);
    auto maximum=simd_inst::vdup<float>(-__builtin_inff(),all,MODE_ZEROING);
    for(int j=4096;j<16384;j+=64) {
        auto value=simd_inst::vlds_norm<float>(s+j,0);
        asc_max(maximum,maximum,value,all);
    }
    vector_float reduced;
    asc_reduce_max(reduced,maximum,all);
    vector_int32_t lane; asc_arange(lane,0);
    asc_storealign(out,reduced,simd_inst::vcmps_lt(lane,1,all));
}
__aicore__ inline void row_top(__ubuf__ float* s,__ubuf__ int* ids,
    __ubuf__ float* selected,__ubuf__ float* a,__ubuf__ float* b,
    __ubuf__ float* state,__ubuf__ uint32_t* count,int qpos) {
    asc_sync(); qli_tail_max(s,(__ubuf__ float*)count); asc_sync();
    if(((__ubuf__ float*)count)[0]==-__builtin_inff()) {
        row_ids(ids,0,4096); asc_sync(); sort4096(a,b,s,ids);
        row_save(state,a); asc_sync();
    } else row_top_full(s,ids,selected,a,b,state,count,qpos);
}
"""
)


@lru_cache(maxsize=16)
def compile_scores(heads: int, head_dim: int, page_size: int):
    """Specialize only geometry; token counts, page tables and lengths stay live."""
    if (heads, head_dim, page_size) == (32, 128, 128):
        return PreparedKernel(compile_decode_scores())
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
        with T.Kernel(workers, prelude=_MERGE_CODE) as worker:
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
                        4,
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
        with T.Kernel(64, prelude=_MERGE_CODE) as worker:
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
