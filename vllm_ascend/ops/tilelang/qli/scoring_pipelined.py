# SPDX-License-Identifier: Apache-2.0

"""Pipelined FP8 QLI scoring with live paged-cache and causal metadata."""

from functools import lru_cache

import tilelang
import tilelang.ascend.language as T
from tilelang.ascend.callback import register_ascend_postproc
from tilelang.layout.ascend import make_ascend_major_k_layout


def _nz_handoff(source, target):
    """Keep the two 16-head panels directly in the vector reduction layout."""
    if "qli_dynamic_scores_kernel" not in source or "asc_copy_l0c2ub(" not in source:
        return source
    source = source.replace("asc_copy_l0c2ub(", "qli_dynamic_handoff(")
    position = source.index('extern "C" __global__')
    helper = r"""
__aicore__ inline void qli_dynamic_handoff(__ubuf__ float* dst,__cc__ float* src,
    uint16_t n,uint16_t m,uint32_t ds,uint16_t ss,int8_t block,asc_dual_dst_mode dual,
    asc_unit_flag_mode flag,asc_quant_mode quant,asc_relu_pre_mode relu,bool channel,
    bool nd,bool dn,bool clip) {
    asc_copy_l0c2ub(dst,src,n,m,(m/2)*16+32,ss,block,dual,flag,quant,relu,false,false,false,false);
}
"""
    return source[:position] + helper + source[position:]


@lru_cache(maxsize=2)
def compile_decode_scores(stream_kv=False):
    register_ascend_postproc(_nz_handoff)
    tokens, pages, requests, table_width, rows, capacity = [
        T.dynamic(name) for name in ("tokens", "pages", "requests", "table_width", "rows", "capacity")
    ]
    width, half, query_tile, skew = 512, 256, 8, 32
    cache_policy = "notalloc_keep" if stream_kv else "normal_fv"

    @T.prim_func
    def qli_dynamic_scores(
        Q: T.Tensor((tokens, 32, 128), "float8_e4m3fn"),
        K: T.Tensor((pages, 128, 1, 128), "float8_e4m3fn"),
        QS: T.Tensor((tokens, 32), "float32"),
        W: T.Tensor((tokens, 32), "float32"),
        KS: T.Tensor((pages, 128, 1), "float32"),
        Table: T.Tensor((requests, table_width), "int32"),
        Starts: T.Tensor((requests + 1,), "int32"),
        Lengths: T.Tensor((requests,), "int32"),
        Scores: T.Tensor((rows, capacity), "float32"),
        row_offset: T.int32,
    ):
        tiles = capacity // width
        k_flat = T.view(K, (pages * 128, 128), "float8_e4m3fn")
        ks_flat = T.view(KS, (pages * 128,), "float32")
        with T.MixedKernel(32, sids=2) as (worker, sid):
            q_l1 = T.alloc_l1((query_tile, 32, 128), "float8_e4m3fn")
            q_l0 = T.alloc_l0b((query_tile, 32, 128), "float8_e4m3fn")
            k_l1 = T.alloc_l1((width, 128), "float8_e4m3fn")
            k_l0 = T.alloc_l0a((width, 128), "float8_e4m3fn")
            dot = T.alloc_l0c((width, 32), "float32")
            values = T.alloc_shared((half + 1, 32), "float32")
            raw = T.view(values, ((half + 1) * 32,), "float32")
            weights = T.alloc_shared((query_tile + 2, 32), "float32")
            query_scales = T.alloc_shared((query_tile + 2, 32), "float32")
            factors = T.alloc_shared((query_tile, 128), "float32")
            scales = T.alloc_shared((half + 64,), "float32")
            pairs = T.alloc_shared((half // 4, 8), "float32")
            scores = T.alloc_shared((half,), "float32")
            T.annotate_layout({q_l1: make_ascend_major_k_layout(q_l1), k_l1: make_ascend_major_k_layout(k_l1)})
            # Prefetch the next KV tile while the current tile is consumed.
            # This also overlaps transfers when a request has only one query.
            T.annotate_buffer_versions({dot: 2, values: 2, scores: 2, k_l0: 1, q_l0: 1, k_l1: 2})
            # Graph replay may have fewer live rows than its captured token
            # bucket. Overwrite padding as well, including after workspace reuse.
            padded_begin = T.max(Starts[requests], row_offset)
            padded_rows = T.max(0, row_offset + rows - padded_begin)
            for task in T.serial(worker, padded_rows * tiles, 32):
                row, tile = padded_begin + task // tiles, task % tiles
                with T.SimdVF():
                    for item in T.serial(half // 64):
                        T.simd.vsts(scores[item * 64], T.simd.vdup(-T.infinity("float32"), "float32"))
                T.copy(
                    scores,
                    Scores[row - row_offset, tile * width + sid * half : tile * width + (sid + 1) * half],
                )
            # A workspace chunk can split a request's query rows. Find the
            # intersecting requests before distributing their KV tiles to cores.
            first = T.alloc_var("int32", init=0)
            high = T.alloc_var("int32", init=requests)
            while first + 1 < high:
                middle = (first + high) // 2
                if Starts[middle] <= row_offset:
                    first = middle
                else:
                    high = middle
            last = T.alloc_var("int32", init=first)
            high = requests
            while last + 1 < high:
                middle = (last + high) // 2
                if Starts[middle] < row_offset + rows:
                    last = middle
                else:
                    high = middle
            tasks = (last - first + 1) * tiles
            task_start = worker * tasks // 32
            task_end = (worker + 1) * tasks // 32
            cached_begin = T.alloc_var("int32", init=0)
            cached_end = T.alloc_var("int32", init=0)
            cached_request_end = T.alloc_var("int32", init=0)
            cached_length = T.alloc_var("int32", init=0)
            for task in T.Pipelined(task_start, task_end, annotations={"enable_offset": True}):
                request = first + task // tiles
                tile = task % tiles
                if task == task_start or tile == 0:
                    cached_begin = T.max(Starts[request], row_offset)
                    cached_request_end = Starts[request + 1]
                    cached_end = T.min(cached_request_end, row_offset + rows)
                    cached_length = Lengths[request]
                begin = cached_begin
                end = cached_end
                length = cached_length
                if begin < end:
                    if tile * width < length:
                        first_page = T.alloc_var("int32", init=-1)
                        contiguous = T.alloc_var("bool", init=False)
                        if tile * 4 + 3 < table_width and (tile * 4 + 3) * 128 < length:
                            first_page = Table[request, tile * 4]
                            contiguous = (
                                first_page >= 0
                                and first_page + 3 < pages
                                and Table[request, tile * 4 + 1] == first_page + 1
                                and Table[request, tile * 4 + 2] == first_page + 2
                                and Table[request, tile * 4 + 3] == first_page + 3
                            )
                        if contiguous:
                            T.copy(
                                k_flat[first_page * 128 : first_page * 128 + width, :], k_l1, l2_cache_ctrl=cache_policy
                            )
                        else:
                            for page in T.unroll(4, explicit=True):
                                logical = tile * 4 + page
                                physical = T.alloc_var("int32", init=0)
                                if logical < table_width and logical * 128 < length:
                                    physical = Table[request, logical]
                                if physical >= 0 and physical < pages:
                                    T.copy(
                                        K[physical, :, 0, :],
                                        k_l1[page * 128 : (page + 1) * 128, :],
                                        l2_cache_ctrl=cache_policy,
                                    )
                                else:
                                    T.fill(k_l1[page * 128 : (page + 1) * 128, :], 0)
                        T.copy(k_l1, k_l0)
                        if contiguous:
                            T.copy(
                                ks_flat[first_page * 128 + sid * half : first_page * 128 + (sid + 1) * half],
                                scales[:half],
                            )
                        else:
                            for page in T.unroll(2, explicit=True):
                                logical = tile * 4 + sid * 2 + page
                                physical_scale = T.alloc_var("int32", init=0)
                                if logical < table_width and logical * 128 < length:
                                    physical_scale = Table[request, logical]
                                if physical_scale >= 0 and physical_scale < pages:
                                    T.copy(KS[physical_scale, :, 0], scales[page * 128 : (page + 1) * 128])
                                else:
                                    T.fill(scales[page * 128 : (page + 1) * 128], 0)
                        for query_group in T.serial(T.ceildiv(end - begin, query_tile)):
                            query_begin = begin + query_group * query_tile
                            count = T.min(query_tile, end - query_begin)
                            if task == task_start or tile == 0 or end - begin > query_tile:
                                for t in T.serial(count):
                                    T.copy(Q[query_begin + t, :, :], q_l1[t, :, :])
                                    T.copy(q_l1[t, :, :], q_l0[t, :, :])
                                    T.copy(W[query_begin + t, :], weights[t, :])
                                    T.copy(QS[query_begin + t, :], query_scales[t, :])
                                with T.SimdVF():
                                    duplicate = T.simd.vand(T.simd.vci(0, "int32"), T.simd.vdup(15, "int32"))
                                    for t in T.serial(count):
                                        weighted = T.simd.vmul(
                                            T.simd.vld(weights[t, 0]), T.simd.vld(query_scales[t, 0])
                                        )
                                        for h in T.unroll(2, explicit=True):
                                            T.simd.vsts(
                                                factors[t, h * 64],
                                                T.simd.vselr(weighted, T.simd.vadds(duplicate, h * 16)),
                                            )
                            for t in T.serial(count):
                                T.gemm(k_l0, q_l0[t, :, :], dot, transpose_B=True, clear_accum=True)
                                T.dual_copy(dot, values[:half, :])
                                with T.SimdVF():
                                    keep = T.simd.vcmps(T.simd.vci(0, "int32"), 8, op="lt")
                                    f0 = T.simd.vld(factors[t, 0])
                                    f1 = T.simd.vld(factors[t, 64])
                                    for block in T.serial(half // 16):
                                        for u in T.unroll(4, explicit=True):
                                            i = block * 4 + u
                                            value0 = T.simd.vmaxs(T.simd.vld(raw[i * 64]), 0.0)
                                            value1 = T.simd.vmaxs(T.simd.vld(raw[half * 16 + skew + i * 64]), 0.0)
                                            accumulator = T.simd.alloc_local(1, "float32")
                                            accumulator[0] = T.simd.vmul(value0, f0)
                                            T.simd.vmula(accumulator[0], value1, f1)
                                            T.simd.vsts(pairs[i, 0], T.simd.vcgadd(accumulator[0]), keep)
                                visible = T.max(0, length - cached_request_end + query_begin + t + 1)
                                with T.SimdVF():
                                    lanes = T.simd.vci(0, "int32")
                                    keep = T.simd.vcmps(lanes, 32, op="lt")
                                    for v in T.serial(half // 32):
                                        total = T.simd.vcpadd(T.simd.vld(pairs[v * 8, 0]))
                                        value = T.simd.vmul(total, T.simd.vld(scales[v * 32]))
                                        valid = T.simd.vcmps(
                                            lanes, visible - tile * width - sid * half - v * 32, op="lt"
                                        )
                                        T.simd.vsts(
                                            scores[v * 32],
                                            T.simd.vsel(value, T.simd.vdup(-T.infinity("float32"), "float32"), valid),
                                            keep,
                                        )
                                T.copy(
                                    scores,
                                    Scores[
                                        query_begin + t - row_offset,
                                        tile * width + sid * half : tile * width + (sid + 1) * half,
                                    ],
                                )
                    else:
                        with T.SimdVF():
                            for item in T.serial(half // 64):
                                T.simd.vsts(scores[item * 64], T.simd.vdup(-T.infinity("float32"), "float32"))
                        for row in T.serial(begin, end):
                            T.copy(
                                scores,
                                Scores[row - row_offset, tile * width + sid * half : tile * width + (sid + 1) * half],
                            )

    return tilelang.compile(qli_dynamic_scores, target="ascend", execution_backend="cython")
