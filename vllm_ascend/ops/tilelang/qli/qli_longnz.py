# SPDX-License-Identifier: Apache-2.0

from functools import lru_cache

import tilelang
import tilelang.ascend.language as T
from tilelang.ascend.callback import register_ascend_postproc
from tilelang.layout.ascend import make_ascend_major_k_layout

from .handoff import single_target_relu


@lru_cache(maxsize=15)
def compile_longnz(length, per_task, tile_pages, tokens=5):
    assert length == 921600 and tile_pages == 4
    if not 1 <= tokens <= 15:
        raise ValueError("Expected 1..15 query tokens per request")
    heads_per_request = tokens * 32
    # A SIMD load reads 64 lanes, including the last 32-head query.
    scale_slots = ((heads_per_request + 32 + 63) // 64) * 64
    width = tile_pages * 128
    half = width // 2
    pages = length // 128
    b = T.dynamic("requests")
    n = T.dynamic("physical_pages")
    version = 2
    fix = False
    register_ascend_postproc(single_target_relu)
    kc = 4
    oc = 0
    group = 4
    late_mask = False
    inner = T.Pipelined
    inner_ann = {"enable_offset": True}
    inner_kw = {"annotations": inner_ann}
    prep = True
    wide_scale = True
    redloop = T.serial
    redargs = {}
    pitch = length
    eight = False
    direct = False
    use_fma = True
    skew = 32
    padrows = (skew + 31) // 32

    @T.prim_func
    def qli_scores_stride_longnz(
        Q: T.Tensor((b * heads_per_request, 128), "float8_e4m3fn"),
        K: T.Tensor((n * 128, 128), "float8_e4m3fn"),
        QS: T.Tensor((b * heads_per_request,), "float32"),
        W: T.Tensor((b * heads_per_request,), "float32"),
        KS: T.Tensor((n, 128), "float32"),
        Table: T.Tensor((b, pages), "int32"),
        Out: T.Tensor((b * tokens, pitch), "float32"),
    ):
        T.func_attr({"qli_flip_fix": int(fix)})
        with T.MixedKernel(32, sids=2) as (task, sid):
            q1 = T.alloc_l1((tokens, 32, 128), "float8_e4m3fn")
            qa = T.alloc_l0b((tokens, 32, 128), "float8_e4m3fn")
            k1 = T.alloc_l1((width, 128), "float8_e4m3fn")
            kb = T.alloc_l0a((width, 128), "float8_e4m3fn")
            dot = T.alloc_l0c((width, 32), "float32")
            ds = T.alloc_shared((half + padrows, 32), "float32")
            raw = T.view(ds, ((half + padrows) * 32,), "float32")
            w = T.alloc_shared((scale_slots,), "float32")
            qs = T.alloc_shared((scale_slots,), "float32")
            pairw = T.alloc_shared((tokens, 256), "float32")
            ks = T.alloc_shared((half + 64,), "float32")
            parts = T.alloc_shared((half // 2, 8), "float32")
            score = T.alloc_shared((half,), "float32")
            T.annotate_layout({q1: make_ascend_major_k_layout(q1), k1: make_ascend_major_k_layout(k1)})
            T.annotate_buffer_versions({dot: version, ds: version, score: version, kb: 1, qa: 1, k1: 1})
            tiles_per_request = pages // tile_pages
            start = task * (b * tiles_per_request) // 32
            end = (task + 1) * (b * tiles_per_request) // 32
            for j in T.serial(end - start):
                linear = start + j
                req = linear // tiles_per_request
                page = (linear % tiles_per_request) * tile_pages
                if (j == 0) | (page == 0):
                    for t in T.unroll(tokens, explicit=True):
                        T.copy(
                            Q[req * heads_per_request + 32 * t : req * heads_per_request + 32 * t + 32, :], q1[t, :, :]
                        )
                        T.copy(q1[t, :, :], qa[t, :, :])
                    T.copy(
                        W[req * heads_per_request : req * heads_per_request + heads_per_request], w[:heads_per_request]
                    )
                    T.copy(
                        QS[req * heads_per_request : req * heads_per_request + heads_per_request],
                        qs[:heads_per_request],
                    )
                    with T.SimdVF():
                        if prep:
                            duplicate = T.simd.vand(T.simd.vci(0, "int32"), T.simd.vdup(7 if eight else 15, "int32"))
                            for tok in T.unroll(tokens, explicit=True):
                                wf0 = T.simd.vmul(T.simd.vld(w[tok * 32]), T.simd.vld(qs[tok * 32]))
                                for h in T.unroll(4 if eight else 2, explicit=True):
                                    T.simd.vsts(
                                        pairw[tok, h * 64],
                                        T.simd.vselr(wf0, T.simd.vadds(duplicate, h * (8 if eight else 16))),
                                    )
                        else:
                            for vi in T.unroll(scale_slots // 64):
                                T.simd.vsts(w[vi * 64], T.simd.vmul(T.simd.vld(w[vi * 64]), T.simd.vld(qs[vi * 64])))
                for p in T.unroll(tile_pages, explicit=True):
                    phys = T.cast(Table[req, page + p], "int64")
                    T.copy(K[phys * 128 : phys * 128 + 128, :], k1[p * 128 : p * 128 + 128, :], l2_cache_ctrl=kc)
                T.copy(k1, kb)
                if wide_scale:
                    for v in T.unroll(half // 128, explicit=True):
                        offset = sid * half + v * 128
                        phys = T.cast(Table[req, page + offset // 128], "int64")
                        T.copy(KS[phys, :], ks[v * 128 : v * 128 + 128])
                else:
                    for v in T.unroll(half // 64, explicit=True):
                        loc = sid * half + v * 64
                        phys = T.cast(Table[req, page + loc // 128], "int64")
                        T.copy(KS[phys, loc % 128 : loc % 128 + 64], ks[v * 64 : v * 64 + 64])
                for t in inner(tokens, **inner_kw):
                    T.gemm(kb, qa[t, :, :], dot, transpose_B=True, clear_accum=True)
                    T.dual_copy(dot, ds[:half, :])
                    with T.SimdVF():
                        waves = 4 if eight else 2
                        keys = 8 if eight else 4
                        heads = 8 if eight else 16
                        keep8 = T.simd.vcmps(T.simd.vci(0, "int32"), 8, op="lt")
                        keepkeys = T.simd.vcmps(T.simd.vci(0, "int32"), keys, op="lt")
                        factors = T.simd.alloc_local(waves, "float32")
                        for h in T.unroll(waves, explicit=True):
                            factors[h] = T.simd.vld(pairw[t, h * 64])
                        for block in T.serial(half // (keys * group)):
                            for u in T.unroll(group, explicit=True):
                                i = block * group + u
                                acc = T.simd.alloc_local(1, "float32")
                                acc[0] = T.simd.vmul(T.simd.vmaxs(T.simd.vld(raw[i * 64]), 0.0), factors[0])
                                for h in T.unroll(1, waves, explicit=True):
                                    v = T.simd.vmaxs(T.simd.vld(raw[h * (half * heads + skew) + i * 64]), 0.0)
                                    if use_fma:
                                        T.simd.vmula(acc[0], v, factors[h])
                                    else:
                                        acc[0] = T.simd.vadd(acc[0], T.simd.vmul(v, factors[h]))
                                reduced = T.simd.vcgadd(acc[0])
                                if eight:
                                    T.simd.vsts(score[i * 8], T.simd.vmul(reduced, T.simd.vld(ks[i * 8])), keep8)
                                elif direct:
                                    T.simd.vsts(
                                        score[i * 4],
                                        T.simd.vmul(T.simd.vcpadd(reduced), T.simd.vld(ks[i * 4])),
                                        keepkeys,
                                    )
                                else:
                                    T.simd.vsts(parts[i, 0], reduced, keep8)
                    if not eight and not direct:
                        with T.SimdVF():
                            lanes = T.simd.vci(0, "int32")
                            keep16 = T.simd.vcmps(lanes, 32, op="lt")
                            for v in redloop(half // 32, **redargs):
                                total = T.simd.vcpadd(T.simd.vld(parts[v * 8, 0]))
                                z = T.simd.vmul(total, T.simd.vld(ks[v * 32]))
                                if late_mask:
                                    T.simd.vsts(score[v * 32], z, keep16)
                                else:
                                    valid = T.simd.vcmps(
                                        lanes, length - tokens + 1 + t - page * 128 - sid * half - v * 32, op="lt"
                                    )
                                    T.simd.vsts(
                                        score[v * 32],
                                        T.simd.vsel(z, T.simd.vdup(-T.infinity("float32"), "float32"), valid),
                                        keep16,
                                    )
                    T.copy(
                        score,
                        Out[req * tokens + t, page * 128 + sid * half : page * 128 + sid * half + half],
                        l2_cache_ctrl=oc,
                    )

    return tilelang.compile(qli_scores_stride_longnz, target="ascend", execution_backend="cython")
