# SPDX-License-Identifier: Apache-2.0

from functools import lru_cache

import tilelang
import tilelang.ascend.language as T
import torch
from tilelang.language.builtin import access_ptr
from tilelang.layout.ascend import make_ascend_compact_nz_layout, make_ascend_major_k_layout
from tvm import tirx

from .repair import repair


def copy_two_rows(dst, src, pitch):
    return tirx.call_intrin(
        "void",
        tirx.op.Op.get("tl.ascend_copy_gm_to_ubuf"),
        access_ptr(dst, "w", extent=168 + 164),
        access_ptr(src, "r", extent=164),
        0,
        2,
        656,
        0,
        0,
        0,
        4,
        pitch,
        672,
    )


def program(k, group):
    b = T.dynamic("batch")
    chunks = k // 128
    pages = T.dynamic("pages")

    @T.prim_func
    def short_attention(
        Q: T.Tensor((b * 6 * 64, 576), "bfloat16"),
        Packed: T.Tensor((pages, 164), "float32"),
        Table: T.Tensor((b, 1024), "int32"),
        Idx: T.Tensor((b * 6, k), "int32"),
        Lens: T.Tensor((b,), "int32"),
        Output: T.Tensor((b * 6 * 64, 512), "bfloat16"),
        Flag: T.Tensor((b * 6, 2), "int32"),
    ):
        with T.MixedKernel(T.ceildiv(b * 6, group), sids=2) as (block, sid):
            q = T.alloc_l1((64, 320), "bfloat16")
            keep0 = T.alloc_l0a((64, 64), "bfloat16")
            keep1 = T.alloc_l0a((64, 64), "bfloat16")
            keep2 = T.alloc_l0a((64, 64), "bfloat16")
            keep3 = T.alloc_l0a((64, 64), "bfloat16")
            qa0 = T.alloc_l0a((64, 64), "bfloat16")
            kb0 = T.alloc_l0b((128, 64), "bfloat16")
            qa1 = T.alloc_l0a((64, 64), "bfloat16")
            kb1 = T.alloc_l0b((128, 64), "bfloat16")
            pa = T.alloc_l0a((64, 128), "bfloat16")
            vb = T.alloc_l0b((128, 128), "bfloat16")
            key = T.alloc_l1((128, 576), "bfloat16")

            p = T.alloc_l1((64, 128), "bfloat16")
            dot = T.alloc_l0c((64, 128), "float32")
            prod0 = T.alloc_l0c((64, 128), "float32")
            prod1 = T.alloc_l0c((64, 128), "float32")
            prod2 = T.alloc_l0c((64, 128), "float32")
            prod3 = T.alloc_l0c((64, 128), "float32")
            scores = T.alloc_shared((32, 128), "float32")
            prob = T.alloc_shared((32, 128), "bfloat16")

            repair_flag = T.alloc_shared((8,), "int32")
            inverse_mass = T.alloc_shared((64,), "float32")
            partial_mass = T.alloc_shared((32, 64), "float32")
            sm = T.alloc_shared((64,), "float32")
            ids = T.alloc_shared((128,), "int32")
            page_map = T.alloc_shared((1024,), "int32")
            dma_args = T.alloc_shared((128,), "int32")
            lenbuf = T.alloc_shared((8,), "int32")
            ordered = T.alloc_shared((160,), "int32")
            packed = T.alloc_shared((65, 168), "float32")
            bits = T.view(packed, (65, 336), "uint16")
            _fp8 = T.view(packed, (65, 672), "float8_e4m3fn")
            dense = T.alloc_shared((17, 576), "bfloat16")
            other_dense = T.alloc_shared((17, 576), "bfloat16")
            rope_view = T.view(packed, (65, 336), "bfloat16")

            T.annotate_layout(
                {
                    other_dense: make_ascend_compact_nz_layout(other_dense),
                    dense: make_ascend_compact_nz_layout(dense),
                    q: make_ascend_major_k_layout(q),
                    key: make_ascend_major_k_layout(key),
                    p: make_ascend_major_k_layout(p),
                }
            )
            addend = T.alloc_shared((32, 128), "float32")
            out = T.alloc_shared((32, 128), "bfloat16")
            T.annotate_buffer_versions(
                {
                    key: 3,
                    p: 2,
                    ordered: 3,
                    dma_args: 1,
                    other_dense: 1,
                    dense: 1,
                    packed: 2,
                    q: 1,
                    keep0: 1,
                    keep1: 1,
                    keep2: 1,
                    keep3: 1,
                    qa0: 1,
                    qa1: 1,
                    kb0: 1,
                    kb1: 1,
                    pa: 1,
                    vb: 1,
                    dot: 1,
                    prod0: 1,
                    prod1: 1,
                    prod2: 1,
                    prod3: 1,
                    sm: 2,
                    partial_mass: 1,
                    page_map: 1,
                }
            )
            for step in T.Pipelined(chunks * group, annotations={"enable_offset": True}):
                with T.Stage(0):
                    t0 = T.min(block * group + step // chunks, b * 6 - 1)
                    chunk = step % chunks
                    if chunk == 0:
                        T.copy(Table[t0 // 6, 0:1024], page_map)
                        T.copy(Lens[t0 // 6 : t0 // 6 + 1], lenbuf[0:1])
                    T.copy(Idx[t0, chunk * 128 : (chunk + 1) * 128], ids)
                    with T.SimdVF():
                        full = T.simd.pset(32, "PAT_ALL")
                        limit = T.simd.vadds(T.simd.vld(lenbuf[0], dist="BRC_B32"), t0 % 6 - 5)
                        negative = T.simd.vdup(-1, "int32")
                        lanes = T.simd.vci(0, "int32")
                        ix0 = T.simd.vld(ids[0])
                        pos0 = T.simd.vadds(lanes, chunk * 128 + 0)
                        valid0 = T.simd.pand(
                            T.simd.vcmps(ix0, 0, full, op="ge"), T.simd.vcmp(ix0, limit, full, op="lt"), full
                        )
                        validpos0 = T.simd.pand(valid0, T.simd.vcmp(pos0, limit, full, op="lt"), full)
                        safe0 = T.simd.vsel(ix0, T.simd.vdup(0, "int32"), validpos0)
                        page0 = T.simd.vgather2(
                            page_map[0], tirx.reinterpret("uint32x64", T.simd.vshrs(safe0, 7)), full
                        )
                        slot0 = T.simd.vsel(
                            T.simd.vadd(T.simd.vshls(page0, 7), T.simd.vand(safe0, T.simd.vdup(127, "int32"))),
                            negative,
                            validpos0,
                        )
                        ix1 = T.simd.vld(ids[64])
                        pos1 = T.simd.vadds(lanes, chunk * 128 + 64)
                        valid1 = T.simd.pand(
                            T.simd.vcmps(ix1, 0, full, op="ge"), T.simd.vcmp(ix1, limit, full, op="lt"), full
                        )
                        validpos1 = T.simd.pand(valid1, T.simd.vcmp(pos1, limit, full, op="lt"), full)
                        safe1 = T.simd.vsel(ix1, T.simd.vdup(0, "int32"), validpos1)
                        page1 = T.simd.vgather2(
                            page_map[0], tirx.reinterpret("uint32x64", T.simd.vshrs(safe1, 7)), full
                        )
                        slot1 = T.simd.vsel(
                            T.simd.vadd(T.simd.vshls(page1, 7), T.simd.vand(safe1, T.simd.vdup(127, "int32"))),
                            negative,
                            validpos1,
                        )
                        first, second = T.simd.vintlv(T.simd.vmin(slot0, slot1), T.simd.vmax(slot0, slot1))
                        T.simd.vsts(ordered[0], first)
                        T.simd.vsts(ordered[64], second)
                        zero = T.simd.vdup(0, "int32")
                        low = T.simd.vmax(T.simd.vmin(slot0, slot1), zero)
                        high = T.simd.vmax(T.simd.vmax(slot0, slot1), zero)
                        gap = T.simd.vsub(high, low)
                        args0, args1 = T.simd.vintlv(low, gap)
                        T.simd.vsts(dma_args[0], args0)
                        T.simd.vsts(dma_args[64], args1)
                    for bundle in T.Serial(4):
                        for lane in T.unroll(8):
                            pair = bundle * 8 + lane
                            arg = (pair // 8) * 32 + sid * 16 + (pair % 8) * 2
                            lo = T.cast(dma_args[arg], "int64")
                            delta = T.cast(dma_args[arg + 1], "int64")
                            copy_two_rows(packed[pair * 2, 0], Packed[lo, 0], delta * 656)
                with T.Stage(1):
                    _base = sid * 64
                    for tile_pair in T.Serial(2):
                        with T.SimdVF():
                            all32 = T.simd.pset(32, "PAT_ALL")
                            dst0 = T.simd.make_ubuf_ptr(dense[0, 0], "bfloat16")
                            dst1 = T.simd.make_ubuf_ptr(dense[0, 128], "bfloat16")
                            dst2 = T.simd.make_ubuf_ptr(dense[0, 256], "bfloat16")
                            dst3 = T.simd.make_ubuf_ptr(dense[0, 384], "bfloat16")
                            dst4 = T.simd.make_ubuf_ptr(dense[0, 512], "bfloat16")
                            byte_mask = T.simd.pset(8, "PAT_ALL")
                            mask16 = T.simd.pset(16, "PAT_ALL")
                            first64 = T.simd.pset(16, "PAT_VL64")
                            for r in T.Serial(16):
                                slot = T.simd.vld(ordered[(tile_pair * 2) * 32 + sid * 16 + r], dist="BRC_B32")
                                valid = T.simd.vcmps(slot, 0, all32, op="ge")
                                scale0 = T.simd.vld(packed[(tile_pair * 2) * 16 + r, 160], dist="BRC_B32")
                                raw0 = tirx.reinterpret(
                                    "float8_e4m3fnx256", T.simd.vld(bits[(tile_pair * 2) * 16 + r, 0], dist="UNPK_B16")
                                )
                                x0 = T.simd.vcvt(raw0, "float32", byte_mask, part=0)
                                y0 = T.simd.vcvt(raw0, "float32", byte_mask, part=1)
                                hx0 = T.simd.vcvt(T.simd.vmul(x0, scale0, valid), "bfloat16", mask16, part=0)
                                hy0 = T.simd.vcvt(T.simd.vmul(y0, scale0, valid), "bfloat16", mask16, part=1)
                                vec0 = tirx.reinterpret(
                                    "bfloat16x128",
                                    T.simd.vor(
                                        tirx.reinterpret("uint16x128", hx0), tirx.reinterpret("uint16x128", hy0)
                                    ),
                                )
                                dst0 = T.simd.vsstb(vec0, dst0, (17 << 16) | 1, mask16, update=True)
                                scale1 = T.simd.vld(packed[(tile_pair * 2) * 16 + r, 161], dist="BRC_B32")
                                raw1 = tirx.reinterpret(
                                    "float8_e4m3fnx256", T.simd.vld(bits[(tile_pair * 2) * 16 + r, 64], dist="UNPK_B16")
                                )
                                x1 = T.simd.vcvt(raw1, "float32", byte_mask, part=0)
                                y1 = T.simd.vcvt(raw1, "float32", byte_mask, part=1)
                                hx1 = T.simd.vcvt(T.simd.vmul(x1, scale1, valid), "bfloat16", mask16, part=0)
                                hy1 = T.simd.vcvt(T.simd.vmul(y1, scale1, valid), "bfloat16", mask16, part=1)
                                vec1 = tirx.reinterpret(
                                    "bfloat16x128",
                                    T.simd.vor(
                                        tirx.reinterpret("uint16x128", hx1), tirx.reinterpret("uint16x128", hy1)
                                    ),
                                )
                                dst1 = T.simd.vsstb(vec1, dst1, (17 << 16) | 1, mask16, update=True)
                                scale2 = T.simd.vld(packed[(tile_pair * 2) * 16 + r, 162], dist="BRC_B32")
                                raw2 = tirx.reinterpret(
                                    "float8_e4m3fnx256",
                                    T.simd.vld(bits[(tile_pair * 2) * 16 + r, 128], dist="UNPK_B16"),
                                )
                                x2 = T.simd.vcvt(raw2, "float32", byte_mask, part=0)
                                y2 = T.simd.vcvt(raw2, "float32", byte_mask, part=1)
                                hx2 = T.simd.vcvt(T.simd.vmul(x2, scale2, valid), "bfloat16", mask16, part=0)
                                hy2 = T.simd.vcvt(T.simd.vmul(y2, scale2, valid), "bfloat16", mask16, part=1)
                                vec2 = tirx.reinterpret(
                                    "bfloat16x128",
                                    T.simd.vor(
                                        tirx.reinterpret("uint16x128", hx2), tirx.reinterpret("uint16x128", hy2)
                                    ),
                                )
                                dst2 = T.simd.vsstb(vec2, dst2, (17 << 16) | 1, mask16, update=True)
                                scale3 = T.simd.vld(packed[(tile_pair * 2) * 16 + r, 163], dist="BRC_B32")
                                raw3 = tirx.reinterpret(
                                    "float8_e4m3fnx256",
                                    T.simd.vld(bits[(tile_pair * 2) * 16 + r, 192], dist="UNPK_B16"),
                                )
                                x3 = T.simd.vcvt(raw3, "float32", byte_mask, part=0)
                                y3 = T.simd.vcvt(raw3, "float32", byte_mask, part=1)
                                hx3 = T.simd.vcvt(T.simd.vmul(x3, scale3, valid), "bfloat16", mask16, part=0)
                                hy3 = T.simd.vcvt(T.simd.vmul(y3, scale3, valid), "bfloat16", mask16, part=1)
                                vec3 = tirx.reinterpret(
                                    "bfloat16x128",
                                    T.simd.vor(
                                        tirx.reinterpret("uint16x128", hx3), tirx.reinterpret("uint16x128", hy3)
                                    ),
                                )
                                dst3 = T.simd.vsstb(vec3, dst3, (17 << 16) | 1, mask16, update=True)
                                rope = T.simd.vld(rope_view[(tile_pair * 2) * 16 + r, 256])
                                dst4 = T.simd.vsstb(rope, dst4, (17 << 16) | 1, first64, update=True)
                        with T.SimdVF():
                            all32 = T.simd.pset(32, "PAT_ALL")
                            dst0 = T.simd.make_ubuf_ptr(other_dense[0, 0], "bfloat16")
                            dst1 = T.simd.make_ubuf_ptr(other_dense[0, 128], "bfloat16")
                            dst2 = T.simd.make_ubuf_ptr(other_dense[0, 256], "bfloat16")
                            dst3 = T.simd.make_ubuf_ptr(other_dense[0, 384], "bfloat16")
                            dst4 = T.simd.make_ubuf_ptr(other_dense[0, 512], "bfloat16")
                            byte_mask = T.simd.pset(8, "PAT_ALL")
                            mask16 = T.simd.pset(16, "PAT_ALL")
                            first64 = T.simd.pset(16, "PAT_VL64")
                            for r in T.Serial(16):
                                slot = T.simd.vld(ordered[(tile_pair * 2 + 1) * 32 + sid * 16 + r], dist="BRC_B32")
                                valid = T.simd.vcmps(slot, 0, all32, op="ge")
                                scale0 = T.simd.vld(packed[(tile_pair * 2 + 1) * 16 + r, 160], dist="BRC_B32")
                                raw0 = tirx.reinterpret(
                                    "float8_e4m3fnx256",
                                    T.simd.vld(bits[(tile_pair * 2 + 1) * 16 + r, 0], dist="UNPK_B16"),
                                )
                                x0 = T.simd.vcvt(raw0, "float32", byte_mask, part=0)
                                y0 = T.simd.vcvt(raw0, "float32", byte_mask, part=1)
                                hx0 = T.simd.vcvt(T.simd.vmul(x0, scale0, valid), "bfloat16", mask16, part=0)
                                hy0 = T.simd.vcvt(T.simd.vmul(y0, scale0, valid), "bfloat16", mask16, part=1)
                                vec0 = tirx.reinterpret(
                                    "bfloat16x128",
                                    T.simd.vor(
                                        tirx.reinterpret("uint16x128", hx0), tirx.reinterpret("uint16x128", hy0)
                                    ),
                                )
                                dst0 = T.simd.vsstb(vec0, dst0, (17 << 16) | 1, mask16, update=True)
                                scale1 = T.simd.vld(packed[(tile_pair * 2 + 1) * 16 + r, 161], dist="BRC_B32")
                                raw1 = tirx.reinterpret(
                                    "float8_e4m3fnx256",
                                    T.simd.vld(bits[(tile_pair * 2 + 1) * 16 + r, 64], dist="UNPK_B16"),
                                )
                                x1 = T.simd.vcvt(raw1, "float32", byte_mask, part=0)
                                y1 = T.simd.vcvt(raw1, "float32", byte_mask, part=1)
                                hx1 = T.simd.vcvt(T.simd.vmul(x1, scale1, valid), "bfloat16", mask16, part=0)
                                hy1 = T.simd.vcvt(T.simd.vmul(y1, scale1, valid), "bfloat16", mask16, part=1)
                                vec1 = tirx.reinterpret(
                                    "bfloat16x128",
                                    T.simd.vor(
                                        tirx.reinterpret("uint16x128", hx1), tirx.reinterpret("uint16x128", hy1)
                                    ),
                                )
                                dst1 = T.simd.vsstb(vec1, dst1, (17 << 16) | 1, mask16, update=True)
                                scale2 = T.simd.vld(packed[(tile_pair * 2 + 1) * 16 + r, 162], dist="BRC_B32")
                                raw2 = tirx.reinterpret(
                                    "float8_e4m3fnx256",
                                    T.simd.vld(bits[(tile_pair * 2 + 1) * 16 + r, 128], dist="UNPK_B16"),
                                )
                                x2 = T.simd.vcvt(raw2, "float32", byte_mask, part=0)
                                y2 = T.simd.vcvt(raw2, "float32", byte_mask, part=1)
                                hx2 = T.simd.vcvt(T.simd.vmul(x2, scale2, valid), "bfloat16", mask16, part=0)
                                hy2 = T.simd.vcvt(T.simd.vmul(y2, scale2, valid), "bfloat16", mask16, part=1)
                                vec2 = tirx.reinterpret(
                                    "bfloat16x128",
                                    T.simd.vor(
                                        tirx.reinterpret("uint16x128", hx2), tirx.reinterpret("uint16x128", hy2)
                                    ),
                                )
                                dst2 = T.simd.vsstb(vec2, dst2, (17 << 16) | 1, mask16, update=True)
                                scale3 = T.simd.vld(packed[(tile_pair * 2 + 1) * 16 + r, 163], dist="BRC_B32")
                                raw3 = tirx.reinterpret(
                                    "float8_e4m3fnx256",
                                    T.simd.vld(bits[(tile_pair * 2 + 1) * 16 + r, 192], dist="UNPK_B16"),
                                )
                                x3 = T.simd.vcvt(raw3, "float32", byte_mask, part=0)
                                y3 = T.simd.vcvt(raw3, "float32", byte_mask, part=1)
                                hx3 = T.simd.vcvt(T.simd.vmul(x3, scale3, valid), "bfloat16", mask16, part=0)
                                hy3 = T.simd.vcvt(T.simd.vmul(y3, scale3, valid), "bfloat16", mask16, part=1)
                                vec3 = tirx.reinterpret(
                                    "bfloat16x128",
                                    T.simd.vor(
                                        tirx.reinterpret("uint16x128", hx3), tirx.reinterpret("uint16x128", hy3)
                                    ),
                                )
                                dst3 = T.simd.vsstb(vec3, dst3, (17 << 16) | 1, mask16, update=True)
                                rope = T.simd.vld(rope_view[(tile_pair * 2 + 1) * 16 + r, 256])
                                dst4 = T.simd.vsstb(rope, dst4, (17 << 16) | 1, first64, update=True)
                        T.dual_copy(dense[0:16, 0:576], key[(tile_pair * 2) * 32 : (tile_pair * 2) * 32 + 32, 0:576])
                        T.dual_copy(
                            other_dense[0:16, 0:576],
                            key[(tile_pair * 2 + 1) * 32 : (tile_pair * 2 + 1) * 32 + 32, 0:576],
                        )
                with T.Stage(2):
                    t2 = T.min(block * group + step // chunks, b * 6 - 1)
                    if step % chunks == 0:
                        T.copy(Q[t2 * 64 : (t2 + 1) * 64, 0:256], q[0:64, 0:256])
                        T.copy(q[0:64, 0:64], keep0)
                        T.copy(q[0:64, 64:128], keep1)
                        T.copy(q[0:64, 128:192], keep2)
                        T.copy(q[0:64, 192:256], keep3)
                        T.copy(Q[t2 * 64 : (t2 + 1) * 64, 256:576], q)
                        with T.SimdVF():
                            zero = T.simd.vdup(0.0, "float32")
                            for h in T.Serial(32):
                                T.simd.vsts(partial_mass[h, 0], zero)
                    T.copy(key[0:128, 0:64], kb0)
                    T.copy(key[0:128, 64:128], kb1)
                    T.gemm(keep0, kb0, dot, transpose_B=True, clear_accum=True)
                    T.copy(key[0:128, 128:192], kb0)
                    T.gemm(keep1, kb1, dot, transpose_B=True, clear_accum=False)
                    T.copy(key[0:128, 192:256], kb1)
                    T.gemm(keep2, kb0, dot, transpose_B=True, clear_accum=False)
                    T.copy(q[0:64, 0:64], qa0)
                    T.copy(key[0:128, 256:320], kb0)
                    T.gemm(keep3, kb1, dot, transpose_B=True, clear_accum=False)
                    T.copy(q[0:64, 64:128], qa1)
                    T.copy(key[0:128, 320:384], kb1)
                    T.gemm(qa0, kb0, dot, transpose_B=True, clear_accum=False)
                    T.copy(q[0:64, 128:192], qa0)
                    T.copy(key[0:128, 384:448], kb0)
                    T.gemm(qa1, kb1, dot, transpose_B=True, clear_accum=False)
                    T.copy(q[0:64, 192:256], qa1)
                    T.copy(key[0:128, 448:512], kb1)
                    T.gemm(qa0, kb0, dot, transpose_B=True, clear_accum=False)
                    T.copy(q[0:64, 256:320], qa0)
                    T.copy(key[0:128, 512:576], kb0)
                    T.gemm(qa1, kb1, dot, transpose_B=True, clear_accum=False)
                    T.gemm(qa0, kb0, dot, transpose_B=True, clear_accum=False)
                    T.dual_copy(dot, scores)
                    with T.SimdVF():
                        full = T.simd.pset(32, "PAT_ALL")
                        _one = T.simd.pset(32, "PAT_VL1")
                        valid_lo = T.simd.vcmps(T.simd.vld(ordered[0]), -1, full, op="gt")
                        valid_hi = T.simd.vcmps(T.simd.vld(ordered[64]), -1, full, op="gt")
                        masked = T.simd.vdup(-T.infinity("float32"), "float32")
                        for h in T.Serial(32):
                            x = T.simd.vsel(T.simd.vmuls(T.simd.vld(scores[h, 0]), 0.0625), masked, valid_lo)
                            y = T.simd.vsel(T.simd.vmuls(T.simd.vld(scores[h, 64]), 0.0625), masked, valid_hi)
                            px = T.simd.vexp(x)
                            py = T.simd.vexp(y)
                            mass = T.simd.vadd(T.simd.vld(partial_mass[h, 0]), T.simd.vadd(px, py))
                            T.simd.vsts(partial_mass[h, 0], mass)
                            T.simd.vsts(prob[h, 0], T.simd.vcvt(px, "bfloat16", full), full, dist="PK_B32")
                            T.simd.vsts(prob[h, 64], T.simd.vcvt(py, "bfloat16", full), full, dist="PK_B32")
                    T.dual_copy(prob, p)
                    if step % chunks == chunks - 1:
                        with T.SimdVF():
                            first_lane = T.simd.pset(32, "PAT_VL1")
                            for h in T.Serial(32):
                                mass = T.simd.vcadd(T.simd.vld(partial_mass[h, 0]))
                                T.simd.vsts(sm[h], mass, first_lane, dist="ONEPT_B32", extent=1)
                with T.Stage(3):
                    T.copy(p, pa)
                    T.copy(key[0:128, 0:128], vb)
                    T.gemm(pa, vb, prod0, transpose_B=False, clear_accum=(step % chunks == 0))
                    T.copy(key[0:128, 128:256], vb)
                    T.gemm(pa, vb, prod1, transpose_B=False, clear_accum=(step % chunks == 0))
                    T.copy(key[0:128, 256:384], vb)
                    T.gemm(pa, vb, prod2, transpose_B=False, clear_accum=(step % chunks == 0))
                    T.copy(key[0:128, 384:512], vb)
                    T.gemm(pa, vb, prod3, transpose_B=False, clear_accum=(step % chunks == 0))
                    if step % chunks == chunks - 1:
                        t3 = T.min(block * group + step // chunks, b * 6 - 1)
                        # Compute one reciprocal per head and share it across all four PV tiles.
                        with T.SimdVF():
                            active_heads = T.simd.pset(32, "PAT_VL32")
                            mass = T.simd.vld(sm[0])
                            safe_mass = T.simd.vmax(mass, T.simd.vdup(1.0e-15, "float32"), active_heads)
                            reciprocal = T.simd.vdiv(T.simd.vdup(1.0, "float32"), safe_mass, active_heads)
                            T.simd.vsts(inverse_mass[0], reciprocal, active_heads, extent=32)
                        T.dual_copy(prod0, addend)
                        with T.SimdVF():
                            mask = T.simd.pset(32, "PAT_ALL")
                            for h in T.Serial(32):
                                inv = T.simd.vld(inverse_mass[h], dist="BRC_B32")
                                for v in T.unroll(2):
                                    z = T.simd.vmul(T.simd.vld(addend[h, v * 64]), inv)
                                    T.simd.vsts(out[h, v * 64], T.simd.vcvt(z, "bfloat16", mask), mask, dist="PK_B32")
                        T.copy(out, Output[t3 * 64 + sid * 32 : t3 * 64 + (sid + 1) * 32, 0:128])
                        T.dual_copy(prod1, addend)
                        with T.SimdVF():
                            mask = T.simd.pset(32, "PAT_ALL")
                            for h in T.Serial(32):
                                inv = T.simd.vld(inverse_mass[h], dist="BRC_B32")
                                for v in T.unroll(2):
                                    z = T.simd.vmul(T.simd.vld(addend[h, v * 64]), inv)
                                    T.simd.vsts(out[h, v * 64], T.simd.vcvt(z, "bfloat16", mask), mask, dist="PK_B32")
                        T.copy(out, Output[t3 * 64 + sid * 32 : t3 * 64 + (sid + 1) * 32, 128:256])
                        T.dual_copy(prod2, addend)
                        with T.SimdVF():
                            mask = T.simd.pset(32, "PAT_ALL")
                            for h in T.Serial(32):
                                inv = T.simd.vld(inverse_mass[h], dist="BRC_B32")
                                for v in T.unroll(2):
                                    z = T.simd.vmul(T.simd.vld(addend[h, v * 64]), inv)
                                    T.simd.vsts(out[h, v * 64], T.simd.vcvt(z, "bfloat16", mask), mask, dist="PK_B32")
                        T.copy(out, Output[t3 * 64 + sid * 32 : t3 * 64 + (sid + 1) * 32, 256:384])
                        T.dual_copy(prod3, addend)
                        with T.SimdVF():
                            mask = T.simd.pset(32, "PAT_ALL")
                            for h in T.Serial(32):
                                inv = T.simd.vld(inverse_mass[h], dist="BRC_B32")
                                for v in T.unroll(2):
                                    z = T.simd.vmul(T.simd.vld(addend[h, v * 64]), inv)
                                    T.simd.vsts(out[h, v * 64], T.simd.vcvt(z, "bfloat16", mask), mask, dist="PK_B32")
                        T.copy(out, Output[t3 * 64 + sid * 32 : t3 * 64 + (sid + 1) * 32, 384:512])
                        with T.SimdVF():
                            heads = T.simd.pset(32, "PAT_VL32")
                            first_lane = T.simd.pset(32, "PAT_VL1")
                            mass = T.simd.vld(sm[0])
                            above_min = T.simd.vcmps(mass, 1.0e-10, heads, op="gt")
                            below_max = T.simd.vcmps(mass, 1.0e12, heads, op="lt")
                            zeros = T.simd.vdup(0, "int32")
                            ones = T.simd.vdup(1, "int32")
                            low_bad = T.simd.vsel(zeros, ones, above_min)
                            bad = T.simd.vsel(low_bad, ones, below_max)
                            T.simd.vsts(
                                repair_flag[0], T.simd.vcmax(bad, heads), first_lane, dist="ONEPT_B32", extent=1
                            )
                        Flag[t3, sid] = repair_flag[0]

    return short_attention


def choose_group(n):
    return (n + 31) // 32


@lru_cache(None)
def compile_main(group):
    return tilelang.compile(program(2048, group), target="ascend", execution_backend="cython")


@lru_cache(None)
def compile_final():
    return tilelang.compile(repair(2048), target="ascend", execution_backend="cython")


class QSFA:
    def __init__(self, q, idx, stats):
        n = q.size(0)
        if stats or n % 6 or idx.size(-1) != 2048:
            raise ValueError("Expected MTP5 Pass1 with 2048 selected keys")
        group = choose_group(n)
        self.kernel = compile_main(group)
        self.fix = compile_final()
        self.out = q.new_empty((n, 64, 512))
        self.flag = idx.new_empty((n, 2))

    def __call__(self, q, kv, idx, table, lens):
        args = (
            q.view(-1, 576),
            kv.view(torch.float32).reshape(-1, 164),
            table,
            idx.reshape(-1, 2048),
            lens,
            self.out.view(-1, 512),
            self.flag,
        )
        self.kernel(*args)
        self.fix(*args)
        return self.out
