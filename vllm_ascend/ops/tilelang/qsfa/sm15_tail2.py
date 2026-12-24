# SPDX-License-Identifier: Apache-2.0

from functools import lru_cache

import tilelang
import tilelang.ascend.language as T
import torch
from tilelang.language.builtin import access_ptr
from tilelang.layout.ascend import make_ascend_compact_nz_layout, make_ascend_major_k_layout
from tvm import tirx

from .dma import dma_rows
from .reduction import needs_repair, sum_masses, sum_partials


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


def program(k, group, splits, tail_steps):
    b = T.dynamic("batch")
    chunks = k // 128
    total = chunks * group + tail_steps
    pages = T.dynamic("pages")

    @T.prim_func
    def short_attention(
        Q: T.Tensor((b * 6 * 64, 576), "bfloat16"),
        Packed: T.Tensor((pages, 164), "float32"),
        Table: T.Tensor((b, 1024), "int32"),
        Idx: T.Tensor((b * 6, k), "int32"),
        Lens: T.Tensor((b,), "int32"),
        Output: T.Tensor((b * 6 * 64, 512), "bfloat16"),
        Parts: T.Tensor(((b * 6 % 32) * splits * 64, 512), "float32"),
        Mass: T.Tensor(((b * 6 % 32) * splits, 64), "float32"),
        Flag: T.Tensor((b * 6 + (b * 6 % 32) * splits, 2), "int32"),
    ):
        with T.MixedKernel(32, sids=2) as (block, sid):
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
            lenbuf = T.alloc_shared((8,), "int32")
            ids = T.alloc_shared((128,), "int32")
            page_map = T.alloc_shared((1024,), "int32")
            dma_args = T.alloc_shared((128,), "int32")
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
            for step in T.Pipelined(total, annotations={"enable_offset": True}):
                with T.Stage(0):
                    t0 = T.if_then_else(
                        step < group * chunks,
                        block * group + step // chunks,
                        group * 32 + (block * tail_steps + step - group * chunks) // chunks,
                    )
                    chunk = T.if_then_else(
                        step < group * chunks, step % chunks, (block * tail_steps + step - group * chunks) % chunks
                    )
                    begin = chunk * 128
                    if (chunk == 0) | (step == group * chunks):
                        T.copy(Table[t0 // 6, 0:1024], page_map)
                        T.copy(Lens[t0 // 6 : t0 // 6 + 1], lenbuf[0:1])
                    T.copy(Idx[t0, begin : begin + 128], ids)
                    with T.SimdVF():
                        full = T.simd.pset(32, "PAT_ALL")
                        limit = T.simd.vadds(T.simd.vld(lenbuf[0], dist="BRC_B32"), t0 % 6 - 5)
                        negative = T.simd.vdup(-1, "int32")
                        lanes = T.simd.vci(0, "int32")
                        ix0 = T.simd.vld(ids[0])
                        pos0 = T.simd.vadds(lanes, begin + 0)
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
                        pos1 = T.simd.vadds(lanes, begin + 64)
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
                        good = T.simd.vcmps(gap, 6500000, full, op="lt")
                        pitch = T.simd.vsel(T.simd.vmuls(gap, 656), zero, good)
                        args0, args1 = T.simd.vintlv(low, pitch)
                        T.simd.vsts(dma_args[0], args0)
                        T.simd.vsts(dma_args[64], args1)
                    for pair in T.Serial(32):
                        arg = (pair // 8) * 32 + sid * 16 + (pair % 8) * 2
                        lo = T.cast(dma_args[arg], "int64")
                        pitch = tirx.reinterpret("uint32", dma_args[arg + 1])
                        if pitch != 0:
                            copy_two_rows(packed[pair * 2, 0], Packed[lo, 0], T.cast(pitch, "int64"))
                        else:
                            hi = T.cast(T.max(ordered[arg + 1], 0), "int64")
                            T.copy(Packed[lo, 0:164], packed[pair * 2, 0:164])
                            T.copy(Packed[hi, 0:164], packed[pair * 2 + 1, 0:164])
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
                    t2 = T.if_then_else(
                        step < group * chunks,
                        block * group + step // chunks,
                        group * 32 + (block * tail_steps + step - group * chunks) // chunks,
                    )
                    if (
                        ((step % chunks == 0) & (step < group * chunks))
                        | (step == group * chunks)
                        | ((step >= group * chunks) & ((block * tail_steps + step - group * chunks) % chunks == 0))
                    ):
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
                    if (
                        ((step < group * chunks) & (step % chunks == chunks - 1))
                        | (
                            (step >= group * chunks)
                            & ((block * tail_steps + step - group * chunks) % chunks == chunks - 1)
                        )
                        | (step == total - 1)
                    ):
                        with T.SimdVF():
                            first_lane = T.simd.pset(32, "PAT_VL1")
                            for h in T.Serial(32):
                                mass = T.simd.vcadd(T.simd.vld(partial_mass[h, 0]))
                                T.simd.vsts(sm[h], mass, first_lane, dist="ONEPT_B32", extent=1)
                with T.Stage(3):
                    T.copy(p, pa)
                    T.copy(key[0:128, 0:128], vb)
                    T.gemm(
                        pa,
                        vb,
                        prod0,
                        transpose_B=False,
                        clear_accum=(
                            ((step % chunks == 0) & (step < group * chunks))
                            | (step == group * chunks)
                            | ((step >= group * chunks) & ((block * tail_steps + step - group * chunks) % chunks == 0))
                        ),
                    )
                    T.copy(key[0:128, 128:256], vb)
                    T.gemm(
                        pa,
                        vb,
                        prod1,
                        transpose_B=False,
                        clear_accum=(
                            ((step % chunks == 0) & (step < group * chunks))
                            | (step == group * chunks)
                            | ((step >= group * chunks) & ((block * tail_steps + step - group * chunks) % chunks == 0))
                        ),
                    )
                    T.copy(key[0:128, 256:384], vb)
                    T.gemm(
                        pa,
                        vb,
                        prod2,
                        transpose_B=False,
                        clear_accum=(
                            ((step % chunks == 0) & (step < group * chunks))
                            | (step == group * chunks)
                            | ((step >= group * chunks) & ((block * tail_steps + step - group * chunks) % chunks == 0))
                        ),
                    )
                    T.copy(key[0:128, 384:512], vb)
                    T.gemm(
                        pa,
                        vb,
                        prod3,
                        transpose_B=False,
                        clear_accum=(
                            ((step % chunks == 0) & (step < group * chunks))
                            | (step == group * chunks)
                            | ((step >= group * chunks) & ((block * tail_steps + step - group * chunks) % chunks == 0))
                        ),
                    )
                    if (
                        ((step < group * chunks) & (step % chunks == chunks - 1))
                        | (
                            (step >= group * chunks)
                            & ((block * tail_steps + step - group * chunks) % chunks == chunks - 1)
                        )
                        | (step == total - 1)
                    ):
                        if step < group * chunks:
                            t3 = T.if_then_else(
                                step < group * chunks,
                                block * group + step // chunks,
                                group * 32 + (block * tail_steps + step - group * chunks) // chunks,
                            )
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
                                        T.simd.vsts(
                                            out[h, v * 64], T.simd.vcvt(z, "bfloat16", mask), mask, dist="PK_B32"
                                        )
                            T.copy(out, Output[t3 * 64 + sid * 32 : t3 * 64 + (sid + 1) * 32, 0:128])
                            T.dual_copy(prod1, addend)
                            with T.SimdVF():
                                mask = T.simd.pset(32, "PAT_ALL")
                                for h in T.Serial(32):
                                    inv = T.simd.vld(inverse_mass[h], dist="BRC_B32")
                                    for v in T.unroll(2):
                                        z = T.simd.vmul(T.simd.vld(addend[h, v * 64]), inv)
                                        T.simd.vsts(
                                            out[h, v * 64], T.simd.vcvt(z, "bfloat16", mask), mask, dist="PK_B32"
                                        )
                            T.copy(out, Output[t3 * 64 + sid * 32 : t3 * 64 + (sid + 1) * 32, 128:256])
                            T.dual_copy(prod2, addend)
                            with T.SimdVF():
                                mask = T.simd.pset(32, "PAT_ALL")
                                for h in T.Serial(32):
                                    inv = T.simd.vld(inverse_mass[h], dist="BRC_B32")
                                    for v in T.unroll(2):
                                        z = T.simd.vmul(T.simd.vld(addend[h, v * 64]), inv)
                                        T.simd.vsts(
                                            out[h, v * 64], T.simd.vcvt(z, "bfloat16", mask), mask, dist="PK_B32"
                                        )
                            T.copy(out, Output[t3 * 64 + sid * 32 : t3 * 64 + (sid + 1) * 32, 256:384])
                            T.dual_copy(prod3, addend)
                            with T.SimdVF():
                                mask = T.simd.pset(32, "PAT_ALL")
                                for h in T.Serial(32):
                                    inv = T.simd.vld(inverse_mass[h], dist="BRC_B32")
                                    for v in T.unroll(2):
                                        z = T.simd.vmul(T.simd.vld(addend[h, v * 64]), inv)
                                        T.simd.vsts(
                                            out[h, v * 64], T.simd.vcvt(z, "bfloat16", mask), mask, dist="PK_B32"
                                        )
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
                        else:
                            tail_query = (block * tail_steps + step - group * chunks) // chunks
                            slot = tail_query * splits + block - (tail_query * chunks) // tail_steps
                            T.copy(prod0, Parts[slot * 64 : (slot + 1) * 64, 0:128])
                            T.copy(prod1, Parts[slot * 64 : (slot + 1) * 64, 128:256])
                            T.copy(prod2, Parts[slot * 64 : (slot + 1) * 64, 256:384])
                            T.copy(prod3, Parts[slot * 64 : (slot + 1) * 64, 384:512])
                            T.copy(sm[0:32], Mass[slot, sid * 32 : (sid + 1) * 32])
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
                            Flag[group * 32 + slot, sid] = repair_flag[0]

    return short_attention


def repair_merge(k, splits, groups, steps):
    width = min(32 // groups, 32 // splits)
    counts = [((t + 1) * 16 - 1) // steps - (t * 16) // steps + 1 for t in range(steps * 2)]
    low_count, high_count = min(counts), max(counts)
    b = T.dynamic("batch")
    chunks = k // 128
    pages = T.dynamic("pages")

    @T.prim_func
    def repair_attention(
        Q: T.Tensor((b * 6 * 64, 576), "bfloat16"),
        Packed: T.Tensor((pages, 164), "float32"),
        Table: T.Tensor((b, 1024), "int32"),
        Idx: T.Tensor((b * 6, k), "int32"),
        Lens: T.Tensor((b,), "int32"),
        Output: T.Tensor((b * 6 * 64, 512), "bfloat16"),
        Parts: T.Tensor(((b * 6 % 32) * splits * 64, 512), "float32"),
        Mass: T.Tensor(((b * 6 % 32) * splits, 64), "float32"),
        Flag: T.Tensor((b * 6 + (b * 6 % 32) * splits, 2), "int32"),
    ):
        with T.MixedKernel(b * 6 // 32 * 2 + (b * 6 % 32) * groups, sids=2) as (task, sid):
            prefix_tokens = b * 6 // 32 * 32
            first_tail_block = b * 6 // 32 * 2
            pair_flags = T.view(Flag, (b * 6 + (b * 6 % 32) * splits,), "int64")
            q = T.alloc_l1((64, 576), "bfloat16")
            qa = T.alloc_l0a((64, 96), "bfloat16")
            kb = T.alloc_l0b((128, 96), "bfloat16")
            pa = T.alloc_l0a((64, 128), "bfloat16")
            vb = T.alloc_l0b((128, 128), "bfloat16")
            key = T.alloc_l1((128, 576), "bfloat16")

            p = T.alloc_l1((64, 128), "bfloat16")
            dot = T.alloc_l0c((64, 128), "float32")
            prod = T.alloc_l0c((64, 128), "float32")
            scores = T.alloc_shared((32, 128), "float32")
            prob = T.alloc_shared((32, 128), "bfloat16")

            mx = T.alloc_shared((32,), "float32")
            sm = T.alloc_shared((32,), "float32")
            ids = T.alloc_shared((128,), "int32")
            page_map = T.alloc_shared((1024,), "int32")
            slots = T.alloc_shared((160,), "int32")
            packed = T.alloc_shared((32, 192), "float32")
            fp8 = T.view(packed, (32, 768), "float8_e4m3fn")
            dense = T.alloc_shared((33, 576), "bfloat16")
            rope_view = T.view(packed, (32, 384), "bfloat16")

            T.annotate_layout(
                {
                    dense: make_ascend_compact_nz_layout(dense),
                    q: make_ascend_major_k_layout(q),
                    key: make_ascend_major_k_layout(key),
                    p: make_ascend_major_k_layout(p),
                }
            )
            accum = T.alloc_shared((32, 512), "float32")
            addend = T.alloc_shared((32, 128), "float32")
            alpha = T.alloc_shared((32,), "float32")
            out = T.alloc_shared((32, 512), "bfloat16")
            for scan in T.Serial(T.if_then_else(task < first_tail_block, 16, 1)):
                t = T.if_then_else(
                    task < first_tail_block, task * 16 + scan, prefix_tokens + (task - first_tail_block) // groups
                )
                head_group = T.if_then_else(task < first_tail_block, 0, (task - first_tail_block) % groups)
                flag_pos = T.if_then_else(task < first_tail_block, t, prefix_tokens + (t - prefix_tokens) * splits)
                if T.if_then_else(
                    task < first_tail_block, pair_flags[flag_pos] != 0, needs_repair(pair_flags, flag_pos, splits)
                ):
                    if head_group == 0:
                        T.copy(Table[t // 6, 0:1024], page_map)
                        T.copy(Q[t * 64 : (t + 1) * 64, 0:576], q)
                        with T.SimtVF(threads=256):
                            for h, d in T.Parallel(32, 512):
                                accum[h, d] = 0.0
                            for h in T.Parallel(32):
                                mx[h] = -3.4e38
                                sm[h] = 0.0
                        T.annotate_buffer_versions(
                            {
                                key: 2,
                                slots: 2,
                                dense: 1,
                                packed: 1,
                                qa: 1,
                                kb: 1,
                                pa: 1,
                                vb: 1,
                                dot: 1,
                                prod: 1,
                                accum: 1,
                                mx: 1,
                                sm: 1,
                            }
                        )
                        for chunk in T.Pipelined(chunks, annotations={"enable_offset": True}):
                            with T.Stage(0):
                                T.copy(Idx[t, chunk * 128 : (chunk + 1) * 128], ids)
                                with T.SimtVF(threads=128):
                                    for j in T.Parallel(128):
                                        pos = ids[j]
                                        limit = Lens[t // 6] - 5 + t % 6
                                        valid = (pos >= 0) & (pos < limit) & (chunk * 128 + j < limit)
                                        safe = T.if_then_else(valid, pos, 0)
                                        slots[j] = T.if_then_else(valid, page_map[safe // 128] * 128 + safe % 128, -1)
                                for part in T.Serial(2):
                                    base = part * 64 + sid * 32
                                    for r in T.Serial(32):
                                        slot = T.cast(T.max(slots[base + r], 0), "int64")
                                        T.copy(Packed[slot, 0:164], packed[r, 0:164])
                                    with T.SimdVF():
                                        all32 = T.simd.pset(32, "PAT_ALL")
                                        for g in T.Serial(4):
                                            ptr = T.simd.make_ubuf_ptr(dense[0, g * 128], "bfloat16")
                                            for r in T.Serial(32):
                                                slot = T.simd.vld(slots[base + r], dist="BRC_B32")
                                                valid = T.simd.vcmps(slot, 0, all32, op="ge")
                                                scale = T.simd.vld(packed[r, 160 + g], dist="BRC_B32")
                                                x0 = T.simd.vld(fp8[r, g * 128], dist="UNPK4_B8")
                                                x1 = T.simd.vld(fp8[r, g * 128 + 64], dist="UNPK4_B8")
                                                h0 = T.simd.vcvt(
                                                    T.simd.vmul(T.simd.vcvt(x0, "float32", all32), scale, valid),
                                                    "bfloat16",
                                                    all32,
                                                )
                                                h1 = T.simd.vcvt(
                                                    T.simd.vmul(T.simd.vcvt(x1, "float32", all32), scale, valid),
                                                    "bfloat16",
                                                    all32,
                                                )
                                                combined, unused = T.simd.vdintlv(h0, h1)
                                                mask16 = T.simd.pset(16, "PAT_ALL")
                                                ptr = T.simd.vsstb(combined, ptr, (33 << 16) | 1, mask16, update=True)
                                        tailptr = T.simd.make_ubuf_ptr(dense[0, 512], "bfloat16")
                                        first64 = T.simd.pset(16, "PAT_VL64")
                                        for r in T.Serial(32):
                                            rope = T.simd.vld(rope_view[r, 256])
                                            tailptr = T.simd.vsstb(rope, tailptr, (33 << 16) | 1, first64, update=True)
                                    T.dual_copy(dense[0:32, 0:576], key[part * 64 : part * 64 + 64, 0:576])
                            with T.Stage(1):
                                for dk in T.Serial(6):
                                    T.copy(q[0:64, dk * 96 : (dk + 1) * 96], qa)
                                    T.copy(key[0:128, dk * 96 : (dk + 1) * 96], kb)
                                    T.gemm(qa, kb, dot, transpose_B=True, clear_accum=(dk == 0))
                                T.dual_copy(dot, scores)
                                with T.SimdVF():
                                    full = T.simd.pset(32, "PAT_ALL")
                                    one = T.simd.pset(32, "PAT_VL1")
                                    valid_lo = T.simd.vcmps(T.simd.vld(slots[0]), -1, full, op="gt")
                                    valid_hi = T.simd.vcmps(T.simd.vld(slots[64]), -1, full, op="gt")
                                    masked = T.simd.vdup(-T.infinity("float32"), "float32")
                                    for h in T.Serial(32):
                                        x = T.simd.vsel(
                                            T.simd.vmuls(T.simd.vld(scores[h, 0]), 0.0625), masked, valid_lo
                                        )
                                        y = T.simd.vsel(
                                            T.simd.vmuls(T.simd.vld(scores[h, 64]), 0.0625), masked, valid_hi
                                        )
                                        m = T.simd.vdupv(T.simd.vcmax(T.simd.vmax(x, y)))
                                        oldpeak = T.simd.vld(mx[h], dist="BRC_B32")
                                        peak = T.simd.vmax(m, oldpeak)
                                        decay = T.simd.vexp(T.simd.vsub(oldpeak, peak))
                                        oldmass = T.simd.vmul(T.simd.vld(sm[h], dist="BRC_B32"), decay)
                                        ex = T.simd.vexp(T.simd.vsub(x, peak))
                                        ey = T.simd.vexp(T.simd.vsub(y, peak))
                                        den = T.simd.vadd(oldmass, T.simd.vdupv(T.simd.vcadd(T.simd.vadd(ex, ey))))
                                        safe = T.simd.vmax(den, T.simd.vdup(1.0, "float32"))
                                        T.simd.vsts(alpha[h], decay, one, dist="ONEPT_B32", extent=1)
                                        px = ex
                                        py = ey
                                        T.simd.vsts(mx[h], peak, one, dist="ONEPT_B32", extent=1)
                                        T.simd.vsts(sm[h], den, one, dist="ONEPT_B32", extent=1)
                                        T.simd.vsts(prob[h, 0], T.simd.vcvt(px, "bfloat16", full), full, dist="PK_B32")
                                        T.simd.vsts(prob[h, 64], T.simd.vcvt(py, "bfloat16", full), full, dist="PK_B32")
                                T.dual_copy(prob, p)
                                T.copy(p, pa)
                                for half in T.Serial(4):
                                    T.copy(key[0:128, half * 128 : (half + 1) * 128], vb)
                                    T.gemm(pa, vb, prod, transpose_B=False, clear_accum=True)
                                    T.dual_copy(prod, addend)
                                    with T.SimdVF():
                                        for h in T.Serial(32):
                                            scale = T.simd.vld(alpha[h], dist="BRC_B32")
                                            for lane in T.unroll(2):
                                                d = half * 128 + lane * 64
                                                old = T.simd.vld(accum[h, d])
                                                current = T.simd.vld(addend[h, lane * 64])
                                                T.simd.vsts(accum[h, d], T.simd.vadd(T.simd.vmul(old, scale), current))
                        with T.SimdVF():
                            mask = T.simd.pset(32, "PAT_ALL")
                            for h in T.Serial(32):
                                inv = T.simd.vdiv(
                                    T.simd.vdup(1.0, "float32"),
                                    T.simd.vmax(T.simd.vld(sm[h], dist="BRC_B32"), T.simd.vdup(1.0, "float32")),
                                )
                                for v in T.Serial(8):
                                    T.simd.vsts(
                                        out[h, v * 64],
                                        T.simd.vcvt(T.simd.vmul(T.simd.vld(accum[h, v * 64]), inv), "bfloat16", mask),
                                        mask,
                                        dist="PK_B32",
                                    )
                        T.copy(out, Output[t * 64 + sid * 32 : t * 64 + (sid + 1) * 32, 0:512])
                elif task >= first_tail_block:
                    parts = T.view(accum, (splits, 32 // splits, 512), "float32")
                    if (
                        low_count == high_count
                        or (
                            ((t - prefix_tokens + 1) * chunks - 1) // steps
                            - ((t - prefix_tokens) * chunks) // steps
                            + 1
                        )
                        == low_count
                    ):
                        dma_rows(scores[0, 0], Mass[(t - prefix_tokens) * splits, sid * 32], low_count, 128, 256, 512)
                        for g in T.Serial((32 // groups) // width):
                            group = head_group * ((32 // groups) // width) + g
                            head = sid * 32 + group * width
                            dma_rows(
                                parts[0, 0, 0],
                                Parts[(t - prefix_tokens) * splits * 64 + head, 0],
                                low_count,
                                width * 2048,
                                64 * 2048,
                                (32 // splits) * 2048,
                            )
                            with T.SimdVF():
                                all_lanes = T.simd.pset(32, "PAT_ALL")
                                for head_in_group in T.Serial(width):
                                    total_mass = sum_masses(scores, group * width + head_in_group, low_count)
                                    inv = T.simd.vdiv(T.simd.vdup(1.0, "float32"), total_mass)
                                    for lane in T.Serial(8):
                                        numerator = sum_partials(parts, head_in_group, lane * 64, low_count)
                                        T.simd.vsts(
                                            out[group * width + head_in_group, lane * 64],
                                            T.simd.vcvt(T.simd.vmul(numerator, inv), "bfloat16", all_lanes),
                                            all_lanes,
                                            dist="PK_B32",
                                        )
                    else:
                        dma_rows(scores[0, 0], Mass[(t - prefix_tokens) * splits, sid * 32], high_count, 128, 256, 512)
                        for g in T.Serial((32 // groups) // width):
                            group = head_group * ((32 // groups) // width) + g
                            head = sid * 32 + group * width
                            dma_rows(
                                parts[0, 0, 0],
                                Parts[(t - prefix_tokens) * splits * 64 + head, 0],
                                high_count,
                                width * 2048,
                                64 * 2048,
                                (32 // splits) * 2048,
                            )
                            with T.SimdVF():
                                all_lanes = T.simd.pset(32, "PAT_ALL")
                                for head_in_group in T.Serial(width):
                                    total_mass = sum_masses(scores, group * width + head_in_group, high_count)
                                    inv = T.simd.vdiv(T.simd.vdup(1.0, "float32"), total_mass)
                                    for lane in T.Serial(8):
                                        numerator = sum_partials(parts, head_in_group, lane * 64, high_count)
                                        T.simd.vsts(
                                            out[group * width + head_in_group, lane * 64],
                                            T.simd.vcvt(T.simd.vmul(numerator, inv), "bfloat16", all_lanes),
                                            all_lanes,
                                            dist="PK_B32",
                                        )
                    T.copy(
                        out[head_group * (32 // groups) : (head_group + 1) * (32 // groups), 0:512],
                        Output[
                            t * 64 + sid * 32 + head_group * (32 // groups) : t * 64
                            + sid * 32
                            + (head_group + 1) * (32 // groups),
                            0:512,
                        ],
                    )

    return repair_attention


@lru_cache(None)
def compile_shape(prefix, steps, splits, groups):
    opts = dict(target="ascend", execution_backend="cython")
    return tilelang.compile(program(2048, prefix, splits, steps), **opts), tilelang.compile(
        repair_merge(2048, splits, groups, steps), **opts
    )


class QSFA:
    def __init__(self, q, idx, stats):
        n = q.size(0)
        rem = n % 32
        if n % 6 or stats or idx.size(-1) != 2048:
            raise ValueError("Expected TP1 MTP5 Pass1")
        steps = rem // 2
        count = max(((t + 1) * 16 - 1) // steps - (t * 16) // steps + 1 for t in range(rem))
        splits = 1 << (count - 1).bit_length()
        self.main, self.merge = compile_shape(n // 32, steps, splits, 2)
        self.out = q.new_empty((n, 64, 512))
        self.parts = q.new_zeros((rem * splits * 64, 512), dtype=torch.float32)
        self.mass = q.new_zeros((rem * splits, 64), dtype=torch.float32)
        self.flags = idx.new_zeros((n + rem * splits, 2))

    def __call__(self, q, kv, idx, table, lens):
        args = (
            q.view(-1, 576),
            kv.view(torch.float32).reshape(-1, 164),
            table,
            idx.reshape(-1, 2048),
            lens,
            self.out.view(-1, 512),
            self.parts,
            self.mass,
            self.flags,
        )
        self.main(*args)
        self.merge(*args)
        return self.out
