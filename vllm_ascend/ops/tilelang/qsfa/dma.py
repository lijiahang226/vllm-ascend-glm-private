# SPDX-License-Identifier: Apache-2.0

import tilelang.ascend.language as T
from tilelang.language.builtin import access_ptr
from tilelang.layout.ascend import make_ascend_compact_nz_layout, make_ascend_major_k_layout
from tvm import tirx

from .query_layout import causal_offset, length_index, request_index
from .repair import needs_repair, sum_masses, sum_partials


def dma_rows(dst, src, count, length, src_pitch, dst_pitch):
    return tirx.call_intrin(
        "void",
        tirx.op.Op.get("tl.ascend_copy_gm_to_ubuf"),
        access_ptr(dst, "w", extent=((count - 1) * dst_pitch + length) // 4),
        access_ptr(src, "r", extent=((count - 1) * src_pitch + length) // 4),
        0,
        count,
        length,
        0,
        0,
        0,
        0,
        src_pitch,
        dst_pitch,
    )


def repair_merge(k, splits, groups, steps, query_tokens=6):
    counts = [((i + 1) * 16 - 1) // steps - (i * 16) // steps + 1 for i in range(2 * steps)]
    low_count, high_count = min(counts), max(counts)
    assert high_count - low_count <= 1
    width = min(32 // splits, 32 // groups)
    b = T.dynamic("batch")
    rows = b * query_tokens if query_tokens else T.dynamic("query_rows")
    metadata_size = b if query_tokens else 2 * rows
    chunks = k // 128
    pages = T.dynamic("pages")

    @T.prim_func
    def repair_attention(
        Q: T.Tensor((rows * 64, 576), "bfloat16"),
        Packed: T.Tensor((pages, 164), "float32"),
        Table: T.Tensor((b, 1024), "int32"),
        Idx: T.Tensor((rows, k), "int32"),
        Lens: T.Tensor((metadata_size,), "int32"),
        Output: T.Tensor((rows * 64, 512), "bfloat16"),
        Parts: T.Tensor((rows * splits * 64, 512), "float32"),
        Mass: T.Tensor((rows * splits, 64), "float32"),
        Flag: T.Tensor((rows * splits, 2), "int32"),
    ):
        with T.MixedKernel(rows * groups, sids=2) as (task, sid):
            t = task // groups
            head_group = task % groups
            pair_flags = T.view(Flag, (rows * splits,), "int64")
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
            if needs_repair(pair_flags, t, splits):
                if head_group == 0:
                    T.copy(Table[request_index(t, Lens, query_tokens), 0:1024], page_map)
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
                                    limit = Lens[length_index(t, rows, query_tokens)] + causal_offset(t, query_tokens)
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
                                    x = T.simd.vsel(T.simd.vmuls(T.simd.vld(scores[h, 0]), 0.0625), masked, valid_lo)
                                    y = T.simd.vsel(T.simd.vmuls(T.simd.vld(scores[h, 64]), 0.0625), masked, valid_hi)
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
            else:
                parts = T.view(accum, (splits, 32 // splits, 512), "float32")
                if low_count == high_count or ((t + 1) * chunks - 1) // steps - (t * chunks) // steps + 1 == low_count:
                    dma_rows(scores[0, 0], Mass[t * splits, sid * 32], low_count, 128, 256, 512)
                    for g in T.Serial((32 // groups) // width):
                        group = head_group * ((32 // groups) // width) + g
                        head = sid * 32 + group * width
                        dma_rows(
                            parts[0, 0, 0],
                            Parts[t * splits * 64 + head, 0],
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
                    dma_rows(scores[0, 0], Mass[t * splits, sid * 32], high_count, 128, 256, 512)
                    for g in T.Serial((32 // groups) // width):
                        group = head_group * ((32 // groups) // width) + g
                        head = sid * 32 + group * width
                        dma_rows(
                            parts[0, 0, 0],
                            Parts[t * splits * 64 + head, 0],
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
