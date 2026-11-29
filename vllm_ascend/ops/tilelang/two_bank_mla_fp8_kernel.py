# SPDX-License-Identifier: Apache-2.0
# mypy: disable-error-code="valid-type"

import tilelang  # type: ignore[import-not-found]
import tilelang.ascend.language as T  # type: ignore[import-not-found]
from tilelang import tvm
from tilelang.ascend.language import simd as S
from tilelang.layout import make_ascend_compact_nz_layout

_OP = tvm.tirx.op.Op


@tilelang.jit(out_idx=None, target="ascend")
def two_bank_mla_fp8_kernel(topk, window, scale):
    n, gp, lp = [T.dynamic(name) for name in ("n", "gp", "lp")]
    qt, qh, rt, rh = [T.dynamic(name, "int64") for name in ("qt", "qh", "rt", "rh")]
    key_tile, rows, kr = 64, 32, 32
    head_stats_size = 64
    global_length = tilelang.math.cdiv(topk, key_tile) * key_tile
    length = global_length + tilelang.math.cdiv(window, key_tile) * key_tile

    @T.macro
    def read(Cache, sid, slots, raw):
        with T.SimdVF():
            valid = S.pset(8, "PAT_ALL")
            zero = S.vdup(T.uint8(0), "uint8", valid)
            for row in range(kr):
                S.vsts(raw[row, 0], zero, valid, "NORM_B8")
                S.vsts(raw[row, 256], zero, valid, "NORM_B8")
                S.vsts(raw[row, 384], zero, valid, "NORM_B8")
        for row in T.serial(kr):
            if slots[sid * kr + row] >= 0:
                T.copy(Cache[slots[sid * kr + row], :640], raw[row, :])

    @T.macro
    def pack_payload(raw, panel, packed):
        # FP8 payloads expand exactly to BF16; cache scales stay in FP32.
        with T.SimdVF():
            wide_mask = S.pset(16, "PAT_ALL")
            table_mask = S.pset(16, "PAT_ALL")
            table_index = T.reinterpret(S.vci(T.int16(0), "int16"), "uint16x128")
            lut = S.vadds(S.vshls(table_index, T.int32(4), table_mask), T.uint16(0x3C00), table_mask)
            mask_0 = S.vcmps(table_index, T.uint16(0), table_mask, op="eq")
            lut = S.vsel(S.vdup(T.uint16(0), "uint16", table_mask), lut, mask_0)
            mask_1 = S.vcmps(table_index, T.uint16(1), table_mask, op="eq")
            lut = S.vsel(S.vdup(T.uint16(15104), "uint16", table_mask), lut, mask_1)
            mask_2 = S.vcmps(table_index, T.uint16(2), table_mask, op="eq")
            lut = S.vsel(S.vdup(T.uint16(15232), "uint16", table_mask), lut, mask_2)
            mask_3 = S.vcmps(table_index, T.uint16(3), table_mask, op="eq")
            lut = S.vsel(S.vdup(T.uint16(15296), "uint16", table_mask), lut, mask_3)
            mask_4 = S.vcmps(table_index, T.uint16(4), table_mask, op="eq")
            lut = S.vsel(S.vdup(T.uint16(15360), "uint16", table_mask), lut, mask_4)
            mask_5 = S.vcmps(table_index, T.uint16(5), table_mask, op="eq")
            lut = S.vsel(S.vdup(T.uint16(15392), "uint16", table_mask), lut, mask_5)
            mask_6 = S.vcmps(table_index, T.uint16(6), table_mask, op="eq")
            lut = S.vsel(S.vdup(T.uint16(15424), "uint16", table_mask), lut, mask_6)
            mask_7 = S.vcmps(table_index, T.uint16(7), table_mask, op="eq")
            lut = S.vsel(S.vdup(T.uint16(15456), "uint16", table_mask), lut, mask_7)
            mask_127 = S.vcmps(table_index, T.uint16(127), table_mask, op="eq")
            lut = S.vsel(S.vdup(T.uint16(32704), "uint16", table_mask), lut, mask_127)
            magnitude_mask = S.vdup(T.uint16(127), "uint16", wide_mask)
            sign_mask = S.vdup(T.uint16(128), "uint16", wide_mask)
            for half in range(2):
                dst = S.make_ubuf_ptr(T.access_ptr(packed[0, half * 128], "w", kr + 1, 128), "bfloat16")
                for row in range(kr):
                    bits = T.reinterpret(S.vld(raw[row, panel * 256 + half * 128], "UNPK_B8"), "uint16x128")
                    magnitude = S.vand(bits, magnitude_mask, wide_mask)
                    sign = S.vshls(S.vand(bits, sign_mask, wide_mask), T.int32(8), wide_mask)
                    selected = S.vselr(lut, magnitude)
                    dense = T.reinterpret(S.vor(selected, sign, wide_mask), "bfloat16x128")
                    dst = S.vsstb(dense, dst, T.int32(((kr + 1) << 16) | 1), wide_mask, update=True)

    @T.macro
    def pack_rope(raw, packed):
        with T.SimdVF():
            valid = S.pset(16, "PAT_VL64")
            dst = S.make_ubuf_ptr(T.access_ptr(packed[0, 0], "w", kr + 1, 64), "bfloat16")
            src = S.make_ubuf_ptr(T.access_ptr(raw[0, 512], "r", kr, 128), "bfloat16")
            for row in range(kr):
                sparse, src = S.vld(src, "UNPK_B16", post_inc=320)
                dense = T.reinterpret(S.vpack(T.reinterpret(sparse, "uint32x64"), part=0), "bfloat16x128")
                dst = S.vsstb(dense, dst, T.int32(((kr + 1) << 16) | 1), valid, update=True)

    @T.prim_func
    def main(
        Q: T.StridedTensor((n, 64, 512), (qt, qh, 1), "bfloat16"),
        QR: T.StridedTensor((n, 64, 64), (rt, rh, 1), "bfloat16"),
        G: T.Tensor((gp, 656), "uint8"),
        L: T.Tensor((lp, 656), "uint8"),
        Slots: T.Tensor((n, length), "int32"),
        Mask: T.Tensor((n, length), "int32"),
        Scales: T.Tensor((n, 4, length), "float32"),
        Limits: T.Tensor((n,), "int32"),
        Out: T.Tensor((n, 64, 512), "bfloat16"),
    ):
        with T.MixedKernel(32, sids=2) as (worker, sid):
            T.set_hf32_mode(None)
            query = T.alloc_l1((64, 512), "bfloat16")
            query_rope = T.alloc_l1((64, 64), "bfloat16")
            kv = T.alloc_l1((key_tile, 512), "bfloat16")
            rope = T.alloc_l1((key_tile, 64), "bfloat16")
            qa0 = T.alloc_l0a((64, 128), "bfloat16")
            qa1 = T.alloc_l0a((64, 128), "bfloat16")
            kb0 = T.alloc_l0b((key_tile, 128), "bfloat16")
            kb1 = T.alloc_l0b((key_tile, 128), "bfloat16")
            ra = T.alloc_l0a((64, 64), "bfloat16")
            rb = T.alloc_l0b((key_tile, 64), "bfloat16")
            result0 = T.alloc_l0c((64, key_tile), "float32")
            result1 = T.alloc_l0c((64, key_tile), "float32")
            rope_result = T.alloc_l0c((64, key_tile), "float32")
            raw = T.alloc_shared((kr, 640), "uint8")
            packed = T.alloc_shared((kr + 1, 256), "bfloat16")
            slots = T.alloc_shared((key_tile,), "int32")
            mask = T.alloc_shared((key_tile,), "int32")
            scales = T.alloc_shared((4, key_tile), "float32")
            partial0 = T.alloc_shared((rows, key_tile), "float32")
            partial1 = T.alloc_shared((rows, key_tile), "float32")
            partial2 = T.alloc_shared((rows, key_tile), "float32")
            partial3 = T.alloc_shared((rows, key_tile), "float32")
            pv_partial = T.alloc_shared((rows, 128), "float32")
            probability = T.alloc_shared((rows, key_tile), "float32")
            phi0 = T.alloc_shared((rows + 1, key_tile), "bfloat16")
            phi1 = T.alloc_shared((rows + 1, key_tile), "bfloat16")
            p_pair0_l1 = T.alloc_l1((128, key_tile), "bfloat16")
            p_pair1_l1 = T.alloc_l1((128, key_tile), "bfloat16")
            phi_l0 = T.alloc_l0a((64, key_tile), "bfloat16")
            value_l0 = T.alloc_l0b((key_tile, 128), "bfloat16")
            value_result = T.alloc_l0c((64, 128), "float32")
            numerator = T.alloc_shared((rows, 512), "float32")
            row_statistics = T.alloc_shared((head_stats_size,), "float32")
            maximum = T.alloc_shared((head_stats_size,), "float32")
            mass = T.alloc_shared((head_stats_size,), "float32")
            alpha = T.alloc_shared((head_stats_size,), "float32")
            # Forward packing keeps stores behind the unread FP32 elements.
            output_bf16 = T.view(numerator, (rows, numerator.shape[1] * 2), "bfloat16")
            T.annotate_layout(
                {
                    packed: make_ascend_compact_nz_layout(packed),
                    phi0: make_ascend_compact_nz_layout(phi0),
                    phi1: make_ascend_compact_nz_layout(phi1),
                }
            )
            T.annotate_buffer_versions(
                {
                    query: 1,
                    query_rope: 1,
                    kv: 3,
                    rope: 2,
                    qa0: 1,
                    qa1: 1,
                    kb0: 1,
                    kb1: 1,
                    ra: 1,
                    rb: 1,
                    result0: 1,
                    result1: 1,
                    rope_result: 1,
                    raw: 2,
                    packed: 1,
                    slots: 2,
                    mask: 3,
                    scales: 3,
                    partial0: 1,
                    partial1: 1,
                    partial2: 1,
                    partial3: 1,
                    pv_partial: 2,
                    probability: 1,
                    phi0: 1,
                    phi1: 1,
                    p_pair0_l1: 2,
                    p_pair1_l1: 2,
                    phi_l0: 1,
                    value_l0: 1,
                    value_result: 2,
                    numerator: 1,
                    row_statistics: 1,
                    maximum: 1,
                    mass: 1,
                    alpha: 2,
                }
            )
            for token in T.serial(worker, n, 32):
                T.copy(Q[token, :, :], query)
                T.copy(QR[token, :, :], query_rope)
                with T.SimdVF():
                    full = S.pset(32, "PAT_ALL")
                    one = S.pset(32, "PAT_VL1")
                    zero = S.vdup(T.float32(0), "float32", full)
                    negative = S.vdup(T.float32(-3.4028234663852886e38), "float32", full)
                    for row in range(rows):
                        S.vsts(maximum[row], negative, one, "ONEPT_B32")
                        S.vsts(mass[row], zero, one, "ONEPT_B32")
                        for col in range(0, 512, 64):
                            S.vsts(numerator[row, col], zero, full, "NORM_B32")
                active_global_tiles = Limits[token]
                for tile in T.Pipelined(
                    active_global_tiles + (length - global_length) // key_tile,
                    num_stages=4,
                    annotations={"enable_offset": True},
                ):
                    with T.Stage(0):
                        key = (
                            T.if_then_else(
                                tile < active_global_tiles, tile, global_length // key_tile + tile - active_global_tiles
                            )
                            * key_tile
                        )
                        T.copy(Slots[token, key : key + key_tile], slots)
                        T.copy(Mask[token, key : key + key_tile], mask)
                        T.copy(Scales[token, :, key : key + key_tile], scales)
                        if key < global_length:
                            read(G, sid, slots, raw)
                        else:
                            read(L, sid, slots, raw)
                    with T.Stage(1):
                        for panel in T.serial(2):
                            pack_payload(raw, panel, packed)
                            T.dual_copy(packed[:kr, :], kv[:, panel * 256 : (panel + 1) * 256])
                        pack_rope(raw, packed)
                        T.evaluate(
                            T.call_intrin(
                                "handle",
                                _OP.get("tl.ascend_nd2nz_post_copy"),
                                T.access_ptr(rope[sid * kr, 0], "w", kr, 64),
                                T.access_ptr(packed[0, 0], "r", kr + 1, 64),
                                kr,
                                64,
                                key_tile,
                                "bfloat16_t",
                            )
                        )
                    with T.Stage(2):
                        T.copy(query[:, 0 * 128 : (0 + 1) * 128], qa0)
                        T.copy(kv[:, 0 * 128 : (0 + 1) * 128], kb0)
                        T.gemm(qa0, kb0, result0, transpose_B=True, clear_accum=True)
                        T.dual_copy(result0, partial0[:, :key_tile])
                        T.copy(query[:, 1 * 128 : (1 + 1) * 128], qa1)
                        T.copy(kv[:, 1 * 128 : (1 + 1) * 128], kb1)
                        T.gemm(qa1, kb1, result1, transpose_B=True, clear_accum=True)
                        T.dual_copy(result1, partial1[:, :key_tile])
                        T.copy(query[:, 2 * 128 : (2 + 1) * 128], qa0)
                        T.copy(kv[:, 2 * 128 : (2 + 1) * 128], kb0)
                        T.gemm(qa0, kb0, result0, transpose_B=True, clear_accum=True)
                        T.dual_copy(result0, partial2[:, :key_tile])
                        T.copy(query[:, 3 * 128 : (3 + 1) * 128], qa1)
                        T.copy(kv[:, 3 * 128 : (3 + 1) * 128], kb1)
                        T.gemm(qa1, kb1, result1, transpose_B=True, clear_accum=True)
                        T.dual_copy(result1, partial3[:, :key_tile])
                        T.copy(query_rope, ra)
                        T.copy(rope, rb)
                        T.gemm(ra, rb, rope_result, transpose_B=True, clear_accum=True)
                        T.dual_copy(rope_result, probability)
                        with T.SimdVF():
                            full = S.pset(32, "PAT_ALL")
                            one = S.pset(32, "PAT_VL1")
                            half_mask = S.pset(16, "PAT_VL64")
                            zero = S.vdup(T.float32(0), "float32", full)
                            negative = S.vdup(T.float32(-3.4028234663852886e38), "float32", full)
                            valid = S.vcmps(S.vld(mask[0], "NORM"), T.int32(0), full, op="gt")
                            factor0 = S.vld(scales[0, 0], "NORM")
                            high_ptr0 = S.make_ubuf_ptr(T.access_ptr(phi0[0, 0], "w", rows + 1, key_tile), "bfloat16")
                            factor1 = S.vld(scales[1, 0], "NORM")
                            high_ptr1 = S.make_ubuf_ptr(T.access_ptr(phi1[0, 0], "w", rows + 1, key_tile), "bfloat16")
                            factor2 = S.vld(scales[2, 0], "NORM")
                            factor3 = S.vld(scales[3, 0], "NORM")
                            for row in range(rows):
                                value0 = S.vmul(S.vld(partial0[row, 0], "NORM"), factor0, full)
                                value1 = S.vmul(S.vld(partial1[row, 0], "NORM"), factor1, full)
                                logits01 = S.vadd(value1, value0, full)
                                value2 = S.vmul(S.vld(partial2[row, 0], "NORM"), factor2, full)
                                logits012 = S.vadd(value2, logits01, full)
                                value3 = S.vmul(S.vld(partial3[row, 0], "NORM"), factor3, full)
                                logits0123 = S.vadd(value3, logits012, full)
                                logits_raw = S.vadd(logits0123, S.vld(probability[row, 0], "NORM"), full)
                                logits = S.vsel(S.vmuls(logits_raw, T.float32(scale), full), negative, valid)
                                row_maximum = S.vdupv(S.vcmax(logits, full), full)
                                S.vsts(row_statistics[row], row_maximum, one, "ONEPT_B32")
                                S.vsts(probability[row, 0], logits, full, "NORM_B32")
                            S.mem_bar("VST_VLD")
                            heads_mask = S.pset(32, "PAT_VL32")
                            old_heads = S.vld(maximum[0], "NORM")
                            updated_heads = S.vmax(old_heads, S.vld(row_statistics[0], "NORM"), heads_mask)
                            adjustments = S.vexpdif(old_heads, updated_heads, heads_mask)
                            scaled_mass = S.vmul(S.vld(mass[0], "NORM"), adjustments, heads_mask)
                            S.vsts(maximum[0], updated_heads, heads_mask, "NORM_B32")
                            S.vsts(alpha[0], adjustments, heads_mask, "NORM_B32")
                            S.vsts(mass[0], scaled_mass, heads_mask, "NORM_B32")
                            S.mem_bar("VST_VLD")
                            for row in range(rows):
                                logits = S.vld(probability[row, 0], "NORM")
                                updated = S.vld(maximum[row], "BRC_B32")
                                p = S.vsel(S.vexpdif(logits, updated, full), zero, valid)
                                S.vsts(row_statistics[row], S.vcadd(p, full), one, "ONEPT_B32")
                                S.vsts(probability[row, 0], p, full, "NORM_B32")
                                scaled0 = S.vmul(p, factor0, full)
                                high0 = S.vcvt(scaled0, "bfloat16", full, part=0)
                                packed_high0 = T.reinterpret(
                                    S.vpack(T.reinterpret(high0, "uint32x64"), part=0), "bfloat16x128"
                                )
                                high_ptr0 = S.vsstb(
                                    packed_high0, high_ptr0, T.int32(((rows + 1) << 16) | 1), half_mask, update=True
                                )
                                scaled1 = S.vmul(p, factor1, full)
                                high1 = S.vcvt(scaled1, "bfloat16", full, part=0)
                                packed_high1 = T.reinterpret(
                                    S.vpack(T.reinterpret(high1, "uint32x64"), part=0), "bfloat16x128"
                                )
                                high_ptr1 = S.vsstb(
                                    packed_high1, high_ptr1, T.int32(((rows + 1) << 16) | 1), half_mask, update=True
                                )
                            S.mem_bar("VST_VLD")
                            totals = S.vadd(S.vld(mass[0], "NORM"), S.vld(row_statistics[0], "NORM"), heads_mask)
                            S.vsts(mass[0], totals, heads_mask, "NORM_B32")
                            S.mem_bar("VST_VLD")
                        # Publish the first pair separately so PV can start before the second pair.
                        with T.Task():
                            T.dual_copy(phi0[:rows, :], p_pair0_l1[0:64, :])
                            T.dual_copy(phi1[:rows, :], p_pair0_l1[64:128, :])
                    with T.Stage(3):
                        for value_group in T.serial(2):
                            T.copy(p_pair0_l1[value_group * 64 : value_group * 64 + 64, :], phi_l0)
                            T.copy(kv[:, (0 * 2 + value_group) * 128 : (0 * 2 + value_group + 1) * 128], value_l0)
                            T.gemm(phi_l0, value_l0, value_result, clear_accum=True)
                            T.dual_copy(value_result, pv_partial)
                            with T.SimdVF():
                                full = S.pset(32, "PAT_ALL")
                                for row in range(rows):
                                    adjustment = S.vld(alpha[row], "BRC_B32")
                                    for col in range(0, 128, 64):
                                        old = S.vld(numerator[row, (0 * 2 + value_group) * 128 + col], "NORM")
                                        updated = S.vadd(
                                            S.vmul(old, adjustment, full), S.vld(pv_partial[row, col], "NORM"), full
                                        )
                                        S.vsts(
                                            numerator[row, (0 * 2 + value_group) * 128 + col], updated, full, "NORM_B32"
                                        )
                    with T.Stage(2):
                        with T.SimdVF():
                            full = S.pset(32, "PAT_ALL")
                            half_mask = S.pset(16, "PAT_VL64")
                            factor2 = S.vld(scales[2, 0], "NORM")
                            high_ptr2 = S.make_ubuf_ptr(T.access_ptr(phi0[0, 0], "w", rows + 1, key_tile), "bfloat16")
                            factor3 = S.vld(scales[3, 0], "NORM")
                            high_ptr3 = S.make_ubuf_ptr(T.access_ptr(phi1[0, 0], "w", rows + 1, key_tile), "bfloat16")
                            for row in range(rows):
                                p = S.vld(probability[row, 0], "NORM")
                                scaled2 = S.vmul(p, factor2, full)
                                high2 = S.vcvt(scaled2, "bfloat16", full, part=0)
                                packed_high2 = T.reinterpret(
                                    S.vpack(T.reinterpret(high2, "uint32x64"), part=0), "bfloat16x128"
                                )
                                high_ptr2 = S.vsstb(
                                    packed_high2, high_ptr2, T.int32(((rows + 1) << 16) | 1), half_mask, update=True
                                )
                                scaled3 = S.vmul(p, factor3, full)
                                high3 = S.vcvt(scaled3, "bfloat16", full, part=0)
                                packed_high3 = T.reinterpret(
                                    S.vpack(T.reinterpret(high3, "uint32x64"), part=0), "bfloat16x128"
                                )
                                high_ptr3 = S.vsstb(
                                    packed_high3, high_ptr3, T.int32(((rows + 1) << 16) | 1), half_mask, update=True
                                )
                        with T.Task():
                            T.dual_copy(phi0[:rows, :], p_pair1_l1[0:64, :])
                            T.dual_copy(phi1[:rows, :], p_pair1_l1[64:128, :])
                    with T.Stage(3):
                        for value_group in T.serial(2):
                            T.copy(p_pair1_l1[value_group * 64 : value_group * 64 + 64, :], phi_l0)
                            T.copy(kv[:, (1 * 2 + value_group) * 128 : (1 * 2 + value_group + 1) * 128], value_l0)
                            T.gemm(phi_l0, value_l0, value_result, clear_accum=True)
                            T.dual_copy(value_result, pv_partial)
                            with T.SimdVF():
                                full = S.pset(32, "PAT_ALL")
                                for row in range(rows):
                                    adjustment = S.vld(alpha[row], "BRC_B32")
                                    for col in range(0, 128, 64):
                                        old = S.vld(numerator[row, (1 * 2 + value_group) * 128 + col], "NORM")
                                        updated = S.vadd(
                                            S.vmul(old, adjustment, full), S.vld(pv_partial[row, col], "NORM"), full
                                        )
                                        S.vsts(
                                            numerator[row, (1 * 2 + value_group) * 128 + col], updated, full, "NORM_B32"
                                        )
                with T.SimdVF():
                    full = S.pset(32, "PAT_ALL")
                    half_mask = S.pset(16, "PAT_VL64")
                    ones = S.vdup(T.float32(1), "float32", full)
                    for row in range(rows):
                        denominator = S.vld(mass[row], "BRC_B32")
                        positive = S.vcmps(denominator, T.float32(0), full, op="gt")
                        safe_denominator = S.vsel(denominator, ones, positive)
                        for col in range(0, 512, 64):
                            normalized = S.vdiv(S.vld(numerator[row, col], "NORM"), safe_denominator, full)
                            converted = S.vcvt(normalized, "bfloat16", full, part=0)
                            dense = T.reinterpret(
                                S.vpack(T.reinterpret(converted, "uint32x64"), part=0), "bfloat16x128"
                            )
                            S.vsts(output_bf16[row, col], dense, half_mask, "NORM_B16")
                T.copy(output_bf16[:, :512], Out[token, sid * rows : (sid + 1) * rows, :])

    return main


@tilelang.jit(out_idx=None, target="ascend")
def prepare_fp8_metadata(topk, window, page_size, index_dtypes, explicit_positions, position_dtype):
    n, req, gp, lp, gw, lw = [T.dynamic(s) for s in ("n", "req", "gp", "lp", "gw", "lw")]
    strides = [tuple(T.dynamic(f"m{i}_{j}", "int64") for j in range(rank)) for i, rank in enumerate((2, 2, 2, 1, 1, 1))]
    global_length = tilelang.math.cdiv(topk, 64) * 64
    length = global_length + tilelang.math.cdiv(window, 64) * 64

    @T.prim_func
    def main(
        G: T.Tensor((gp * page_size, 164), "float32"),
        L: T.Tensor((lp * page_size, 164), "float32"),
        Indices: T.StridedTensor((n, topk), strides[0], index_dtypes[0]),
        GT: T.StridedTensor((req, gw), strides[1], index_dtypes[1]),
        LT: T.StridedTensor((req, lw), strides[2], index_dtypes[2]),
        Starts: T.StridedTensor((req + 1,), strides[3], index_dtypes[3]),
        Lengths: T.StridedTensor((req,), strides[4], index_dtypes[4]),
        Positions: T.StridedTensor((n if explicit_positions else 1,), strides[5], position_dtype),
        Slots: T.Tensor((n, length), "int32"),
        Mask: T.Tensor((n, length), "int32"),
        Scales: T.Tensor((n, 4, length), "float32"),
        Limits: T.Tensor((n,), "int32"),
    ):
        with T.Kernel(T.min(n, 64)) as worker:
            raw_slots = T.alloc_shared((length,), "int32")
            raw_mask = T.alloc_shared((length,), "int32")
            raw_scales = T.alloc_shared((4, length), "float32")
            out_slots = T.alloc_shared((length,), "int32")
            out_mask = T.alloc_shared((length,), "int32")
            out_scales = T.alloc_shared((4, length), "float32")
            total_count = T.alloc_shared((1,), "int32")
            for t in T.serial(worker, n, 64):
                lo = T.alloc_var("int32", init=0)
                hi = T.alloc_var("int32", init=req)
                while lo + 1 < hi:
                    mid = (lo + hi) // 2
                    if Starts[mid] <= t:
                        lo = mid
                    else:
                        hi = mid
                position = Positions[t] if explicit_positions else Lengths[lo] - Starts[lo + 1] + t
                pos = T.if_then_else(t < Starts[lo + 1] and Lengths[lo] > 0, position, -1)
                with T.SimtVF(threads=128):
                    for k in T.Parallel(length):
                        logical = T.alloc_var("int64", init=-1)
                        page = T.alloc_var("int64", init=-1)
                        if k < global_length:
                            if k < topk:
                                logical = Indices[t, k]
                            if logical >= 0 and logical <= pos and (logical // page_size < gw):
                                page = GT[lo, logical // page_size]
                            if page < 0 or page >= gp:
                                page = -1
                        else:
                            logical = pos - window + 1 + k - global_length
                            if logical >= 0 and logical <= pos and (logical // page_size < lw):
                                page = LT[lo, logical // page_size]
                            if page < 0 or page >= lp:
                                page = -1
                        slot = T.cast(page * page_size + T.max(logical, 0) % page_size, "int32")
                        raw_slots[k] = T.if_then_else(page >= 0, slot, -1)
                        raw_mask[k] = T.cast(page >= 0, "int32")
                        for g in T.unroll(4):
                            val = T.alloc_var("float32", init=0)
                            if page >= 0:
                                if k < global_length:
                                    val = G[slot, 160 + g]
                                else:
                                    val = L[slot, 160 + g]
                            raw_scales[g, k] = val
                with T.SimtVF(threads=128):
                    entries = T.alloc_fragment((global_length,), "int32")
                    count = T.alloc_fragment((1,), "int32")
                    for k in T.Parallel(global_length):
                        entries[k] = raw_mask[k]
                    T.reduce_sum(entries, count, dim=0)
                    total_count[0] = count[0]
                Limits[t] = T.ceildiv(total_count[0], 64)
                if total_count[0] == global_length:
                    T.copy(raw_slots, Slots[t, :])
                    T.copy(raw_mask, Mask[t, :])
                    T.copy(raw_scales, Scales[t, :, :])
                else:
                    with T.SimdVF():
                        full = S.pset(32, "PAT_ALL")
                        one = S.vdup(T.int32(1), "int32", full)
                        zero = S.vdup(T.int32(0), "int32", full)
                        minus_one = S.vdup(T.int32(-1), "int32", full)
                        float_zero = S.vdup(T.float32(0), "float32", full)
                        # A mutable register carries the prefix across SIMD blocks.
                        offset = S.alloc_var("int32")
                        offset = S.vdup(T.int32(0), "int32", full)
                        for block in range(global_length // 64):
                            S.vsts(out_slots[block * 64], minus_one, full, "NORM_B32")
                            S.vsts(out_mask[block * 64], zero, full, "NORM_B32")
                            for group in range(4):
                                S.vsts(out_scales[group, block * 64], float_zero, full, "NORM_B32")
                        for block in range(global_length // 64):
                            valid = S.vcmps(S.vld(raw_mask[block * 64], "NORM"), T.int32(0), full, op="gt")
                            prefix = S.vusqz(valid, "int32")
                            destination = T.reinterpret(S.vadd(prefix, offset, full), "uint32x64")
                            S.vscatter(
                                S.vld(raw_slots[block * 64], "NORM"),
                                T.access_ptr(out_slots[0], "w", global_length),
                                destination,
                                valid,
                            )
                            S.vscatter(one, T.access_ptr(out_mask[0], "w", global_length), destination, valid)
                            for group in range(4):
                                S.vscatter(
                                    S.vld(raw_scales[group, block * 64], "NORM"),
                                    T.access_ptr(out_scales[group, 0], "w", global_length),
                                    destination,
                                    valid,
                                )
                            count = S.vdupv(S.vcadd(S.vsel(one, zero, valid), full), full)
                            offset = S.vadd(offset, count, full)
                    T.copy(raw_slots[global_length:], out_slots[global_length:])
                    T.copy(raw_mask[global_length:], out_mask[global_length:])
                    T.copy(raw_scales[:, global_length:], out_scales[:, global_length:])
                    T.copy(out_slots, Slots[t, :])
                    T.copy(out_mask, Mask[t, :])
                    T.copy(out_scales, Scales[t, :, :])

    return main
