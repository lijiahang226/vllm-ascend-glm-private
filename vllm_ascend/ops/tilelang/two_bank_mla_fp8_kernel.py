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
    gather_unroll = 4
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
        for block in T.serial(kr // gather_unroll):
            for lane in T.unroll(gather_unroll):
                row = block * gather_unroll + lane
                if slots[sid * kr + row] >= 0:
                    T.copy(Cache[slots[sid * kr + row], :640], raw[row, :])

    @T.macro
    def read_full(Cache, sid, slots, raw):
        # Compacted SFA tiles before the last tile contain only valid slots.
        for block in T.serial(kr // gather_unroll):
            for lane in T.unroll(gather_unroll):
                row = block * gather_unroll + lane
                slot = T.alloc_var("int32", init=slots[sid * kr + row])
                T.assume(slot >= 0 and slot < Cache.shape[0])
                T.copy(Cache[slot, :640], raw[row, :])

    @T.macro
    def pack_payload(raw, panel, packed):
        # FP8 values are exact in BF16; merge the high FP32 halves.
        with T.SimdVF():
            full = S.pset(32, "PAT_ALL")
            wide = S.pset(16, "PAT_ALL")
            high_mask = S.vdup(T.uint32(0xFFFF0000), "uint32", full)
            for half in range(2):
                dst = S.make_ubuf_ptr(T.access_ptr(packed[0, half * 128], "w", kr + 1, 128), "bfloat16")
                for row in range(kr):
                    raw_bits = T.reinterpret(S.vld(raw[row, panel * 256 + half * 128], "UNPK_B8"), "float8_e4m3fnx256")
                    even = S.vcvt(raw_bits, "float32", part=0)
                    odd = S.vcvt(raw_bits, "float32", part=2)
                    even_bits = S.vshrs(T.reinterpret(even, "uint32x64"), T.int32(16), full)
                    odd_bits = S.vand(T.reinterpret(odd, "uint32x64"), high_mask, full)
                    dense = T.reinterpret(S.vor(even_bits, odd_bits, full), "bfloat16x128")
                    dst = S.vsstb(dense, dst, T.int32(((kr + 1) << 16) | 1), wide, update=True)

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
                            if tile + 1 < active_global_tiles:
                                read_full(G, sid, slots, raw)
                            else:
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
                    heads = S.pset(32, "PAT_VL32")
                    denominators = S.vld(mass[0], "NORM")
                    positive = S.vcmps(denominators, T.float32(0), heads, op="gt")
                    safe_denominators = S.vsel(denominators, ones, positive)
                    inverse = S.vdiv(ones, safe_denominators, heads)
                    S.vsts(row_statistics[0], inverse, heads, "NORM_B32")
                    S.mem_bar("VST_VLD")
                    for row in range(rows):
                        normalizer = S.vld(row_statistics[row], "BRC_B32")
                        for col in range(0, 512, 64):
                            normalized = S.vmul(S.vld(numerator[row, col], "NORM"), normalizer, full)
                            converted = S.vcvt(normalized, "bfloat16", full, part=0)
                            dense = T.reinterpret(
                                S.vpack(T.reinterpret(converted, "uint32x64"), part=0), "bfloat16x128"
                            )
                            S.vsts(output_bf16[row, col], dense, half_mask, "NORM_B16")
                T.copy(output_bf16[:, :512], Out[token, sid * rows : (sid + 1) * rows, :])

    return main


@tilelang.jit(out_idx=None, target="ascend")
def prepare_fp8_metadata(
    topk, window, page_size, index_dtypes, explicit_positions, position_dtype, vector_scales=False
):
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
            packed_scales = T.alloc_shared((length if vector_scales else 1, 4), "float32")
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
                        if vector_scales:
                            for g in T.vectorized(4):
                                packed_scales[k, g] = T.if_then_else(
                                    page >= 0,
                                    T.if_then_else(k < global_length, G[slot, 160 + g], L[slot, 160 + g]),
                                    T.float32(0),
                                )
                        else:
                            for g in T.unroll(4):
                                val = T.alloc_var("float32", init=0)
                                if page >= 0:
                                    if k < global_length:
                                        val = G[slot, 160 + g]
                                    else:
                                        val = L[slot, 160 + g]
                                raw_scales[g, k] = val
                if vector_scales:
                    with T.SimdVF():
                        full = S.pset(32, "PAT_ALL")
                        lanes = T.reinterpret(S.vci(T.int32(0), "int32"), "uint32x64")
                        offsets = S.vshls(lanes, T.int32(2), full)
                        for block in range(length // 64):
                            for group in range(4):
                                address = S.vadds(offsets, T.uint32(group), full)
                                values = S.vgather2(
                                    T.access_ptr(packed_scales[block * 64, 0], "r", 64, 4), address, full
                                )
                                S.vsts(raw_scales[group, block * 64], values, full, "NORM_B32")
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
                        if vector_scales:
                            S.mem_bar("VST_VST")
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
