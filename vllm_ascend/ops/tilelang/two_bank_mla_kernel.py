# SPDX-License-Identifier: Apache-2.0
# mypy: disable-error-code="valid-type"

import tilelang  # type: ignore[import-not-found]
import tilelang.ascend.language as T  # type: ignore[import-not-found]
from tilelang.ascend.language import simd as S
from tilelang.layout import make_ascend_compact_nz_layout

from .two_bank_mla_config import (
    ALL_ROWS,
    COMPENSATED_GEOMETRY,
    HEAD_TILE,
    INDEX_LIMIT_BLOCKS,
    KEY_TILE,
    MAX_ACTIVE_BLOCKS,
    PARTIAL_ROWS,
    QUANT_KEY_TILE,
)

QK_PANEL = 64
VALUE_PANEL = 128
COMPENSATED_QK_PANEL = 192
OUTPUT_PANEL = 128
PACKED_DMA_ALIGNMENT = 32
VF_THREADS = 128
MASKED_SCORE = -3.4028234663852886e38
FP8_TO_FP32_EXP_BIAS = 120
FP8_MIN_SUBNORMAL = 2.0**-9
FP32_QUIET_NAN_BITS = 0x7FC00000


@tilelang.jit(out_idx=None, target="ascend")
def two_bank_mla_kernel(
    heads,
    latent_dim,
    rope_dim,
    topk,
    window,
    page_size,
    scale,
    dtype,
    index_dtypes,
    splits,
    formats,
    use_dma,
    quant_block_size,
    head_tile=HEAD_TILE,
    pipelined=False,
    trim_mode=ALL_ROWS,
    compensated=False,
    prepared_metadata=False,
    explicit_positions=False,
    position_dtype="int64",
    physical_history=False,
):
    has_packed = any(f != "c16" for f in formats)
    assert not compensated or (pipelined and (latent_dim, rope_dim) == COMPENSATED_GEOMETRY)
    assert not prepared_metadata or compensated
    # Keep high/low BF16 components; accumulate QK and all four PV products in FP32.
    key_tile = QUANT_KEY_TILE if has_packed else KEY_TILE
    compute_dtype = "bfloat16" if compensated else "float32" if has_packed else dtype
    qk_panel = COMPENSATED_QK_PANEL if compensated else QK_PANEL
    scale_groups = latent_dim // quant_block_size
    packed_bytes = latent_dim + 2 * rope_dim + 4 * scale_groups
    packed_dma = any(f != "c16" and dma for f, dma in zip(formats, use_dma))
    raw_width = PACKED_DMA_ALIGNMENT
    if packed_dma:
        raw_width = (
            tilelang.math.cdiv(packed_bytes, PACKED_DMA_ALIGNMENT) * PACKED_DMA_ALIGNMENT
            if compensated
            else max(PACKED_DMA_ALIGNMENT, tilelang.math.next_power_of_2(packed_bytes))
        )
    scale_width = scale_groups if packed_dma else 1
    global_channels = packed_bytes if formats[0] != "c16" else latent_dim
    local_channels = packed_bytes if formats[1] != "c16" else latent_dim
    global_dtype = "uint8" if formats[0] != "c16" else dtype
    global_page_size = 1 if physical_history else page_size
    local_dtype = "uint8" if formats[1] != "c16" else dtype
    strides = tuple(
        tuple(T.dynamic(f"stride_{i}_{j}", "int64") for j in range(rank))
        for i, rank in enumerate((3, 3, 4, 4, 4, 4, 2, 2, 2, 1, 1, 1))
    )
    strides = list(strides)
    for bank in range(2):
        if use_dma[bank]:
            index = 2 + bank * 2
            strides[index] = strides[index][:3] + (1,)
            if formats[bank] == "c16" and rope_dim > 0:
                strides[index + 1] = strides[index + 1][:3] + (1,)
    if pipelined:
        strides[0] = strides[0][:2] + (1,)
        strides[1] = strides[1][:2] + (1,)
    strides = tuple(strides)
    tokens = T.dynamic("tokens")
    requests = T.dynamic("requests")
    gp = T.dynamic("global_pages")
    lp = T.dynamic("local_pages")
    gw = T.dynamic("global_width")
    lw = T.dynamic("local_width")
    groups = tilelang.math.cdiv(heads, head_tile)
    width = max(topk, 1)
    latent_padded = tilelang.math.cdiv(latent_dim, QK_PANEL) * QK_PANEL
    rope_padded = tilelang.math.cdiv(rope_dim, QK_PANEL) * QK_PANEL
    rope_buffer_dim = max(rope_dim, 1)
    q_width = latent_padded + rope_padded
    v_width = tilelang.math.cdiv(latent_dim, VALUE_PANEL) * VALUE_PANEL
    kv_width = max(q_width, v_width)
    if has_packed and not pipelined:
        kv_width = tilelang.math.cdiv(kv_width, VALUE_PANEL) * VALUE_PANEL
    global_tiles = tilelang.math.cdiv(topk, key_tile)
    key_tiles = global_tiles + tilelang.math.cdiv(window, key_tile)
    metadata_width = key_tiles * key_tile
    limit_tokens = tokens if trim_mode else 1
    state_tokens = tokens if splits > 1 else 1
    state_heads = heads if splits > 1 else 1
    state_width = latent_dim + 2 if splits > 1 else 1
    rows = head_tile // 2
    bc = key_tile
    neg = MASKED_SCORE
    vtype = "bfloat16x128" if dtype == "bfloat16" else "float16x128"

    # Interleave even/odd probabilities into compact NZ for the Cube PV input.
    @T.macro
    def softmax_c16(scores, mask, prob, low, maximum, mass, alpha):
        with T.SimdVF():
            full = S.pset(32, "PAT_ALL")
            one = S.pset(32, "PAT_VL1")
            half_mask = S.pset(16, "PAT_VL128")
            zero = S.vdup(T.float32(0), "float32", full)
            negative = S.vdup(T.float32(neg), "float32", full)
            valid_a = S.vcmps(S.vld(mask[0], "NORM"), T.int32(0), full, op="gt")
            valid_b = S.vcmps(S.vld(mask[64], "NORM"), T.int32(0), full, op="gt")
            me, mo = S.vld2(mask[0], "DINTLV_B32")
            valid_e = S.vcmps(me, T.int32(0), full, op="gt")
            valid_o = S.vcmps(mo, T.int32(0), full, op="gt")
            dst = S.make_ubuf_ptr(T.access_ptr(prob[0, 0], "w", rows + 1, bc), dtype)
            for r in range(rows):
                a = S.vsel(S.vmuls(S.vld(scores[r, 0], "NORM"), T.float32(scale), full), negative, valid_a)
                b = S.vsel(S.vmuls(S.vld(scores[r, 64], "NORM"), T.float32(scale), full), negative, valid_b)
                old = S.vld(maximum[r], "BRC_B32")
                current = S.vdupv(S.vcmax(S.vmax(a, b, full), full), full)
                mx = S.vmax(old, current, full)
                adjustment = S.vexpdif(old, mx, full)
                S.vsts(scores[r, 0], a, full, "NORM_B32")
                S.vsts(scores[r, 64], b, full, "NORM_B32")
                S.mem_bar("VST_VLD")
                even, odd = S.vld2(scores[r, 0], "DINTLV_B32")
                pe = S.vsel(S.vexpdif(even, mx, full), zero, valid_e)
                po = S.vsel(S.vexpdif(odd, mx, full), zero, valid_o)
                total = S.vadd(
                    S.vmul(S.vld(mass[r], "BRC_B32"), adjustment, full), S.vcadd(S.vadd(pe, po, full), full), full
                )
                S.vsts(maximum[r], mx, one, "ONEPT_B32")
                S.vsts(mass[r], total, one, "ONEPT_B32")
                S.vsts(alpha[r], adjustment, one, "ONEPT_B32")
                lo = T.reinterpret(S.vcvt(pe, dtype, full, part=0), "uint16x128")
                hi = T.reinterpret(S.vcvt(po, dtype, full, part=1), "uint16x128")
                packed = T.reinterpret(S.vor(lo, hi, half_mask), vtype)  # codespell:ignore vor
                dst = S.vsstb(packed, dst, T.int32(((rows + 1) << 16) | 1), half_mask, update=True)

    @T.macro
    def softmax_c8(scores, mask, prob, low, maximum, mass, alpha):
        with T.SimdVF():
            full = S.pset(32, "PAT_ALL")
            one = S.pset(32, "PAT_VL1")
            zero = S.vdup(T.float32(0), "float32", full)
            negative = S.vdup(T.float32(neg), "float32", full)
            valid = S.vcmps(S.vld(mask[0], "NORM"), T.int32(0), full, op="gt")
            dst = S.make_ubuf_ptr(T.access_ptr(prob[0, 0], "w", rows + 1, bc), compute_dtype)
            if compensated:
                half_mask = S.pset(16, "PAT_VL64")
                low_ptr = S.make_ubuf_ptr(T.access_ptr(low[0, 0], "w", rows + 1, bc), "bfloat16")
            for r in range(rows):
                logits = S.vsel(S.vmuls(S.vld(scores[r, 0], "NORM"), T.float32(scale), full), negative, valid)
                old = S.vld(maximum[r], "BRC_B32")
                mx = S.vmax(old, S.vdupv(S.vcmax(logits, full), full), full)
                adjustment = S.vexpdif(old, mx, full)
                p = S.vsel(S.vexpdif(logits, mx, full), zero, valid)
                total = S.vadd(S.vmul(S.vld(mass[r], "BRC_B32"), adjustment, full), S.vcadd(p, full), full)
                S.vsts(maximum[r], mx, one, "ONEPT_B32")
                S.vsts(mass[r], total, one, "ONEPT_B32")
                S.vsts(alpha[r], adjustment, one, "ONEPT_B32")
                if compensated:
                    rounded = S.vcvt(p, "bfloat16", full, part=0)
                    restored = S.vcvt(rounded, "float32", full, part=0)
                    residual = S.vcvt(S.vsub(p, restored, full), "bfloat16", full, part=0)
                    packed_high = T.reinterpret(S.vpack(T.reinterpret(rounded, "uint32x64"), part=0), "bfloat16x128")
                    packed_low = T.reinterpret(S.vpack(T.reinterpret(residual, "uint32x64"), part=0), "bfloat16x128")
                    dst = S.vsstb(packed_high, dst, T.int32(((rows + 1) << 16) | 1), half_mask, update=True)
                    low_ptr = S.vsstb(packed_low, low_ptr, T.int32(((rows + 1) << 16) | 1), half_mask, update=True)
                else:
                    dst = S.vsstb(p, dst, T.int32(((rows + 1) << 16) | 1), full, update=True)

    softmax = softmax_c8 if has_packed else softmax_c16

    @T.macro
    def load_dense(Latent, Rotary, pages, offsets, mask, sid, destination, scratch, dma):
        if dma:
            with T.SimdVF():
                all_half = S.pset(16, "PAT_ALL")
                zero_half = T.reinterpret(S.vdup(T.uint16(0), "uint16", all_half), vtype)
                for r in range(key_tile // 2):
                    for c in range(0, kv_width // 128 * 128, 128):
                        S.vsts(scratch[r, c], zero_half, all_half, "NORM_B16")
                    if kv_width % 128:
                        tail_half = S.pset(16, "PAT_VL64")
                        S.vsts(scratch[r, kv_width // 128 * 128], zero_half, tail_half, "NORM_B16")
            for r in T.serial(key_tile // 2):
                row = sid * (key_tile // 2) + r
                if mask[row] != 0:
                    T.copy(Latent[pages[row], offsets[row], 0, 0:latent_dim], scratch[r, 0:latent_dim])
                    if rope_dim > 0:
                        T.copy(
                            Rotary[pages[row], offsets[row], 0, 0:rope_dim],
                            scratch[r, latent_padded : latent_padded + rope_dim],
                        )
            if latent_dim % QK_PANEL:
                # Short DMA rows may overwrite padding that participates in QK/PV.
                with T.SimtVF(threads=VF_THREADS):
                    for r, c in T.Parallel(key_tile // 2, QK_PANEL):
                        if c >= latent_dim % QK_PANEL:
                            scratch[r, latent_dim // QK_PANEL * QK_PANEL + c] = 0
            if rope_dim % QK_PANEL:
                with T.SimtVF(threads=VF_THREADS):
                    for r, c in T.Parallel(key_tile // 2, QK_PANEL):
                        if c >= rope_dim % QK_PANEL:
                            scratch[r, latent_padded + rope_dim // QK_PANEL * QK_PANEL + c] = 0
            if compute_dtype == dtype or dtype == "bfloat16":
                T.copy(scratch, destination[: key_tile // 2, :])
            else:
                for panel in T.serial(kv_width // QK_PANEL):
                    with T.SimtVF(threads=VF_THREADS):
                        for r, c in T.Parallel(key_tile // 2, QK_PANEL):
                            column = panel * QK_PANEL + c
                            destination[r, column] = T.cast(scratch[r, column], compute_dtype)
        else:
            for panel in T.serial(latent_padded // QK_PANEL):
                with T.SimtVF(threads=VF_THREADS):
                    for r, c in T.Parallel(key_tile // 2, QK_PANEL):
                        row = sid * (key_tile // 2) + r
                        column = panel * QK_PANEL + c
                        value_k = T.alloc_var(compute_dtype, init=0)
                        if mask[row] != 0 and column < latent_dim:
                            value_k = T.cast(Latent[pages[row], offsets[row], 0, column], compute_dtype)
                        destination[r, column] = value_k
            for panel in T.serial(rope_padded // QK_PANEL):
                with T.SimtVF(threads=VF_THREADS):
                    for r, c in T.Parallel(key_tile // 2, QK_PANEL):
                        row = sid * (key_tile // 2) + r
                        column = panel * QK_PANEL + c
                        value_r = T.alloc_var(compute_dtype, init=0)
                        if mask[row] != 0 and column < rope_dim:
                            value_r = T.cast(Rotary[pages[row], offsets[row], 0, column], compute_dtype)
                        destination[r, latent_padded + column] = value_r

    @T.macro
    def load_packed(
        Packed, pages, offsets, mask, sid, destination, low, high_l1, low_l1, raw, scales, data_format, dma
    ):
        """Decode packed latent and rotary fields into Cube operands."""
        if dma:
            with T.SimdVF():
                full_byte = S.pset(8, "PAT_ALL")
                zero_byte = S.vdup(T.uint8(0), "uint8", full_byte)
                for r in range(key_tile // 2):
                    for c in range(0, raw_width // 256 * 256, 256):
                        S.vsts(raw[r, c], zero_byte, full_byte, "NORM_B8")
                    if raw_width >= 256 and raw_width % 256:
                        S.vsts(raw[r, raw_width - 256], zero_byte, full_byte, "NORM_B8")
                    if raw_width < 256:
                        byte_tail = S.pset(8, "PAT_VL" + str(raw_width))
                        S.vsts(raw[r, 0], zero_byte, byte_tail, "NORM_B8")
            for r in T.serial(key_tile // 2):
                row = sid * (key_tile // 2) + r
                if mask[row] != 0:
                    T.copy(Packed[pages[row], offsets[row], 0, 0:packed_bytes], raw[r, 0:packed_bytes])
            with T.SimtVF(threads=VF_THREADS):
                for r, g in T.Parallel(key_tile // 2, scale_groups):
                    offset = latent_dim + 2 * rope_dim + g * 4
                    bits = (
                        T.cast(raw[r, offset], "uint32")
                        | (T.cast(raw[r, offset + 1], "uint32") << 8)
                        | (T.cast(raw[r, offset + 2], "uint32") << 16)
                        | (T.cast(raw[r, offset + 3], "uint32") << 24)
                    )
                    scales[r, g] = T.reinterpret(bits, "float32")
        if dma and latent_dim % QK_PANEL == 0 and quant_block_size % QK_PANEL == 0:
            for panel in T.serial(latent_dim // QK_PANEL):
                with T.SimdVF():
                    full = S.pset(32, "PAT_ALL")
                    destination_ptr = S.make_ubuf_ptr(
                        T.access_ptr(
                            destination[0, 0 if compensated else panel * QK_PANEL], "w", key_tile // 2 + 1, QK_PANEL
                        ),
                        compute_dtype,
                    )
                    if compensated:
                        half_mask = S.pset(16, "PAT_VL64")
                        low_ptr = S.make_ubuf_ptr(
                            T.access_ptr(
                                low[0, 0 if compensated else panel * QK_PANEL], "w", key_tile // 2 + 1, QK_PANEL
                            ),
                            "bfloat16",
                        )
                    for r in range(key_tile // 2):
                        payload = S.vld(raw[r, panel * QK_PANEL], "UNPK4_B8")
                        if data_format == "fp8":
                            decoded = S.vcvt(T.reinterpret(payload, "float8_e4m3fnx256"), "float32")
                        else:
                            integer = S.vcvt(T.reinterpret(payload, "int8x256"), "int32")
                            decoded = S.vcvt(integer, "float32")
                        factor = S.vld(scales[r, panel * QK_PANEL // quant_block_size], "BRC_B32")
                        scaled = S.vmul(decoded, factor, full)
                        if compensated:
                            rounded = S.vcvt(scaled, "bfloat16", full, part=0)
                            restored = S.vcvt(rounded, "float32", full, part=0)
                            residual = S.vcvt(S.vsub(scaled, restored, full), "bfloat16", full, part=0)
                            packed_high = T.reinterpret(
                                S.vpack(T.reinterpret(rounded, "uint32x64"), part=0), "bfloat16x128"
                            )
                            packed_low = T.reinterpret(
                                S.vpack(T.reinterpret(residual, "uint32x64"), part=0), "bfloat16x128"
                            )
                            destination_ptr = S.vsstb(
                                packed_high,
                                destination_ptr,
                                T.int32(((key_tile // 2 + 1) << 16) | 1),
                                half_mask,
                                update=True,
                            )
                            low_ptr = S.vsstb(
                                packed_low, low_ptr, T.int32(((key_tile // 2 + 1) << 16) | 1), half_mask, update=True
                            )
                        else:
                            destination_ptr = S.vsstb(
                                scaled, destination_ptr, T.int32(((key_tile // 2 + 1) << 16) | 1), full, update=True
                            )
                if compensated:
                    T.dual_copy(destination[: key_tile // 2, :], high_l1[:, panel * QK_PANEL : (panel + 1) * QK_PANEL])
                    T.dual_copy(low[: key_tile // 2, :], low_l1[:, panel * QK_PANEL : (panel + 1) * QK_PANEL])
        else:
            for panel in T.serial(latent_padded // QK_PANEL):
                with T.SimtVF(threads=VF_THREADS):
                    for r, c in T.Parallel(key_tile // 2, QK_PANEL):
                        row = sid * (key_tile // 2) + r
                        column = panel * QK_PANEL + c
                        value_k = T.alloc_var("float32", init=0)
                        byte = T.alloc_var("uint8", init=0)
                        scale_k = T.alloc_var("float32", init=0)
                        if mask[row] != 0 and column < latent_dim:
                            if dma:
                                byte = raw[r, column]
                                scale_k = scales[r, column // quant_block_size]
                            else:
                                byte = Packed[pages[row], offsets[row], 0, column]
                                offset = latent_dim + 2 * rope_dim + (column // quant_block_size) * 4
                                bits = (
                                    T.cast(Packed[pages[row], offsets[row], 0, offset], "uint32")
                                    | (T.cast(Packed[pages[row], offsets[row], 0, offset + 1], "uint32") << 8)
                                    | (T.cast(Packed[pages[row], offsets[row], 0, offset + 2], "uint32") << 16)
                                    | (T.cast(Packed[pages[row], offsets[row], 0, offset + 3], "uint32") << 24)
                                )
                                scale_k = T.reinterpret(bits, "float32")
                            if data_format == "fp8":
                                # Avoid FP8 phi nodes rejected by the CANN 9.3 SIMT compiler.
                                exponent = (T.cast(byte, "uint32") >> 3) & 15
                                mantissa = T.cast(byte, "uint32") & 7
                                sign = (T.cast(byte, "uint32") & 128) << 24
                                normal = T.reinterpret(
                                    sign | ((exponent + FP8_TO_FP32_EXP_BIAS) << 23) | (mantissa << 20), "float32"
                                )
                                subnormal = T.cast(mantissa, "float32") * T.if_then_else(
                                    sign != 0, -FP8_MIN_SUBNORMAL, FP8_MIN_SUBNORMAL
                                )
                                decoded = T.if_then_else(
                                    (T.cast(byte, "uint32") & 127) == 127,
                                    T.reinterpret(T.uint32(FP32_QUIET_NAN_BITS), "float32"),
                                    T.if_then_else(exponent == 0, subnormal, normal),
                                )
                                value_k = decoded * scale_k
                            else:
                                value_k = T.cast(T.reinterpret(byte, "int8"), "float32") * scale_k
                        destination[r, column] = T.cast(value_k, compute_dtype)
                        if compensated:
                            low[r, column] = T.cast(value_k - T.cast(destination[r, column], "float32"), "bfloat16")
        if pipelined and dma and latent_dim % QK_PANEL == 0 and rope_dim % QK_PANEL == 0:
            for panel in T.serial(rope_padded // QK_PANEL):
                with T.SimdVF():
                    full = S.pset(32, "PAT_ALL")
                    src = S.make_ubuf_ptr(
                        T.access_ptr(raw[0, latent_dim + panel * QK_PANEL * 2], "r", key_tile // 2, QK_PANEL * 2),
                        "bfloat16",
                    )
                    dst = S.make_ubuf_ptr(
                        T.access_ptr(
                            destination[0, 0 if compensated else latent_padded + panel * QK_PANEL],
                            "w",
                            key_tile // 2 + 1,
                            QK_PANEL,
                        ),
                        compute_dtype,
                    )
                    if compensated:
                        half_mask = S.pset(16, "PAT_VL64")
                        low_ptr = S.make_ubuf_ptr(
                            T.access_ptr(
                                low[0, 0 if compensated else latent_padded + panel * QK_PANEL],
                                "w",
                                key_tile // 2 + 1,
                                QK_PANEL,
                            ),
                            "bfloat16",
                        )
                        zero = T.reinterpret(S.vdup(T.uint16(0), "uint16", half_mask), "bfloat16x128")
                    for r in range(key_tile // 2):
                        packed_rope, src = S.vld(src, "UNPK_B16", post_inc=raw_width // 2)
                        if compensated:
                            packed = T.reinterpret(
                                S.vpack(T.reinterpret(packed_rope, "uint32x64"), part=0), "bfloat16x128"
                            )
                            dst = S.vsstb(packed, dst, T.int32(((key_tile // 2 + 1) << 16) | 1), half_mask, update=True)
                            low_ptr = S.vsstb(
                                zero, low_ptr, T.int32(((key_tile // 2 + 1) << 16) | 1), half_mask, update=True
                            )
                        else:
                            decoded_rope = S.vcvt(packed_rope, "float32")
                            dst = S.vsstb(
                                decoded_rope, dst, T.int32(((key_tile // 2 + 1) << 16) | 1), full, update=True
                            )
                if compensated:
                    T.dual_copy(
                        destination[: key_tile // 2, :],
                        high_l1[:, latent_padded + panel * QK_PANEL : latent_padded + (panel + 1) * QK_PANEL],
                    )
                    T.dual_copy(
                        low[: key_tile // 2, :],
                        low_l1[:, latent_padded + panel * QK_PANEL : latent_padded + (panel + 1) * QK_PANEL],
                    )
        else:
            for panel in T.serial(rope_padded // QK_PANEL):
                with T.SimtVF(threads=VF_THREADS):
                    for r, c in T.Parallel(key_tile // 2, QK_PANEL):
                        row = sid * (key_tile // 2) + r
                        column = panel * QK_PANEL + c
                        value_r = T.alloc_var("float32", init=0)
                        lo = T.alloc_var("uint16", init=0)
                        hi = T.alloc_var("uint16", init=0)
                        if mask[row] != 0 and column < rope_dim:
                            offset = latent_dim + column * 2
                            if dma:
                                lo = T.cast(raw[r, offset], "uint16")
                                hi = T.cast(raw[r, offset + 1], "uint16")
                            else:
                                lo = T.cast(Packed[pages[row], offsets[row], 0, offset], "uint16")
                                hi = T.cast(Packed[pages[row], offsets[row], 0, offset + 1], "uint16")
                            value_r = T.cast(T.reinterpret(lo | (hi << 8), "bfloat16"), "float32")
                        destination[r, latent_padded + column] = T.cast(value_r, compute_dtype)
                        if compensated:
                            low[r, latent_padded + column] = T.cast(
                                value_r - T.cast(destination[r, latent_padded + column], "float32"), "bfloat16"
                            )

    @T.macro
    def attention_body(
        Q,
        QR,
        Global,
        GlobalR,
        Local,
        LocalR,
        Indices,
        GT,
        LT,
        Starts,
        Lengths,
        Positions,
        Limits,
        State,
        Out,
        PreparedPages,
        PreparedOffsets,
        PreparedMask,
    ):
        """Reuse bounded on-chip buffers across head/split tasks and query waves."""
        tasks = tokens * groups * splits
        workers = T.min(tasks, MAX_ACTIVE_BLOCKS)
        with T.MixedKernel(workers, sids=2) as (worker, sid):
            if has_packed:
                T.set_hf32_mode(None)
            for wave in T.serial(T.ceildiv(tasks - worker, workers)):
                task = wave * workers + worker
                token = task // (groups * splits)
                head = task // splits % groups * head_tile
                part = task % splits
                if trim_mode == ALL_ROWS or (
                    (Limits[token] != global_tiles) if trim_mode == PARTIAL_ROWS else (Limits[token] == global_tiles)
                ):
                    if not prepared_metadata:
                        lower = T.alloc_var("int32", init=0)
                        upper = T.alloc_var("int32", init=requests)
                        while lower + 1 < upper:
                            middle = (lower + upper) // 2
                            if Starts[middle] <= token:
                                lower = middle
                            else:
                                upper = middle
                        position = (
                            Positions[token] if explicit_positions else Lengths[lower] - Starts[lower + 1] + token
                        )
                        pos = T.if_then_else(token < Starts[lower + 1] and Lengths[lower] > 0, position, -1)
                    q_l1 = T.alloc_l1((head_tile, q_width), compute_dtype)
                    kv_l1 = T.alloc_l1((key_tile, kv_width), compute_dtype)
                    p_l1 = T.alloc_l1((head_tile, key_tile), compute_dtype)
                    q_l0 = T.alloc_l0a((head_tile, qk_panel), compute_dtype)
                    k_l0 = T.alloc_l0b((key_tile, qk_panel), compute_dtype)
                    p_l0 = T.alloc_l0a((head_tile, key_tile), compute_dtype)
                    v_l0 = T.alloc_l0b((key_tile, VALUE_PANEL), compute_dtype)
                    if compensated:
                        p_low_l0 = T.alloc_l0a((head_tile, key_tile), compute_dtype)
                        v_low_l0 = T.alloc_l0b((key_tile, VALUE_PANEL), compute_dtype)
                    score_l0 = T.alloc_l0c((head_tile, key_tile), "float32")
                    value_l0 = T.alloc_l0c((head_tile, VALUE_PANEL), "float32")
                    q_ub = T.alloc_shared((rows + 1, QK_PANEL if pipelined else q_width), compute_dtype)
                    q_nd = T.alloc_shared(
                        (rows, OUTPUT_PANEL if compensated else latent_dim if pipelined else 1), dtype
                    )
                    kv_ub = T.alloc_shared((key_tile // 2 + 1, QK_PANEL if compensated else kv_width), compute_dtype)
                    kv_nd = T.alloc_shared((key_tile // 2, kv_width), dtype)
                    raw = T.alloc_shared((key_tile // 2, raw_width), "uint8")
                    scales = T.alloc_shared((key_tile // 2, scale_width), "float32")
                    prob = T.alloc_shared((rows + 1, key_tile), compute_dtype)
                    T.annotate_layout(
                        {
                            q_ub: make_ascend_compact_nz_layout(q_ub),
                            kv_ub: make_ascend_compact_nz_layout(kv_ub),
                            prob: make_ascend_compact_nz_layout(prob),
                        }
                    )
                    kv_low = T.alloc_shared((key_tile // 2 + 1, QK_PANEL) if compensated else (1, 1), "bfloat16")
                    prob_low = T.alloc_shared((rows + 1, key_tile) if compensated else (1, 1), "bfloat16")
                    kv_low_l1 = T.alloc_l1((key_tile, kv_width) if compensated else (1, 1), "bfloat16")
                    p_low_l1 = T.alloc_l1((head_tile, key_tile) if compensated else (1, 1), "bfloat16")
                    if compensated:
                        T.annotate_layout(
                            {
                                kv_low: make_ascend_compact_nz_layout(kv_low),
                                prob_low: make_ascend_compact_nz_layout(prob_low),
                            }
                        )
                    scores = T.alloc_shared((rows, key_tile), "float32")
                    mask = T.alloc_shared((key_tile,), "int32")
                    pages = T.alloc_shared((key_tile,), "int64")
                    offsets = T.alloc_shared((key_tile,), "int32")
                    maximum = T.alloc_shared((64,), "float32")
                    mass = T.alloc_shared((64,), "float32")
                    alpha = T.alloc_shared((64,), "float32")
                    numerator = T.alloc_shared((rows, v_width), "float32")
                    partial = T.alloc_shared((rows, VALUE_PANEL), "float32")
                    if pipelined:
                        T.annotate_buffer_versions(
                            {
                                maximum: 1,
                                mass: 1,
                                numerator: 1,
                                q_l1: 1,
                                q_ub: 1,
                                q_nd: 1,
                                kv_ub: 2 if compensated else (1, "auto"),
                                raw: 2 if compensated else (1, "auto"),
                                scales: 1 if compensated else (1, "auto"),
                                kv_l1: 2,
                                p_l1: 2,
                                p_l0: 1 if compensated else 2,
                                score_l0: 2,
                                scores: 1 if compensated else 2,
                                prob: 1 if compensated else 2,
                                alpha: 1 if compensated else 2,
                                q_l0: 2,
                                k_l0: 1 if compensated else 2,
                                v_l0: 1,
                                value_l0: 1 if compensated else 2,
                                partial: 2,
                                mask: 2,
                                pages: 2,
                                offsets: 2,
                            }
                        )
                    if compensated:
                        T.annotate_buffer_versions(
                            {kv_low: 2, prob_low: 1, kv_low_l1: 2, p_low_l1: 2, p_low_l0: 1, v_low_l0: 1}
                        )
                    with T.SimdVF():
                        full = S.pset(32, "PAT_ALL")
                        zero = S.vdup(T.float32(0), "float32", full)
                        negative = S.vdup(T.float32(neg), "float32", full)
                        S.vsts(maximum[0], negative, full, "NORM_B32")
                        S.vsts(mass[0], zero, full, "NORM_B32")
                        for r in range(rows):
                            for c in range(0, v_width, 64):
                                S.vsts(numerator[r, c], zero, full, "NORM_B32")
                    if pipelined:
                        for panel in T.serial(q_width // QK_PANEL):
                            if panel * QK_PANEL < latent_dim:
                                T.copy(
                                    Q[
                                        token,
                                        head + sid * rows : head + (sid + 1) * rows,
                                        panel * QK_PANEL : (panel + 1) * QK_PANEL,
                                    ],
                                    q_nd[:, :QK_PANEL],
                                )
                            else:
                                T.copy(
                                    QR[
                                        token,
                                        head + sid * rows : head + (sid + 1) * rows,
                                        panel * QK_PANEL - latent_padded : (panel + 1) * QK_PANEL - latent_padded,
                                    ],
                                    q_nd[:, :QK_PANEL],
                                )
                            with T.SimdVF():
                                full = S.pset(32, "PAT_ALL")
                                dst = S.make_ubuf_ptr(T.access_ptr(q_ub[0, 0], "w", rows + 1, QK_PANEL), compute_dtype)
                                if compensated:
                                    half_mask = S.pset(16, "PAT_VL64")
                                for r in range(rows):
                                    packed_query = S.vld(q_nd[r, 0], "UNPK_B16")
                                    if compensated:
                                        packed = T.reinterpret(
                                            S.vpack(T.reinterpret(packed_query, "uint32x64"), part=0), "bfloat16x128"
                                        )
                                        dst = S.vsstb(
                                            packed, dst, T.int32(((rows + 1) << 16) | 1), half_mask, update=True
                                        )
                                    else:
                                        decoded = S.vcvt(packed_query, "float32")
                                        dst = S.vsstb(decoded, dst, T.int32(((rows + 1) << 16) | 1), full, update=True)
                            T.dual_copy(q_ub[:rows, :], q_l1[:, panel * QK_PANEL : (panel + 1) * QK_PANEL])
                    else:
                        for panel in T.serial(q_width // QK_PANEL):
                            with T.SimtVF(threads=VF_THREADS):
                                for r, c in T.Parallel(rows, QK_PANEL):
                                    h = head + sid * rows + r
                                    channel = panel * QK_PANEL + c
                                    value_q = T.alloc_var(compute_dtype, init=0)
                                    if h < heads:
                                        if channel < latent_dim:
                                            value_q = T.cast(Q[token, h, channel], compute_dtype)
                                        elif channel >= latent_padded and channel < latent_padded + rope_dim:
                                            value_q = T.cast(QR[token, h, channel - latent_padded], compute_dtype)
                                    q_ub[r, channel] = value_q
                        T.dual_copy(q_ub[:rows, :], q_l1)
                    active_global_tiles = Limits[token] if trim_mode == PARTIAL_ROWS else global_tiles
                    for ordinal in T.Pipelined(
                        T.ceildiv(active_global_tiles + key_tiles - global_tiles - part, splits),
                        num_stages=2 if pipelined else 1,
                        annotations={"enable_offset": pipelined},
                    ):
                        tile = ordinal * splits + part
                        if tile < active_global_tiles:
                            if prepared_metadata:
                                T.copy(PreparedPages[token, tile * key_tile : (tile + 1) * key_tile], pages)
                                T.copy(PreparedOffsets[token, tile * key_tile : (tile + 1) * key_tile], offsets)
                                T.copy(PreparedMask[token, tile * key_tile : (tile + 1) * key_tile], mask)
                            else:
                                with T.SimtVF(threads=VF_THREADS):
                                    for row in T.Parallel(key_tile):
                                        entry = tile * key_tile + row
                                        logical = T.alloc_var("int64", init=-1)
                                        physical = T.alloc_var("int64", init=-1)
                                        if entry < topk:
                                            if topk > 0:
                                                logical = Indices[token, entry]
                                            if physical_history:
                                                if pos >= 0:
                                                    physical = logical
                                            elif logical >= 0 and logical <= pos and logical // page_size < gw:
                                                physical = GT[lower, logical // page_size]
                                        pages[row] = physical
                                        offsets[row] = T.cast(T.max(logical, 0) % global_page_size, "int32")
                                        mask[row] = T.cast(physical >= 0 and physical < gp, "int32")
                            if formats[0] == "c16":
                                load_dense(Global, GlobalR, pages, offsets, mask, sid, kv_ub, kv_nd, use_dma[0])
                            else:
                                load_packed(
                                    Global,
                                    pages,
                                    offsets,
                                    mask,
                                    sid,
                                    kv_ub,
                                    kv_low,
                                    kv_l1,
                                    kv_low_l1,
                                    raw,
                                    scales,
                                    formats[0],
                                    use_dma[0],
                                )
                        else:
                            if prepared_metadata:
                                metadata_key = (global_tiles + tile - active_global_tiles) * key_tile
                                T.copy(PreparedPages[token, metadata_key : metadata_key + key_tile], pages)
                                T.copy(PreparedOffsets[token, metadata_key : metadata_key + key_tile], offsets)
                                T.copy(PreparedMask[token, metadata_key : metadata_key + key_tile], mask)
                            else:
                                with T.SimtVF(threads=VF_THREADS):
                                    for row in T.Parallel(key_tile):
                                        entry = (tile - active_global_tiles) * key_tile + row
                                        logical = pos - window + 1 + entry
                                        physical = T.alloc_var("int64", init=-1)
                                        if (
                                            entry < window
                                            and logical >= 0
                                            and logical <= pos
                                            and logical // page_size < lw
                                        ):
                                            physical = LT[lower, logical // page_size]
                                        pages[row] = physical
                                        offsets[row] = T.cast(T.max(logical, 0) % page_size, "int32")
                                        mask[row] = T.cast(physical >= 0 and physical < lp, "int32")
                            if formats[1] == "c16":
                                load_dense(Local, LocalR, pages, offsets, mask, sid, kv_ub, kv_nd, use_dma[1])
                            else:
                                load_packed(
                                    Local,
                                    pages,
                                    offsets,
                                    mask,
                                    sid,
                                    kv_ub,
                                    kv_low,
                                    kv_l1,
                                    kv_low_l1,
                                    raw,
                                    scales,
                                    formats[1],
                                    use_dma[1],
                                )
                        if kv_width > q_width:
                            with T.SimtVF(threads=VF_THREADS):
                                for r, c in T.Parallel(key_tile // 2, QK_PANEL):
                                    kv_ub[r, q_width + c] = 0
                        if not compensated:
                            T.dual_copy(kv_ub[: key_tile // 2, :], kv_l1)
                        for panel in T.serial(q_width // qk_panel):
                            T.copy(q_l1[:, panel * qk_panel : (panel + 1) * qk_panel], q_l0)
                            T.copy(kv_l1[:, panel * qk_panel : (panel + 1) * qk_panel], k_l0)
                            T.gemm(q_l0, k_l0, score_l0, transpose_B=True, clear_accum=panel == 0)
                            if compensated:
                                T.copy(kv_low_l1[:, panel * qk_panel : (panel + 1) * qk_panel], k_l0)
                                T.gemm(q_l0, k_l0, score_l0, transpose_B=True, clear_accum=False)
                        T.dual_copy(score_l0, scores)
                        softmax(scores, mask, prob, prob_low, maximum, mass, alpha)
                        T.dual_copy(prob[:rows, :], p_l1)
                        if compensated:
                            T.dual_copy(prob_low[:rows, :], p_low_l1)
                            T.copy(p_low_l1, p_low_l0)
                        T.copy(p_l1, p_l0)
                        for panel in T.serial(v_width // VALUE_PANEL):
                            if compensated:
                                T.copy(kv_low_l1[:, panel * VALUE_PANEL : (panel + 1) * VALUE_PANEL], v_low_l0)
                            T.copy(kv_l1[:, panel * VALUE_PANEL : (panel + 1) * VALUE_PANEL], v_l0)
                            T.gemm(p_l0, v_l0, value_l0, clear_accum=True)
                            if compensated:
                                T.gemm(p_l0, v_low_l0, value_l0, clear_accum=False)
                                T.gemm(p_low_l0, v_l0, value_l0, clear_accum=False)
                                T.gemm(p_low_l0, v_low_l0, value_l0, clear_accum=False)
                            T.dual_copy(value_l0, partial)
                            with T.SimdVF():
                                full = S.pset(32, "PAT_ALL")
                                for r in range(rows):
                                    adjust = S.vld(alpha[r], "BRC_B32")
                                    for c in range(0, VALUE_PANEL, 64):
                                        offset = panel * VALUE_PANEL + c
                                        old = S.vld(numerator[r, offset], "NORM")
                                        current_value = S.vld(partial[r, c], "NORM")
                                        S.vsts(
                                            numerator[r, offset],
                                            S.vadd(S.vmul(old, adjust, full), current_value, full),
                                            full,
                                            "NORM_B32",
                                        )
                    if compensated:
                        for panel in T.serial(latent_dim // OUTPUT_PANEL):
                            with T.SimdVF():
                                full = S.pset(32, "PAT_ALL")
                                one = S.vdup(T.float32(1), "float32", full)
                                for r in range(rows):
                                    denom = S.vld(mass[r], "BRC_B32")
                                    denom = S.vsel(denom, one, S.vcmps(denom, T.float32(0), full, op="gt"))
                                    for c in range(0, OUTPUT_PANEL, 64):
                                        value = S.vdiv(
                                            S.vld(numerator[r, panel * OUTPUT_PANEL + c], "NORM"), denom, full
                                        )
                                        converted = S.vcvt(value, dtype, full, sat=False)
                                        S.vsts(q_nd[r, c], converted, full, "PK_B32")
                            T.copy(
                                q_nd,
                                Out[
                                    token,
                                    head + sid * rows : head + (sid + 1) * rows,
                                    panel * OUTPUT_PANEL : (panel + 1) * OUTPUT_PANEL,
                                ],
                            )
                    elif pipelined:
                        with T.SimdVF():
                            full = S.pset(32, "PAT_ALL")
                            one = S.vdup(T.float32(1), "float32", full)
                            for r in range(rows):
                                denom = S.vld(mass[r], "BRC_B32")
                                denom = S.vsel(denom, one, S.vcmps(denom, T.float32(0), full, op="gt"))
                                for c in range(0, latent_dim, 64):
                                    value = S.vdiv(S.vld(numerator[r, c], "NORM"), denom, full)
                                    converted = S.vcvt(value, dtype, full, sat=False)
                                    S.vsts(q_nd[r, c], converted, full, "PK_B32")
                        T.copy(q_nd, Out[token, head + sid * rows : head + (sid + 1) * rows, :])
                    else:
                        for block in T.serial(T.ceildiv(latent_dim, QK_PANEL)):
                            with T.SimtVF(threads=VF_THREADS):
                                for r, c in T.Parallel(rows, QK_PANEL):
                                    h = head + sid * rows + r
                                    channel = block * QK_PANEL + c
                                    if h < heads and channel < latent_dim:
                                        if splits == 1:
                                            Out[token, h, channel] = numerator[r, channel] / T.if_then_else(
                                                mass[r] > 0, mass[r], 1
                                            )
                                        else:
                                            State[token, part, h, channel] = numerator[r, channel]
                    if splits > 1:
                        with T.SimtVF(threads=16):
                            for r in T.Parallel(rows):
                                h = head + sid * rows + r
                                if h < heads:
                                    State[token, part, h, latent_dim] = maximum[r]
                                    State[token, part, h, latent_dim + 1] = mass[r]

    if prepared_metadata:

        @T.prim_func
        def main(
            Q: T.StridedTensor((tokens, heads, latent_dim), strides[0], dtype),
            QR: T.StridedTensor((tokens, heads, rope_buffer_dim), strides[1], dtype),
            Global: T.StridedTensor((gp, global_page_size, 1, global_channels), strides[2], global_dtype),
            GlobalR: T.StridedTensor((gp, global_page_size, 1, rope_buffer_dim), strides[3], dtype),
            Local: T.StridedTensor((lp, page_size, 1, local_channels), strides[4], local_dtype),
            LocalR: T.StridedTensor((lp, page_size, 1, rope_buffer_dim), strides[5], dtype),
            Indices: T.StridedTensor((tokens, width), strides[6], index_dtypes[0]),
            GT: T.StridedTensor((requests, gw), strides[7], index_dtypes[1]),
            LT: T.StridedTensor((requests, lw), strides[8], index_dtypes[2]),
            Starts: T.StridedTensor((requests + 1,), strides[9], index_dtypes[3]),
            Lengths: T.StridedTensor((requests,), strides[10], index_dtypes[4]),
            Positions: T.StridedTensor((tokens if explicit_positions else 1,), strides[11], position_dtype),
            Limits: T.Tensor((limit_tokens,), "int32"),
            State: T.Tensor((state_tokens, splits, state_heads, state_width), "float32"),
            Out: T.Tensor((tokens, heads, latent_dim), dtype),
            PreparedPages: T.Tensor((tokens, metadata_width), "int64"),
            PreparedOffsets: T.Tensor((tokens, metadata_width), "int32"),
            PreparedMask: T.Tensor((tokens, metadata_width), "int32"),
        ):
            attention_body(
                Q,
                QR,
                Global,
                GlobalR,
                Local,
                LocalR,
                Indices,
                GT,
                LT,
                Starts,
                Lengths,
                Positions,
                Limits,
                State,
                Out,
                PreparedPages,
                PreparedOffsets,
                PreparedMask,
            )
    else:

        @T.prim_func
        def main(
            Q: T.StridedTensor((tokens, heads, latent_dim), strides[0], dtype),
            QR: T.StridedTensor((tokens, heads, rope_buffer_dim), strides[1], dtype),
            Global: T.StridedTensor((gp, global_page_size, 1, global_channels), strides[2], global_dtype),
            GlobalR: T.StridedTensor((gp, global_page_size, 1, rope_buffer_dim), strides[3], dtype),
            Local: T.StridedTensor((lp, page_size, 1, local_channels), strides[4], local_dtype),
            LocalR: T.StridedTensor((lp, page_size, 1, rope_buffer_dim), strides[5], dtype),
            Indices: T.StridedTensor((tokens, width), strides[6], index_dtypes[0]),
            GT: T.StridedTensor((requests, gw), strides[7], index_dtypes[1]),
            LT: T.StridedTensor((requests, lw), strides[8], index_dtypes[2]),
            Starts: T.StridedTensor((requests + 1,), strides[9], index_dtypes[3]),
            Lengths: T.StridedTensor((requests,), strides[10], index_dtypes[4]),
            Positions: T.StridedTensor((tokens if explicit_positions else 1,), strides[11], position_dtype),
            Limits: T.Tensor((limit_tokens,), "int32"),
            State: T.Tensor((state_tokens, splits, state_heads, state_width), "float32"),
            Out: T.Tensor((tokens, heads, latent_dim), dtype),
        ):
            # The original entry needs no metadata buffers; these aliases are unused.
            attention_body(
                Q,
                QR,
                Global,
                GlobalR,
                Local,
                LocalR,
                Indices,
                GT,
                LT,
                Starts,
                Lengths,
                Positions,
                Limits,
                State,
                Out,
                Indices,
                Indices,
                Indices,
            )

    return main


@tilelang.jit(out_idx=None, target="ascend", pass_configs={tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: False})
def merge_parts(heads, latent_dim, splits, dtype):
    tokens = T.dynamic("tokens")
    part_width = tilelang.math.next_power_of_2(splits)

    @T.prim_func
    def main(
        State: T.Tensor((tokens, splits, heads, latent_dim + 2), "float32"),
        Out: T.Tensor((tokens, heads, latent_dim), dtype),
    ):
        with T.Kernel(tokens * heads) as task:
            token = task // heads
            head = task % heads
            weights = T.alloc_shared((part_width,), "float32")
            denominator = T.alloc_shared((1,), "float32")
            with T.SimtVF(threads=32):
                maxima = T.alloc_fragment((part_width,), "float32")
                weighted_mass = T.alloc_fragment((part_width,), "float32")
                maximum = T.alloc_fragment((1,), "float32")
                total = T.alloc_fragment((1,), "float32")
                for p in T.Parallel(part_width):
                    maxima[p] = T.if_then_else(p < splits, State[token, p, head, latent_dim], MASKED_SCORE)
                T.reduce_max(maxima, maximum, dim=0)
                for p in T.Parallel(part_width):
                    weight = T.alloc_var("float32", init=0)
                    amount = T.alloc_var("float32", init=0)
                    if p < splits:
                        amount = State[token, p, head, latent_dim + 1]
                        if amount > 0:
                            weight = T.exp(maxima[p] - maximum[0])
                    weights[p] = weight
                    weighted_mass[p] = weight * amount
                T.reduce_sum(weighted_mass, total, dim=0)
                T.copy(total, denominator)
            with T.SimtVF(threads=VF_THREADS):
                for channel in T.Parallel(latent_dim):
                    value = T.alloc_var("float32", init=0)
                    for p in T.serial(splits):
                        value += weights[p] * State[token, p, head, channel]
                    Out[token, head, channel] = value / T.if_then_else(denominator[0] > 0, denominator[0], 1)

    return main


@tilelang.jit(out_idx=None, target="ascend", pass_configs={tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: False})
def index_limits(topk, index_dtype):
    tokens = T.dynamic("tokens")
    row_stride = T.dynamic("row_stride", "int64")
    col_stride = T.dynamic("col_stride", "int64")
    width = tilelang.math.next_power_of_2(topk)

    @T.prim_func
    def main(
        Indices: T.StridedTensor((tokens, topk), (row_stride, col_stride), index_dtype),
        Limits: T.Tensor((tokens,), "int32"),
    ):
        with T.Kernel(T.min(tokens, INDEX_LIMIT_BLOCKS)) as worker:
            for wave in T.serial(T.ceildiv(tokens - worker, INDEX_LIMIT_BLOCKS)):
                token = wave * INDEX_LIMIT_BLOCKS + worker
                if Indices[token, topk - 1] >= 0:
                    Limits[token] = T.ceildiv(topk, QUANT_KEY_TILE)
                else:
                    with T.SimtVF(threads=64):
                        entries = T.alloc_fragment((width,), "int32")
                        last = T.alloc_fragment((1,), "int32")
                        for i in T.Parallel(width):
                            entries[i] = 0
                            if i < topk:
                                if Indices[token, i] >= 0:
                                    entries[i] = i + 1
                        T.reduce_max(entries, last, dim=0)
                        Limits[token] = T.ceildiv(last[0], QUANT_KEY_TILE)

    return main


@tilelang.jit(out_idx=None, target="ascend")
def prepare_metadata(topk, window, page_size, index_dtypes, gp, lp, explicit_positions=False, position_dtype="int64"):
    n, req, gw, lw = [T.dynamic(v) for v in ["n", "req", "gw", "lw"]]
    strides = [(T.dynamic(f"r{i}", "int64"), T.dynamic(f"c{i}", "int64")) for i in range(3)]
    ss, ls, ps = [T.dynamic(name, "int64") for name in ("ss", "ls", "ps")]
    global_length = tilelang.math.cdiv(topk, QUANT_KEY_TILE) * QUANT_KEY_TILE
    length = global_length + tilelang.math.cdiv(window, QUANT_KEY_TILE) * QUANT_KEY_TILE

    @T.prim_func
    def main(
        Indices: T.StridedTensor((n, topk), strides[0], index_dtypes[0]),
        GT: T.StridedTensor((req, gw), strides[1], index_dtypes[1]),
        LT: T.StridedTensor((req, lw), strides[2], index_dtypes[2]),
        Starts: T.StridedTensor((req + 1,), (ss,), index_dtypes[3]),
        Lengths: T.StridedTensor((req,), (ls,), index_dtypes[4]),
        Positions: T.StridedTensor((n if explicit_positions else 1,), (ps,), position_dtype),
        Pages: T.Tensor((n, length), "int64"),
        Offsets: T.Tensor((n, length), "int32"),
        Mask: T.Tensor((n, length), "int32"),
    ):
        with T.Kernel(T.min(n, INDEX_LIMIT_BLOCKS)) as worker:
            for t in T.serial(worker, n, INDEX_LIMIT_BLOCKS):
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
                with T.SimtVF(threads=VF_THREADS):
                    for k in T.Parallel(length):
                        logical = T.alloc_var("int64", init=-1)
                        physical = T.alloc_var("int64", init=-1)
                        valid = T.alloc_var("bool", init=False)
                        if k < global_length:
                            if k < topk:
                                logical = Indices[t, k]
                            if logical >= 0 and logical <= pos and logical // page_size < gw:
                                physical = GT[lo, logical // page_size]
                            valid = physical >= 0 and physical < gp
                        else:
                            logical = pos - window + 1 + k - global_length
                            if logical >= 0 and logical <= pos and logical // page_size < lw:
                                physical = LT[lo, logical // page_size]
                            valid = physical >= 0 and physical < lp
                        Pages[t, k] = physical
                        Offsets[t, k] = T.cast(T.max(logical, 0) % page_size, "int32")
                        Mask[t, k] = T.cast(valid, "int32")

    return main
