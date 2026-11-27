# SPDX-License-Identifier: Apache-2.0
# mypy: disable-error-code="valid-type"

import tilelang  # type: ignore[import-not-found]
import tilelang.ascend.language as T  # type: ignore[import-not-found]
from tilelang.ascend.language import simd as S  # type: ignore[import-not-found]
from tilelang.layout import make_ascend_compact_nz_layout  # type: ignore[import-not-found]

LATENT_DIM = 512
ROPE_DIM = 64
QUERY_DIM = LATENT_DIM + ROPE_DIM
HEAD_TILE = 16
KEY_TILE = 128
GATHER_TILE = 16
VF_THREADS = 128
MASKED_SCORE = -3.4028234663852886e38


@tilelang.jit(out_idx=None, target="ascend")
def prepare_two_bank_mla(heads, topk, window, page_size, dtype, strides, index_dtypes):
    tokens = T.dynamic("tokens")
    requests = T.dynamic("requests")
    gp = T.dynamic("global_pages")
    lp = T.dynamic("local_pages")
    gw = T.dynamic("global_width")
    lw = T.dynamic("local_width")
    pad_heads = tilelang.math.cdiv(heads, HEAD_TILE) * HEAD_TILE
    count = tilelang.math.cdiv(topk + window, KEY_TILE) * KEY_TILE
    width = max(topk, 1)

    # Pack both banks with separate entries, including overlapping logical positions.
    @T.prim_func
    def main(
        Q: T.StridedTensor((tokens, heads, LATENT_DIM), strides[0], dtype),
        R: T.StridedTensor((tokens, heads, 64), strides[1], dtype),
        G: T.StridedTensor((gp, page_size, 1, LATENT_DIM), strides[2], dtype),
        GR: T.StridedTensor((gp, page_size, 1, 64), strides[3], dtype),
        L: T.StridedTensor((lp, page_size, 1, LATENT_DIM), strides[4], dtype),
        LR: T.StridedTensor((lp, page_size, 1, 64), strides[5], dtype),
        Indices: T.Tensor((tokens, width), index_dtypes[0]),
        GT: T.Tensor((requests, gw), index_dtypes[1]),
        LT: T.Tensor((requests, lw), index_dtypes[2]),
        Starts: T.Tensor((requests + 1,), index_dtypes[3]),
        Lengths: T.Tensor((requests,), index_dtypes[4]),
        QP: T.Tensor((tokens, pad_heads, QUERY_DIM), dtype),
        KV: T.Tensor((tokens, count, QUERY_DIM), dtype),
        Mask: T.Tensor((tokens, count), "int32"),
    ):
        with T.Kernel(tokens * (count // GATHER_TILE)) as task:
            token = task // (count // GATHER_TILE)
            group = task % (count // GATHER_TILE)
            pages = T.alloc_shared((GATHER_TILE,), "int64")
            offsets = T.alloc_shared((GATHER_TILE,), "int32")
            valid = T.alloc_shared((GATHER_TILE,), "int32")
            with T.SimtVF(threads=GATHER_TILE):
                lower = T.alloc_var("int32", init=0)
                upper = T.alloc_var("int32", init=requests)
                while lower + 1 < upper:
                    middle = (lower + upper) // 2
                    if Starts[middle] <= token:
                        lower = middle
                    else:
                        upper = middle
                pos = Lengths[lower] - (Starts[lower + 1] - Starts[lower]) + token - Starts[lower]
                for row in T.Parallel(GATHER_TILE):
                    entry = group * GATHER_TILE + row
                    logical = T.alloc_var("int64", init=-1)
                    physical = T.alloc_var("int64", init=-1)
                    limit = T.alloc_var("int32", init=gp)
                    if entry < topk:
                        if topk > 0:
                            logical = Indices[token, entry]
                        if logical >= 0 and logical <= pos and logical // page_size < gw:
                            physical = GT[lower, logical // page_size]
                    elif entry < topk + window:
                        logical = pos - window + 1 + entry - topk
                        limit = lp
                        if logical >= 0 and logical <= pos and logical // page_size < lw:
                            physical = LT[lower, logical // page_size]
                    pages[row] = physical
                    offsets[row] = T.cast(T.max(logical, 0) % page_size, "int32")
                    valid[row] = T.cast(physical >= 0 and physical < limit, "int32")
                    Mask[token, entry] = T.cast(physical >= 0 and physical < limit, "int32")
            with T.SimtVF(threads=VF_THREADS):
                for row, col in T.Parallel(GATHER_TILE, QUERY_DIM):
                    entry = group * GATHER_TILE + row
                    value = T.alloc_var(dtype, init=0)
                    if valid[row] != 0:
                        if entry < topk:
                            if col < LATENT_DIM:
                                value = G[pages[row], offsets[row], 0, col]
                            else:
                                value = GR[pages[row], offsets[row], 0, col - LATENT_DIM]
                        else:
                            if col < LATENT_DIM:
                                value = L[pages[row], offsets[row], 0, col]
                            else:
                                value = LR[pages[row], offsets[row], 0, col - LATENT_DIM]
                    KV[token, entry, col] = value
            if group == 0:
                with T.SimtVF(threads=VF_THREADS):
                    for head_group in T.serial(pad_heads // HEAD_TILE):
                        for row, col in T.Parallel(HEAD_TILE, QUERY_DIM):
                            h = head_group * HEAD_TILE + row
                            value_q = T.alloc_var(dtype, init=0)
                            if h < heads:
                                if col < LATENT_DIM:
                                    value_q = Q[token, h, col]
                                else:
                                    value_q = R[token, h, col - LATENT_DIM]
                            QP[token, h, col] = value_q

    return main


@tilelang.jit(out_idx=None, target="ascend")
def two_bank_mla_cube_kernel(heads, topk, window, scale, dtype):
    tokens = T.dynamic("tokens")
    count = tilelang.math.cdiv(topk + window, KEY_TILE) * KEY_TILE
    pad_heads = tilelang.math.cdiv(heads, HEAD_TILE) * HEAD_TILE
    br = HEAD_TILE
    rows = br // 2
    bc = KEY_TILE
    neg = MASKED_SCORE
    vtype = "bfloat16x128" if dtype == "bfloat16" else "float16x128"

    # Interleave even/odd probabilities into compact NZ for the Cube PV input.
    @T.macro
    def softmax(scores, mask, prob, maximum, mass, alpha):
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

    @T.prim_func
    def main(
        Q: T.Tensor((tokens, pad_heads, QUERY_DIM), dtype),
        KV: T.Tensor((tokens, count, QUERY_DIM), dtype),
        Mask: T.Tensor((tokens, count), "int32"),
        Out: T.Tensor((tokens, heads, LATENT_DIM), dtype),
    ):
        with T.MixedKernel(tokens * (pad_heads // br), sids=2) as (task, sid):
            token = task // (pad_heads // br)
            head = task % (pad_heads // br) * br
            q_l1 = T.alloc_l1((br, QUERY_DIM), dtype)
            kv_l1 = T.alloc_l1((bc, QUERY_DIM), dtype)
            p_l1 = T.alloc_l1((br, bc), dtype)
            q_l0 = T.alloc_l0a((br, 64), dtype)
            k_l0 = T.alloc_l0b((bc, 64), dtype)
            p_l0 = T.alloc_l0a((br, bc), dtype)
            v_l0 = T.alloc_l0b((bc, 128), dtype)
            score_l0 = T.alloc_l0c((br, bc), "float32")
            value_l0 = T.alloc_l0c((br, 128), "float32")
            scores = T.alloc_shared((rows, bc), "float32")
            mask = T.alloc_shared((bc,), "int32")
            prob = T.alloc_shared((rows + 1, bc), dtype)
            T.annotate_layout({prob: make_ascend_compact_nz_layout(prob)})
            maximum = T.alloc_shared((64,), "float32")
            mass = T.alloc_shared((64,), "float32")
            alpha = T.alloc_shared((64,), "float32")
            numerator = T.alloc_shared((rows, LATENT_DIM), "float32")
            partial = T.alloc_shared((rows, 128), "float32")
            with T.SimdVF():
                full = S.pset(32, "PAT_ALL")
                zero = S.vdup(T.float32(0), "float32", full)
                negative = S.vdup(T.float32(neg), "float32", full)
                S.vsts(maximum[0], negative, full, "NORM_B32")
                S.vsts(mass[0], zero, full, "NORM_B32")
                for r in range(rows):
                    for c in range(0, LATENT_DIM, 64):
                        S.vsts(numerator[r, c], zero, full, "NORM_B32")
            T.copy(Q[token, head : head + br, :], q_l1)
            for tile in T.serial(count // bc):
                T.copy(KV[token, tile * bc : (tile + 1) * bc, :], kv_l1)
                T.copy(Mask[token, tile * bc : (tile + 1) * bc], mask)
                for panel in T.serial(QUERY_DIM // ROPE_DIM):
                    T.copy(q_l1[:, panel * 64 : (panel + 1) * 64], q_l0)
                    T.copy(kv_l1[:, panel * 64 : (panel + 1) * 64], k_l0)
                    T.gemm(q_l0, k_l0, score_l0, transpose_B=True, clear_accum=panel == 0)
                T.dual_copy(score_l0, scores)
                softmax(scores, mask, prob, maximum, mass, alpha)
                T.dual_copy(prob[:rows, :], p_l1)
                T.copy(p_l1, p_l0)
                for panel in T.serial(LATENT_DIM // KEY_TILE):
                    T.copy(kv_l1[:, panel * 128 : (panel + 1) * 128], v_l0)
                    T.gemm(p_l0, v_l0, value_l0, clear_accum=True)
                    T.dual_copy(value_l0, partial)
                    with T.SimdVF():
                        full = S.pset(32, "PAT_ALL")
                        for r in range(rows):
                            adjust = S.vld(alpha[r], "BRC_B32")
                            for c in range(0, 128, 64):
                                offset = panel * 128 + c
                                old = S.vld(numerator[r, offset], "NORM")
                                current_value = S.vld(partial[r, c], "NORM")
                                S.vsts(
                                    numerator[r, offset],
                                    S.vadd(S.vmul(old, adjust, full), current_value, full),
                                    full,
                                    "NORM_B32",
                                )
            with T.SimtVF(threads=VF_THREADS):
                for r, c in T.Parallel(rows, LATENT_DIM):
                    if head + sid * rows + r < heads:
                        Out[token, head + sid * rows + r, c] = numerator[r, c] / T.if_then_else(mass[r] > 0, mass[r], 1)

    return main
