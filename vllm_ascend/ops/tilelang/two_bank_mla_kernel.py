# SPDX-License-Identifier: Apache-2.0
# mypy: disable-error-code="valid-type"

import tilelang  # type: ignore[import-not-found]
import tilelang.ascend.language as T  # type: ignore[import-not-found]

KV_TILE = 16
VF_THREADS = 128
MASKED_SCORE = -3.4028234663852886e38


@tilelang.jit(
    out_idx=None,
    target="ascend",
    pass_configs={tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: False},
)
def two_bank_mla_kernel(heads, latent_dim, rope_dim, topk, window, page_size, scale, dtype, strides, index_dtypes):
    tokens = T.dynamic("tokens")
    requests = T.dynamic("requests")
    first_pages = T.dynamic("first_pages")
    local_pages = T.dynamic("local_pages")
    first_width = T.dynamic("first_width")
    local_width = T.dynamic("local_width")
    latent_width = tilelang.math.next_power_of_2(latent_dim)
    rope_width = tilelang.math.next_power_of_2(rope_dim)
    tile = KV_TILE
    threads = min(VF_THREADS, max(tile, latent_width))
    index_width = max(topk, 1)

    @T.prim_func
    def main(
        Q: T.StridedTensor((tokens, heads, latent_dim), strides[0], dtype),
        QR: T.StridedTensor((tokens, heads, rope_dim), strides[1], dtype),
        Global: T.StridedTensor((first_pages, page_size, 1, latent_dim), strides[2], dtype),
        GlobalR: T.StridedTensor((first_pages, page_size, 1, rope_dim), strides[3], dtype),
        Local: T.StridedTensor((local_pages, page_size, 1, latent_dim), strides[4], dtype),
        LocalR: T.StridedTensor((local_pages, page_size, 1, rope_dim), strides[5], dtype),
        Indices: T.Tensor((tokens, index_width), index_dtypes[0]),
        GlobalTable: T.Tensor((requests, first_width), index_dtypes[1]),
        LocalTable: T.Tensor((requests, local_width), index_dtypes[2]),
        Starts: T.Tensor((requests + 1,), index_dtypes[3]),
        Lengths: T.Tensor((requests,), index_dtypes[4]),
        Output: T.Tensor((tokens, heads, latent_dim), dtype),
    ):
        with T.Kernel(tokens * heads) as task:
            token = task // heads
            head = task % heads
            lower = T.alloc_var("int32", init=0)
            upper = T.alloc_var("int32", init=requests)
            while lower + 1 < upper:
                middle = (lower + upper) // 2
                if Starts[middle] <= token:
                    lower = middle
                else:
                    upper = middle
            position = Lengths[lower] - (Starts[lower + 1] - Starts[lower]) + token - Starts[lower]
            query = T.alloc_shared((latent_width,), "float32")
            query_rope = T.alloc_shared((rope_width,), "float32")
            latent = T.alloc_shared((tile, latent_width), "float32")
            rope = T.alloc_shared((tile, rope_width), "float32")
            scores = T.alloc_shared((tile,), "float32")
            valid = T.alloc_shared((tile,), "int32")
            pages = T.alloc_shared((tile,), "int64")
            offsets = T.alloc_shared((tile,), "int32")
            probability = T.alloc_shared((tile,), "float32")
            numerator = T.alloc_shared((latent_width,), "float32")
            maximum = T.alloc_shared((1,), "float32")
            denominator = T.alloc_shared((1,), "float32")
            alpha = T.alloc_shared((1,), "float32")
            with T.SimtVF(threads=threads):
                for channel in T.Parallel(latent_width):
                    query[channel] = T.if_then_else(channel < latent_dim, Q[token, head, channel], 0)
                    numerator[channel] = 0
                for channel in T.Parallel(rope_width):
                    query_rope[channel] = T.if_then_else(channel < rope_dim, QR[token, head, channel], 0)
                for i in T.Parallel(1):
                    maximum[i] = MASKED_SCORE
                    denominator[i] = 0
            for bank in T.serial(2):
                count = T.if_then_else(bank == 0, topk, window)
                for block in T.serial(T.ceildiv(count, tile)):
                    # Separate VFs keep each SIMT code section below Bisheng's size limit.
                    with T.SimtVF(threads=KV_TILE):
                        for row in T.Parallel(tile):
                            entry = block * tile + row
                            logical = T.alloc_var("int64", init=-1)
                            if entry < count:
                                if bank == 0:
                                    if topk > 0:
                                        logical = Indices[token, entry]
                                else:
                                    logical = position - window + 1 + entry
                            physical_page = T.alloc_var("int64", init=-1)
                            if logical >= 0 and logical <= position:
                                if bank == 0:
                                    if logical // page_size < first_width:
                                        physical_page = GlobalTable[lower, logical // page_size]
                                else:
                                    if logical // page_size < local_width:
                                        physical_page = LocalTable[lower, logical // page_size]
                            limit = T.if_then_else(bank == 0, first_pages, local_pages)
                            pages[row] = physical_page
                            offsets[row] = T.cast(T.max(logical, 0) % page_size, "int32")
                            valid[row] = T.cast(physical_page >= 0 and physical_page < limit, "int32")
                    with T.SimtVF(threads=threads):
                        for row, channel in T.Parallel(tile, latent_width):
                            value = T.alloc_var("float32", init=0)
                            if valid[row] != 0 and channel < latent_dim:
                                if bank == 0:
                                    value = T.cast(Global[pages[row], offsets[row], 0, channel], "float32")
                                else:
                                    value = T.cast(Local[pages[row], offsets[row], 0, channel], "float32")
                            latent[row, channel] = value
                        for row, channel in T.Parallel(tile, rope_width):
                            value_rope = T.alloc_var("float32", init=0)
                            if valid[row] != 0 and channel < rope_dim:
                                if bank == 0:
                                    value_rope = T.cast(GlobalR[pages[row], offsets[row], 0, channel], "float32")
                                else:
                                    value_rope = T.cast(LocalR[pages[row], offsets[row], 0, channel], "float32")
                            rope[row, channel] = value_rope
                    with T.SimtVF(threads=threads):
                        product = T.alloc_fragment((tile, latent_width), "float32")
                        rope_product = T.alloc_fragment((tile, rope_width), "float32")
                        dot = T.alloc_fragment((tile,), "float32")
                        rope_dot = T.alloc_fragment((tile,), "float32")
                        for row, channel in T.Parallel(tile, latent_width):
                            product[row, channel] = latent[row, channel] * query[channel]
                        for row, channel in T.Parallel(tile, rope_width):
                            rope_product[row, channel] = rope[row, channel] * query_rope[channel]
                        T.reduce_sum(product, dot, dim=1)
                        T.reduce_sum(rope_product, rope_dot, dim=1)
                        for row in T.Parallel(tile):
                            scores[row] = T.if_then_else(
                                valid[row] != 0, (dot[row] + rope_dot[row]) * scale, MASKED_SCORE
                            )
                    with T.SimtVF(threads=KV_TILE):
                        logits = T.alloc_fragment((tile,), "float32")
                        weights = T.alloc_fragment((tile,), "float32")
                        tile_maximum = T.alloc_fragment((1,), "float32")
                        tile_sum = T.alloc_fragment((1,), "float32")
                        next_maximum = T.alloc_shared((1,), "float32")
                        T.copy(scores, logits)
                        T.reduce_max(logits, tile_maximum, dim=0)
                        for i in T.Parallel(1):
                            next_maximum[i] = T.max(maximum[i], tile_maximum[i])
                            alpha[i] = T.exp(maximum[i] - next_maximum[i])
                        for row in T.Parallel(tile):
                            weights[row] = T.if_then_else(valid[row] != 0, T.exp(logits[row] - next_maximum[0]), 0)
                        T.reduce_sum(weights, tile_sum, dim=0)
                        T.copy(weights, probability)
                        for i in T.Parallel(1):
                            denominator[i] = denominator[i] * alpha[i] + tile_sum[i]
                            maximum[i] = next_maximum[i]
                    with T.SimtVF(threads=threads):
                        weighted = T.alloc_fragment((tile, latent_width), "float32")
                        partial = T.alloc_fragment((latent_width,), "float32")
                        for row, channel in T.Parallel(tile, latent_width):
                            weighted[row, channel] = probability[row] * latent[row, channel]
                        T.reduce_sum(weighted, partial, dim=0)
                        for channel in T.Parallel(latent_width):
                            numerator[channel] = numerator[channel] * alpha[0] + partial[channel]
            with T.SimtVF(threads=threads):
                for channel in T.Parallel(latent_dim):
                    Output[token, head, channel] = numerator[channel] / T.if_then_else(
                        denominator[0] > 0, denominator[0], 1
                    )

    return main
