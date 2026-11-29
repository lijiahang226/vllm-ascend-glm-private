# SPDX-License-Identifier: Apache-2.0

import tilelang.ascend.language as T


def needs_repair(flags, base, splits):
    result = flags[base] != 0
    for sp in range(1, splits):
        result = result | (flags[base + sp] != 0)
    return result


def sum_masses(scores, head, splits):
    result = T.simd.vld(scores[0, head], dist="BRC_B32")
    for sp in range(1, splits):
        result = T.simd.vadd(result, T.simd.vld(scores[sp, head], dist="BRC_B32"))
    return result


def sum_partials(parts, head, lane, splits):
    result = T.simd.vld(parts[0, head, lane])
    for sp in range(1, splits):
        result = T.simd.vadd(result, T.simd.vld(parts[sp, head, lane]))
    return result
