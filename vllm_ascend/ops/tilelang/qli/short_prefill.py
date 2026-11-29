# SPDX-License-Identifier: Apache-2.0

from functools import lru_cache

import tilelang
import tilelang.ascend.language as T
import torch


@lru_cache(maxsize=3)
def _compile_indices(group: int):
    blocks = T.dynamic("blocks")

    @T.prim_func
    def causal_short_indices(
        Length: T.Tensor((1,), "int32"),
        Out: T.Tensor((blocks, group, 2048), "int32"),
    ):
        with T.Kernel(blocks) as block:
            length = T.alloc_shared((8,), "int32")
            indices = T.alloc_shared((group, 2048), "int32")
            T.copy(Length[:1], length[:1])
            with T.SimdVF():
                lanes = T.simd.vci(0, "int32")
                invalid = T.simd.vdup(-1, "int32")
                first_limit = T.simd.vadds(
                    T.simd.vld(length[0], dist="BRC_B32"), (block - blocks) * group + 1
                )
                for tile in T.serial(32):
                    index = T.simd.vadds(lanes, 64 * tile)
                    for row in T.unroll(group, explicit=True):
                        limit = T.simd.vadds(first_limit, row)
                        valid = T.simd.vcmp(index, limit, op="lt")
                        T.simd.vsts(indices[row, 64 * tile], T.simd.vsel(index, invalid, valid))
            T.copy(indices, Out[block, :, :])

    return tilelang.compile(causal_short_indices, target="ascend", execution_backend="cython")


def _row_group(rows: int) -> int:
    # Keep at least 64 independent blocks and avoid writing beyond a final partial group.
    for group in (16, 8):
        if rows >= 64 * group and rows % group == 0:
            return group
    return 1


def short_prefill_indices(sequence_length: torch.Tensor, rows: int) -> torch.Tensor:
    group = _row_group(rows)
    out = torch.empty((rows // group, group, 2048), dtype=torch.int32, device=sequence_length.device)
    _compile_indices(group)(sequence_length, out)
    return out.view(rows, 1, 2048)
