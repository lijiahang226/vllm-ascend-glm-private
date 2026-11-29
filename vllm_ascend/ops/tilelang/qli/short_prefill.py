# SPDX-License-Identifier: Apache-2.0

from functools import lru_cache

import tilelang
import tilelang.ascend.language as T
import torch


@lru_cache(maxsize=3)
def _compile_indices(group: int):
    rows = T.dynamic("rows")

    @T.prim_func
    def causal_short_indices(
        Length: T.Tensor((1,), "int32"),
        Out: T.Tensor((rows, 2048), "int32"),
    ):
        with T.Kernel(T.ceildiv(rows, group)) as block:
            length = T.alloc_shared((8,), "int32")
            indices = T.alloc_shared((group, 2048), "int32")
            T.copy(Length[:1], length[:1])
            with T.SimdVF():
                lanes = T.simd.vci(0, "int32")
                invalid = T.simd.vdup(-1, "int32")
                first_limit = T.simd.vadds(
                    T.simd.vld(length[0], dist="BRC_B32"), block * group - rows + 1
                )
                for tile in T.serial(32):
                    index = T.simd.vadds(lanes, 64 * tile)
                    for row in T.unroll(group, explicit=True):
                        limit = T.simd.vadds(first_limit, row)
                        valid = T.simd.vcmp(index, limit, op="lt")
                        T.simd.vsts(indices[row, 64 * tile], T.simd.vsel(index, invalid, valid))
            if (block + 1) * group <= rows:
                T.copy(indices, Out[block * group:(block + 1) * group, :])
            else:
                for row in T.serial(group):
                    if block * group + row < rows:
                        T.copy(indices[row, :], Out[block * group + row, :])

    return tilelang.compile(causal_short_indices, target="ascend", execution_backend="cython")


def _row_group(rows: int) -> int:
    # Keep at least 64 independent blocks when grouping the query rows.
    for group in (16, 8):
        if (rows + group - 1) // group >= 64:
            return group
    return 1


@lru_cache(maxsize=16)
def _compile_ragged_indices(batch: int, static_rows: int | None = None):
    if batch not in (2, 4):
        raise ValueError("Packed short QLI prefill requires two or four requests")
    rows = T.dynamic("rows") if static_rows is None else static_rows
    group = 16

    @T.prim_func
    def packed_causal_short_indices(
        QStart: T.Tensor((batch + 1,), "int32"),
        Length: T.Tensor((batch,), "int32"),
        Out: T.Tensor((rows, 2048), "int32"),
    ):
        with T.Kernel(T.ceildiv(rows, group)) as block:
            starts = T.alloc_shared((8,), "int32")
            lengths = T.alloc_shared((8,), "int32")
            limits = T.alloc_shared((64,), "int32")
            indices = T.alloc_shared((group, 2048), "int32")
            T.copy(QStart[:batch + 1], starts[:batch + 1])
            T.copy(Length[:batch], lengths[:batch])
            with T.SimdVF():
                # For packed row r in request i, the visible length is
                # r + 1 + KVLength[i] - QStart[i + 1].
                positions = T.simd.vadds(T.simd.vci(0, "int32"), block * group)
                end0 = T.simd.vld(starts[1], dist="BRC_B32")
                end1 = T.simd.vld(starts[2], dist="BRC_B32")
                off0 = T.simd.vsub(T.simd.vld(lengths[0], dist="BRC_B32"), end0)
                off1 = T.simd.vsub(T.simd.vld(lengths[1], dist="BRC_B32"), end1)
                first_pair = T.simd.vsel(off0, off1, T.simd.vcmp(positions, end0, op="lt"))
                if batch == 2:
                    T.simd.vsts(limits[0], T.simd.vadds(T.simd.vadd(positions, first_pair), 1))
                else:
                    end2 = T.simd.vld(starts[3], dist="BRC_B32")
                    end3 = T.simd.vld(starts[4], dist="BRC_B32")
                    off2 = T.simd.vsub(T.simd.vld(lengths[2], dist="BRC_B32"), end2)
                    off3 = T.simd.vsub(T.simd.vld(lengths[3], dist="BRC_B32"), end3)
                    last_pair = T.simd.vsel(off2, off3, T.simd.vcmp(positions, end2, op="lt"))
                    offsets = T.simd.vsel(first_pair, last_pair, T.simd.vcmp(positions, end1, op="lt"))
                    T.simd.vsts(limits[0], T.simd.vadds(T.simd.vadd(positions, offsets), 1))
            with T.SimdVF():
                lanes = T.simd.vci(0, "int32")
                invalid = T.simd.vdup(-1, "int32")
                for tile in T.serial(32):
                    index = T.simd.vadds(lanes, 64 * tile)
                    for local in T.unroll(group, explicit=True):
                        keep = T.simd.vcmp(index, T.simd.vld(limits[local], dist="BRC_B32"), op="lt")
                        T.simd.vsts(indices[local, 64 * tile], T.simd.vsel(index, invalid, keep))
            if (block + 1) * group <= rows:
                T.copy(indices, Out[block * group:(block + 1) * group, :])
            else:
                for local in T.serial(group):
                    if block * group + local < rows:
                        T.copy(indices[local, :], Out[block * group + local, :])

    return tilelang.compile(packed_causal_short_indices, target="ascend", execution_backend="cython")


def short_prefill_indices(
    sequence_length: torch.Tensor, rows: int, query_start_loc: torch.Tensor | None = None
) -> torch.Tensor:
    out = torch.empty((rows, 2048), dtype=torch.int32, device=sequence_length.device)
    if query_start_loc is None:
        _compile_indices(_row_group(rows))(sequence_length, out)
    else:
        # Fixed shapes avoid resolving symbolic dimensions on every host launch.
        # Keep one shared dynamic kernel per batch for the remaining row counts.
        static_rows = rows if rows >= 256 and rows & (rows - 1) == 0 else None
        _compile_ragged_indices(sequence_length.numel(), static_rows)(query_start_loc, sequence_length, out)
    return out.view(rows, 1, 2048)
