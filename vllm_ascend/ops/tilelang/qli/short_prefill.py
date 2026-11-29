# SPDX-License-Identifier: Apache-2.0

from functools import lru_cache

import tilelang
import tilelang.ascend.language as T
import torch
from tvm import tirx


@lru_cache(maxsize=3)
def _compile_indices(group: int):
    rows = T.dynamic("rows")

    @T.prim_func
    def causal_short_indices(
        Length: T.Tensor((1,), "int32"),
        Out: T.Tensor((rows, 1, 2048), "int32"),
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
                T.copy(indices, Out[block * group:(block + 1) * group, 0, :])
            else:
                for row in T.serial(group):
                    if block * group + row < rows:
                        T.copy(indices[row, :], Out[block * group + row, 0, :])

    return tilelang.compile(causal_short_indices, target="ascend", execution_backend="cython")


def _row_group(rows: int) -> int:
    # Keep at least 64 independent blocks when grouping the query rows.
    for group in (16, 8):
        if (rows + group - 1) // group >= 64:
            return group
    return 1


@lru_cache(maxsize=64)
def _compile_ragged_indices(batch: int | None, static_rows: int | None = None, group: int = 16):
    rows = T.dynamic("rows") if static_rows is None else static_rows

    @T.macro
    def write_rows(limits, indices, Out, begin):
        with T.SimdVF():
            lanes = T.simd.vci(0, "int32")
            invalid = T.simd.vdup(-1, "int32")
            for tile in T.serial(32):
                index = T.simd.vadds(lanes, 64 * tile)
                for local in T.unroll(group, explicit=True):
                    keep = T.simd.vcmp(index, T.simd.vld(limits[local], dist="BRC_B32"), op="lt")
                    T.simd.vsts(indices[local, 64 * tile], T.simd.vsel(index, invalid, keep))
        if begin + group <= rows:
            T.copy(indices, Out[begin:begin + group, 0, :])
        else:
            for local in T.serial(group):
                if begin + local < rows:
                    T.copy(indices[local, :], Out[begin + local, 0, :])

    if batch is None:
        # With one packed query per request, its KV length is already the causal limit.
        @T.prim_func
        def single_row_indices(Length: T.Tensor((rows,), "int32"), Out: T.Tensor((rows, 1, 2048), "int32")):
            with T.Kernel(T.ceildiv(rows, group)) as block:
                begin = block * group
                active = T.min(group, rows - begin)
                limits = T.alloc_shared((group,), "int32")
                indices = T.alloc_shared((group, 2048), "int32")
                T.copy(Length[begin:begin + active], limits[:active])
                write_rows(limits, indices, Out, begin)

        return tilelang.compile(single_row_indices, target="ascend", execution_backend="cython")

    if not 2 <= batch <= 8:
        raise ValueError("Packed short QLI prefill supports two through eight ragged requests")
    depth = (batch - 1).bit_length()
    pair_select = batch in (2, 4)
    metadata_width = 8 if pair_select else 64

    @T.prim_func
    def packed_causal_short_indices(
        QStart: T.Tensor((batch + 1,), "int32"),
        Length: T.Tensor((batch,), "int32"),
        Out: T.Tensor((rows, 1, 2048), "int32"),
    ):
        with T.Kernel(T.ceildiv(rows, group)) as block:
            starts = T.alloc_shared((metadata_width,), "int32")
            lengths = T.alloc_shared((metadata_width,), "int32")
            limits = T.alloc_shared((64,), "int32")
            indices = T.alloc_shared((group, 2048), "int32")
            T.copy(QStart[:batch + 1], starts[:batch + 1])
            T.copy(Length[:batch], lengths[:batch])
            with T.SimdVF():
                # For packed row r in request i, the visible length is
                # r + 1 + KVLength[i] - QStart[i + 1].
                positions = T.simd.vadds(T.simd.vci(0, "int32"), block * group)
                if pair_select:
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
                else:
                    # Binary search for the last request start <= each packed row.
                    request = T.simd.alloc_local(1, "int32")
                    request[0] = T.simd.vdup(0, "int32")
                    for level in T.unroll(depth, explicit=True):
                        step = 1 << (depth - 1 - level)
                        trial = T.simd.vmins(T.simd.vadds(request[0], step), batch - 1)
                        start = T.simd.vgather2(starts[0], tirx.reinterpret("uint32x64", trial))
                        request[0] = T.simd.vsel(request[0], trial, T.simd.vcmp(positions, start, op="lt"))
                    ids = tirx.reinterpret("uint32x64", request[0])
                    next_ids = tirx.reinterpret("uint32x64", T.simd.vadds(request[0], 1))
                    length = T.simd.vgather2(lengths[0], ids)
                    end = T.simd.vgather2(starts[0], next_ids)
                    T.simd.vsts(limits[0], T.simd.vadds(T.simd.vadd(positions, T.simd.vsub(length, end)), 1))
            write_rows(limits, indices, Out, block * group)

    return tilelang.compile(packed_causal_short_indices, target="ascend", execution_backend="cython")


def short_prefill_indices(
    sequence_length: torch.Tensor, rows: int, query_start_loc: torch.Tensor | None = None
) -> torch.Tensor:
    out = torch.empty((rows, 1, 2048), dtype=torch.int32, device=sequence_length.device)
    if query_start_loc is None:
        _compile_indices(_row_group(rows))(sequence_length, out)
    else:
        # Fixed shapes avoid resolving symbolic dimensions on every host launch.
        # Keep one shared dynamic kernel per batch for the remaining row counts.
        static_rows = rows if rows >= 256 and rows & (rows - 1) == 0 else None
        batch = sequence_length.numel()
        if batch == rows and batch not in (2, 4):
            _compile_ragged_indices(None, static_rows, 16 if rows >= 1024 else 8)(sequence_length, out)
        else:
            _compile_ragged_indices(batch, static_rows)(query_start_loc, sequence_length, out)
    return out
