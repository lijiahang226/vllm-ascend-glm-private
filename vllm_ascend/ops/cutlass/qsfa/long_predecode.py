# Adapted from aaaakai/QuantSparseFlashAttention@4de4acabfa10/operator/long_predecode.py.
"""Decode the physical MLA FP8 page pool on the current stream, once per call."""

import torch
from catlass import tla

from .qsfa_launch import launch_args
from .qsfa_tile_ops import NPU_ARCH, _matrix_tensor, _matrix_tile, _mode2_unpack_group, static_range

_CACHE = {}
_ROWS = 64


@tla.jit
def _expand(raw, decoded):
    layout = tla.arch.RowMajor
    fp8 = _matrix_tensor(tla.recast_ptr(raw, dtype=tla.Float8E4M3FN), _ROWS, 512, 672, 1, layout)
    scales = _matrix_tensor(tla.recast_ptr(raw + 640, dtype=tla.Float32), _ROWS, 4, 168, 1, layout)
    rope = _matrix_tensor(tla.recast_ptr(raw + 512, dtype=tla.BFloat16), _ROWS, 64, 336, 1, layout)
    result = _matrix_tensor(decoded, _ROWS, 576, 576, 1, layout)
    with tla.vec.func(mode="simd"):
        bytes_mask = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float8E4M3FN)
        cast_mask = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
        rope_mask, _ = tla.update_mask(64, dtype=tla.BFloat16)
        brc = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32)
        for row in tla.range(_ROWS):
            for group in static_range(4):
                scale = _matrix_tile(scales, row, group, 1, 1).load(params=brc)
                values = _mode2_unpack_group(fp8, row, group * 128, scale, bytes_mask, cast_mask, False)
                _matrix_tile(result, row, group * 128, 1, 128).store(values)
            _matrix_tile(result, row, 512, 1, 64).store(_matrix_tile(rope, row, 0, 1, 64).load(), mask=rope_mask)


@tla.kernel
def ping64_decode_physical_pages(kv: tla.Tensor, out: tla.Tensor, chunks: tla.Int32):
    with tla.vector():
        raw = tla.allocate(2 * _ROWS * 672, tla.UInt8, tla.AddressSpace.ub, 256)
        decoded = tla.allocate(2 * _ROWS * 576, tla.BFloat16, tla.AddressSpace.ub, 256)
        layout = tla.arch.RowMajor
        loaded = (
            tla.flag("load0", tla.pipes.MTE2, tla.pipes.VECTOR, id=0),
            tla.flag("load1", tla.pipes.MTE2, tla.pipes.VECTOR, id=1),
        )
        expanded = (
            tla.flag("expand0", tla.pipes.VECTOR, tla.pipes.MTE3, id=0),
            tla.flag("expand1", tla.pipes.VECTOR, tla.pipes.MTE3, id=1),
        )
        raw_free = (
            tla.flag("raw0", tla.pipes.VECTOR, tla.pipes.MTE2, id=0),
            tla.flag("raw1", tla.pipes.VECTOR, tla.pipes.MTE2, id=1),
        )
        out_free = (
            tla.flag("out0", tla.pipes.MTE3, tla.pipes.VECTOR, id=0),
            tla.flag("out1", tla.pipes.MTE3, tla.pipes.VECTOR, id=1),
        )
        for bank in static_range(2):
            tla.set_flag(raw_free[bank])
            tla.set_flag(out_free[bank])
        # Each bank has separate raw-read and output-write dependencies.
        # An odd final group is issued only by blocks with a second live chunk.
        stride = tla.arch.block_num()
        for base in tla.range(tla.arch.block_idx(), chunks, 2 * stride):
            for bank in static_range(2):
                chunk = base + bank * stride
                if chunk < chunks:
                    tla.wait_flag(raw_free[bank])
                    dst = tla.recast_ptr(raw + bank * _ROWS * 672, dtype=tla.UInt32)
                    src = tla.recast_ptr(kv.ptr, dtype=tla.UInt32) + chunk.to(tla.Int64) * tla.Int64(_ROWS * 164)
                    tla.copy(
                        _matrix_tensor(dst, _ROWS, 164, 168, 1, layout), _matrix_tensor(src, _ROWS, 164, 164, 1, layout)
                    )
                    tla.set_flag(loaded[bank])
            for bank in static_range(2):
                chunk = base + bank * stride
                if chunk < chunks:
                    tla.wait_flag(loaded[bank])
                    tla.wait_flag(out_free[bank])
                    tile = decoded + bank * _ROWS * 576
                    _expand(raw + bank * _ROWS * 672, tile)
                    tla.set_flag(raw_free[bank])
                    tla.set_flag(expanded[bank])
                    tla.wait_flag(expanded[bank])
                    dest = out.ptr + chunk.to(tla.Int64) * tla.Int64(_ROWS * 576)
                    tla.copy(
                        _matrix_tensor(dest, _ROWS, 576, 576, 1, layout),
                        _matrix_tensor(tile, _ROWS, 576, 576, 1, layout),
                    )
                    tla.set_flag(out_free[bank])
        for bank in static_range(2):
            tla.wait_flag(raw_free[bank])
            tla.wait_flag(out_free[bank])


def predecode(kv):
    pages = kv.shape[0]
    out = torch.empty((pages, 128, 1, 576), device=kv.device, dtype=torch.bfloat16)
    if pages:
        chunks = pages * 128 // _ROWS
        executor, args = launch_args(
            _CACHE,
            str(kv.device),
            ping64_decode_physical_pages,
            (kv.view(torch.uint8), out),
            (tla.Int32(chunks),),
            (),
            NPU_ARCH,
        )
        executor(*args, block_num=min(64, chunks))
    return out
