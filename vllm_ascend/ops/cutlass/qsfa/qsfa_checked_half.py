# Adapted from aaaakai/QuantSparseFlashAttention@4de4acabfa10/operator/qsfa_checked_half.py.
"""Pack BF16 matrices into scaled FP16 and check the round trip on the device."""

import torch
from catlass import tla

from .qsfa_launch import launch_args
from .qsfa_phys64 import NPU_ARCH, _cube_cores, _signal_pipe, _vector_tensor, _vector_view

_SCALE = 8192.0
_CACHE = {}


@tla.jit
def _convert_tile(buffer, flags):
    values = _vector_tensor(buffer, 576, 1)
    status = _vector_tensor(flags, 64, 1)
    with tla.vec.func(mode="simd"):
        mask16 = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.BFloat16)
        full = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
        one, _ = tla.update_mask(1, dtype=tla.Int32)
        low = tla.params.CastParams(reg_slot=tla.params.RegSlot.ZERO)
        high = tla.params.CastParams(reg_slot=tla.params.RegSlot.ONE)
        cast0 = tla.params.CastParams(
            reg_slot=tla.params.RegSlot.ZERO, sat_mode=tla.params.SatMode.SAT, round_mode=tla.params.RoundMode.CAST_RINT
        )
        cast1 = tla.params.CastParams(
            reg_slot=tla.params.RegSlot.ONE, sat_mode=tla.params.SatMode.SAT, round_mode=tla.params.RoundMode.CAST_RINT
        )
        zero = tla.full(0, dtype=tla.Int32)
        fail = tla.full(1, dtype=tla.Int32)
        seen = zero
        for section in tla.range(5):
            win = _vector_view(values, section, 128)
            x = win.load()
            a = tla.mul(x.to(tla.Float32, low, mask=mask16), _SCALE)
            b = tla.mul(x.to(tla.Float32, high, mask=mask16), _SCALE)
            low_half = a.to(tla.Float16, cast0, mask=full)
            high_half = b.to(tla.Float16, cast1, mask=full)
            half = tla.bitwise_or(low_half.bitcast(tla.UInt16), high_half.bitcast(tla.UInt16)).bitcast(tla.Float16)
            even = half.to(tla.Float32, low, mask=mask16)
            odd = half.to(tla.Float32, high, mask=mask16)
            lanes, _ = tla.update_mask(32 if section == 4 else 64, dtype=tla.Float32)
            bad = tla.bitwise_or(tla.cmp(a, even, mode="ne", mask=lanes), tla.cmp(b, odd, mode="ne", mask=lanes))
            seen = tla.max(seen, tla.where(bad, fail, zero))
            store, _ = tla.update_mask(64 if section == 4 else 128, dtype=tla.BFloat16)
            win.store(half.bitcast(tla.BFloat16), mask=store)
        status.store(tla.max(status.load(), seen.reduce(tla.ReductionOp.MAX, mask=full), mask=one), mask=one)
        tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)


@tla.kernel
def pack_checked_half(inp: tla.Tensor, out: tla.Tensor, reports: tla.Tensor, rows: tla.Int32):
    with tla.vector():
        group = 32
        storage = tla.allocate(group * 576, tla.BFloat16, tla.AddressSpace.ub, 256)
        flags = tla.allocate(64, tla.Int32, tla.AddressSpace.ub, 256)
        status = _vector_tensor(flags, 64, 1)
        loaded = tla.flag("loaded", tla.pipes.MTE2, tla.pipes.VECTOR, id=0)
        packed = tla.flag("packed", tla.pipes.VECTOR, tla.pipes.MTE3, id=0)
        drained = tla.flag("drained", tla.pipes.MTE3, tla.pipes.MTE2, id=0)
        with tla.vec.func(mode="simd"):
            status.store(tla.full(0, dtype=tla.Int32))
            tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)
        for first in tla.range(tla.arch.block_idx() * group, rows, tla.arch.block_num() * group):
            address = first.to(tla.Int64) * tla.Int64(576)
            tla.copy(_vector_tensor(storage, group * 576, 1), _vector_tensor(inp.ptr + address, group * 576, 1))
            _signal_pipe(loaded)
            for r in tla.range(group):
                _convert_tile(storage + r * 576, flags)
            _signal_pipe(packed)
            tla.copy(_vector_tensor(out.ptr + address, group * 576, 1), _vector_tensor(storage, group * 576, 1))
            _signal_pipe(drained)
        _signal_pipe(packed)
        tla.copy(_vector_tensor(reports.ptr + tla.arch.block_idx() * 8, 8, 1), _vector_tensor(flags, 8, 1))


def pack_half(tensor, *, inplace=False):
    rows = tensor.numel() // 576
    if rows % 32 or tensor.dtype != torch.bfloat16 or not tensor.is_contiguous():
        raise ValueError("checked packing requires contiguous BF16 matrices with 32-row alignment")
    result = tensor if inplace else torch.empty_like(tensor)
    blocks = min(
        int(getattr(torch.npu.get_device_properties(tensor.device), "vector_core_num", 2 * _cube_cores(tensor.device))),
        rows // 32,
    )
    flags = torch.empty((blocks, 8), device=tensor.device, dtype=torch.int32)
    executor, args = launch_args(
        _CACHE, str(tensor.device), pack_checked_half, (tensor, result, flags), (tla.Int32(rows),), (), NPU_ARCH
    )
    executor(*args, block_num=blocks)
    return result, flags[:, 0].amax().reshape(1)
