"""Prepare a sequence group's live page map and a reusable aligned FP8 workspace."""
import catlass.tla as tla
import torch

from .qsfa_launch import launch_args
from .qsfa_phys64 import NPU_ARCH, _cube_cores, _matrix_tensor, _signal_pipe

PITCH = 896
_CACHE = {}


@tla.kernel
def qsfa_pack_sequence_pages(src: tla.Tensor, dst: tla.Tensor, table: tla.Tensor,
                             page_count: tla.Int32, physical_pages: tla.Int32):
    # One block copies each mapped physical page into its local logical position.
    # Four 32-row transfers preserve the external 656-byte payload per token.
    buffer = tla.allocate(32 * 168, tla.Int32, tla.AddressSpace.ub, 256)
    loaded = tla.flag('seq_kv_loaded', tla.pipes.MTE2, tla.pipes.MTE3, id=0)
    stored = tla.flag('seq_kv_stored', tla.pipes.MTE3, tla.pipes.MTE2, id=0)
    with tla.vector():
        layout = tla.arch.RowMajor
        tile = _matrix_tensor(buffer, 32, 164, 168, 1, layout)
        for page in tla.range(tla.arch.block_idx(), page_count, tla.arch.block_num()):
            physical = table[page]
            if physical >= 0 and physical < physical_pages:
                source = physical.to(tla.Int64) * tla.Int64(128 * 164)
                target = page.to(tla.Int64) * tla.Int64(128 * (PITCH // 4))
                for group in tla.range(4):
                    inp = _matrix_tensor(src.ptr + source + group * (32 * 164),
                                         32, 164, 164, 1, layout)
                    out = _matrix_tensor(dst.ptr + target + group * (32 * (PITCH // 4)),
                                         32, 164, PITCH // 4, 1, layout)
                    tla.copy(tile, inp, cache_policy=tla.params.CachePolicy.DISABLE)
                    _signal_pipe(loaded)
                    tla.copy(out, tile, cache_policy=tla.params.CachePolicy.DISABLE)
                    _signal_pipe(stored)


def pack_subset(kv, table, workspace, identity):
    """Read the live device page table on every call, including graph replays."""
    count = table.numel()
    destination = workspace[:count]
    tensors = (kv.view(torch.int32), destination.view(torch.int32), table.reshape(-1))
    sizes = (tla.Int32(count), tla.Int32(kv.shape[0]))
    executor, args = launch_args(_CACHE, str(kv.device), qsfa_pack_sequence_pages,
                                 tensors, sizes, (), NPU_ARCH)
    executor(*args, block_num=min(count, 2 * _cube_cores(kv.device)))
    valid = (table >= 0) & (table < kv.shape[0])
    local_table = torch.where(valid, identity[:count].view_as(table), -1)
    return destination, local_table
