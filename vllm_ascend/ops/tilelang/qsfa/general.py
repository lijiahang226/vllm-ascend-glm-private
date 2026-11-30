# SPDX-License-Identifier: Apache-2.0
"""Split sparse KV among cores for narrow inputs and stream whole queries for wider inputs."""

from functools import lru_cache

import tilelang
import torch

from . import dma, repair, small_dma_mask, stream
from .query_layout import MAX_LAUNCH_ROWS, stream_group


@lru_cache(maxsize=64)
def _split_kernels(tokens, steps):
    splits = 16 // steps
    main = small_dma_mask.program(2048, steps, splits, tokens, fixed_grid=False)
    merge = dma.repair_merge(2048, splits, splits, steps, tokens)
    return tuple(tilelang.compile(fn, target="ascend", execution_backend="cython") for fn in (main, merge))


@lru_cache(maxsize=64)
def _stream_kernel(tokens, group, topk):
    return tilelang.compile(stream.program(topk, group, tokens), target="ascend", execution_backend="cython")


@lru_cache(maxsize=16)
def _repair_kernel(tokens, stable_only=False, topk=2048, return_lse=False, causal=True):
    # TVM FFI launches on the current Torch NPU stream. Its launch check is
    # independent of thread-local ACL errors left by HCCL topology discovery.
    return tilelang.compile(
        repair.repair(topk, tokens, stable_only, return_lse=return_lse, causal=causal),
        target="ascend",
        execution_backend="tvm_ffi" if return_lse and not causal else "cython",
    )


class GeneralQSFA:
    def __init__(self, q, idx, tokens, counts, *, stable_only=False, return_lse=False, causal=True):
        rows = q.shape[0]
        self.tokens = tokens
        self.topk = idx.shape[-1]
        self.stable_only = stable_only or return_lse or not causal
        self.out = q.new_empty((rows, 64, 512))
        self.lse = q.new_empty((rows, 64, 1), dtype=torch.float32) if return_lse else None
        self.chunk_rows = MAX_LAUNCH_ROWS // tokens * tokens if tokens else MAX_LAUNCH_ROWS
        self.metadata = []
        if not tokens:
            # Build the row map once from CPU scheduler counts. Recompute the visible
            # lengths on device at every replay because the caller can change KV lengths.
            owners = torch.arange(len(counts), dtype=torch.int32, device="cpu").repeat_interleave(
                torch.tensor(counts, device="cpu")
            )
            offsets = None
            if causal:
                offsets = torch.tensor(
                    [pos + 1 - count for count in counts for pos in range(count)], dtype=torch.int32, device="cpu"
                )
            for first in range(0, rows, self.chunk_rows):
                owner = owners[first : first + self.chunk_rows]
                meta = idx.new_empty(2 * len(owner))
                meta[: len(owner)].copy_(owner)
                offset = None if offsets is None else offsets[first : first + len(owner)].to(idx.device)
                self.metadata.append((meta, offset))

        # For narrow launches, divide the 16 sparse KV tiles per query across
        # cores. Divisor steps make the last block finish on a tile boundary.
        if self.stable_only:
            self.main = _repair_kernel(tokens, True, self.topk, return_lse, causal)
            if not return_lse:
                self.flags = idx.new_empty((min(rows, self.chunk_rows), 2))
        elif rows < 32 and self.topk == 2048:
            self.steps = min(16, 1 << ((rows + 1) // 2 - 1).bit_length())
            splits = 16 // self.steps
            self.main, self.merge = _split_kernels(tokens, self.steps)
            self.parts = q.new_empty((rows * splits * 64, 512), dtype=torch.float32)
            self.mass = q.new_empty((rows * splits, 64), dtype=torch.float32)
            self.flags = idx.new_empty((rows * splits, 2))
        else:
            self.steps = 0
            full_rows = min(rows, self.chunk_rows)
            tail_rows = rows % self.chunk_rows or full_rows
            self.stream_kernels = {
                n: _stream_kernel(tokens, stream_group(n), self.topk) for n in (full_rows, tail_rows)
            }
            self.merge = None if self.topk == 128 else _repair_kernel(tokens, topk=self.topk)
            self.flags = idx.new_empty((min(rows, self.chunk_rows), 2))

    def __call__(self, q, kv, idx, table, lens):
        packed = kv.view(torch.float32).view(-1, 164)
        for chunk, first in enumerate(range(0, q.shape[0], self.chunk_rows)):
            end = min(first + self.chunk_rows, q.shape[0])
            n = end - first
            if self.tokens:
                local_table = table[first // self.tokens : end // self.tokens]
                meta = lens[first // self.tokens : end // self.tokens]
            else:
                local_table = table
                meta, offset = self.metadata[chunk]
                torch.index_select(lens, 0, meta[:n], out=meta[n:])
                if offset is not None:
                    meta[n:].add_(offset)
            out = self.out[first:end].view(-1, 512)
            inputs = (q[first:end].view(-1, 576), packed, local_table, idx[first:end].view(n, self.topk), meta)
            if self.stable_only:
                aux = self.flags[:n] if self.lse is None else self.lse[first:end, :, 0]
                self.main(*inputs, out, aux)
            elif self.steps:
                self.main(*inputs, self.parts, self.mass, self.flags)
                self.merge(*inputs, out, self.parts, self.mass, self.flags)
            else:
                flags = self.flags[:n]
                self.stream_kernels[n](*inputs, out, flags)
                if self.merge is not None:
                    self.merge(*inputs, out, flags)
        return self.out if self.lse is None else (self.out, self.lse)
