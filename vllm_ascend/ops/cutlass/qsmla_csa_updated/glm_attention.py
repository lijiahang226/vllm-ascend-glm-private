"""Launch updated CATLASS CSA directly on GLM's 656-byte KV records."""

import catlass.tla as tla
import torch

from . import mixed_quant_sparse_flash_mla_quant_mode2 as base
from .csa_flat_binding import launch_args
from .qsmla_csa import csa_kernel
from .resolver import resolve_model

_PAGE_SIZE = 128
_TOPK = 2048
_CHUNK_ROWS = 8192
_RESOLVER_OPTIONS = (False, False, False, False, False, False, False)


def _query_partitions(offsets, rows, batch):
    if (
        len(offsets) != batch + 1
        or not batch
        or offsets[0] != 0
        or offsets[-1] != rows
        or any(start > stop for start, stop in zip(offsets, offsets[1:]))
    ):
        raise ValueError("CSA query offsets must cover every row in request order")
    span = offsets[1]
    if span and all(offset == index * span for index, offset in enumerate(offsets)):
        yield 0, rows, 0, batch, span
    else:
        for index, (start, stop) in enumerate(zip(offsets, offsets[1:])):
            if start < stop:
                yield start, stop, index, index + 1, stop - start


def attention(
    q,
    ori,
    cmp,
    ori_table,
    cmp_table,
    indices,
    ori_lengths,
    cmp_lengths,
    query_offsets,
    *,
    scale,
    want_lse=False,
    cmp_causal=True,
    query_positions=None,
    compile_only=False,
):
    rows, heads, _ = q.shape
    batch, ori_width = ori_table.shape
    cmp_width = cmp_table.shape[1]
    if (
        cmp_table.shape[0] != batch
        or not 1 <= ori_width <= 8192
        or not 1 <= cmp_width <= 8192
        or ori_lengths.shape != (batch,)
        or cmp_lengths.shape != (batch,)
    ):
        raise ValueError("CSA requires one nonempty page table and KV length per request in both banks")
    partitions = tuple(_query_partitions(query_offsets, rows, batch))
    output = q.new_empty((rows, heads, 512))
    lse = q.new_empty((1, rows, heads) if want_lse else (0,), dtype=torch.float32)
    ori_bytes = ori.view(torch.uint8)
    cmp_bytes = cmp.view(torch.uint8)
    slots = min(_TOPK, cmp_width * _PAGE_SIZE)
    tiles = 1 + slots // _PAGE_SIZE
    cores = base._cube_cores(q.device)
    dummy = None if want_lse else base._dummy(q.device, torch.float32)
    attention_options = (False, bool(want_lse), base._MODE2_GLM_FP32)
    # PCP prefill rows can come from two noncontiguous spans of the same request.
    explicit_positions = query_positions is not None
    resolver_options = (*_RESOLVER_OPTIONS, cmp_causal, explicit_positions)
    for start, stop, first_request, last_request, span in partitions:
        request_slice = slice(first_request, last_request)
        for lo in range(start, stop, _CHUNK_ROWS):
            hi = min(lo + _CHUNK_ROWS, stop)
            size = hi - lo
            desc = q.new_empty((size, _PAGE_SIZE + slots), dtype=torch.int32)
            resolver_tensors = (
                ori_table[request_slice],
                cmp_table[request_slice],
                indices[lo:hi],
                desc,
                ori_lengths[request_slice],
                cmp_lengths[request_slice],
                cmp_bytes,
                query_positions[lo:hi] if explicit_positions else ori_lengths,
            )
            resolver_values = (
                size,
                last_request - first_request,
                lo - start,
                span,
                span,
                0,
                ori_width,
                cmp_width,
                ori.shape[0],
                cmp.shape[0],
                slots,
            )
            executor, args = launch_args(
                base._EXECUTOR_CACHE,
                (id(resolve_model), str(q.device), resolver_options),
                resolve_model,
                resolver_tensors,
                tuple(map(tla.Int32, resolver_values)),
                resolver_options,
                base.NPU_ARCH,
            )
            if not compile_only:
                executor(*args, block_num=min(size, cores * 2))
            aux = lse[0, lo:hi] if want_lse else dummy
            executor, args = launch_args(
                base._EXECUTOR_CACHE,
                (id(csa_kernel), str(q.device), attention_options),
                csa_kernel,
                (q[lo:hi], ori_bytes, cmp_bytes, desc, output[lo:hi], aux),
                (tla.Float32(scale), *map(tla.Int32, (size, tiles, 0, 1, 0))),
                attention_options,
                base.NPU_ARCH,
            )
            if not compile_only:
                executor(*args, block_num=min(size, cores))
            if want_lse and not compile_only:
                empty = (desc == -1).all(-1, keepdim=True)
                aux.masked_fill_(empty, 0.0 if cmp_causal else -torch.inf)
                if not cmp_causal:
                    output[lo:hi].masked_fill_(empty.unsqueeze(-1), 0)
    return output, lse
