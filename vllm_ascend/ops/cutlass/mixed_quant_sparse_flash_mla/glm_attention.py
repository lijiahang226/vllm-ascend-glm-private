# SPDX-License-Identifier: Apache-2.0
"""GLM bindings for the PR 149 CSA resolver and joint online attention."""

import catlass.tla as tla
import torch

from ..qsfa.qsfa_launch import launch_args
from . import mixed_quant_sparse_flash_mla_quant_mode2 as base
from .kernels import resolve_glm_dcp, resolve_model
from .qsmla_csa import glm_csa_kernel

_PAGE_SIZE = 128
_TOPK = 2048
_CHUNK_ROWS = 8192
_MARKER_WORDS = 8
_RESOLVER_OPTIONS = (False, False, False, False, False, False, False)
_EXECUTORS = {}


def launch_resolved(query, ori, cmp, desc, out, lse, scale, tiles, *, compile_only=False):
    """Descriptors contain the row IDs followed by one aligned marker per query."""
    rows = query.shape[0]
    want_lse = lse is not None
    aux = lse if want_lse else query.new_empty(1, dtype=torch.float32)
    options = (False, want_lse)
    args = (
        tla.Float32(scale),
        tla.Int32(rows),
        tla.Int32(tiles),
        tla.Int32(0),
        tla.Int32(1),
        tla.Int32(0),
        tla.Int64(_PAGE_SIZE * 656),
        tla.Int64(_PAGE_SIZE * 656),
    )
    executor, packet = launch_args(
        _EXECUTORS,
        (id(glm_csa_kernel), options),
        glm_csa_kernel,
        (query, ori.view(torch.uint8), cmp.view(torch.uint8), desc, out, aux),
        args,
        options,
        base.NPU_ARCH,
    )
    if not compile_only:
        executor(*packet, block_num=min(rows, base._cube_cores(query.device)))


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
    prefill=False,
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
    # PCP prefill rows can come from two noncontiguous spans of the same request.
    explicit_positions = query_positions is not None
    resolver = resolve_model
    resolver_options = _RESOLVER_OPTIONS
    if explicit_positions or not cmp_causal:
        resolver = resolve_glm_dcp
        resolver_options += (cmp_causal, explicit_positions)
    for start, stop, first_request, last_request, span in partitions:
        request_slice = slice(first_request, last_request)
        for lo in range(start, stop, _CHUNK_ROWS):
            hi = min(lo + _CHUNK_ROWS, stop)
            size = hi - lo
            desc = q.new_empty(size * (_PAGE_SIZE + slots + _MARKER_WORDS), dtype=torch.int32)
            resolver_tensors = (
                ori_table[request_slice],
                cmp_table[request_slice],
                indices[lo:hi],
                desc,
                ori_lengths[request_slice],
                cmp_lengths[request_slice],
                cmp_bytes,
            )
            if resolver is resolve_glm_dcp:
                resolver_tensors += (query_positions[lo:hi] if explicit_positions else ori_lengths,)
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
                _EXECUTORS,
                (id(resolver), str(q.device), resolver_options),
                resolver,
                resolver_tensors,
                tuple(map(tla.Int32, resolver_values)),
                resolver_options,
                base.NPU_ARCH,
            )
            if not compile_only:
                executor(*args, block_num=min(size, cores * 2))
            aux = lse[0, lo:hi] if want_lse else None
            launch_resolved(
                q[lo:hi], ori_bytes, cmp_bytes, desc, output[lo:hi], aux, scale, tiles, compile_only=compile_only
            )
            if want_lse and not compile_only:
                empty = (desc[: size * tiles * _PAGE_SIZE].view(size, -1) == -1).all(-1, keepdim=True)
                aux.masked_fill_(empty, 0.0 if cmp_causal else -torch.inf)
                if not cmp_causal:
                    output[lo:hi].masked_fill_(empty.unsqueeze(-1), 0)
    return output, lse
