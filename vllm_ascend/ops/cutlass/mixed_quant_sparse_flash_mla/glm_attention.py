# SPDX-License-Identifier: Apache-2.0
"""GLM bindings for the PR 149 CSA resolver and joint online attention."""

from contextlib import nullcontext
from types import SimpleNamespace

import torch

from .._launcher import compile_only as prepare_launches
from .._paged_kv import base_kv
from ..qsfa.kernels import CHUNK_ROWS, attend
from ..qsfa.qsfa_page_translation import TRAILER
from .kernels import resolve
from .runner import Runner

_PAGE_SIZE = 128
_MAX_TABLE_WIDTH = 8192
# Bound temporary per-row DCP tables to 16 MiB at the maximum width.
_DCP_ROWS = 256
_RUNNER = Runner(SimpleNamespace(kernel_id="catlass_dsl/glm_v5/mixed_quant_sparse_flash_mla/Ascend950"))


def launch_resolved(query, ori, cmp, desc, out, lse, scale, tiles, *, compile_only=False):
    """HiSparse supplies physical rows and a tile-count trailer for each query."""
    if desc.shape != (len(query), tiles * _PAGE_SIZE + TRAILER):
        raise ValueError("CSA requires a tile count after each row of physical indices")
    with prepare_launches() if compile_only else nullcontext():
        attend(query, ori.view(torch.uint8), desc, out, lse, scale, history=cmp.view(torch.uint8))


def _resolve_dcp(tables, lengths, idx, cu, first, span, pages, positions, cmp_causal):
    # A sharded history is already masked. Express each query as a one-row
    # request with its own causal end so the upstream resolver does not mask it twice.
    ot, ct = tables
    ol, cl = lengths
    rows = torch.arange(first, first + len(idx), device=idx.device, dtype=torch.int32)
    if span:
        req = rows // span
        rel = rows + 1 - (req + 1) * span
    else:
        req = torch.bucketize(rows, cu[1:], right=True, out_int32=True)
        rel = rows + 1 - cu.index_select(0, req + 1)
    window = ol.index_select(0, req)
    history = cl.index_select(0, req)
    window = window + rel if positions is None else torch.minimum(window, positions + 1)
    if cmp_causal:
        history = history + rel
    return resolve(
        ot.index_select(0, req),
        ct.index_select(0, req),
        idx,
        window.clamp_min(0),
        history.clamp_min(0),
        window,
        0,
        1,
        *pages,
    )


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
    query_starts=None,
    prefill=False,
    compile_only=False,
):
    rows, heads, _ = q.shape
    batch, ori_width = ori_table.shape
    cmp_width = cmp_table.shape[1]
    if (
        cmp_table.shape[0] != batch
        or not 1 <= ori_width <= _MAX_TABLE_WIDTH
        or not 1 <= cmp_width <= _MAX_TABLE_WIDTH
        or ori_lengths.shape != (batch,)
        or cmp_lengths.shape != (batch,)
    ):
        raise ValueError("CSA requires one nonempty page table and KV length per request in both banks")
    if (
        len(query_offsets) != batch + 1
        or not batch
        or query_offsets[0] != 0
        or query_offsets[-1] != rows
        or any(a > b for a, b in zip(query_offsets, query_offsets[1:]))
    ):
        raise ValueError("CSA query offsets must cover every row in request order")
    span = query_offsets[1]
    if any(offset != index * span for index, offset in enumerate(query_offsets)):
        span = 0
    output = q.new_empty((rows, heads, 512))
    lse = q.new_empty((1, rows, heads) if want_lse else (0,), dtype=torch.float32)
    dcp = query_positions is not None or not cmp_causal
    with prepare_launches() if compile_only else nullcontext():
        if not dcp and span:
            _RUNNER(
                q,
                ori,
                cmp,
                ori_table,
                cmp_table,
                indices,
                ori_lengths,
                cmp_lengths,
                None,
                output,
                lse,
                return_softmax_lse=want_lse,
                softmax_scale=scale,
            )
            return output, lse

        # Use the exact resolver and online kernel from Runner with the
        # scheduler's validated offsets. Avoid a per-layer device-to-host read.
        cu = ori_lengths if span else query_starts
        if cu is None:
            cu = torch.tensor(query_offsets, device=q.device, dtype=torch.int32)
        if not span and (cu.shape != (batch + 1,) or cu.dtype != torch.int32 or cu.device != q.device):
            raise ValueError("CSA requires INT32 query starts [B + 1] on the query device")
        cu = cu.contiguous()
        window = base_kv(ori).view(torch.uint8)
        history = base_kv(cmp).view(torch.uint8)
        pages = len(window), len(history)
        chunk = _DCP_ROWS if dcp else CHUNK_ROWS
        for start in range(0, rows, chunk):
            part = slice(start, start + chunk)
            if dcp:
                positions = query_positions[part] if query_positions is not None else None
                desc = _resolve_dcp(
                    (ori_table, cmp_table),
                    (ori_lengths, cmp_lengths),
                    indices[part],
                    cu,
                    start,
                    span,
                    pages,
                    positions,
                    cmp_causal,
                )
            else:
                desc = resolve(ori_table, cmp_table, indices[part], ori_lengths, cmp_lengths, cu, start, span, *pages)
            stats = lse[0, part] if want_lse else None
            attend(q[part], window, desc, output[part], stats, scale, history=history)
            if want_lse and not cmp_causal and not compile_only:
                # The upstream two-bank contract returns zero on empty rows.
                # An empty DCP shard must have zero mass during the LSE merge.
                empty = desc[:, :-TRAILER].eq(-1).all(-1, keepdim=True)
                stats.masked_fill_(empty, -torch.inf)
    return output, lse
