"""Bind PA128 score and TopK pipelines with reusable compiled artifacts."""

from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module
from itertools import accumulate
from threading import Lock

import catlass.tla as tla
import torch
import torch_npu  # noqa: F401

from vllm_ascend.ops.cutlass.compiler import compile_with_cache_lock

from ..launch import bind_launch
from . import CONTEXT_BUCKETS, host_variant
from .topk_radix import MAX_SHARE, N_BINS

HEADS = 32
DIM = 128
PAGE = 128
TOPK = 2048
AIC = 32
OPTION = "--npu-arch 3510"
_ARTIFACTS = {}
_COMPILE_LOCK = Lock()


def clear_cache():
    with _COMPILE_LOCK:
        _ARTIFACTS.clear()


@dataclass
class Prepared:
    launches: tuple
    indices: torch.Tensor
    values: torch.Tensor

    def __call__(self):
        for launch in self.launches:
            launch()
        return self.indices, self.values


def _kernel(module, entry):
    return getattr(import_module(f".{module}", package=__package__), entry)


def _view(tensor):
    return tla.from_dlpack(tensor, layout_tag=tla.arch.RowMajor)


def _views(inp, lengths):
    rows = inp["w"].size(0)
    physical_keys = inp["k"].size(0)
    paged_keys = inp["k"].ndim == 1
    dtype = tla.Float8E4M3FN

    def packed(name, tag, shape, dtype):
        return tla.from_dlpack(inp[name], layout_tag=tag, origin_shape=shape, element_type=dtype).mark_layout_dynamic()

    return (
        packed("q", tla.arch.RowMajor, (rows * HEADS, DIM), dtype),
        packed("k", tla.arch.RowMajor, inp["k"].shape, dtype)
        if paged_keys
        else packed("k", tla.arch.ColumnMajor, (DIM, physical_keys), dtype),
        packed("sq", tla.arch.RowMajorMxScaleA, (rows * HEADS, 4), tla.Float8E8M0),
        packed("sk", tla.arch.RowMajor, inp["sk"].shape, tla.Float8E8M0)
        if paged_keys
        else packed("sk", tla.arch.ColMajorMxScaleB, (4, physical_keys), tla.Float8E8M0),
        _view(inp["w"]).mark_layout_dynamic(),
        _view(inp["table"]).mark_layout_dynamic(),
        _view(lengths),
        _view(inp["scores"]).mark_layout_dynamic(),
    )


def _bind(kernel, views, config, blocks, device, extra=()):
    # Dynamic tensor descriptors and runtime batch counts keep B and the
    # actual Q/K lengths out of the artifact key.
    views = tuple(view.mark_layout_dynamic() for view in views)
    cache_key = (id(kernel), device, config, extra)
    with _COMPILE_LOCK:
        artifact = _ARTIFACTS.get(cache_key)
        if artifact is None:
            artifact = compile_with_cache_lock(kernel, *views, *config, *extra, options=OPTION)
            _ARTIFACTS[cache_key] = artifact
    return bind_launch(artifact, views, block_num=blocks, stream=torch.npu.current_stream(device).npu_stream)


def _partition_pages(lengths, device):
    """Distribute the visible PA pages of variable-length decode evenly."""
    pages_per_request = [(length + PAGE - 1) // PAGE for length in lengths]
    total = sum(pages_per_request)
    lanes = [[] for _ in range(AIC)]
    consumed = lane = 0
    for request, pages in enumerate(pages_per_request):
        offset = 0
        while offset < pages:
            room = total * (lane + 1) // AIC - consumed
            if room == 0:
                lane += 1
                continue
            take = min(room, pages - offset)
            lanes[lane].append((request, offset, offset + take))
            offset += take
            consumed += take
    rounds = max(map(len, lanes))
    tasks = [lane[i] if i < len(lane) else (0, 0, 0) for i in range(rounds) for lane in lanes]
    return torch.tensor(tasks, dtype=torch.int32, device=device)


def visible_lengths(query_lengths, key_lengths):
    """Build the causal visible length for each packed query on the host."""
    return torch.cat([torch.arange(k - q + 1, k + 1, dtype=torch.int32) for q, k in zip(query_lengths, key_lengths)])


def score_columns(context):
    bucket = next(k for k in CONTEXT_BUCKETS if k >= context)
    return (bucket + PAGE - 1) // PAGE * PAGE


def _bind_pipeline(inp, s1, key_lengths, visible, output):
    """Bind the launches for a pure decode or split prefill batch."""
    batch = len(key_lengths)
    rows = batch * s1
    max_k = inp["scores"].size(1)
    long_context = max_k > 131072
    device = inp["q"].device
    ragged = len(set(key_lengths)) > 1
    uneven = AIC % batch != 0 if batch < AIC else batch % AIC != 0
    tile = 6 if s1 == 6 else 8
    shape = (PAGE, 6 if s1 == 6 else None, HEADS, DIM, tile, None)
    prefetch = long_context and batch >= 2 and s1 == 6
    plan = s1 == 6 and ragged
    partial = torch.empty((AIC, 2 * MAX_SHARE * N_BINS), dtype=torch.int32, device=device)
    lengths = (
        _partition_pages(key_lengths, device) if plan else torch.tensor(key_lengths, dtype=torch.int32, device=device)
    )

    page_strides = inp.get("page_strides")
    if s1 == 6 and not ragged and page_strides is None:
        if not long_context and batch <= 2:
            offsets = torch.zeros(rows, dtype=torch.int32, device=device)
            candidates = torch.empty((rows, MAX_SHARE * (3 * TOPK + 8)), dtype=torch.int32, device=device)
            views = (*_views(inp, lengths), *(_view(t) for t in (visible, offsets, partial, candidates, *output)))
            launch = _bind(_kernel("decode_128k_small", "qli_scores"), views, (*shape, max_k), AIC, device)
            return (launch,)

    if s1 != 6:
        score = "score_prefill"
        topk = "topk_prefill_long_context"
    else:
        score = "score_decode_prefetch" if prefetch else "score_decode"
        score += "_ragged" if plan else "_balanced" if uneven else ""
        topk = "topk_decode_long_context" if long_context and batch >= 5 else "topk_radix"

    if page_strides is not None:
        if score == "score_decode":
            shape = (*shape, 0)  # Disable the graph-only short-KV cutoff.
        shape = (*shape, *page_strides)
    score_launch = _bind(_kernel(score, "qli_scores"), _views(inp, lengths), shape, AIC, device)
    aiv = 48 if rows < 48 else 64
    candidate_shape = (rows, MAX_SHARE * (3 * TOPK + 8)) if aiv >= 2 * rows else (1, 8)
    candidates = torch.empty(candidate_shape, dtype=torch.int32, device=device)
    offsets = torch.zeros(rows, dtype=torch.int32, device=device)
    views = (
        _view(inp["scores"]).mark_layout_dynamic(),
        *(_view(t) for t in (visible, offsets, partial, candidates, *output)),
    )
    if topk == "topk_radix":
        filter_min_keys = 65536 if max_k == 131072 and 3 <= batch <= 10 else 262144
        topk_extra = (filter_min_keys, True, rows >= 64)
    elif topk == "topk_prefill_long_context":
        topk_extra = (True, rows >= 4096)
    else:
        topk_extra = (True, rows >= 64)
    topk_launch = _bind(_kernel(topk, "qli_topk"), views, (None, max_k, TOPK), aiv, device, topk_extra)
    return score_launch, topk_launch


def prepare(q, k, sq, sk, weights, block_table, *, query_lengths, key_lengths):
    """Prepare a QLI call over packed requests using host-known sequence lengths.

    Q/K are packed E4M3FN bytes. Scales are raw E8M0 bytes. The prepared call returns int32 indices and
    BF16 scores in two reusable [total_query_tokens, 2048] output tensors.
    """
    queries, keys = tuple(query_lengths), tuple(key_lengths)
    batch = len(queries)
    variant = host_variant(queries, keys)
    if variant is None:
        raise ValueError("unsupported PA128 host query and KV lengths")
    context = max(keys)
    width = q.size(1) if q.ndim == 2 else 0
    # The page table can contain padding beyond the longest active request.
    pages = int(block_table.size(1)) if block_table.ndim == 2 else 0
    min_pages = (context + PAGE - 1) // PAGE
    if pages < min_pages:
        raise ValueError("block_table must cover ceil(max(key_lengths)/128) pages")
    rows = sum(queries)
    paged_keys = k.ndim == 3
    if paged_keys and (
        variant != "decode"
        or k.shape[1:] != (PAGE, DIM)
        or sk.shape != (k.shape[0], PAGE, 4)
        or k.stride()[1:] != (DIM, 1)
        or sk.stride()[1:] != (4, 1)
        or k.stride(0) < PAGE * DIM
        or sk.stride(0) < PAGE * 4
    ):
        raise ValueError("strided PA128 K/scale pages require six-token decode and packed rows")
    physical_keys = k.size(0) * PAGE if paged_keys else (k.size(0) if k.ndim == 2 else 0)
    expected = (
        (q, (rows * HEADS, width), torch.uint8),
        (k, (k.size(0), PAGE, DIM) if paged_keys else (physical_keys, width), torch.uint8),
        (sq, (rows * HEADS, 4), torch.uint8),
        (sk, (k.size(0), PAGE, 4) if paged_keys else (physical_keys, 4), torch.uint8),
        (weights, (rows, HEADS), torch.float32),
        (block_table, (batch, pages), torch.int32),
    )
    if width != DIM or physical_keys == 0 or physical_keys % PAGE != 0:
        raise ValueError("expected E4M3FN storage and a page-aligned physical K pool")
    if q.device.type != "npu":
        raise ValueError("QLI requires Ascend NPU tensors")
    if any(
        t.shape != shape
        or t.dtype != dtype
        or t.device != q.device
        or (not t.is_contiguous() and not (paged_keys and (t is k or t is sk)))
        for t, shape, dtype in expected
    ):
        raise ValueError("incompatible shape, dtype, device or strides for packed QLI inputs")
    score_cols = score_columns(context)
    outputs = (
        torch.empty((rows, TOPK), dtype=torch.int32, device=q.device),
        torch.empty((rows, TOPK), dtype=torch.bfloat16, device=q.device),
    )
    inp = dict(q=q, k=k, sq=sq, sk=sk, w=weights, table=block_table)
    if paged_keys:
        inp["page_strides"] = (k.stride(0), sk.stride(0))
        inp["k"] = k.as_strided(((k.size(0) - 1) * k.stride(0) + PAGE * DIM,), (1,))
        inp["sk"] = sk.as_strided(((sk.size(0) - 1) * sk.stride(0) + PAGE * 4,), (1,))
    # Bound the full score matrix for the split path as in the upstream dispatch.
    split_prefill = context > 131072 and len(set(queries)) == 1 and rows * score_cols <= 16384 * 262144
    if variant == "decode" or split_prefill:
        inp["scores"] = torch.empty((rows, score_cols), dtype=torch.bfloat16, device=q.device)
        visible = visible_lengths(queries, keys).to(q.device)
        launches = _bind_pipeline(inp, queries[0], keys, visible, outputs)
    else:
        launches = (_bind_main_prefill(inp, queries, keys, outputs),)
    return Prepared(launches, *outputs)


def _bind_main_prefill(inp, queries, keys, output):
    from ..prefill import qli_v2_prefill_main

    device = inp["q"].device
    context = max(keys)
    cache_16k = context <= 16384
    score_cols = 16384 if cache_16k else (context + 32767) // 32768 * 32768
    inp["scores"] = torch.empty((AIC * 8, score_cols), dtype=torch.bfloat16, device=device)
    lengths = torch.tensor(keys, dtype=torch.int32, device=device)
    q_prefix = torch.tensor(tuple(accumulate(queries, initial=0)), dtype=torch.int32, device=device)
    views = (*_views(inp, lengths), *(_view(t) for t in (*output, q_prefix)))
    return _bind(qli_v2_prefill_main, views, (cache_16k,), AIC, device)
