"""Prepare the fixed-shape GLM QLI operator for repeated device launches."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from importlib import import_module
from itertools import accumulate, groupby

import catlass.tla as tla
import torch
import torch_npu  # noqa: F401

from vllm_ascend.ops.cutlass.compiler import compile_with_cache_lock

from ..pa128 import host_variant
from .kernels.topk_radix import MAX_SHARE, N_BINS

HEADS = 32
DIM = 128
PAGE = 128
TOPK = 2048
AIC = 32
CONTEXTS = (131072, 262144, 1_048_576)
OPTION = "--npu-arch 3510"


GRAPH_DECODE_QUERY_LEN = 6
GRAPH_DECODE_MAX_BATCH = 100
GRAPH_DECODE_MAX_PAGES = (max(CONTEXTS) + PAGE - 1) // PAGE
# The 950DT six-query graph favors the fused path up to 52 KV pages,
# including the cost of launching the inactive stages during replay.
GRAPH_DECODE_SHORT_KV_MAX = 52 * PAGE
_FUSED_QUERY_TILE = 2


@dataclass(frozen=True)
class GraphDecodeKernels:
    fused: Callable | None
    score: Callable
    topk: Callable
    causal_offsets: torch.Tensor
    block_offsets: torch.Tensor
    score_blocks: int


_EXTERNAL_CACHE: dict[tuple, GraphDecodeKernels] = {}


@dataclass(frozen=True)
class Chunk:
    batches: slice
    tokens: slice
    query_length: int
    key_lengths: tuple[int, ...]


@dataclass
class Stage:
    launches: tuple

    def __call__(self):
        for launch in self.launches:
            launch()


@dataclass
class Prepared:
    stages: list[Stage]
    indices: torch.Tensor
    values: torch.Tensor

    def __call__(self):
        for stage in self.stages:
            stage()
        return self.indices, self.values


def _kernel(module, entry):
    return getattr(import_module(f".kernels.{module}", package=__package__), entry)


def _view(tensor):
    return tla.from_dlpack(tensor, layout_tag=tla.arch.RowMajor)


def _views(inp, lengths, *, paged_keys=False):
    rows = inp["w"].size(0)
    physical_keys = inp["k"].size(0)
    dtype = {64: tla.Float4E2M1, 128: tla.Float8E4M3FN}[inp["q"].size(1)]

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


def _bind(kernel, views, config, blocks, extra=()):
    artifact = compile_with_cache_lock(kernel, *views, *config, *extra, options=OPTION)

    def launch():
        artifact(*views, block_num=blocks)

    return launch


def _key_storage(tensor, width):
    if tensor.is_contiguous():
        return tensor.view(-1, width)
    # Keep the page gaps in the device address range without packing or copying.
    length = (tensor.size(0) - 1) * tensor.stride(0) + PAGE * width
    return tensor.as_strided((length,), (1,))


def run_graph_decode(q, k, sq, sk, weights, block_table, key_lengths):
    """Run the external kernels for a uniform six-query decode graph."""
    batch, pages = block_table.shape
    rows = batch * GRAPH_DECODE_QUERY_LEN
    max_k = pages * PAGE
    device = q.device
    physical_pages = k.shape[0]
    if (
        not 1 <= batch <= GRAPH_DECODE_MAX_BATCH
        or not 1 <= pages <= GRAPH_DECODE_MAX_PAGES
        or q.shape != (rows * HEADS, DIM)
        or k.shape != (physical_pages, PAGE, DIM)
        or not physical_pages
        or k.stride()[1:] != (DIM, 1)
        or k.stride(0) < PAGE * DIM
        or sq.shape != (rows * HEADS, 4)
        or sk.shape != (physical_pages, PAGE, 4)
        or sk.stride()[1:] != (4, 1)
        or sk.stride(0) < PAGE * 4
        or any(t.dtype != torch.uint8 for t in (q, k, sq, sk))
        or weights.shape != (rows, HEADS)
        or weights.dtype != torch.float32
        or block_table.dtype != torch.int32
        or key_lengths.shape != (batch,)
        or key_lengths.dtype != torch.int32
        or k.device != device
        or sk.device != device
        or any(t.device != device or not t.is_contiguous() for t in (q, sq, weights, block_table, key_lengths))
    ):
        raise ValueError("invalid uniform six-query inputs for external QLI graph decode")

    paged_keys = not (k.is_contiguous() and sk.is_contiguous())
    key_stride, scale_stride = (k.stride(0), sk.stride(0)) if paged_keys else (0, 0)
    k, sk = _key_storage(k, DIM), _key_storage(sk, 4)
    stream = torch.npu.current_stream(device)
    cache_key = (stream, batch, pages, physical_pages, key_stride, scale_stride)
    kernels = _EXTERNAL_CACHE.get(cache_key)
    warming = kernels is None
    if kernels is None and torch.npu.is_current_stream_capturing():
        raise RuntimeError("external QLI graph decode must be warmed on the capture stream")

    # Model graph replay changes the contents of these inputs at stable addresses.
    # Use shape-dependent score partitioning and live lengths for its page limits.
    # TopK also masks each of the six rows by its own causal prefix.
    scores = torch.empty((rows, max_k), dtype=torch.bfloat16, device=device)
    indices = torch.empty((rows, TOPK), dtype=torch.int32, device=device)
    values = torch.empty((rows, TOPK), dtype=torch.bfloat16, device=device)
    aiv = 48 if rows < 48 else 64
    partial = torch.empty((AIC, 2 * MAX_SHARE * N_BINS), dtype=torch.int32, device=device)
    candidate_shape = (rows, MAX_SHARE * (3 * TOPK + 8)) if aiv >= 2 * rows else (1, 8)
    candidates = torch.empty(candidate_shape, dtype=torch.int32, device=device)

    # Cache artifacts and constants only. Q, weights, KV and graph-pool scratch
    # are bound per call, since two layers need not use the same addresses.
    if kernels is None:
        causal_offsets = torch.arange(GRAPH_DECODE_QUERY_LEN - 1, -1, -1, dtype=torch.int32, device=device)
        block_offsets = torch.zeros(rows, dtype=torch.int32, device=device)
    else:
        causal_offsets, block_offsets = kernels.causal_offsets, kernels.block_offsets
    visible = (key_lengths[:, None] - causal_offsets).clamp_min_(0).view(rows)
    score_views = _views(
        dict(q=q, k=k, sq=sq, sk=sk, w=weights, table=block_table, scores=scores), key_lengths, paged_keys=paged_keys
    )
    topk_views = (
        _view(scores).mark_layout_dynamic(),
        *(_view(t) for t in (visible, block_offsets, partial, candidates, indices, values)),
    )
    fused_views = (*score_views, *topk_views[-2:])
    if kernels is None:
        fused = None
        if paged_keys:
            # PA128 fused scoring assumes dense K and scale storage.
            score_kernel = _kernel("score_decode", "qli_scores")
            topk_kernel = _kernel("topk_radix", "qli_topk")
            score_args = (key_stride, scale_stride)
            topk_args = ()
        else:
            from ..pa128.score_decode import qli_scores
            from ..pa128.topk_radix import FILTER_MIN_KEYS, qli_topk

            score_kernel = qli_scores
            topk_kernel = qli_topk
            score_args = (GRAPH_DECODE_SHORT_KV_MAX,)
            topk_args = (FILTER_MIN_KEYS, True, False, GRAPH_DECODE_QUERY_LEN, GRAPH_DECODE_SHORT_KV_MAX)
            fused = compile_with_cache_lock(
                _kernel("score_decode_b1", "qli_scores"),
                *fused_views,
                PAGE,
                GRAPH_DECODE_QUERY_LEN,
                HEADS,
                DIM,
                _FUSED_QUERY_TILE,
                batch,
                max_k,
                TOPK,
                GRAPH_DECODE_SHORT_KV_MAX,
                options=OPTION,
            )
        score = compile_with_cache_lock(
            score_kernel,
            *score_views,
            PAGE,
            GRAPH_DECODE_QUERY_LEN,
            HEADS,
            DIM,
            GRAPH_DECODE_QUERY_LEN,
            batch,
            *score_args,
            options=OPTION,
        )
        topk = compile_with_cache_lock(topk_kernel, *topk_views, rows, max_k, TOPK, *topk_args, options=OPTION)
        score_blocks = int(torch.npu.get_device_properties(device).cube_core_num)
        kernels = GraphDecodeKernels(fused, score, topk, causal_offsets, block_offsets, score_blocks)

    if kernels.fused is not None:
        kernels.fused(*fused_views, block_num=min(kernels.score_blocks, rows // _FUSED_QUERY_TILE))
    kernels.score(*score_views, block_num=kernels.score_blocks)
    kernels.topk(*topk_views, block_num=aiv)
    if warming:
        _EXTERNAL_CACHE[cache_key] = kernels
    return indices, values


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


def bind_chunk(inp, chunk, visible, output, scores, context, *, mixed):
    """Compile the tuned path for one contiguous group of requests."""
    batch = len(chunk.key_lengths)
    s1 = chunk.query_length
    rows = batch * s1
    max_k = inp["table"].size(1) * PAGE
    device = inp["q"].device
    heads = slice(chunk.tokens.start * HEADS, chunk.tokens.stop * HEADS)
    payload = dict(
        inp,
        q=inp["q"][heads],
        sq=inp["sq"][heads],
        w=inp["w"][chunk.tokens],
        table=inp["table"][chunk.batches],
        scores=scores[:rows],
    )
    visible = visible[chunk.tokens]
    output = tuple(t[chunk.tokens] for t in output)
    uneven = AIC % batch != 0 if batch < AIC else batch % AIC != 0
    tile = 6 if s1 == 6 else 8
    shape = (PAGE, s1, HEADS, DIM, tile, batch)
    long_context = context != 131072
    prefetch = long_context and batch >= 2 and s1 == 6
    plan = s1 == 6 and len(set(chunk.key_lengths)) > 1
    partial = torch.empty((AIC, 2 * MAX_SHARE * N_BINS), dtype=torch.int32, device=device)
    lengths = (
        _partition_pages(chunk.key_lengths, device)
        if plan
        else torch.tensor(chunk.key_lengths, dtype=torch.int32, device=device)
    )

    if s1 == 2048 and context == 131072 and not mixed:
        payload["scores"] = torch.empty((AIC * tile, max_k), dtype=torch.bfloat16, device=device)
        views = (*_views(payload, lengths), *(_view(t) for t in (visible, *output)))
        launch = _bind(_kernel("prefill_128k", "qli_fused"), views, (*shape, max_k), AIC)
        return Stage((launch,))

    # The mixed small-decode barrier has stalled readback on this DSL build.
    topk_extra = ()
    if s1 == 2048:
        score = "score_prefill_128k_mixed" if context == 131072 else "score_prefill"
        topk = "topk_prefill_long_context" if long_context else "topk_radix"
    else:
        score = "score_decode_prefetch" if prefetch else "score_decode"
        score += "_ragged" if plan else "_balanced" if uneven else ""
        topk = "topk_radix"
        if long_context and batch >= 5:
            topk = "topk_decode_long_context"
        elif context == 131072 and 3 <= batch <= 10:
            topk_extra = (65536,)

    if score == "score_decode":
        shape = (*shape, 0, 0)
    score_launch = _bind(_kernel(score, "qli_scores"), _views(payload, lengths), shape, AIC)
    aiv = 48 if rows < 48 else 64
    candidate_shape = (rows, MAX_SHARE * (3 * TOPK + 8)) if aiv >= 2 * rows else (1, 8)
    candidates = torch.empty(candidate_shape, dtype=torch.int32, device=device)
    offsets = torch.zeros(rows, dtype=torch.int32, device=device)
    views = (
        _view(payload["scores"]).mark_layout_dynamic(),
        *(_view(t) for t in (visible, offsets, partial, candidates, *output)),
    )
    topk_launch = _bind(_kernel(topk, "qli_topk"), views, (rows, max_k, TOPK), aiv, topk_extra)
    return Stage((score_launch, topk_launch))


def prepare(q, k, sq, sk, weights, block_table, *, query_lengths, key_lengths):
    """Prepare a QLI call over packed requests using host-known sequence lengths.

    Q/K are packed uint8 storage for E2M1 (64 bytes) or E4M3FN (128 bytes).
    Scales are raw E8M0 bytes. The prepared call returns int32 indices and
    BF16 scores in two reusable [total_query_tokens, 2048] output tensors.
    """
    queries, keys = tuple(query_lengths), tuple(key_lengths)
    width = q.size(1) if q.ndim == 2 else 0
    if width == DIM and host_variant(queries, keys) is not None:
        from ..pa128.operator import prepare as prepare_pa128

        return prepare_pa128(q, k, sq, sk, weights, block_table, query_lengths=queries, key_lengths=keys)

    batch = len(queries)
    context = max(keys, default=0)
    if len(keys) != batch or not 1 <= batch <= 100 or context not in CONTEXTS:
        raise ValueError(f"expected B=1..100 and maximum S2 in {CONTEXTS}")
    if any(n not in (6, 2048) for n in queries) or queries.count(2048) > 1:
        raise ValueError("expected 6-token decode and at most one 2,048-token prefill")
    if context == max(CONTEXTS) and any(n != GRAPH_DECODE_QUERY_LEN for n in queries):
        raise ValueError("1M external QLI supports only uniform six-query decode")
    if any(k_len < q_len for q_len, k_len in zip(queries, keys)):
        raise ValueError("each KV length must cover its query length")
    cu = tuple(accumulate(queries, initial=0))
    pages = (context + PAGE - 1) // PAGE
    rows = cu[-1]
    physical_keys = k.size(0) if k.ndim == 2 else 0
    expected = (
        (q, (rows * HEADS, width), torch.uint8),
        (k, (physical_keys, width), torch.uint8),
        (sq, (rows * HEADS, 4), torch.uint8),
        (sk, (physical_keys, 4), torch.uint8),
        (weights, (rows, HEADS), torch.float32),
        (block_table, (batch, pages), torch.int32),
    )
    if width not in (64, 128) or physical_keys == 0 or physical_keys % PAGE != 0:
        raise ValueError("expected E2M1/E4M3FN storage and a page-aligned physical K pool")
    if q.device.type != "npu":
        raise ValueError("QLI requires Ascend NPU tensors")
    if any(
        t.shape != shape or t.dtype != dtype or t.device != q.device or not t.is_contiguous()
        for t, shape, dtype in expected
    ):
        raise ValueError("incompatible shape, dtype, device or strides for packed QLI inputs")
    mixed = 6 in queries and 2048 in queries
    chunks = []
    start = 0
    for s1, group in groupby(queries):
        stop = start + sum(1 for _ in group)
        chunks.append(Chunk(slice(start, stop), slice(cu[start], cu[stop]), s1, keys[start:stop]))
        start = stop
    score_rows = max(
        (
            c.tokens.stop - c.tokens.start
            for c in chunks
            if not (c.query_length == 2048 and context == 131072 and not mixed)
        ),
        default=0,
    )
    scores = torch.empty((score_rows, pages * PAGE), dtype=torch.bfloat16, device=q.device)
    outputs = (
        torch.empty((rows, TOPK), dtype=torch.int32, device=q.device),
        torch.empty((rows, TOPK), dtype=torch.bfloat16, device=q.device),
    )
    visible = visible_lengths(queries, keys).to(q.device)
    inp = dict(q=q, k=k, sq=sq, sk=sk, w=weights, table=block_table)
    stages = [bind_chunk(inp, c, visible, outputs, scores, context, mixed=mixed) for c in chunks]
    return Prepared(stages, *outputs)
