"""Bind PA128 score and TopK pipelines with reusable compiled artifacts."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from importlib import import_module
from threading import Lock

import catlass.tla as tla
import torch
import torch_npu  # noqa: F401
from vllm.logger import logger

from vllm_ascend.ops.cutlass.compiler import compile_with_cache_lock

from ..launch import bind_launch
from . import CONTEXT_BUCKETS, decode_plan, host_variant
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
        _GRAPH_DECODE_KERNELS.clear()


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
    physical_keys = inp.get("physical_keys", inp["k"].size(0))
    dtype = tla.Float8E4M3FN

    def packed(name, tag, shape, dtype):
        return tla.from_dlpack(inp[name], layout_tag=tag, origin_shape=shape, element_type=dtype).mark_layout_dynamic()

    return (
        packed("q", tla.arch.RowMajor, (rows * HEADS, DIM), dtype),
        packed(
            "k",
            tla.arch.RowMajor if inp.get("key_page_stride", 0) else tla.arch.ColumnMajor,
            inp["k"].shape if inp.get("key_page_stride", 0) else (DIM, physical_keys),
            dtype,
        ),
        packed("sq", tla.arch.RowMajorMxScaleA, (rows * HEADS, 4), tla.Float8E8M0),
        packed(
            "sk",
            tla.arch.RowMajor if inp.get("key_page_stride", 0) else tla.arch.ColMajorMxScaleB,
            inp["sk"].shape if inp.get("key_page_stride", 0) else (4, physical_keys),
            tla.Float8E8M0,
        ),
        _view(inp["w"]).mark_layout_dynamic(),
        _view(inp["table"]).mark_layout_dynamic(),
        _view(lengths),
        _view(inp["scores"]).mark_layout_dynamic(),
    )


def _get_dynamic_artifact(kernel, views, config, device, extra=()):
    """Cache a kernel specialized by compile-time options for dynamic views."""
    cache_key = (id(kernel), device, config, extra)
    with _COMPILE_LOCK:
        artifact = _ARTIFACTS.get(cache_key)
        if artifact is None:
            artifact = compile_with_cache_lock(kernel, *views, *config, *extra, options=OPTION)
            _ARTIFACTS[cache_key] = artifact
    return artifact


def _bind(kernel, views, config, blocks, device, extra=()):
    views = tuple(view.mark_layout_dynamic() for view in views)
    artifact = _get_dynamic_artifact(kernel, views, config, device, extra)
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


def _decode_tile_rows(query_len: int) -> int:
    # Each AIV reduces half the query rows in the score tile.
    return next(tile for tile in (6, 4, 2) if query_len % tile == 0)


def _padded_decode_inputs(batch: int, query_len: int, *inputs: torch.Tensor):
    """Prepend one row per request so the real rows retain their causal positions."""
    sources = tuple(tensor.reshape(batch, query_len, -1) for tensor in inputs)
    padded = tuple(source.new_empty((batch, query_len + 1, source.shape[-1])) for source in sources)

    def pack():
        for source, target in zip(sources, padded):
            target[:, :1].copy_(source[:, :1])
            target[:, 1:].copy_(source)

    return tuple(target.view(-1, tensor.shape[-1]) for target, tensor in zip(padded, inputs)), pack


def score_columns(context):
    bucket = next(k for k in CONTEXT_BUCKETS if k >= context)
    return (bucket + PAGE - 1) // PAGE * PAGE


def _pipeline_variants(s1, batch, max_k, ragged, strided, *, decode):
    """Share kernel and constexpr selection between startup and live binds."""
    rows = batch * s1
    long_context = max_k > 131072
    six_row_decode = decode and s1 == 6
    if six_row_decode and not ragged and not strided and not long_context and batch <= 2:
        return "decode_128k_small", None, ()

    if decode:
        score = "score_decode"
        if six_row_decode:
            uneven = AIC % batch != 0 if batch < AIC else batch % AIC != 0
            if long_context and batch >= 2:
                score += "_prefetch"
            score += "_ragged" if ragged else "_balanced" if uneven else ""
        topk = "topk_decode_long_context" if long_context and batch >= 5 else "topk_radix"
    else:
        score = "score_prefill"
        topk = "topk_prefill_long_context"

    if topk == "topk_radix":
        filter_min_keys = 65536 if max_k == 131072 and 3 <= batch <= 10 else 262144
        topk_extra = (filter_min_keys, True, rows >= 64)
    elif topk == "topk_prefill_long_context":
        topk_extra = (True, rows >= 4096)
    else:
        topk_extra = (True, rows >= 64)
    return score, topk, topk_extra


def decode_warmup_lengths(query_len: int, max_batch: int, capacity: int, *, strided: bool):
    """Cover host decode specializations for one device and K/scale stride pair."""
    packed = query_len + query_len % 2
    candidates = []
    for bucket in CONTEXT_BUCKETS:
        length = min(bucket, capacity)
        if length < query_len:
            break
        columns = score_columns(length)
        for batch in range(1, max_batch + 1):
            # Stop at the same host dispatch limit as live requests.
            keys = (length,) * batch
            if host_variant((query_len,) * batch, keys) != "decode":
                break
            for ragged in (False, True):
                if ragged and (batch == 1 or length == query_len):
                    continue
                score, topk, extra = _pipeline_variants(packed, batch, columns, ragged, strided, decode=True)
                # Only the fused small-batch score specializes on the KV bucket.
                variants = {(score, columns if topk is None else None)}
                if topk is not None:
                    variants.add((topk, columns, extra))
                candidates.append((variants, (*keys[:-1], length - 1) if ragged else keys))
        if length == capacity:
            break
    # A score variant may be shared across KV buckets. Prefer representatives
    # covering two new artifacts, keeping the smaller buckets and batches first.
    seen = set()
    while candidates:
        variants, keys = max(candidates, key=lambda case: len(case[0] - seen))
        if variants <= seen:
            break
        seen.update(variants)
        yield keys


def _bind_pipeline(inp, s1, key_lengths, visible, output, *, decode):
    """Bind the launches for a pure decode or split prefill batch."""
    batch = len(key_lengths)
    rows = batch * s1
    max_k = inp["scores"].size(1)
    device = inp["q"].device
    ragged = len(set(key_lengths)) > 1
    tile = _decode_tile_rows(s1) if decode else 8
    shape = (PAGE, s1 if decode else None, HEADS, DIM, tile, None)
    key_page_stride = inp.get("key_page_stride", 0)
    scale_page_stride = inp.get("scale_page_stride", 0)
    score, topk, topk_extra = _pipeline_variants(s1, batch, max_k, ragged, bool(key_page_stride), decode=decode)
    plan = decode and s1 == 6 and ragged
    partial = torch.empty((AIC, 2 * MAX_SHARE * N_BINS), dtype=torch.int32, device=device)
    lengths = (
        _partition_pages(key_lengths, device) if plan else torch.tensor(key_lengths, dtype=torch.int32, device=device)
    )

    if topk is None:
        offsets = torch.zeros(rows, dtype=torch.int32, device=device)
        candidates = torch.empty((rows, MAX_SHARE * (3 * TOPK + 8)), dtype=torch.int32, device=device)
        views = (*_views(inp, lengths), *(_view(t) for t in (visible, offsets, partial, candidates, *output)))
        launch = _bind(_kernel(score, "qli_scores"), views, (*shape, max_k), AIC, device)
        return (launch,)

    score_config = (*shape, key_page_stride, scale_page_stride) if key_page_stride else shape
    score_launch = _bind(_kernel(score, "qli_scores"), _views(inp, lengths), score_config, AIC, device)
    aiv = 48 if rows < 48 else 64
    candidate_shape = (rows, MAX_SHARE * (3 * TOPK + 8)) if aiv >= 2 * rows else (1, 8)
    candidates = torch.empty(candidate_shape, dtype=torch.int32, device=device)
    offsets = torch.zeros(rows, dtype=torch.int32, device=device)
    views = (
        _view(inp["scores"]).mark_layout_dynamic(),
        *(_view(t) for t in (visible, offsets, partial, candidates, *output)),
    )
    topk_launch = _bind(_kernel(topk, "qli_topk"), views, (None, max_k, TOPK), aiv, device, topk_extra)
    return score_launch, topk_launch


def prepare(
    q,
    k,
    sq,
    sk,
    weights,
    block_table,
    *,
    query_lengths,
    key_lengths,
    decode: bool,
    key_page_stride=0,
    scale_page_stride=0,
    physical_pages=None,
):
    """Prepare a QLI call over packed requests using host-known sequence lengths.

    Q/K are packed E4M3FN bytes. Scales are raw E8M0 bytes. Decode accepts a
    physical page stride for K and its scales. The prepared call returns int32
    indices and BF16 scores in two reusable [total_query_tokens, 2048] tensors.
    """
    queries, keys = tuple(query_lengths), tuple(key_lengths)
    batch = len(queries)
    context = max(keys, default=0)
    if len(keys) != batch or not 1 <= batch <= 100 or not 0 < context <= CONTEXT_BUCKETS[-1]:
        raise ValueError(f"expected B=1..100 and maximum KV length in [1, {CONTEXT_BUCKETS[-1]}]")
    s1 = queries[0]
    if s1 <= 0 or any(n != s1 for n in queries) or (not decode and (s1 < 256 or s1 % 8 or context <= 131072)):
        raise ValueError("expected uniform decode or equal-length split prefill with KV above 131072")
    if any(k_len < q_len for q_len, k_len in zip(queries, keys)):
        raise ValueError("each KV length must cover its query length")
    strided_pages = bool(key_page_stride or scale_page_stride)
    if strided_pages:
        if (
            not decode
            or not key_page_stride
            or not scale_page_stride
            or not physical_pages
            or key_page_stride < PAGE * DIM
            or scale_page_stride < PAGE * 4
        ):
            raise ValueError("strided K pages require uniform decode and page-sized K/scale strides")
    width = q.size(1) if q.ndim == 2 else 0
    # The page table can contain padding beyond the longest active request.
    pages = int(block_table.size(1)) if block_table.ndim == 2 else 0
    min_pages = (context + PAGE - 1) // PAGE
    if pages < min_pages:
        raise ValueError("block_table must cover ceil(max(key_lengths)/128) pages")
    rows = batch * s1
    physical_keys = physical_pages * PAGE if strided_pages else (k.size(0) if k.ndim == 2 else 0)
    if strided_pages:
        expected_k_shape = ((physical_pages - 1) * key_page_stride + PAGE * DIM,)
        expected_sk_shape = ((physical_pages - 1) * scale_page_stride + PAGE * 4,)
    else:
        expected_k_shape = (physical_keys, width)
        expected_sk_shape = (physical_keys, 4)
    expected = (
        (q, (rows * HEADS, width), torch.uint8),
        (k, expected_k_shape, torch.uint8),
        (sq, (rows * HEADS, 4), torch.uint8),
        (sk, expected_sk_shape, torch.uint8),
        (weights, (rows, HEADS), torch.float32),
        (block_table, (batch, pages), torch.int32),
    )
    if width != DIM or physical_keys == 0 or physical_keys % PAGE != 0:
        raise ValueError("expected E4M3FN storage and a page-aligned physical K pool")
    if q.device.type != "npu":
        raise ValueError("QLI requires Ascend NPU tensors")
    if any(
        t.shape != shape or t.dtype != dtype or t.device != q.device or not t.is_contiguous()
        for t, shape, dtype in expected
    ):
        raise ValueError("incompatible shape, dtype, device or strides for packed QLI inputs")
    pack = None
    query_len = s1
    if decode and s1 % 2:
        (q, sq, weights), pack = _padded_decode_inputs(batch, s1, q, sq, weights)
        s1 += 1
    # Score rows address logical keys independently of padded PA tables.
    packed_rows = batch * s1
    score_cols = score_columns(context)
    scores = torch.empty((packed_rows, score_cols), dtype=torch.bfloat16, device=q.device)
    outputs = (
        torch.empty((packed_rows, TOPK), dtype=torch.int32, device=q.device),
        torch.empty((packed_rows, TOPK), dtype=torch.bfloat16, device=q.device),
    )
    visible = visible_lengths((s1,) * batch, keys).to(q.device)
    inp = dict(
        q=q,
        k=k,
        sq=sq,
        sk=sk,
        w=weights,
        table=block_table,
        scores=scores,
        physical_keys=physical_keys,
        key_page_stride=key_page_stride,
        scale_page_stride=scale_page_stride,
    )
    launches = _bind_pipeline(inp, s1, keys, visible, outputs, decode=decode)
    if pack is None:
        return Prepared(launches, *outputs)

    indices = outputs[0].new_empty((rows, TOPK))
    values = outputs[1].new_empty((rows, TOPK))

    def unpack():
        for result, packed in zip((indices, values), outputs):
            result.view(batch, query_len, TOPK).copy_(packed.view(batch, s1, TOPK)[:, 1:])

    return Prepared((pack, *launches, unpack), indices, values)


_GRAPH_DECODE_KERNELS: dict[tuple, tuple] = {}
_GRAPH_MAX_BATCH = 100


@dataclass
class _DecodePlanner:
    packed_rows: int
    tile: int
    slots: int
    causal_offsets: torch.Tensor | None = None
    kernel: Callable | None = None

    def build(self, lengths, stream):
        if self.slots:
            visible = lengths.new_empty((lengths.numel() * self.packed_rows // self.tile, self.tile))
            tasks = lengths.new_empty((self.slots, decode_plan.TASK_FIELDS))
            row_map = lengths.new_empty((decode_plan.ROW_HEADER + visible.numel(),))
            views = tuple(_view(t).mark_layout_dynamic() for t in (lengths, visible, tasks, row_map))
            if self.kernel is None:
                # Only the first (warmup) call can reach compilation.
                self.kernel = _get_dynamic_artifact(decode_plan.qli_decode_plan, views, (PAGE,), lengths.device)
            self.kernel(*views, block_num=1, stream=stream.npu_stream)
            return visible.view(-1), tasks, row_map
        if self.causal_offsets is None:
            self.causal_offsets = torch.arange(self.packed_rows - 1, -1, -1, dtype=torch.int32, device=lengths.device)
        return (lengths[:, None] - self.causal_offsets).clamp_min_(0).view(-1), lengths, None


def _plan_slots(tiles: int, blocks: int) -> int:
    # At least half a wave remains available for long requests even when
    # the number of query tiles reaches or exceeds the hardware core count.
    rounds = (tiles + blocks // 2 - 1) // blocks + 1
    slots = rounds * blocks
    if tiles > decode_plan.MAX_TILES or slots > decode_plan.MAX_TASKS:
        logger.warning_once("CATLASS QLI page plan exceeds UB capacity. Using the regular PA128 scorer.")
        return 0
    return slots


def run_graph_decode(
    q, k, weights, sq, sk, block_table, key_lengths, *, plan_cache=None, allow_fallback=False, fp32_qk=False
):
    """Run PA128 with live length and page-table tensors bound to replay.

    A plan_cache belongs to one graph forward and is shared by its indexer
    layers. Eager callers pass None and keep the direct length-based scorer.
    fp32_qk uses the PCP split-M reduction and the prefill tie order.
    """
    batch, pages = block_table.shape
    device = q.device
    if (
        not 1 <= batch <= _GRAPH_MAX_BATCH
        or not 1 <= pages <= CONTEXT_BUCKETS[-1] // PAGE
        or q.shape[1:] != (HEADS, DIM)
        or not q.shape[0]
        or q.shape[0] % batch
        or not k.shape[0]
        or key_lengths.shape != (batch,)
        or key_lengths.dtype != torch.int32
        or any(t.device != device for t in (k, weights, sq, sk, block_table, key_lengths))
    ):
        if allow_fallback:
            return None
        raise ValueError("invalid uniform-query inputs for PA128 QLI graph decode")

    query_len = q.shape[0] // batch
    packed_query_len = query_len + query_len % 2
    rows = batch * packed_query_len
    physical_pages = k.shape[0]
    k_bytes = k.view(torch.uint8).squeeze(2)
    sk_bytes = sk.view(torch.uint8).reshape(physical_pages, PAGE, 4)
    strided = not k_bytes.is_contiguous() or not sk_bytes.is_contiguous()
    key_stride, scale_stride = (k_bytes.stride(0), sk_bytes.stride(0)) if strided else (0, 0)
    if strided:
        k_rows = k_bytes.as_strided(((physical_pages - 1) * key_stride + PAGE * DIM,), (1,))
        sk_rows = sk_bytes.as_strided(((physical_pages - 1) * scale_stride + PAGE * 4,), (1,))
    else:
        k_rows = k_bytes.view(-1, DIM)
        sk_rows = sk_bytes.view(-1, 4)

    stream = torch.npu.current_stream(device)
    tile = _decode_tile_rows(packed_query_len)
    use_tasks = plan_cache is not None and tile <= decode_plan.MAX_TILE_ROWS
    cache_key = (stream, batch, packed_query_len, pages, physical_pages, key_stride, scale_stride, use_tasks, fp32_qk)
    kernels = _GRAPH_DECODE_KERNELS.get(cache_key)
    capturing = torch.npu.is_current_stream_capturing()
    if kernels is None and capturing:
        if allow_fallback:
            logger.warning_once("CATLASS PA128 QLI has no warmup on the capture stream; using the native indexer.")
            return None
        raise RuntimeError("PA128 QLI graph decode must be warmed on its capture stream")

    max_k = pages * PAGE
    scores = torch.empty((rows, max_k), dtype=torch.bfloat16, device=device)
    indices = torch.empty((rows, TOPK), dtype=torch.int32, device=device)
    values = torch.empty((rows, TOPK), dtype=torch.bfloat16, device=device)
    partial = torch.empty((AIC, 2 * MAX_SHARE * N_BINS), dtype=torch.int32, device=device)
    q_rows = q.view(torch.uint8).reshape(-1, DIM)
    sq_rows = sq.view(torch.uint8).reshape(-1, 4)
    if query_len != packed_query_len:
        (q_rows, sq_rows, weights), pack = _padded_decode_inputs(batch, query_len, q_rows, sq_rows, weights)
        pack()
    inputs = dict(
        q=q_rows,
        k=k_rows,
        sq=sq_rows,
        sk=sk_rows,
        w=weights,
        table=block_table,
        scores=scores,
        physical_keys=physical_pages * PAGE,
        key_page_stride=key_stride,
        scale_page_stride=scale_stride,
    )

    def score_views_for(lengths_or_tasks):
        return tuple(view.mark_layout_dynamic() for view in _views(inputs, lengths_or_tasks))

    if kernels is None:
        props = torch.npu.get_device_properties(device)
        score_blocks = int(props.cube_core_num)
        aiv = 48 if rows < 48 else 64
        slots = _plan_slots(rows // tile, score_blocks) if use_tasks else 0
        score_config = (PAGE, packed_query_len, HEADS, DIM, tile, None)
        if key_stride or fp32_qk:
            score_config += (key_stride, scale_stride)
        if fp32_qk:
            score_config += (True,)

        def warmup_score(task_count):
            planner = _DecodePlanner(packed_query_len, tile, task_count)
            visible, score_input, row_map = planner.build(key_lengths, stream)
            views = score_views_for(score_input)
            kernel = _kernel("score_decode_ragged" if task_count else "score_decode", "qli_scores")
            score = _get_dynamic_artifact(kernel, views, score_config, device)
            return planner, visible, views, score, row_map

        try:
            planner, visible, score_views, score, row_map = warmup_score(slots)
        except Exception as exc:
            if not slots:
                raise
            logger.warning_once(
                "CATLASS QLI dynamic page warmup failed (%s). Using the regular PA128 scorer.", str(exc)
            )
            planner, visible, score_views, score, row_map = warmup_score(0)
        # Sharded TopK uses a global barrier. Limit both regular and compact
        # launches to one resident wave (56 AIVs on 28 cubes, 64 on 32).
        aiv = min(aiv, int(getattr(props, "vector_core_num", 0) or 2 * score_blocks))
    else:
        score, topk, score_blocks, aiv, planner, block_offsets = kernels
        # Only share within this recording. Replaying the graph always runs
        # the first layer's producer over the current device lengths.
        plan_key = (stream, key_lengths, packed_query_len, pages, planner.slots)
        plan = plan_cache.get(plan_key) if capturing and plan_cache is not None else None
        if plan is None:
            plan = planner.build(key_lengths, stream)
            if capturing and plan_cache is not None:
                plan_cache[plan_key] = plan
        visible, score_input, row_map = plan
        score_views = score_views_for(score_input)

    def prepare_topk(mapping, artifact):
        if mapping is not None:
            # At most one candidate slot per launched AIV, independent of
            # the padded batch size or the original row of the last live query.
            candidate_shape = (aiv, 3 * TOPK + 8)
        else:
            candidate_shape = (rows, MAX_SHARE * (3 * TOPK + 8)) if aiv >= 2 * rows else (1, 8)
        candidates = torch.empty(candidate_shape, dtype=torch.int32, device=device)
        offsets = mapping
        if offsets is None:
            offsets = torch.zeros(rows, dtype=torch.int32, device=device) if artifact is None else block_offsets
        views = tuple(
            _view(tensor).mark_layout_dynamic()
            for tensor in (scores, visible, offsets, partial, candidates, indices, values)
        )
        if artifact is None:
            from .topk_radix import FILTER_MIN_KEYS, qli_topk

            extra = (FILTER_MIN_KEYS, True, rows >= 64)
            if fp32_qk:
                # The graph and eager fallback both return indices alone.
                extra += (mapping is not None, True, True)  # compact, indices_only, prefill_order
            elif mapping is not None:
                extra += (True, True)  # compact_decode, indices_only
            artifact = _get_dynamic_artifact(qli_topk, views, (None, max_k, TOPK), device, extra)
        return artifact, views, offsets if mapping is None else None

    if kernels is None:
        try:
            topk, topk_views, block_offsets = prepare_topk(row_map, None)
        except Exception as exc:
            if row_map is None:
                raise
            logger.warning_once("CATLASS QLI compact TopK warmup failed (%s). Using regular TopK.", str(exc))
            topk, topk_views, block_offsets = prepare_topk(None, None)
    else:
        topk, topk_views, _ = prepare_topk(row_map if block_offsets is None else None, topk)
    score(*score_views, block_num=score_blocks, stream=stream.npu_stream)
    topk(*topk_views, block_num=aiv, stream=stream.npu_stream)
    if kernels is None:
        _GRAPH_DECODE_KERNELS[cache_key] = (score, topk, score_blocks, aiv, planner, block_offsets)
    if query_len != packed_query_len:
        indices = indices.view(batch, packed_query_len, TOPK)[:, 1:].reshape(-1, TOPK)
    return indices.unsqueeze(1)
