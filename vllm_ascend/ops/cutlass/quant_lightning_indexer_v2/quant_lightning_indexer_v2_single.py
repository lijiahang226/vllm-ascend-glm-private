"""QLI V2 entry points for PA128 and general device-length pipelines."""

from __future__ import annotations

from itertools import accumulate
from threading import Lock

import catlass.tla as tla
import torch
from vllm_ascend.ops.cutlass.compiler import compile_with_cache_lock

from .kernels.launch import bind_launch
from .kernels.ld_merge import choose_parts_per_round
from .kernels.main import (
    INIT,
    INIT_ARENA_BYTES,
    MERGE,
    SCORE,
    TOPK,
    qli_v2_single_init,
    qli_v2_single_main,
    single_arena_bytes,
)
from .kernels.metadata import (
    QliV2MetadataPlan,
    alloc_qli_v2_metadata_plan,
    bind_qli_v2_metadata_plan,
    run_qli_v2_metadata_plan,
)
from .kernels.pa128 import FP32_PREFILL_TILE_ROWS, supports_fp32_prefill_layout
from .kernels.pa128 import operator as pa128
from .kernels.prefill import PREFILL_TILE_ROWS, qli_v2_prefill_main
from .kernels.s1 import (
    S1_EPI_MODE,
    S1_HAS_BF16_FMA,
    _s1_6q256_keys_views,
    s1_arena_bytes,
)
from .kernels.s1_role import (
    ROLE_S1_ARENA_BYTES,
)
from .kernels.scores_6q import _tensor
from .kernels.topk import (
    LD_ARENA_BYTES,
    _coprime_row_stride,
    ld_arena_offsets,
    row_stride,
    topk_arena_bytes,
)
from .kernels.topk_select import choose_local_trunk


def _view(tensor):
    return tla.from_dlpack(tensor, layout_tag=tla.arch.RowMajor)


def _infer_batch(q, cu_seqlens_q, seqused_q):
    if cu_seqlens_q is not None:
        return int(cu_seqlens_q.numel()) - 1
    if seqused_q is not None:
        return int(seqused_q.numel())
    return 1


def _capacity(k, block_table, layout_k, max_seqlen_k):
    if layout_k == "PA_BBND":
        page = int(k.shape[1])
        if block_table is not None:
            capacity = int(block_table.shape[1]) * page
        else:
            capacity = int(k.shape[0]) * page
        return capacity, page
    capacity = int(max_seqlen_k) if max_seqlen_k is not None and int(max_seqlen_k) > 0 else int(k.shape[0])
    return capacity, 128


def _align256(value: int) -> int:
    return (int(value) + 255) // 256 * 256


# Process-wide compile/plan caches. They are keyed by static shapes (and,
# where needed, stream); call clear_qli_v2_single_caches() before unloading a
# model or after destroying captured graphs. All caches are bounded so that
# long-running services with changing shapes cannot grow them indefinitely.
_MAIN_CACHE: dict[tuple, object] = {}
_PREFILL_CACHE: dict[tuple, object] = {}
_PREFILL_COMPILE_LOCK = Lock()
_META_CACHE: dict[tuple, object] = {}
_WORKSPACE_CACHE: dict[tuple, tuple] = {}
_LAUNCH_CACHE: dict[tuple, tuple] = {}
_PA128_LAUNCH_CACHE: dict[tuple, object] = {}
_COMPILE_CACHE_LIMIT = 32
_WORKSPACE_CACHE_LIMIT = 8


def _prepared_plan_key(
    batch, total_q, capacity, workers, topk, device, stream, layout_k, mask_mode, cmp_ratio, total_k
):
    meta_key = (batch, total_q, capacity, int(workers), int(topk), device, stream)
    return meta_key, layout_k, int(mask_mode), int(cmp_ratio), total_k


def prepare_qli_v2_paged_prefill_plan(
    query_start_loc: torch.Tensor,
    key_lengths: torch.Tensor,
    block_table: torch.Tensor,
    *,
    total_q: int,
    page_size: int,
    topk: int,
    workers: int = 32,
) -> dict[tuple, QliV2MetadataPlan]:
    """Enqueue the unsplit causal prefill plan before the first layer needs Q/K."""
    device = query_start_loc.device
    if device.type != "npu" or torch.npu.is_current_stream_capturing():
        return {}
    batch, pages = block_table.shape
    if not pages or query_start_loc.shape != (batch + 1,) or key_lengths.shape != (batch,):
        return {}
    capacity = pages * page_size
    query_start_loc = query_start_loc.to(torch.int32).contiguous()
    key_lengths = key_lengths.to(torch.int32).contiguous()
    # Get the raw handle after queuing casts so the CATLASS launch follows them.
    stream = torch.npu.current_stream(device).npu_stream
    key = _prepared_plan_key(batch, total_q, capacity, workers, topk, device, stream, "PA_BBND", 3, 1, None)
    plan = alloc_qli_v2_metadata_plan(batch, total_q, capacity, workers=workers, topk=topk, device=device)
    run_qli_v2_metadata_plan(
        plan,
        cu_seqlens_q=query_start_loc,
        seqused_k=key_lengths,
        mask_mode=3,
        stream=stream,
    )
    return {key: plan}


def _cache_put(cache: dict, key: tuple, value, limit: int) -> None:
    """Insert with a FIFO bound; explicit clear_* still drops everything."""
    if key in cache:
        cache[key] = value
        return
    while len(cache) >= limit:
        cache.pop(next(iter(cache)))
    cache[key] = value


def _host_lengths(name, values):
    if isinstance(values, torch.Tensor):
        raise TypeError(f"{name} must be a host sequence of ints, not a device tensor")
    return tuple(int(x) for x in values)


def _tensor_cache_key(tensor):
    # A fresh view object over the same storage must hit the prepared cache.
    return (
        tensor.data_ptr(),
        tensor.dtype,
        tuple(tensor.shape),
        tuple(tensor.stride()),
    )


def _prepare_pa128(q, k, w, sq, sk, table, queries, keys, *, return_value, cache_launch):
    device = q.device
    if device.type != "npu" or device.index != torch.npu.current_device():
        raise ValueError("prepare QLI on the current NPU")
    stream = torch.npu.current_stream(device).npu_stream
    launch_key = None
    if cache_launch:
        launch_key = (
            queries,
            keys,
            str(device),
            stream,
            return_value,
            *map(_tensor_cache_key, (q, k, w, sq, sk, table)),
        )
        prepared = _PA128_LAUNCH_CACHE.get(launch_key)
        if prepared is not None:
            return prepared
    key_page_stride = 0
    scale_page_stride = 0
    if not k.is_contiguous() or not sk.is_contiguous():
        if any(query != 6 for query in queries):
            raise ValueError("strided PA128 pages are supported only for six-token decode")
        key_pages = k.shape[0]
        key_bytes = k.view(torch.uint8).squeeze(2)
        scale_bytes = sk.view(torch.uint8).reshape(key_pages, 128, 4)
        key_page_stride = key_bytes.stride(0)
        scale_page_stride = scale_bytes.stride(0)
        key_storage_size = (key_pages - 1) * key_page_stride + 128 * 128
        scale_storage_size = (key_pages - 1) * scale_page_stride + 128 * 4
        k_rows = torch.as_strided(key_bytes, (key_storage_size,), (1,))
        sk_rows = torch.as_strided(scale_bytes, (scale_storage_size,), (1,))
    else:
        k_rows = k.view(torch.uint8).reshape(-1, 128)
        sk_rows = sk.view(torch.uint8).reshape(-1, 4)
    prepared = pa128.prepare(
        q.view(torch.uint8).reshape(-1, 128),
        k_rows,
        sq.view(torch.uint8).reshape(-1, 4),
        sk_rows,
        w,
        table,
        query_lengths=queries,
        key_lengths=keys,
        key_page_stride=key_page_stride,
        scale_page_stride=scale_page_stride,
        physical_pages=k.shape[0] if key_page_stride else None,
    )
    launch = _PreparedPA128(prepared, return_value=return_value, device=device, stream=stream)
    if launch_key is not None:
        _cache_put(_PA128_LAUNCH_CACHE, launch_key, launch, _WORKSPACE_CACHE_LIMIT)
    return launch


def _valid_pa128_inputs(q, k, w, sq, sk, table, *, allow_strided_keys=False):
    page_layout = (
        k.ndim == 4
        and sk.ndim == 5
        and k.stride(-1) == 1
        and k.stride(-2) == 128
        and k.stride(-3) == 128
        and sk.stride(-1) == 1
        and sk.stride(-2) == 2
        and sk.stride(-3) == 4
        and k.stride(0) >= 128 * 128
        and sk.stride(0) >= 128 * 4
    )
    return (
        q.ndim == 3
        and tuple(q.shape[1:]) == (32, 128)
        and q.dtype in (torch.uint8, torch.float8_e4m3fn)
        and k.ndim == 4
        and tuple(k.shape[1:]) == (128, 1, 128)
        and k.shape[0] > 0
        and k.dtype == q.dtype
        and q.device.type == "npu"
        and table is not None
        and table.ndim == 2
        and table.dtype == torch.int32
        and all(t.device == q.device and t.is_contiguous() for t in (q, w, sq, table))
        and k.device == q.device
        and sk.device == q.device
        and (k.is_contiguous() and sk.is_contiguous() or allow_strided_keys and page_layout)
        and w.dtype == torch.float32
        and w.shape == q.shape[:2]
        and sq.dtype in (torch.uint8, torch.float8_e8m0fnu)
        and sk.dtype in (torch.uint8, torch.float8_e8m0fnu)
        and sq.shape == (*q.shape[:-1], 2, 2)
        and sk.shape == (*k.shape[:-1], 2, 2)
    )


def _decode_launch(q, k, w, descale_q, descale_k, block_table, key_lengths, *, return_value, use_cache):
    keys = _host_lengths("key_lengths", key_lengths)
    if not 1 <= len(keys) <= 20 or not all(6 <= key <= pa128.CONTEXT_BUCKETS[-1] for key in keys):
        raise ValueError(f"decode requires B=1..20 and key lengths in [6, {pa128.CONTEXT_BUCKETS[-1]}]")
    if q.ndim != 3 or q.shape[0] != 6 * len(keys):
        raise ValueError("decode Q must have exactly 6 rows per request")
    if not _valid_pa128_inputs(
        q,
        k,
        w,
        descale_q,
        descale_k,
        block_table,
        allow_strided_keys=True,
    ):
        raise ValueError("decode requires valid MXFP8 PA128 inputs on the same NPU")
    return _prepare_pa128(
        q,
        k,
        w,
        descale_q,
        descale_k,
        block_table[: len(keys)],
        (6,) * len(keys),
        keys,
        return_value=return_value,
        cache_launch=use_cache,
    )


def prepare_quant_lightning_indexer_v2_decode(
    q,
    k,
    w,
    descale_q,
    descale_k,
    block_table,
    key_lengths,
    *,
    return_value=False,
):
    """Prepare causal MXFP8 PA128 decode with six Q tokens per request.

    Host key lengths are bound at preparation time. Reuse the compiled kernels
    across batches; keep the callable alive during graph replay.
    """
    return _decode_launch(
        q,
        k,
        w,
        descale_q,
        descale_k,
        block_table,
        key_lengths,
        return_value=return_value,
        use_cache=False,
    )


def quant_lightning_indexer_v2_decode(
    q,
    k,
    w,
    descale_q,
    descale_k,
    block_table,
    key_lengths,
    *,
    return_value=False,
):
    """Run causal MXFP8 PA128 decode with six Q tokens per request and TopK=2048."""
    return _decode_launch(
        q,
        k,
        w,
        descale_q,
        descale_k,
        block_table,
        key_lengths,
        return_value=return_value,
        use_cache=True,
    )()


def _require_bound_context(device, stream, label):
    if torch.npu.current_device() != device.index or torch.npu.current_stream(device).npu_stream != stream:
        raise ValueError(f"prepared {label} must run on its original device and stream")


class _PreparedPA128:
    def __init__(self, prepared, *, return_value, device, stream):
        self._device = device
        self._stream = stream
        self._prepared = prepared
        self._indices = prepared.indices.unsqueeze(1)
        self._values = prepared.values.unsqueeze(1) if return_value else prepared.values.reshape(-1)[:0]

    @property
    def indices(self):
        return self._indices

    @property
    def values(self):
        return self._values

    def __call__(self):
        _require_bound_context(self._device, self._stream, "PA128 QLI")
        self._prepared()
        return self._indices, self._values


def quant_lightning_indexer_v2_single(
    q,
    k,
    w,
    descale_q,
    descale_k,
    *,
    cu_seqlens_q=None,
    cu_seqlens_k=None,
    seqused_q=None,
    seqused_k=None,
    cmp_residual_k=None,
    block_table=None,
    output_idx_offset=None,
    topk: int,
    quant_mode: int = 3,
    max_seqlen_q: int = -1,
    max_seqlen_k: int = -1,
    mask_mode: int = 0,
    cmp_ratio: int = 1,
    layout_q: str = "TND",
    layout_k: str = "PA_BBND",
    return_value: bool = False,
    workers: int = 32,
    stream=None,
    query_lengths=None,
    key_lengths=None,
    assume_uniform_lengths: bool = False,
    fp32_qk: bool = False,
    prepared_plans: dict[tuple, QliV2MetadataPlan] | None = None,
    _metadata: bool = True,
    _reuse_workspace: bool = False,
    _prepare_only: bool = False,
):
    """Run the tuned PA128 pipeline or the general device-length path."""
    quant_mode = int(quant_mode)
    if (
        quant_mode not in (1, 3)
        or layout_q != "TND"
        or layout_k
        not in (
            "TND",
            "PA_BBND",
        )
    ):
        raise ValueError(
            "the single-kernel path supports MXFP8 quant_mode=3 and FP8 quant_mode=1, Q=TND, K=TND/PA_BBND"
        )
    if not 1 <= int(topk) <= 8192:
        raise ValueError("topk must be in [1,8192]")
    # Task-local TopK is the fast path for topk=2048. The role split is
    # enabled only for the validated PA128 BF16 dyn6 configuration.
    local_topk = int(topk) == 2048
    data_dim = 128
    if q.ndim != 3 or tuple(q.shape[1:]) != (32, data_dim):
        raise ValueError(f"q must be packed [T1,32,{data_dim}]")
    if w.shape != q.shape[:2] or w.dtype != torch.float32:
        raise ValueError("w must be FP32 [T1,32]")
    if not 1 <= int(workers) <= 36:
        raise ValueError("workers must be in [1,36]")
    requested_stream = stream
    if stream is None:
        stream = torch.npu.current_stream(q.device).npu_stream

    batch = _infer_batch(q, cu_seqlens_q, seqused_q)
    total_q = int(q.shape[0])
    capacity, page = _capacity(k, block_table, layout_k, max_seqlen_k)
    role_pipeline = (
        local_topk
        and layout_k == "PA_BBND"
        and page == 128
        and not fp32_qk
        and S1_HAS_BF16_FMA
        and S1_EPI_MODE == "dyn6"
    )
    # With few 6-row requests, the split-K workers often have only one
    # task. Using both AIVs for S1 and local TopK beats the role handoff.
    if (
        role_pipeline
        and quant_mode == 3
        and capacity == 131072
        and max_seqlen_q == 6
        and int(workers) == 32
        and mask_mode == 3
        and cmp_ratio == 1
        and total_q == batch * 6
        and 1 <= batch <= 20
    ):
        role_pipeline = False
    if quant_mode == 1 and not role_pipeline:
        raise ValueError("FP8 quant_mode=1 currently requires the PA128/topk=2048 role pipeline")
    implicit_pa = False
    if layout_k == "PA_BBND":
        implicit_pa = block_table is None
        if implicit_pa and batch != 1:
            raise ValueError("multi-batch PA K requires block_table")
        if block_table is not None and (block_table.dtype != torch.int32 or block_table.ndim != 2):
            raise ValueError("block_table must be int32[B,max_pages]")
    elif block_table is not None:
        raise ValueError("TND K does not accept block_table")

    if output_idx_offset is not None:
        if output_idx_offset.dtype != torch.int32 or output_idx_offset.shape not in (
            (total_q,),
            (total_q, 1),
        ):
            raise ValueError("output_idx_offset must be int32[T1] or int32[T1,1]")
        offsets = output_idx_offset.reshape(-1)
        has_offset = True
    else:
        offsets = None
        has_offset = False

    if query_lengths is not None or key_lengths is not None or assume_uniform_lengths:
        fast_options = dict(
            _auto_query_lengths=query_lengths,
            _auto_key_lengths=key_lengths,
            _auto_uniform=assume_uniform_lengths,
            quant_mode=quant_mode,
            layout_q=layout_q,
            layout_k=layout_k,
            topk=topk,
            mask_mode=mask_mode,
            cmp_ratio=cmp_ratio,
            cmp_residual_k=cmp_residual_k,
            output_idx_offset=output_idx_offset,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            seqused_q=seqused_q,
            block_table=block_table,
            workers=workers,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            stream=requested_stream,
        )
        plan = _host_length_plan(q, k, w, descale_q, descale_k, fast_options, fp32_qk=fp32_qk)
        if plan is not None:
            queries, keys = plan
            table = block_table[: len(queries)]
            prefill = queries[0] != 6
            max_k = max(keys)
            # Large uniform prefill benefits from distributing the TopK work
            # after scoring. Bound the full score matrix for this split path.
            split_prefill = (
                prefill
                and not fp32_qk
                and max_k > 131072
                and len(set(queries)) == 1
                and total_q * pa128.score_columns(max_k) <= 16384 * 262144
            )
            if prefill and not split_prefill:
                launch = _prepare_main_prefill(
                    q,
                    k,
                    w,
                    descale_q,
                    descale_k,
                    table,
                    queries,
                    keys,
                    max_key_length=max_k,
                    return_value=return_value,
                    fp32_qk=fp32_qk,
                )
            else:
                launch = _prepare_pa128(
                    q,
                    k,
                    w,
                    descale_q,
                    descale_k,
                    table,
                    queries,
                    keys,
                    return_value=return_value,
                    cache_launch=False,
                )
            return launch if _prepare_only else launch()

    capturing = q.device.type == "npu" and torch.npu.is_current_stream_capturing()
    if capturing or _prepare_only:
        prepared_plans = None
    total_k = int(k.shape[0]) if layout_k == "TND" else None
    prepared_key = _prepared_plan_key(
        batch, total_q, capacity, workers, topk, q.device, stream, layout_k, mask_mode, cmp_ratio, total_k
    )
    meta_key = prepared_key[0]
    if prepared_plans is None:
        meta_plan = None if capturing or _prepare_only else _META_CACHE.get(meta_key)
    else:
        # Published prefill plans are read only and scoped to the caller's batch.
        meta_plan = prepared_plans.get(prepared_key)
    needs_metadata = (_metadata and prepared_plans is None) or meta_plan is None
    if meta_plan is None:
        meta_plan = alloc_qli_v2_metadata_plan(
            batch,
            total_q,
            capacity,
            num_heads=32,
            workers=int(workers),
            topk=int(topk),
            device=q.device,
        )
        if not capturing and not _prepare_only and prepared_plans is None:
            _cache_put(_META_CACHE, meta_key, meta_plan, _COMPILE_CACHE_LIMIT)
    if not has_offset:
        # Offset reads are compiled out; alias an existing int32 buffer.
        offsets = meta_plan.s1_control
    if capturing:
        _reuse_workspace = False
    max_k = max(256, _align256(capacity))
    out_stride = row_stride(int(topk))
    slot_rows = int(meta_plan.max_slots) * 6
    workspace_key = (
        total_q,
        max_k,
        out_stride,
        slot_rows,
        str(q.device),
        str(stream),
    )
    workspace = None if _prepare_only or not _reuse_workspace else _WORKSPACE_CACHE.get(workspace_key)
    if workspace is None:
        keys = torch.empty((total_q, max_k), dtype=torch.uint16, device=q.device)
        out_idx = torch.empty((total_q, out_stride), dtype=torch.int32, device=q.device)
        out_val = torch.empty((total_q, out_stride), dtype=torch.bfloat16, device=q.device)
        part_idx = torch.empty((slot_rows, out_stride), dtype=torch.int32, device=q.device)
        part_bits = torch.empty((slot_rows, out_stride), dtype=torch.uint16, device=q.device)
        if _reuse_workspace and not _prepare_only:
            _cache_put(
                _WORKSPACE_CACHE,
                workspace_key,
                (keys, out_idx, out_val, part_idx, part_bits),
                _WORKSPACE_CACHE_LIMIT,
            )
    else:
        keys, out_idx, out_val, part_idx, part_bits = workspace

    trunk = choose_local_trunk(int(topk))
    ppr = choose_parts_per_round(int(topk))
    ld_row_stride = _coprime_row_stride(total_q)
    # The vectorized LD selector keeps the full merge array in UB, so clamp
    # the number of parts merged per round to the shared-arena bound.
    while ppr > 1 and ld_arena_offsets(int(topk), ppr)["total"] > LD_ARENA_BYTES:
        ppr -= 1
    arena_bytes = single_arena_bytes(int(topk), trunk, ppr, fp32_qk=fp32_qk)
    local_trunk = 8192
    key_prefetch = False
    if local_topk:
        s1_bytes = 0 if role_pipeline else s1_arena_bytes(fp32_qk)
        if role_pipeline:
            arena_bytes = max(arena_bytes, ROLE_S1_ARENA_BYTES)
        for candidate in (22528, 20480, 16384, 8192):
            if s1_bytes + topk_arena_bytes(int(topk), candidate) <= arena_bytes:
                local_trunk = candidate
                break
        else:
            raise ValueError("local TopK trunk does not fit the shared UB arena")
    short_k = role_pipeline and max_k <= 16384
    k_prefetch = role_pipeline
    direct_single = False
    if implicit_pa:
        # The physical page number is the logical page number. Reuse a real
        # descriptor for ABI shape validation; the compiled kernel never reads it.
        block_table = meta_plan.s1_tasks

    if _reuse_workspace and not _prepare_only:
        launch_key = (
            workspace_key,
            id(q),
            id(k),
            id(w),
            id(descale_q),
            id(descale_k),
            id(cu_seqlens_q),
            id(cu_seqlens_k),
            id(seqused_q),
            id(seqused_k),
            id(cmp_residual_k),
            id(block_table),
            id(offsets),
            id(meta_plan),
            int(topk),
            local_trunk,
            bool(local_topk),
            bool(role_pipeline),
            k_prefetch,
            short_k,
            direct_single,
            key_prefetch,
            has_offset,
            quant_mode,
            fp32_qk,
        )
        cached_launch = _LAUNCH_CACHE.get(launch_key)
        if cached_launch is not None:
            cached_artifact, cached_views = cached_launch
            if needs_metadata:
                run_qli_v2_metadata_plan(
                    meta_plan,
                    cu_seqlens_q=cu_seqlens_q,
                    cu_seqlens_k=cu_seqlens_k,
                    seqused_q=seqused_q,
                    seqused_k=seqused_k,
                    cmp_residual_k=cmp_residual_k,
                    mask_mode=mask_mode,
                    cmp_ratio=cmp_ratio,
                    layout_k=layout_k,
                    total_k=int(k.shape[0]) if layout_k == "TND" else None,
                    stream=stream,
                )
            if needs_metadata and prepared_plans is not None:
                prepared_plans[prepared_key] = meta_plan
            for artifact in cached_artifact:
                artifact(*cached_views, block_num=int(workers), stream=stream)
            indices = out_idx[:, : int(topk)].unsqueeze(1)
            values = out_val[:, : int(topk)].unsqueeze(1) if return_value else out_val.reshape(-1)[:0]
            return indices, values

    q_u8 = q if q.dtype == torch.uint8 else q.view(torch.uint8)
    k_u8 = k if k.dtype == torch.uint8 else k.view(torch.uint8)
    if quant_mode == 3:
        sq_arg = descale_q if descale_q.dtype == torch.uint8 else descale_q.view(torch.uint8)
        sk_arg = descale_k if descale_k.dtype == torch.uint8 else descale_k.view(torch.uint8)
    else:
        sq_arg = descale_q
        sk_arg = descale_k
    s1_views = _s1_6q256_keys_views(
        q_u8,
        k_u8,
        sq_arg,
        sk_arg,
        w,
        meta_plan.s1_tasks,
        keys,
        block_table=block_table,
        control=meta_plan.s1_control,
        layout_k=layout_k,
        page_size=page,
        quant_mode=quant_mode,
    )
    views = list(s1_views)
    views.extend(
        _view(x)
        for x in (
            meta_plan.seg_valid,
            meta_plan.seg_qrow,
            meta_plan.seg_visible,
            meta_plan.seg_row_visible,
            meta_plan.seg_kbegin,
            meta_plan.seg_klocal,
            meta_plan.seg_active,
            meta_plan.seg_slot,
            meta_plan.control,
            meta_plan.ld_base,
            meta_plan.ld_parts,
            meta_plan.ld_m,
            out_idx,
            out_val,
            part_idx,
            part_bits,
            offsets,
        )
    )
    main_key = (
        total_q,
        tuple(k.shape),
        max_k,
        int(topk),
        out_stride,
        slot_rows,
        int(meta_plan.max_segments),
        int(meta_plan.max_slots),
        trunk,
        local_trunk,
        ppr,
        arena_bytes,
        layout_k,
        page,
        int(workers),
        has_offset,
        implicit_pa,
        None if implicit_pa or block_table is None else tuple(block_table.shape),
        str(q.device),
        bool(local_topk),
        bool(role_pipeline),
        k_prefetch,
        short_k,
        direct_single,
        key_prefetch,
        quant_mode,
        fp32_qk,
    )
    artifacts = _MAIN_CACHE.get(main_key)
    if artifacts is None:
        # Separate phases avoid mixed-core whole-grid barriers on Ascend 950DT.
        phases = (INIT, SCORE, MERGE) if local_topk else (INIT, SCORE, TOPK, MERGE)
        artifacts = tuple(
            compile_with_cache_lock(
                qli_v2_single_main,
                *views,
                total_q,
                slot_rows,
                arena_bytes,
                int(topk),
                out_stride,
                out_stride,
                int(meta_plan.max_segments),
                int(meta_plan.max_slots),
                trunk,
                local_trunk,
                ppr,
                layout_k,
                page,
                max_k,
                int(workers),
                has_offset,
                bool(local_topk),
                int(ld_row_stride),
                data_dim,
                bool(role_pipeline),
                k_prefetch,
                short_k,
                direct_single,
                key_prefetch,
                implicit_pa,
                quant_mode,
                phase,
                fp32_qk,
                options="--npu-arch 3510",
            )
            for phase in phases
        )
        _cache_put(_MAIN_CACHE, main_key, artifacts, _COMPILE_CACHE_LIMIT)
    if _prepare_only:
        metadata = bind_qli_v2_metadata_plan(
            meta_plan,
            stream=stream,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            seqused_q=seqused_q,
            seqused_k=seqused_k,
            cmp_residual_k=cmp_residual_k,
            mask_mode=mask_mode,
            cmp_ratio=cmp_ratio,
            layout_k=layout_k,
            total_k=int(k.shape[0]) if layout_k == "TND" else None,
        )
        main = tuple(bind_launch(artifact, views, block_num=int(workers), stream=stream) for artifact in artifacts)
        indices = out_idx[:, : int(topk)].unsqueeze(1)
        values = out_val[:, : int(topk)].unsqueeze(1) if return_value else out_val.reshape(-1)[:0]
        return _PreparedSingle(q.device, stream, metadata, main, (indices, values))

    # Preparing the main kernel above is host-only. Launch it immediately after
    # metadata on the same stream instead of preparing its descriptors in the
    # interval between the two device tasks.
    if needs_metadata:
        run_qli_v2_metadata_plan(
            meta_plan,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            seqused_q=seqused_q,
            seqused_k=seqused_k,
            cmp_residual_k=cmp_residual_k,
            mask_mode=mask_mode,
            cmp_ratio=cmp_ratio,
            layout_k=layout_k,
            total_k=int(k.shape[0]) if layout_k == "TND" else None,
            stream=stream,
        )
    if _reuse_workspace:
        _cache_put(_LAUNCH_CACHE, launch_key, (artifacts, views), _WORKSPACE_CACHE_LIMIT)
    if needs_metadata and prepared_plans is not None:
        prepared_plans[prepared_key] = meta_plan
    for artifact in artifacts:
        artifact(*views, block_num=int(workers), stream=stream)

    indices = out_idx[:, : int(topk)].unsqueeze(1)
    values = out_val[:, : int(topk)].unsqueeze(1) if return_value else out_val.reshape(-1)[:0]
    return indices, values


class _PreparedSingle:
    def __init__(self, device, stream, metadata, main, output):
        self._device = device
        self._stream = stream
        self._metadata = metadata
        self._main = main
        self._output = output

    def __call__(self):
        _require_bound_context(self._device, self._stream, "QLI")
        if self._metadata is not None:
            self._metadata()
        for launch in self._main:
            launch()
        return self._output


def prepare_quant_lightning_indexer_v2_single(q, k, w, descale_q, descale_k, **kwargs):
    """Prepare a reusable launch on the current NPU stream without enqueueing.

    Update input and page-table tensors in place. The metadata path also
    accepts updates to device length tensors. Host lengths are bound at
    preparation time. Each launch overwrites the same output buffers.
    Keep the callable alive until its work, including any graph replays, ends.
    """
    if any(key.startswith("_") or key == "stream" for key in kwargs):
        raise TypeError("prepared QLI only accepts public options and uses the current stream")
    if q.device.type != "npu" or q.device.index != torch.npu.current_device():
        raise ValueError("prepare QLI on the current NPU device")
    return quant_lightning_indexer_v2_single(q, k, w, descale_q, descale_k, _prepare_only=True, **kwargs)


def clear_qli_v2_single_caches() -> None:
    """Drop all compiled/workspace caches; destroy captured graphs first."""
    _MAIN_CACHE.clear()
    with _PREFILL_COMPILE_LOCK:
        _PREFILL_CACHE.clear()
    pa128.clear_cache()
    _META_CACHE.clear()
    _WORKSPACE_CACHE.clear()
    _LAUNCH_CACHE.clear()
    _PA128_LAUNCH_CACHE.clear()


def _host_length_plan(q, k, w, sq, sk, options, *, fp32_qk):
    if (
        options["quant_mode"] != 3
        or options["topk"] != 2048
        or options["layout_q"] != "TND"
        or options["layout_k"] != "PA_BBND"
        or options["mask_mode"] != 3
        or options["cmp_ratio"] != 1
        or options["cmp_residual_k"] is not None
        or options["output_idx_offset"] is not None
        or options["cu_seqlens_k"] is not None
        or options["workers"] != 32
        or options["stream"] is not None
    ):
        return None

    queries = options["_auto_query_lengths"]
    keys = options["_auto_key_lengths"]
    if (queries is None) != (keys is None):
        raise ValueError("query_lengths and key_lengths must be provided together")
    if queries is None:
        if not options["_auto_uniform"]:
            return None
        batch = _infer_batch(q, options["cu_seqlens_q"], options["seqused_q"])
        queries = (int(options["max_seqlen_q"]),) * batch
        keys = (int(options["max_seqlen_k"]),) * batch
    else:
        queries = _host_lengths("query_lengths", queries)
        keys = _host_lengths("key_lengths", keys)
    if not queries or len(queries) != len(keys) or len(queries) > 100:
        return None
    if fp32_qk:
        if any(n < FP32_PREFILL_TILE_ROWS or n % FP32_PREFILL_TILE_ROWS != 0 for n in queries):
            return None
    elif any(n != 6 and (n < 256 or n % PREFILL_TILE_ROWS != 0) for n in queries):
        return None
    if any(kv < qv for qv, kv in zip(queries, keys)) or sum(queries) != q.shape[0]:
        return None
    max_k = max(keys)
    decode_count = queries.count(6)
    if decode_count == 0:
        min_k = 1 if fp32_qk else pa128.CONTEXT_BUCKETS[0]
        if not min_k <= max_k <= pa128.CONTEXT_BUCKETS[-1]:
            return None
    elif decode_count == len(queries):
        if len(queries) > 20 or max_k > pa128.CONTEXT_BUCKETS[-1]:
            return None
    else:
        return None

    table = options["block_table"]
    if not _valid_pa128_inputs(q, k, w, sq, sk, table, allow_strided_keys=decode_count == len(queries)):
        return None
    if table.shape[0] < len(queries) or table.shape[1] * 128 < max_k:
        return None
    return queries, keys


def prepare_qli_v2_pcp_prefill(q, k, w, sq, sk, table, starts, lengths, layout, *, return_value=False):
    """Prepare aligned PCP spans using a host KV bound and live device lengths.

    The host offsets prove tile alignment in local span order. The device
    offsets and lengths must describe that same layout on the current stream.
    """
    offsets, max_key_length = layout
    batch = len(offsets) - 1
    if (
        not supports_fp32_prefill_layout(offsets, max_key_length)
        or offsets[-1] != q.shape[0]
        or not _valid_pa128_inputs(q, k, w, sq, sk, table)
        or table.shape[0] != batch
        or table.shape[1] * 128 < max_key_length
        or starts.shape != (batch + 1,)
        or lengths.shape != (batch,)
        or any(t.device != q.device or t.dtype != torch.int32 or not t.is_contiguous() for t in (starts, lengths))
    ):
        return None
    # Keep the original table stride and bound the score ring independently.
    return _prepare_main_prefill(
        q,
        k,
        w,
        sq,
        sk,
        table,
        None,
        lengths,
        max_key_length=max_key_length,
        return_value=return_value,
        fp32_qk=True,
        q_prefix=starts,
    )


def _prepare_main_prefill(
    q, k, w, sq, sk, table, queries, keys, *, max_key_length, return_value, fp32_qk, q_prefix=None, compile_only=False
):
    rows = q.shape[0]
    device = q.device
    if torch.npu.current_device() != device.index:
        raise ValueError("prepare QLI on the current NPU device")
    # Whole DMA blocks can be read safely at the logical row tail.
    cache_16k = max_key_length <= pa128.CONTEXT_BUCKETS[0]
    score_cols = pa128.CONTEXT_BUCKETS[0] if cache_16k else (max_key_length + 32767) // 32768 * 32768
    tile_rows = FP32_PREFILL_TILE_ROWS if fp32_qk else PREFILL_TILE_ROWS
    scores = torch.empty((32 * tile_rows, score_cols), dtype=torch.bfloat16, device=device)
    lengths = keys if isinstance(keys, torch.Tensor) else torch.tensor(keys, dtype=torch.int32, device=device)
    if q_prefix is None:
        q_prefix = torch.tensor(tuple(accumulate(queries, initial=0)), dtype=torch.int32, device=device)
    indices = torch.empty((rows, 2048), dtype=torch.int32, device=device)
    values = torch.empty((rows, 2048), dtype=torch.bfloat16, device=device)
    key_rows = k.shape[0] * 128
    views = (
        _tensor(q.view(torch.uint8), tla.arch.RowMajor, (rows * 32, 128), tla.Float8E4M3FN),
        _tensor(k.view(torch.uint8), tla.arch.ColumnMajor, (128, key_rows), tla.Float8E4M3FN),
        _tensor(sq.view(torch.uint8).reshape(rows * 32, 4), tla.arch.RowMajorMxScaleA, (rows * 32, 4), tla.Float8E8M0),
        _tensor(sk.view(torch.uint8).reshape(key_rows, 4), tla.arch.ColMajorMxScaleB, (4, key_rows), tla.Float8E8M0),
        *(_tensor(t, tla.arch.RowMajor) for t in (w, table, lengths, scores, indices, values, q_prefix)),
    )
    # All tensor descriptors are dynamic. The same MXFP8/PA128 binary is
    # valid for different query prefixes, KV extents and workspace strides.
    cache_key = (str(device), cache_16k, fp32_qk)
    with _PREFILL_COMPILE_LOCK:
        artifact = _PREFILL_CACHE.get(cache_key)
        if artifact is None:
            artifact = compile_with_cache_lock(
                qli_v2_prefill_main, *views, cache_16k, fp32_qk, options="--npu-arch 3510"
            )
            _cache_put(_PREFILL_CACHE, cache_key, artifact, _COMPILE_CACHE_LIMIT)
    if compile_only:
        return None
    stream = torch.npu.current_stream(device).npu_stream
    launch = bind_launch(artifact, views, block_num=32, stream=stream)
    output = (indices.unsqueeze(1), values.unsqueeze(1) if return_value else values.reshape(-1)[:0])
    return _PreparedSingle(device, stream, None, (launch,), output)


def precompile_qli_v2_pcp_prefill(key, key_scale, capacity: int) -> int:
    """Fill the live qli_v2_prefill_main cache without launching or binding to a request."""
    device = key.device
    short_limit = pa128.CONTEXT_BUCKETS[0]
    prepared = 0
    # Both the precision-preserving PCP path and the host-length path can
    # dispatch this kernel. The tile is an ABI representative, not a batch size.
    for fp32_qk, rows, short_bound in (
        (True, FP32_PREFILL_TILE_ROWS, FP32_PREFILL_TILE_ROWS),
        (False, PREFILL_TILE_ROWS, short_limit),
    ):
        q = torch.empty((rows, 32, 128), dtype=key.dtype, device=device)
        w = torch.empty((rows, 32), dtype=torch.float32, device=device)
        sq = torch.empty((rows, 32, 2, 2), dtype=key_scale.dtype, device=device)
        starts = torch.empty((2,), dtype=torch.int32, device=device)
        lengths = torch.empty((1,), dtype=torch.int32, device=device)
        for bound in (short_bound, short_limit + 1):
            if bound > capacity:
                break
            if (str(device), bound <= short_limit, fp32_qk) in _PREFILL_CACHE:
                continue
            table = torch.empty((1, (bound + 127) // 128), dtype=torch.int32, device=device)
            if not _valid_pa128_inputs(q, key, w, sq, key_scale, table):
                break
            _prepare_main_prefill(
                q,
                key,
                w,
                sq,
                key_scale,
                table,
                None,
                lengths,
                max_key_length=bound,
                return_value=False,
                fp32_qk=fp32_qk,
                q_prefix=starts,
                compile_only=True,
            )
            prepared += 1
    return prepared


def quant_lightning_indexer_v2(
    q,
    k,
    w,
    descale_q,
    descale_k,
    *,
    backend: str = "auto",
    query_lengths=None,
    key_lengths=None,
    assume_uniform_lengths: bool = False,
    **kwargs,
):
    """Unified QLI V2 entry with safe auto dispatch.

    Known host lengths allow the tuned PA128 pipelines. If both Q and
    KV lengths are uniform, callers can use ``assume_uniform_lengths=True``
    with ``max_seqlen_q/max_seqlen_k``. The metadata path reads device lengths
    when host lengths are unavailable.
    """
    if backend not in ("auto", "single"):
        raise ValueError("backend must be 'auto' or 'single'")
    return quant_lightning_indexer_v2_single(
        q,
        k,
        w,
        descale_q,
        descale_k,
        query_lengths=query_lengths,
        key_lengths=key_lengths,
        assume_uniform_lengths=assume_uniform_lengths,
        **kwargs,
    )


def prepare_quant_lightning_indexer_v2(
    q,
    k,
    w,
    descale_q,
    descale_k,
    *,
    backend: str = "auto",
    query_lengths=None,
    key_lengths=None,
    assume_uniform_lengths: bool = False,
    **kwargs,
):
    """Prepared unified entry; auto dispatch has the same proof conditions."""
    if backend not in ("auto", "single"):
        raise ValueError("backend must be 'auto' or 'single'")
    return prepare_quant_lightning_indexer_v2_single(
        q,
        k,
        w,
        descale_q,
        descale_k,
        query_lengths=query_lengths,
        key_lengths=key_lengths,
        assume_uniform_lengths=assume_uniform_lengths,
        **kwargs,
    )


__all__ = [
    "INIT_ARENA_BYTES",
    "qli_v2_single_init",
    "qli_v2_single_main",
    "quant_lightning_indexer_v2",
    "quant_lightning_indexer_v2_single",
    "quant_lightning_indexer_v2_decode",
    "prepare_quant_lightning_indexer_v2_decode",
    "prepare_quant_lightning_indexer_v2",
    "prepare_quant_lightning_indexer_v2_single",
    "single_arena_bytes",
    "clear_qli_v2_single_caches",
]
