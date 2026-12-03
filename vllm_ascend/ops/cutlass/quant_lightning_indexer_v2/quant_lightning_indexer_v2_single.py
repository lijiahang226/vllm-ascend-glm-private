"""Launch the CATLASS MXFP8 indexer using device-resident sequence metadata."""

from __future__ import annotations

import catlass.tla as tla
import torch

from vllm_ascend.ops.cutlass.compiler import compile_with_cache_lock

from .kernels.ld_merge import choose_parts_per_round
from .kernels.main import FUSED, HAS_GRID_SYNC, INIT, MERGE, SCORE, TOPK, qli_v2_single_main, single_arena_bytes
from .kernels.metadata import (
    QUERY_ROWS,
    alloc_qli_v2_metadata_plan,
    run_qli_v2_metadata_plan,
)
from .kernels.s1 import (
    S1_ARENA_BYTES,
    S1_EPI_MODE,
    S1_HAS_BF16_FMA,
    S1_MXFP8,
    _s1_6q256_keys_views,
)
from .kernels.s1_role import (
    ROLE_S1_ARENA_BYTES,
)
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


def _infer_batch(cu_seqlens_q, seqused_q):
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


_MAIN_CACHE: dict[tuple, tuple] = {}
_META_CACHE: dict[tuple, object] = {}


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
    quant_mode: int = 5,
    max_seqlen_q: int = -1,
    max_seqlen_k: int = -1,
    mask_mode: int = 0,
    cmp_ratio: int = 1,
    layout_q: str = "TND",
    layout_k: str = "PA_BBND",
    return_value: bool = False,
    workers: int = 32,
    stream=None,
):
    """Schedule selection from the current device tensors on the caller's stream."""
    quant_mode = int(quant_mode)
    if (
        quant_mode != 3
        or layout_q != "TND"
        or layout_k
        not in (
            "TND",
            "PA_BBND",
        )
    ):
        raise ValueError("the single-kernel path supports only MXFP8 quant_mode=3, Q=TND, K=TND/PA_BBND")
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
    if stream is None:
        stream = torch.npu.current_stream(q.device).npu_stream

    batch = _infer_batch(cu_seqlens_q, seqused_q)
    total_q = int(q.shape[0])
    capacity, page = _capacity(k, block_table, layout_k, max_seqlen_k)
    role_pipeline = (
        local_topk
        and layout_k == "PA_BBND"
        and page == 128
        and not S1_MXFP8
        and S1_HAS_BF16_FMA
        and S1_EPI_MODE == "dyn6"
    )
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
        offsets = torch.empty((total_q,), dtype=torch.int32, device=q.device)
        has_offset = False

    capturing = q.device.type == "npu" and torch.npu.is_current_stream_capturing()
    # Mutable metadata must belong to the captured call. Eager calls on one
    # stream can reuse their plan because metadata and all phases are ordered.
    meta_key = (batch, total_q, capacity, int(workers), int(topk), q.device, stream)
    meta_plan = None if capturing else _META_CACHE.get(meta_key)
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
        if not capturing:
            _META_CACHE[meta_key] = meta_plan
    max_k = max(256, _align256(capacity))
    out_stride = row_stride(int(topk))
    slot_rows = int(meta_plan.max_slots) * QUERY_ROWS
    keys = torch.empty((total_q, max_k), dtype=torch.uint16, device=q.device)
    out_idx = torch.empty((total_q, out_stride), dtype=torch.int32, device=q.device)
    out_val = torch.empty((total_q, out_stride), dtype=torch.bfloat16, device=q.device)
    part_idx = torch.empty((slot_rows, out_stride), dtype=torch.int32, device=q.device)
    part_bits = torch.empty((slot_rows, out_stride), dtype=torch.uint16, device=q.device)

    trunk = choose_local_trunk(int(topk))
    ppr = choose_parts_per_round(int(topk))
    ld_row_stride = _coprime_row_stride(total_q)
    # The vectorized LD selector keeps the full merge array in UB, so clamp
    # the number of parts merged per round to the shared-arena bound.
    while ppr > 1 and ld_arena_offsets(int(topk), ppr)["total"] > LD_ARENA_BYTES:
        ppr -= 1
    arena_bytes = single_arena_bytes(int(topk), trunk, ppr)
    local_trunk = 8192
    if local_topk:
        s1_bytes = 0 if role_pipeline else S1_ARENA_BYTES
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
    key_prefetch = False
    if implicit_pa:
        # The physical page number is the logical page number. Reuse a real
        # descriptor for ABI shape validation; the compiled kernel never reads it.
        block_table = meta_plan.s1_tasks

    q_u8 = q if q.dtype == torch.uint8 else q.view(torch.uint8)
    k_u8 = k if k.dtype == torch.uint8 else k.view(torch.uint8)
    sq_u8 = descale_q if descale_q.dtype == torch.uint8 else descale_q.view(torch.uint8)
    sk_u8 = descale_k if descale_k.dtype == torch.uint8 else descale_k.view(torch.uint8)
    s1_views = _s1_6q256_keys_views(
        q_u8,
        k_u8,
        sq_u8,
        sk_u8,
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
    )
    artifacts = _MAIN_CACHE.get(main_key)
    if artifacts is None:
        # The public DSL lacks the grid-barrier ABI. On that runtime, stream
        # ordering supplies the same global memory visibility between phases.
        phases = (FUSED,) if HAS_GRID_SYNC else ((INIT, SCORE, MERGE) if local_topk else (INIT, SCORE, TOPK, MERGE))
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
                phase,
                options="--npu-arch 3510",
            )
            for phase in phases
        )
        _MAIN_CACHE[main_key] = artifacts
    # Preparing the main kernel above is host-only. Launch it immediately after
    # metadata on the same stream instead of preparing its descriptors in the
    # interval between the two device tasks.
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
    for artifact in artifacts:
        artifact(*views, block_num=int(workers), stream=stream)

    indices = out_idx[:, : int(topk)].unsqueeze(1)
    values = out_val[:, : int(topk)].unsqueeze(1) if return_value else out_val.reshape(-1)[:0]
    return indices, values


def clear_qli_v2_single_caches() -> None:
    _MAIN_CACHE.clear()
    _META_CACHE.clear()
