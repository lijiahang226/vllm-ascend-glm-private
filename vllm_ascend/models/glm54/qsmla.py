# SPDX-License-Identifier: Apache-2.0

import torch
import torch.nn.functional as F

from vllm_ascend.hisparse.c8 import c8_storage_view, map_c8_physical_indices

PAGE_SIZE = 128
RECORD_BYTES = 656
LATENT_DIM = 512
ROPE_DIM = 64
NATIVE_HEAD_COUNTS = (4, 8, 16, 64)
TOPK = 2048
MAX_TABLE_WIDTH = 8192


def a3_qsmla_available() -> bool:
    probe = getattr(torch.ops._C_ascend, "is_mixed_quant_sparse_flash_mla_a3_available", None)
    return probe is not None and probe()


def can_run_a3_qsmla_csa(
    query_latent: torch.Tensor,
    query_rope: torch.Tensor,
    main_cache: torch.Tensor,
    window_cache: torch.Tensor,
    indices: torch.Tensor,
    main_table: torch.Tensor,
    window_table: torch.Tensor,
    query_offsets: torch.Tensor,
    main_lengths: torch.Tensor,
    window_lengths: torch.Tensor,
    *,
    window: int,
    quant_block_size: int | None,
    head_groups: int = 1,
) -> bool:
    rows, heads, latent_dim = query_latent.shape
    device = query_latent.device
    batch = main_lengths.numel()
    if (
        device.type != "npu"
        or not rows
        or not 0 < heads * head_groups <= NATIVE_HEAD_COUNTS[-1]
        or latent_dim != LATENT_DIM
        or query_latent.dtype != torch.bfloat16
        or query_rope.shape != (rows, heads, ROPE_DIM)
        or query_rope.dtype != torch.bfloat16
        or query_rope.device != device
        or window != PAGE_SIZE
        or quant_block_size != PAGE_SIZE
    ):
        return False
    if any(
        bank.shape[1:] != (PAGE_SIZE, 1, RECORD_BYTES)
        or bank.dtype != torch.int8
        or bank.device != device
        or not bank.is_contiguous()
        for bank in (main_cache, window_cache)
    ):
        return False
    return (
        batch > 0
        and indices.shape[:-1] in ((rows,), (rows, 1))
        and indices.shape[-1] <= TOPK
        and query_offsets.shape == (batch + 1,)
        and main_lengths.shape == window_lengths.shape == (batch,)
        and not any(
            table.ndim != 2 or table.shape[0] != batch or not 1 <= table.shape[1] <= MAX_TABLE_WIDTH
            for table in (main_table, window_table)
        )
        and not any(
            tensor.dtype != torch.int32 or tensor.device != device
            for tensor in (indices, main_table, window_table, query_offsets, main_lengths, window_lengths)
        )
    )


def run_a3_qsmla_csa(
    query_latent: torch.Tensor,
    query_rope: torch.Tensor,
    main_cache: torch.Tensor,
    window_cache: torch.Tensor,
    indices: torch.Tensor,
    main_table: torch.Tensor,
    window_table: torch.Tensor,
    query_offsets: torch.Tensor,
    main_lengths: torch.Tensor,
    window_lengths: torch.Tensor,
    scale: float,
    *,
    main_causal: bool = True,
    return_lse: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    rows, heads, _ = query_latent.shape
    kernel_heads = next(count for count in NATIVE_HEAD_COUNTS if count >= heads)
    query = torch.cat((query_latent, query_rope), dim=-1)
    if heads < kernel_heads:
        query = F.pad(query, (0, 0, 0, kernel_heads - heads))
    indices = indices.reshape(rows, 1, indices.shape[-1])
    if indices.shape[-1] < TOPK:
        indices = F.pad(indices, (0, TOPK - indices.shape[-1]), value=-1)
    output, lse = torch.ops._C_ascend.npu_mixed_quant_sparse_flash_mla_a3(
        query,
        window_cache,
        main_cache,
        indices.contiguous(),
        window_table.contiguous(),
        main_table.contiguous(),
        query_offsets.contiguous(),
        window_lengths.contiguous(),
        main_lengths.contiguous(),
        scale,
        return_lse,
        main_causal,
    )
    if heads < kernel_heads:
        output = output[:, :heads].contiguous()
        if return_lse:
            lse = lse[..., :heads].contiguous()
    return output, lse


def _compact_main_indices(indices: torch.Tensor, stride_rows: int, logical_pages: int) -> torch.Tensor:
    """Translate dense physical row addresses back to the slab owner's logical rows."""
    safe_indices = indices.clamp_min(0).to(torch.int64)
    pages = safe_indices.div(stride_rows, rounding_mode="floor")
    rows = safe_indices - pages * stride_rows
    valid = (indices >= 0) & (pages < logical_pages) & (rows < PAGE_SIZE)
    return torch.where(valid, pages * PAGE_SIZE + rows, -1).to(torch.int32)


def try_a3_qsmla_hisparse_decode(
    query_latent: torch.Tensor,
    query_rope: torch.Tensor | None,
    cache: torch.Tensor,
    indices: torch.Tensor,
    query_offsets: torch.Tensor,
    scale: float,
    *,
    indices_are_mapped: bool,
    workspace: dict,
    target_query_end: torch.Tensor | None = None,
    window_cache: torch.Tensor | None = None,
    window_table: torch.Tensor | None = None,
    window_lengths: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Run QSMLA on the rows already selected by HiSparse's residency resolver."""
    if query_latent.device.type != "npu" or query_rope is None or cache.dtype != torch.int8:
        return None
    if not a3_qsmla_available():
        return None

    view, block, stride_rows, capacity = c8_storage_view(cache)
    span = view.shape[0]
    physical_pages = (span + PAGE_SIZE - 1) // PAGE_SIZE
    compact_table = block == PAGE_SIZE and stride_rows > PAGE_SIZE and stride_rows % PAGE_SIZE == 0
    table_pages = cache.shape[0] if compact_table else physical_pages
    storage_end = cache.storage_offset() + physical_pages * PAGE_SIZE * RECORD_BYTES
    if table_pages > MAX_TABLE_WIDTH or storage_end > cache.untyped_storage().nbytes():
        return None

    # Alias the HMA slab with the dense physical stride the kernel expects.
    # Whole-page HMA gaps can be skipped in a compact logical page table.
    main = view.as_strided(
        (physical_pages, PAGE_SIZE, 1, RECORD_BYTES),
        (PAGE_SIZE * RECORD_BYTES, RECORD_BYTES, RECORD_BYTES, 1),
    )
    batch = query_offsets.numel() - 1
    device = query_latent.device
    if batch <= 0:
        return None
    page_stride = stride_rows // PAGE_SIZE if compact_table else 1
    main_length = capacity if compact_table else span
    key = (device, batch, table_pages, page_stride, main_length)
    if key not in workspace:
        page_ids = torch.arange(table_pages, dtype=torch.int32, device=device) * page_stride
        main_table = page_ids.expand(batch, table_pages).contiguous()
        main_lengths = torch.full((batch,), main_length, dtype=torch.int32, device=device)
        workspace[key] = main_table, main_lengths
    main_table, main_lengths = workspace[key]
    single_bank = window_cache is None
    if single_bank:
        # Loop1 attends only to the sparse bank. The ABI still takes a window
        # bank, but a zero length prevents any reads from it.
        window_cache = main[:1]
        window_table = main_table[:, :1]
        empty_key = (device, batch)
        if empty_key not in workspace:
            workspace[empty_key] = torch.zeros_like(main_lengths)
        window_lengths = workspace[empty_key]
    assert window_table is not None and window_lengths is not None

    if not can_run_a3_qsmla_csa(
        query_latent,
        query_rope,
        main,
        window_cache,
        indices,
        main_table,
        window_table,
        query_offsets,
        main_lengths,
        window_lengths,
        window=PAGE_SIZE,
        quant_block_size=PAGE_SIZE,
    ):
        return None
    if compact_table and indices_are_mapped:
        indices = _compact_main_indices(indices, stride_rows, table_pages)
    elif not compact_table and not indices_are_mapped:
        indices = map_c8_physical_indices(indices, block, stride_rows, capacity)

    # For one MTP5 target, QSFA can consume the resolver's compact logical rows
    # through the same strided page table. Include all six rows to clear graph
    # padding: the resolver fills unused rows with -1.
    if (
        target_query_end is not None
        and single_bank
        and compact_table
        and not indices_are_mapped
        and batch == 1
        and query_latent.shape[:2] == (6, 64)
        and indices.shape[-1] == TOPK
    ):
        import torch_npu

        result = torch_npu.npu_kv_quant_sparse_flash_attention(
            query=torch.cat((query_latent, query_rope), dim=-1),
            key=main,
            value=main,
            sparse_indices=indices.reshape(6, 1, TOPK).contiguous(),
            scale_value=scale,
            sparse_block_size=1,
            block_table=main_table,
            actual_seq_lengths_query=target_query_end,
            actual_seq_lengths_kv=main_lengths,
            layout_query="TND",
            layout_kv="PA_BSND",
            sparse_mode=0,
            attention_mode=2,
            quant_scale_repo_mode=1,
            tile_size=PAGE_SIZE,
            key_quant_mode=2,
            value_quant_mode=2,
            rope_head_dim=ROPE_DIM,
        )
        return result[0] if isinstance(result, tuple) else result

    output, _ = run_a3_qsmla_csa(
        query_latent,
        query_rope,
        main,
        window_cache,
        indices,
        main_table,
        window_table,
        query_offsets,
        main_lengths,
        window_lengths,
        scale,
        # The resolver has already applied causality in logical coordinates.
        main_causal=False,
    )
    return output
