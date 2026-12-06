# SPDX-License-Identifier: Apache-2.0

import torch
import torch.nn.functional as F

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
