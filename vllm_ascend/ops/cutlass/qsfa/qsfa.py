# SPDX-License-Identifier: CANN-OFL-2.0
"""GLM integration for FlashInfer Ascend PR 149 single-pool attention."""

import torch

from .kernels import _execute_quant_mode2, _run_quant_mode2
from .qsfa_phys64 import ROPE_DIM


def run_glm(
    q,
    kv,
    indices,
    table,
    starts,
    lengths,
    scale,
    *,
    mask=3,
    want_lse=False,
    share_translation=False,
    mapped=False,
    cache_prefill_kv=False,
):
    # A masked sink keeps the GLM softmax sink-free while the upstream default
    # (a zero logit) remains available to standalone callers.
    sinks = q.new_full((64,), -1e30, dtype=torch.float32)
    resolved = None
    if share_translation and not mapped:
        from .qsfa_page_group import resolve

        resolved = resolve(indices, table, starts, lengths, 0, kv.shape[0], mask == 3)
        indices = resolved
    args = (q, kv, indices, table, starts, 0, lengths, None, sinks, scale, mask, want_lse, False)
    if share_translation or cache_prefill_kv:
        out, lse = _execute_quant_mode2(*args, indices_are_mapped=share_translation, cache_prefill_kv=cache_prefill_kv)
    else:
        out, lse = _run_quant_mode2(*args)
    return out, resolved if share_translation else lse


def run(
    q,
    quant_mode,
    ori_kv=None,
    cmp_kv=None,
    ori_sparse_indices=None,
    cmp_sparse_indices=None,
    ori_block_table=None,
    cmp_block_table=None,
    cu_seqlens_q=None,
    cu_seqlens_ori_kv=None,
    cu_seqlens_cmp_kv=None,
    seqused_q=None,
    seqused_ori_kv=None,
    seqused_cmp_kv=None,
    cmp_residual_kv=None,
    ori_topk_length=None,
    cmp_topk_length=None,
    sinks=None,
    metadata=None,
    rope_head_dim=None,
    softmax_scale=None,
    cmp_ratio=1,
    ori_mask_mode=0,
    cmp_mask_mode=0,
    ori_win_left=-1,
    ori_win_right=-1,
    layout_q="BSND",
    layout_kv="BSND",
    topk_value_mode=1,
    return_softmax_lse=False,
    packed_causal_topk=False,
    *,
    query_offsets_cpu=None,
    cache_prefill_kv=False,
):
    """Run quant_mode=2 on the current NPU stream.

    Mode 2 takes TND BF16 queries of width 576 and one paged FP8 KV head.
    Each 128-token page contains 656-byte records with 512 E4M3FN NoPE
    bytes, 64 BF16 RoPE values and four FP32 scales for 128 NoPE values each.
    Only the 512 NoPE values contribute to the output. The logical top-k
    indices may be padded with -1. Set packed_causal_topk only when valid
    entries occupy the first min(visible KV length, 2048) slots or fewer,
    with all remaining slots set to -1. TND query offsets include the initial zero.
    """
    if int(quant_mode) == 2:
        if layout_q != "TND" or layout_kv not in ("PA_BBND", "PA_BSND"):
            raise NotImplementedError("quant_mode=2 requires TND query and paged KV")
        if (
            any(
                tensor is not None
                for tensor in (
                    cmp_kv,
                    cmp_sparse_indices,
                    cmp_block_table,
                    cu_seqlens_cmp_kv,
                    seqused_cmp_kv,
                    cmp_residual_kv,
                    cmp_topk_length,
                )
            )
            or int(cmp_ratio) != 1
            or int(cmp_mask_mode) != 0
        ):
            raise NotImplementedError("quant_mode=2 supports one original sparse KV input")
        if int(ori_mask_mode) not in (0, 3) or int(topk_value_mode) != 1:
            raise NotImplementedError("quant_mode=2 requires logical top-k and mask mode 0 or 3")
        if rope_head_dim is not None and int(rope_head_dim) != ROPE_DIM:
            raise NotImplementedError("only rope_head_dim=64 is implemented")
        if cu_seqlens_q is None:
            if seqused_q is None:
                raise ValueError("QSFA requires query starts or lengths")
            cu_seqlens_q = torch.cat((seqused_q.new_zeros(1), seqused_q.cumsum(0, dtype=torch.int32)))
        if query_offsets_cpu is not None and (
            len(query_offsets_cpu) != ori_block_table.shape[0] + 1
            or query_offsets_cpu[0] != 0
            or query_offsets_cpu[-1] != q.shape[0]
            or any(a > b for a, b in zip(query_offsets_cpu, query_offsets_cpu[1:]))
        ):
            raise ValueError("QSFA query offsets must cover all rows in order")
        if sinks is None:
            sinks = q.new_full((64,), -1e30, dtype=torch.float32)
        result = _execute_quant_mode2(
            q,
            ori_kv,
            ori_sparse_indices,
            ori_block_table,
            cu_seqlens_q,
            0,
            seqused_ori_kv,
            ori_topk_length,
            sinks,
            softmax_scale,
            int(ori_mask_mode),
            bool(return_softmax_lse),
            bool(packed_causal_topk),
            cache_prefill_kv=cache_prefill_kv,
        )
        if return_softmax_lse:
            from .qsfa_empty_lse import mask_empty_spans

            mask_empty_spans(result[1], cu_seqlens_q, seqused_q, seqused_ori_kv, ori_block_table, ori_mask_mode)
        return result
    raise NotImplementedError("this kernel implements quant_mode=2")
