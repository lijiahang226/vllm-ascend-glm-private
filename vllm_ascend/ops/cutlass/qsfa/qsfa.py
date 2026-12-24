# SPDX-License-Identifier: CANN-OFL-2.0
"""GLM integration for FlashInfer Ascend PR 149 single-pool attention."""

from types import SimpleNamespace

import torch

from .._paged_kv import base_kv
from .kernels import CHUNK_ROWS, attend
from .model_attention import _check
from .qsfa_page_group import resolve
from .qsfa_phys64 import HEAD_DIM, ROPE_DIM
from .runner import Runner

_RUNNER = Runner(SimpleNamespace(kernel_id="catlass_dsl/glm_v5/quant_sparse_flash_attention/Ascend950"))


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
    """Use validated, live device offsets without reading them back in the layer loop."""
    rows, heads, _ = q.shape
    output = q.new_empty((rows, heads, HEAD_DIM))
    lse = q.new_empty((1, rows, heads) if want_lse else (0,), dtype=torch.float32)
    pool = base_kv(kv).view(torch.uint8)
    cu, span = (lengths, rows // len(lengths)) if starts is None else (starts, 0)
    # The new online kernel fixes its own KV cache policy. Keep cache_prefill_kv
    # in the local graph ABI for callers that still pass the previous hint.
    packets = []
    for start in range(0, rows, CHUNK_ROWS):
        part = slice(start, start + CHUNK_ROWS)
        if mapped:
            desc = indices[part]
        else:
            desc = resolve(indices[part], table, cu, lengths, span, len(pool), mask == 3, start)
            if share_translation:
                packets.append(desc)
        attend(q[part], pool, desc, output[part], lse[0, part] if want_lse else None, scale)
    if not share_translation:
        return output, lse
    if mapped:
        return output, None
    return output, packets[0] if len(packets) == 1 else torch.cat(packets)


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
    indices may be padded with -1. With no explicit sinks this GLM entry
    normalizes over valid keys only. Empty rows have zero output and LSE
    of negative infinity. TND query offsets include the initial zero.
    The online resolver preserves holes regardless of packed_causal_topk.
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
        _check(q, ori_kv, ori_sparse_indices, ori_block_table, seqused_ori_kv, cu_seqlens_q, query_offsets_cpu)
        rows, heads, dim = q.shape
        if ori_topk_length is not None and (
            ori_topk_length.dtype != torch.int32
            or ori_topk_length.shape not in ((rows,), (rows, 1))
            or ori_topk_length.device != q.device
            or not ori_topk_length.is_contiguous()
        ):
            raise ValueError("QSFA expects one contiguous INT32 TopK length per query")
        if sinks is not None and (
            sinks.dtype != torch.float32
            or sinks.shape != (heads,)
            or sinks.device != q.device
            or not sinks.is_contiguous()
        ):
            raise ValueError("QSFA expects one contiguous FP32 sink per head")
        output = q.new_empty((rows, heads, HEAD_DIM))
        lse = q.new_empty((1, rows, heads) if return_softmax_lse else (0,), dtype=torch.float32)
        _RUNNER(
            q,
            ori_kv,
            ori_sparse_indices,
            ori_block_table,
            seqused_ori_kv,
            cu_seqlens_q,
            ori_topk_length,
            sinks,
            output,
            lse,
            softmax_scale=dim**-0.5 if softmax_scale is None else softmax_scale,
            sparse_mode=int(ori_mask_mode),
            return_softmax_lse=bool(return_softmax_lse),
        )
        return output, lse
    raise NotImplementedError("this kernel implements quant_mode=2")
