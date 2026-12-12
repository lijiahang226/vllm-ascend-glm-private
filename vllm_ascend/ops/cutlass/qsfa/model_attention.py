# SPDX-License-Identifier: Apache-2.0

import torch

_NUM_HEADS = 64
_Q_DIM = 576
_V_DIM = 512
_PAGE_SIZE = 128
_RECORD_BYTES = 656
_TOPK = 2048
_MAX_TABLE_WIDTH = 8192

_lib = torch.library.Library("qsfa", "FRAGMENT")
_lib.define(
    "model_attention(Tensor q, Tensor kv, Tensor indices, Tensor table, Tensor kv_lengths, "
    "float scale, Tensor? query_starts=None, int[]? host_offsets=None, bool cache_prefill_kv=False) -> Tensor"
)


_lib.define(
    "model_attention_with_lse(Tensor q, Tensor kv, Tensor indices, Tensor table, Tensor kv_lengths, "
    "float scale, Tensor query_starts, int[] host_offsets, int sparse_mode) -> (Tensor, Tensor)"
)


# Keep the translation edge explicit in the graph. Only the producer returns
# slots. Readers never return an alias of the supplied slot tensor.
_lib.define(
    "_shared_model_attention(Tensor q, Tensor kv, Tensor indices, Tensor table, Tensor kv_lengths, "
    "float scale, Tensor query_starts, int[] host_offsets, bool mapped) -> (Tensor, Tensor?)"
)


def _check(q, kv, indices, table, kv_lengths, query_starts, host_offsets):
    if q.ndim != 3 or q.shape[1:] != (_NUM_HEADS, _Q_DIM) or q.dtype != torch.bfloat16:
        raise ValueError("QSFA expects BF16 queries [T, 64, 576]")
    if (
        kv.ndim != 4
        or kv.shape[1:] != (_PAGE_SIZE, 1, _RECORD_BYTES)
        or kv.dtype
        not in (
            torch.uint8,
            torch.float8_e4m3fn,
        )
    ):
        raise ValueError("QSFA expects packed uint8 or FP8 KV [P, 128, 1, 656]")
    if table.ndim != 2 or table.dtype != torch.int32 or not 0 < table.shape[1] <= _MAX_TABLE_WIDTH:
        raise ValueError("QSFA expects an int32 page table [B, pages] with at most 8192 columns")
    rows, batch = q.shape[0], table.shape[0]
    if rows == 0 or batch == 0 or kv_lengths.shape != (batch,) or kv_lengths.dtype != torch.int32:
        raise ValueError("QSFA expects nonempty queries and int32 KV lengths [B]")
    if indices.dtype != torch.int32 or indices.shape not in ((rows, _TOPK), (rows, 1, _TOPK)):
        raise ValueError("QSFA expects int32 sparse indices [T, 2048] or [T, 1, 2048]")
    tensors = (kv, indices, table, kv_lengths)
    if query_starts is None:
        if host_offsets is not None or rows % batch:
            raise ValueError("QSFA expects equal query spans when query starts are omitted")
    else:
        if query_starts.shape != (batch + 1,) or query_starts.dtype != torch.int32 or host_offsets is None:
            raise ValueError("QSFA expects int32 query starts [B + 1] and matching host offsets")
        tensors += (query_starts,)
    if not q.is_contiguous() or any(x.device != q.device or not x.is_contiguous() for x in tensors):
        raise ValueError("QSFA expects contiguous inputs on the same device")


@torch.library.register_fake("qsfa::model_attention")
def _output(q, kv, indices, table, kv_lengths, scale, query_starts=None, host_offsets=None, cache_prefill_kv=False):
    _check(q, kv, indices, table, kv_lengths, query_starts, host_offsets)
    return q.new_empty((q.shape[0], _NUM_HEADS, _V_DIM))


@torch.library.impl(_lib, "model_attention", "PrivateUse1")
def _npu(q, kv, indices, table, kv_lengths, scale, query_starts=None, host_offsets=None, cache_prefill_kv=False):
    from .updated.qsfa_group_wide import run

    _check(q, kv, indices, table, kv_lengths, query_starts, host_offsets)
    uniform = query_starts is None
    if uniform:
        span = q.shape[0] // table.shape[0]
        host_offsets = tuple(range(0, q.shape[0] + 1, span))
        query_starts = torch.arange(0, q.shape[0] + 1, span, device=q.device, dtype=torch.int32)
    # The standalone release uses a zero-logit sink. GLM Pass1 supplies
    # its live starts and uses the no-sink softmax.
    sinks = q.new_zeros((_NUM_HEADS,), dtype=torch.float32) if uniform else None
    result, _ = run(
        q,
        2,
        ori_kv=kv,
        ori_sparse_indices=indices,
        ori_block_table=table,
        cu_seqlens_q=query_starts,
        seqused_ori_kv=kv_lengths,
        softmax_scale=scale,
        ori_mask_mode=3,
        layout_q="TND",
        layout_kv="PA_BSND",
        packed_causal_topk=uniform,
        cache_prefill_kv=cache_prefill_kv,
        query_offsets_cpu=host_offsets,
        sinks=sinks,
    )
    return result


@torch.library.register_fake("qsfa::_shared_model_attention")
def _shared_output(q, kv, indices, table, kv_lengths, scale, query_starts, host_offsets, mapped):
    output = _output(q, kv, indices, table, kv_lengths, scale, query_starts, host_offsets)
    return output, None if mapped else torch.empty_like(indices)


@torch.library.impl(_lib, "_shared_model_attention", "PrivateUse1")
def _shared_npu(q, kv, indices, table, kv_lengths, scale, query_starts, host_offsets, mapped):
    from .updated.qsfa_group_wide import _run_quant_mode2

    _check(q, kv, indices, table, kv_lengths, query_starts, host_offsets)
    return _run_quant_mode2(
        q,
        kv,
        indices,
        table,
        query_starts,
        None,
        kv_lengths,
        None,
        None,
        scale,
        mask=3,
        want_lse=False,
        packed_causal_topk=False,
        query_offsets_cpu=host_offsets,
        share_translation=True,
        indices_are_mapped=mapped,
    )


def shared_model_attention(q, kv, indices, table, kv_lengths, scale, query_starts, host_offsets, *, mapped):
    """Pass1 only. Mapped rows must come from the same TopK write and KV layout."""
    return torch.ops.qsfa._shared_model_attention.default(
        q, kv, indices, table, kv_lengths, scale, query_starts, host_offsets, mapped
    )


@torch.library.register_fake("qsfa::model_attention_with_lse")
def _output_with_lse(q, kv, indices, table, kv_lengths, scale, query_starts, host_offsets, sparse_mode):
    _check(q, kv, indices, table, kv_lengths, query_starts, host_offsets)
    return q.new_empty((q.shape[0], _NUM_HEADS, _V_DIM)), q.new_empty((q.shape[0], _NUM_HEADS, 1), dtype=torch.float32)


@torch.library.impl(_lib, "model_attention_with_lse", "PrivateUse1")
def _npu_with_lse(q, kv, indices, table, kv_lengths, scale, query_starts, host_offsets, sparse_mode):
    from .updated.qsfa_group_wide import run

    _check(q, kv, indices, table, kv_lengths, query_starts, host_offsets)
    output, lse = run(
        q,
        2,
        ori_kv=kv,
        ori_sparse_indices=indices,
        ori_block_table=table,
        cu_seqlens_q=query_starts,
        seqused_ori_kv=kv_lengths,
        softmax_scale=scale,
        ori_mask_mode=sparse_mode,
        layout_q="TND",
        layout_kv="PA_BSND",
        query_offsets_cpu=host_offsets,
        return_softmax_lse=True,
    )
    # A rank can own a nonempty cache but no selected index for a given query.
    empty = (indices.reshape(q.shape[0], _TOPK) < 0).all(dim=-1).view(-1, 1, 1)
    lse = lse.transpose(0, 1).transpose(1, 2).masked_fill(empty, -torch.inf)
    return output.masked_fill(empty, 0), lse


def model_attention_with_lse(q, kv, indices, table, kv_lengths, scale, query_starts, host_offsets, sparse_mode):
    return torch.ops.qsfa.model_attention_with_lse.default(
        q, kv, indices, table, kv_lengths, scale, query_starts, host_offsets, sparse_mode
    )


def model_attention(
    q, kv, indices, table, kv_lengths, scale, query_starts=None, host_offsets=None, *, cache_prefill_kv=False
):
    """Run QSFA as a single graph node, with optional live query starts for GLM."""
    return torch.ops.qsfa.model_attention.default(
        q, kv, indices, table, kv_lengths, scale, query_starts, host_offsets, cache_prefill_kv
    )
