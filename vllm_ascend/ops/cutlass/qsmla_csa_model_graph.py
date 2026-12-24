# SPDX-License-Identifier: Apache-2.0

import torch

_NUM_HEADS = 64
_Q_DIM = 576
_V_DIM = 512
_PAGE_SIZE = 128
_RECORD_BYTES = 656
_TOPK = 2048
_MAX_TABLE_WIDTH = 8192
_DEFAULT_SCALE = _Q_DIM**-0.5

_lib = torch.library.Library("qsmla_csa_model", "FRAGMENT")
_lib.define(
    "attention(Tensor q, Tensor ori, Tensor cmp, Tensor ori_table, Tensor cmp_table, Tensor idx, "
    "Tensor ori_lengths, Tensor cmp_lengths, bool lse=False, float? scale=None, "
    "bool cmp_causal=True) -> (Tensor, Tensor)"
)


def _check(q, ori, cmp, ori_table, cmp_table, idx, ori_lengths, cmp_lengths):
    if (
        ori_table.ndim != 2
        or cmp_table.ndim != 2
        or ori_table.shape[0] != cmp_table.shape[0]
        or ori_table.shape[0] == 0
        or not 0 < ori_table.shape[1] <= _MAX_TABLE_WIDTH
        or not 0 < cmp_table.shape[1] <= _MAX_TABLE_WIDTH
    ):
        raise ValueError("CSA expects two page tables with matching batches and at most 8192 columns")
    batch = ori_table.shape[0]
    if (
        q.ndim != 3
        or q.dtype != torch.bfloat16
        or q.shape[1:] != (_NUM_HEADS, _Q_DIM)
        or q.shape[0] == 0
        or q.shape[0] % batch
        or q.requires_grad
    ):
        raise ValueError("CSA expects BF16 inference queries [B * S1, 64, 576] with equal spans")
    for pool in (ori, cmp):
        if (
            pool.ndim != 4
            or pool.shape[1:] != (_PAGE_SIZE, 1, _RECORD_BYTES)
            or pool.dtype not in (torch.uint8, torch.float8_e4m3fn)
            or not 0 < pool.shape[0] < (1 << 25)
        ):
            raise ValueError("CSA expects packed uint8 or FP8 KV pools [P, 128, 1, 656]")
    rows = q.shape[0]
    if (
        idx.shape not in ((rows, _TOPK), (rows, 1, _TOPK))
        or ori_lengths.shape != (batch,)
        or cmp_lengths.shape != (batch,)
    ):
        raise ValueError("CSA expects Top-2048 indices and distinct per-bank KV lengths [B]")
    if any(x.dtype != torch.int32 for x in (ori_table, cmp_table, idx, ori_lengths, cmp_lengths)) or any(
        x.device != q.device or not x.is_contiguous()
        for x in (q, ori, cmp, ori_table, cmp_table, idx, ori_lengths, cmp_lengths)
    ):
        raise ValueError("CSA expects contiguous inputs on the same device and int32 metadata")


@torch.library.register_fake("qsmla_csa_model::attention")
def _fake(q, ori, cmp, ori_table, cmp_table, idx, ori_lengths, cmp_lengths, lse=False, scale=None, cmp_causal=True):
    _check(q, ori, cmp, ori_table, cmp_table, idx, ori_lengths, cmp_lengths)
    rows = q.shape[0]
    return q.new_empty((rows, _NUM_HEADS, _V_DIM)), q.new_empty(
        (1, rows, _NUM_HEADS) if lse else (0,), dtype=torch.float32
    )


@torch.library.impl(_lib, "attention", "PrivateUse1")
def _npu(q, ori, cmp, ori_table, cmp_table, idx, ori_lengths, cmp_lengths, lse=False, scale=None, cmp_causal=True):
    from .mixed_quant_sparse_flash_mla.glm_attention import attention

    _check(q, ori, cmp, ori_table, cmp_table, idx, ori_lengths, cmp_lengths)
    return attention(
        q,
        ori,
        cmp,
        ori_table,
        cmp_table,
        idx,
        ori_lengths,
        cmp_lengths,
        tuple(range(0, q.shape[0] + 1, q.shape[0] // ori_table.shape[0])),
        scale=_DEFAULT_SCALE if scale is None else scale,
        want_lse=lse,
        cmp_causal=cmp_causal,
    )


def attention(q, ori, cmp, ori_table, cmp_table, idx, ori_lengths, cmp_lengths, lse=False, scale=None, cmp_causal=True):
    """Run equal-span CSA with independent ORI/CMP lengths read from device on replay."""
    return torch.ops.qsmla_csa_model.attention.default(
        q, ori, cmp, ori_table, cmp_table, idx, ori_lengths, cmp_lengths, lse, scale, cmp_causal
    )
