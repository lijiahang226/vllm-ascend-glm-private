"""Host-side tensor validation and 6-query view building for QLI V2.

The two experimental 6Q score kernels and their compile/run wrappers were
retired after the 6Qx256 path became the production S1 body; only the shape
validation and dynamic descriptor builder are kept because ``kernels.s1``
reuses them for its own launches.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import catlass.tla as tla

if TYPE_CHECKING:
    import torch


MX_SCALE_GROUP_NUM = 32
# Strict LI task rows address 256-token S2 tiles (the
# ``quant_lightning_indexer_v2_metadata_li_ld`` ABI).  A kernel with a smaller
# local K tile covers several local tiles per scheduled tile.
STRICT_S2_TILE_TOKENS = 256


def _as_uint8(tensor: torch.Tensor) -> torch.Tensor:
    import torch

    return tensor if tensor.dtype == torch.uint8 else tensor.view(torch.uint8)


def _tensor(tensor: torch.Tensor, tag, shape=None, element_type=None):
    if shape is None:
        desc = tla.from_dlpack(tensor, layout_tag=tag)
    else:
        desc = tla.from_dlpack(tensor, layout_tag=tag, origin_shape=shape, element_type=element_type)
    return desc.mark_layout_dynamic()


def _layout_and_page(k, layout_k, page_size):
    """Resolve static layout/page parameters without inspecting device values."""
    if layout_k is None:
        layout_k = "PA_BBND" if k.ndim == 4 else "TND"
    aliases = {"PA": "PA_BBND", "PA_BBND": "PA_BBND", "TND": "TND"}
    try:
        layout_k = aliases[str(layout_k).upper()]
    except KeyError as exc:
        raise ValueError("layout_k must be 'TND', 'PA' or 'PA_BBND'") from exc
    if layout_k == "PA_BBND":
        if k.ndim != 4:
            raise ValueError("PA K must have shape [P,page_size,1,64]")
        physical_page = int(k.shape[1])
        if page_size is not None and int(page_size) != physical_page:
            raise ValueError("page_size must match K.shape[1]")
        page_size = physical_page
        if page_size < 16 or page_size % 16:
            raise ValueError("PA page_size must be a positive multiple of 16")
    else:
        page_size = 128 if page_size is None else int(page_size)
    return layout_k, page_size


def qli_v2_6q_views(
    q,
    k,
    sq,
    sk,
    w,
    task_metadata,
    scores,
    *,
    block_table=None,
    control=None,
    layout_k=None,
    page_size=None,
    quant_mode=None,
):
    """Statically validate raw tensors and return nine dynamic TLA descriptors.

    For TND/no-control launches the unused block-table/control descriptors alias
    ``task_metadata``; their reads are removed by constexpr branches.  No device
    tensor is copied or synchronized by this function.
    """
    import torch

    q = _as_uint8(q)
    k = _as_uint8(k)
    if quant_mode is None:
        quant_mode = 3 if q.shape[-1] == 128 else 5
    fp8_mode = int(quant_mode) == 1
    if fp8_mode:
        if sq.dtype != torch.float32 or sk.dtype != torch.float32:
            raise ValueError("FP8 descales must be float32")
    else:
        sq = _as_uint8(sq)
        sk = _as_uint8(sk)
    if int(quant_mode) in (1, 3):
        data_dim = 128
        data_type = tla.Float8E4M3FN
    elif int(quant_mode) == 5:
        data_dim = 64
        data_type = tla.Float4E2M1
    else:
        raise ValueError("quant_mode must be 1 (FP8), 3 (MXFP8) or 5 (MXFP4)")
    layout_k, page_size = _layout_and_page(k, layout_k, page_size)
    tensors = [q, k, sq, sk, w, task_metadata, scores]
    if block_table is not None:
        tensors.append(block_table)
    if control is not None:
        tensors.append(control)
    if any(not tensor.is_contiguous() for tensor in tensors):
        raise ValueError("all batched S1 tensors must be contiguous")
    if q.ndim != 3 or tuple(q.shape[1:]) != (32, data_dim):
        raise ValueError(f"q must have packed shape [T1,32,{data_dim}]")
    total_q = q.shape[0]
    if layout_k == "TND":
        valid_tnd = (k.ndim == 3 and tuple(k.shape[1:]) == (1, data_dim)) or (k.ndim == 2 and k.shape[1] == data_dim)
        if not valid_tnd:
            raise ValueError(f"TND K must have packed shape [T2,1,{data_dim}]")
        total_k = k.shape[0]
    else:
        if k.ndim != 4 or tuple(k.shape[2:]) != (1, data_dim):
            raise ValueError(f"PA K must have packed shape [P,page_size,1,{data_dim}]")
        total_k = k.shape[0] * page_size
        if block_table is None:
            raise ValueError("PA K requires block_table[B,max_pages]")
        if (
            block_table.dtype != torch.int32
            or block_table.ndim != 2
            or block_table.shape[0] < 1
            or block_table.shape[1] < 1
        ):
            raise ValueError("block_table must be int32 [B,max_pages]")
        # Runtime k_len can be smaller than the 128-aligned scores stride, so
        # requiring ceil(max_k/page_size) entries would reject valid short PA
        # batches.  Device metadata owns the logical-page bound.
    if fp8_mode:
        if sq.numel() != total_q * 32:
            raise ValueError("sq must contain one FP32 scale per [T1,32]")
        if sk.numel() != total_k:
            raise ValueError("sk must contain one FP32 scale per K token")
    else:
        if sq.numel() != total_q * 32 * 4:
            raise ValueError("sq must contain [T1*32,4] E8M0 values")
        if sk.numel() != total_k * 4:
            raise ValueError("sk must have the same raw token prefix as K")
    if w.dtype != torch.float32 or tuple(w.shape) != (total_q, 32):
        raise ValueError("w must be float32 [T1,32]")
    if task_metadata.dtype != torch.int32 or task_metadata.ndim != 2:
        raise ValueError("task_metadata must be int32 [N,8]")
    if task_metadata.shape[0] < 1 or task_metadata.shape[1] != 8:
        raise ValueError("task_metadata must be int32 [N,8], with N >= 1")
    if control is not None and control.dtype != torch.int32:
        raise ValueError("control must be an int32 tensor with control[0]")
    if control is not None and control.numel() < 1:
        raise ValueError("control must contain at least one int32 value")
    if scores.dtype != torch.bfloat16 or scores.ndim != 2:
        raise ValueError("scores must be bfloat16 [T1,max_k]")
    if scores.shape[0] != total_q or scores.shape[1] < 128 or scores.shape[1] % 128:
        raise ValueError("scores must be [T1,max_k], max_k a positive multiple of 128")

    if fp8_mode:
        sq_desc = _tensor(sq.reshape(total_q * 32), tla.arch.RowMajor, (total_q * 32,), tla.Float32)
        sk_desc = _tensor(sk.reshape(total_k), tla.arch.RowMajor, (total_k,), tla.Float32)
    else:
        sq = sq.reshape(total_q * 32, 4)
        sk = sk.reshape(total_k, 4)
        sq_desc = _tensor(
            sq,
            tla.arch.RowMajorMxScaleA,
            (total_q * 32, 4),
            tla.Float8E8M0,
        )
        sk_desc = _tensor(sk, tla.arch.ColMajorMxScaleB, (4, total_k), tla.Float8E8M0)
    block_desc = _tensor(
        block_table if block_table is not None else task_metadata,
        tla.arch.RowMajor,
    )
    control_desc = _tensor(
        control.reshape(-1) if control is not None else task_metadata.reshape(-1),
        tla.arch.RowMajor,
    )
    return (
        _tensor(q, tla.arch.RowMajor, (total_q * 32, 128), data_type),
        _tensor(k, tla.arch.ColumnMajor, (128, total_k), data_type),
        sq_desc,
        sk_desc,
        _tensor(w, tla.arch.RowMajor),
        _tensor(task_metadata, tla.arch.RowMajor),
        _tensor(scores, tla.arch.RowMajor),
        block_desc,
        control_desc,
    )


__all__ = [
    "STRICT_S2_TILE_TOKENS",
    "_as_uint8",
    "_tensor",
    "_layout_and_page",
    "qli_v2_6q_views",
]
