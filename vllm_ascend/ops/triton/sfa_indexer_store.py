# SPDX-License-Identifier: Apache-2.0
"""Prepare page coordinates and publish native-quantized indexer keys and scales.

Keep native quantization and its INT8 tie behavior. Only final scale conversion
and the two scatters are fused. Valid cache slots must be unique, as provided
by decode slot mapping; padded negative slots are skipped.
"""

import torch
from vllm.triton_utils import HAS_TRITON, tl, triton


@triton.jit(
    do_not_specialize=["num_slots", "capacity"],
    do_not_specialize_on_alignment=["slots_ptr", "out_ptr"],
)
def _build_indexer_scatter_indices(
    slots_ptr, out_ptr, num_slots, capacity, PAGE_SHIFT: tl.constexpr, TILE: tl.constexpr
):
    rows = tl.program_id(0) * TILE + tl.arange(0, TILE)
    slots = tl.load(slots_ptr + rows, mask=rows < num_slots, other=-1)
    # Signed arithmetic shift implements floor division even for PAD_SLOT_ID.
    pages = slots >> PAGE_SHIFT
    offsets = slots & ((1 << PAGE_SHIFT) - 1)
    pairs = tl.reshape(tl.join(pages, offsets), (2 * TILE,))
    indices = tl.program_id(0) * (2 * TILE) + tl.arange(0, 2 * TILE)
    tl.store(out_ptr + indices, pairs, mask=indices < 2 * capacity)


def build_indexer_scatter_indices(
    slots: torch.Tensor, page_size: int, out: torch.Tensor, *, launchers: dict | None = None
) -> torch.Tensor:
    """Refresh persistent [capacity, 2] page/offset storage, including the captured padding tail."""
    count = slots.numel()
    if page_size <= 0 or slots.ndim != 1 or out.ndim != 2 or out.shape[1] != 2 or count > out.shape[0]:
        raise ValueError("Invalid indexer slot geometry")
    if slots.dtype != out.dtype or slots.device != out.device or slots.dtype not in (torch.int32, torch.int64):
        raise ValueError("Indexer slots and output must share a device and integer dtype")
    capacity = out.shape[0]
    indices = out[:count]
    if (
        HAS_TRITON
        and slots.device.type == "npu"
        and count
        and (page_size & (page_size - 1)) == 0
        and slots.is_contiguous()
        and out.is_contiguous()
    ):
        # A fixed tile covers common small decode batches without specializing on row counts.
        tile = 256
        # Reuse only the executable and its fixed grid. Bind live pointers,
        # length and current stream on every call, including graph capture.
        kernel = _build_indexer_scatter_indices
        key = (slots.device, slots.dtype, capacity, page_size)
        if getattr(kernel, "pre_run_hooks", ()):
            launchers = None
        cached = launchers.get(key) if launchers is not None else None
        if cached is not None:
            launch, constants = cached
            launch(slots, out, count, capacity, *constants)
        else:
            grid = (triton.cdiv(capacity, tile), 1, 1)
            shift = page_size.bit_length() - 1
            compiled = kernel[grid](slots, out, count, capacity, shift, tile)
            if launchers is not None and hasattr(compiled, "src"):
                # As in the KDA state-copy plan, Triton versions differ in
                # whether constexpr arguments appear in the launch signature.
                constants = (shift, tile) if "constexpr" in compiled.src.signature.values() else ()
                launchers[key] = (compiled[grid], constants)
    else:
        if count:
            torch.stack((slots // page_size, slots % page_size), dim=-1, out=indices)
        out[count:, 0].fill_(-1)
        out[count:, 1].fill_(page_size - 1)
    return indices


@triton.jit(do_not_specialize=["capacity", "key_block_stride", "scale_block_stride"])
def _store_indexer_key_scale(
    quant_ptr,
    scales_ptr,
    slots_ptr,
    cache_ptr,
    scale_cache_ptr,
    capacity,
    key_block_stride,
    scale_block_stride,
    KEY_WIDTH: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    column = tl.arange(0, KEY_WIDTH)
    key = tl.load(quant_ptr + row * KEY_WIDTH + column)
    scale = tl.load(scales_ptr + row)
    slot = tl.load(slots_ptr + row).to(tl.int64)
    valid = (slot >= 0) & (slot < capacity)
    page = slot // BLOCK_SIZE
    offset = slot % BLOCK_SIZE
    tl.store(cache_ptr + page * key_block_stride + offset * KEY_WIDTH + column, key, valid)
    tl.store(scale_cache_ptr + page * scale_block_stride + offset, scale, valid)


def store_indexer_key_scale(
    quant: torch.Tensor,
    scales: torch.Tensor,
    slots: torch.Tensor,
    cache: torch.Tensor,
    scale_cache: torch.Tensor,
    *,
    block_size: int = 1,
    key_block_stride: int | None = None,
    scale_block_stride: int | None = None,
) -> None:
    """Publish at the existing cache-write point, after the connector wait."""
    rows = slots.numel()
    key_width = quant.shape[-1]
    key_block_stride = block_size * key_width if key_block_stride is None else key_block_stride
    scale_block_stride = block_size if scale_block_stride is None else scale_block_stride
    # Rows only set the launch grid; 12 was a test setting, not a kernel limit.
    _store_indexer_key_scale[(rows,)](
        quant,
        scales,
        slots,
        cache,
        scale_cache,
        cache.numel() // key_width,
        key_block_stride,
        scale_block_stride,
        key_width,
        block_size,
    )
