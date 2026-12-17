# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Bind shared-slab views while retaining Core HiSparse allocation."""

import math
from collections.abc import Sequence
from dataclasses import replace
from typing import Any

import torch
from vllm.v1.attention.backend import MultipleOf
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroupRole, KVCacheSpec, MLAAttentionSpec, SparseCacheRole

from vllm_ascend.core.kv_cache_compat import get_group_layer_layouts, get_group_layout
from vllm_ascend.core.kv_cache_interface import AlignedKVCacheTensor, AscendSFAIndexerCacheSpec
from vllm_ascend.hisparse.c8 import WindowPrologSlots
from vllm_ascend.utils import vllm_version_is

if vllm_version_is("0.34.0"):
    from vllm.v1.kv_cache_interface import HiSparseHotSpec, HiSparseResidentSpec

    _SYNTHETIC_PAGE_SPECS: tuple[type[KVCacheSpec], ...] = (HiSparseHotSpec, HiSparseResidentSpec)
else:
    from vllm.v1.kv_cache_interface import HiSparsePageSpec

    _SYNTHETIC_PAGE_SPECS = (HiSparsePageSpec,)

# Ascend PA_BSND requires block_size >= 16 and divisible by 16.
PA_BLOCK_ALIGNMENT = 16


def _align_hisparse_slab_views(kv_cache_config: KVCacheConfig, kv_caches: dict[str, Any]) -> list[AlignedKVCacheTensor]:
    """Rebase Core's device views onto one aligned slice, without allocating or copying KV."""
    device_tensors = [t for t in kv_cache_config.kv_cache_tensors if not t.host_resident]
    reserved = [t for t in device_tensors if isinstance(t, AlignedKVCacheTensor)]
    if not reserved:
        if any(
            getattr(get_group_layout(g), "requires_aligned_device_slab", False) for g in kv_cache_config.kv_cache_groups
        ):
            raise RuntimeError("HiSparse AscendStore device views require a slab alignment reservation.")
        return []
    logical_size_bytes, alignment = reserved[0].logical_size, reserved[0].alignment
    if len(reserved) != len(device_tensors) or any(
        (t.logical_size, t.alignment) != (logical_size_bytes, alignment) for t in reserved
    ):
        raise ValueError("HiSparse device views require a consistent slab alignment reservation.")
    first_view = kv_caches[reserved[0].layers[0]]
    backing_storage = first_view.untyped_storage()
    reserved_bytes = logical_size_bytes + alignment - 1
    if backing_storage.nbytes() < reserved_bytes:
        raise ValueError("HiSparse device slab is missing its reserved alignment padding.")

    # Skip the fewest bytes needed to reach the next aligned address (zero if aligned).
    align_offset_bytes = -backing_storage.data_ptr() % alignment
    aligned_storage = backing_storage[align_offset_bytes : align_offset_bytes + logical_size_bytes]
    for tensor in reserved:
        for name in tensor.layers:
            view = kv_caches[name]
            if view.untyped_storage().data_ptr() != backing_storage.data_ptr():
                raise ValueError("HiSparse device cache views must share one backing allocation.")
            if view.ndim == 1 and view.element_size() == 1:
                # Core gives Resident and Hot the flat byte buffer. Drop all allocator padding.
                if view.storage_offset() != 0 or view.stride(0) != 1 or view.numel() < reserved_bytes:
                    raise ValueError("HiSparse raw device view must cover the reserved slab from its base.")
                kv_caches[name] = view.new_empty(0).set_(aligned_storage, 0, (logical_size_bytes,), (1,))
            else:
                # Typed offsets are in elements and remain relative to the shared slab base.
                kv_caches[name] = view.new_empty(0).set_(
                    aligned_storage, view.storage_offset(), view.size(), view.stride()
                )
    return reserved


def prepare_hisparse_cache_views(
    kv_cache_config: KVCacheConfig, kv_caches: dict[str, Any], forward_context: dict[str, Any]
) -> None:
    """Replace the view objects before Core binds them to layers or registers them with connectors.

    Callers that retain individual tensors before this hook would keep the original views.
    """
    prepared_caches = kv_caches.copy()
    reserved = _align_hisparse_slab_views(kv_cache_config, prepared_caches)
    _bind_indexer_views(prepared_caches, get_hisparse_indexer_specs(kv_cache_config), forward_context)
    _bind_glm54_window_views(kv_cache_config, prepared_caches, forward_context)
    kv_caches.update(prepared_caches)
    for tensor in reserved:
        tensor.size = tensor.logical_size


def bind_hisparse_prolog_slots(tables, layers, *, query_start_loc: torch.Tensor | None = None) -> None:
    """Pair flat Resident and Window views with per-group physical write slots."""
    tables.prolog_slots = tables.prolog_strides = None
    slots = tables.slot_mappings
    groups = {row.data_ptr(): i for i, row in enumerate(slots)}
    strides = [0] * len(groups)
    windows: dict[int, WindowPrologSlots] = {}
    for layer in layers:
        handle = getattr(layer, "hisparse_cache", None)
        if handle is None:
            window = getattr(layer, "window_prolog_slots", None)
            if isinstance(window, WindowPrologSlots):
                windows[window.group] = window
            continue
        # A cache handle can survive a rebind with a different slab layout.
        handle.prolog_slots = None
        if tables.cp_size != 1 or handle.draft_layer or handle.view is None:
            continue
        view = handle.view
        flat = view.attention_cache
        if view.cache.is_contiguous() or not flat.is_contiguous():
            continue
        group = groups.get(handle.slot_mapping.data_ptr())
        if group is None or strides[group] not in (0, view.attention_block_stride):
            continue
        strides[group] = view.attention_block_stride
        if tables.prolog_slots is None:
            tables.prolog_slots = torch.full_like(slots, -1)
        handle.prolog_slots = tables.prolog_slots[group]
    for group, window in windows.items():
        # A profiling bind must not retain its output when the worker rebinds.
        window.logical = window.physical = window.query_start_loc = None
        if (
            tables.cp_size != 1
            or query_start_loc is None
            or group >= len(strides)
            or strides[group]
            or tables.block_sizes[group] != window.page
        ):
            continue
        if tables.prolog_slots is None:
            tables.prolog_slots = torch.full_like(slots, -1)
        # The Triton output stride is in token rows, not physical pages.
        strides[group] = window.page * window.stride
        window.logical = slots[group]
        window.physical = tables.prolog_slots[group]
        window.query_start_loc = query_start_loc
    if any(strides):
        tables.prolog_strides = torch.tensor(strides, dtype=torch.int32, device=slots.device)


def use_expanded_hisparse_indexer(vllm_config: Any) -> bool:
    transfer = getattr(vllm_config, "kv_transfer_config", None)
    if not getattr(transfer, "is_kv_consumer", False):
        return False
    extra = transfer.kv_connector_extra_config or {}
    for child in extra.get("connectors", ()):
        options = child.get("kv_connector_extra_config") or {}
        if (
            child.get("kv_connector") == "MooncakeConnectorV2"
            and options.get("transfer_backend") == "memfabric"
            and options.get("use_layerwise", False)
        ):
            return True
    return False


def get_hisparse_push_window_alignment(vllm_config, groups) -> int:
    """Return the prefix alignment of a HiSparse Push consumer."""
    cache = getattr(vllm_config, "cache_config", None)
    transfer = getattr(vllm_config, "kv_transfer_config", None)
    # Push sees a child transfer config. The resolved cache groups, rather
    # than that config's connector list, carry the Indexer page geometry.
    if not (
        getattr(cache, "enable_prefix_caching", False)
        and getattr(transfer, "is_kv_consumer", False)
        and any(group.role is KVCacheGroupRole.HISPARSE_INDEXER for group in groups)
    ):
        return 0
    dcp = vllm_config.parallel_config.decode_context_parallel_size
    sizes = []
    for group in groups:
        spec = get_group_layout(group)
        if getattr(group, "prefix_cacheable", getattr(spec, "prefix_cacheable", True)):
            sizes.append(spec.block_size * (dcp if spec.dcp_sharded else 1))
    return math.lcm(*sizes)


def adapt_hisparse_window_retention(vllm_config: Any, groups: list[Any]) -> list[Any]:
    """Extend Window retention across HiSparse's coarse prefix alignment."""
    from vllm_ascend.core.kv_cache_compat import KVCacheGroupSpec, UniformTypeKVCacheSpecs
    from vllm_ascend.models.glm54.cache_config import Glm54WindowCacheSpec, is_glm54_model

    if not (use_expanded_hisparse_indexer(vllm_config) and is_glm54_model(vllm_config)):
        return groups
    alignment = get_hisparse_push_window_alignment(vllm_config, groups)
    if not alignment:
        return groups
    lookahead = max(0, getattr(vllm_config, "num_hash_lookahead_tokens", 0) - 1)
    result = []
    for group in groups:
        layouts = get_group_layer_layouts(group)
        if not all(isinstance(spec, Glm54WindowCacheSpec) for spec in layouts.values()):
            result.append(group)
            continue
        block_size = next(iter(layouts.values())).block_size
        if alignment <= block_size:
            result.append(group)
            continue
        # Keep the last reusable Window across the possible distance to the
        # coarse boundary, including Core's existing lookahead allowance.
        updated_layouts = {
            name: replace(spec, extra_retained_tokens=alignment + max(spec.extra_retained_tokens, lookahead))
            for name, spec in layouts.items()
        }
        if not isinstance(group, KVCacheGroupSpec):
            params = group.manager_config.params
            manager_config = replace(
                group.manager_config,
                params=replace(params, extra_retained_tokens=alignment + max(params.extra_retained_tokens, lookahead)),
            )
            result.append(replace(group, kv_cache_specs=updated_layouts, manager_config=manager_config))
        else:
            spec = group.kv_cache_spec
            if isinstance(spec, UniformTypeKVCacheSpecs):
                spec = UniformTypeKVCacheSpecs.from_specs(updated_layouts)
                assert spec is not None
            else:
                spec = next(iter(updated_layouts.values()))
            result.append(replace(group, kv_cache_spec=spec))
    return result


def align_hisparse_indexer_specs(
    specs: dict[str, KVCacheSpec],
    *,
    packed_row_bytes: int | None = None,
    expand_indexer_pages: bool = False,
) -> dict[str, KVCacheSpec]:
    """Declare dense indexer-page and C8 sub-page alignment to Core's planner.

    Core includes this alignment when sizing each physical device block, before
    choosing the block count. Non-sparse source MLA specs and host layout stay
    intact.
    """
    if packed_row_bytes is not None and packed_row_bytes <= 0:
        raise ValueError("HiSparse packed row width must be positive")
    indexer_page_alignment = 1
    if expand_indexer_pages:
        indexer_page_alignment = math.lcm(
            *(spec.page_size_bytes for spec in specs.values() if isinstance(spec, AscendSFAIndexerCacheSpec))
        )
    aligned = {}
    for name, spec in specs.items():
        current = spec.get_block_stride_alignment()
        alignment = current
        updates: dict[str, Any] = {}
        if isinstance(spec, AscendSFAIndexerCacheSpec):
            _validate_indexer_spec(spec)
            if spec.cache_sparse_li_c8 or spec.cache_sparse_li_mxfp8:
                # K and scale occupy separate contiguous regions within each
                # page. Reserve both before Core computes the layer stride.
                updates["page_size_padded"] = max(spec.page_size_bytes, spec.page_size_padded or 0)
                alignment = math.lcm(alignment, spec.head_size, spec.scale_dim * spec.scale_dtype.itemsize)
            else:
                alignment = math.lcm(alignment, spec.page_size_bytes)
        elif packed_row_bytes is not None and isinstance(spec, _SYNTHETIC_PAGE_SPECS):
            # Core derives these synthetic specs without the source row alignment.
            # Declare it before shared-slab sizing, never round runtime addresses.
            alignment = math.lcm(alignment, packed_row_bytes)
        elif (
            packed_row_bytes is not None
            and isinstance(spec, MLAAttentionSpec)
            and spec.cache_role is SparseCacheRole.SPARSE
            and spec.block_size >= PA_BLOCK_ALIGNMENT
            and spec.block_size % PA_BLOCK_ALIGNMENT == 0
        ):
            # Declare 16-row C8 PA_BSND sub-page alignment on sparse MLA specs
            # so Core propagates it when deriving the hot-cache pages.
            existing = spec.block_stride_alignment
            if existing is None or isinstance(existing, MultipleOf):
                target = MultipleOf(math.lcm(existing.base if existing is not None else 1, PA_BLOCK_ALIGNMENT))
                if target != existing:
                    updates["block_stride_alignment"] = target
            else:
                alignment = math.lcm(alignment, PA_BLOCK_ALIGNMENT * packed_row_bytes)
        if expand_indexer_pages and getattr(spec, "uses_packed_sfa_main_cache", False):
            alignment = math.lcm(alignment, indexer_page_alignment)
        if alignment != current:
            updates["block_stride_alignment"] = alignment
        aligned[name] = replace(spec, **updates) if updates else spec
    return aligned


def get_hisparse_indexer_specs(
    kv_cache_config: KVCacheConfig,
) -> dict[str, AscendSFAIndexerCacheSpec]:
    """Collect the Ascend indexer specs keyed by layer."""
    indexer_specs = {}
    for group in kv_cache_config.kv_cache_groups:
        for name, spec in get_group_layer_layouts(group).items():
            if isinstance(spec, AscendSFAIndexerCacheSpec):
                indexer_specs[name] = spec

    return indexer_specs


def hisparse_indexer_transfer_views(caches: Sequence[torch.Tensor], layer: Any) -> tuple[torch.Tensor, ...]:
    """Recover logical pages from the dense Indexer alias used by attention."""
    stride = getattr(layer, "hisparse_block_stride", 1)
    if stride > 1:
        (dense_cache,) = caches
        manager_size = getattr(layer, "hisparse_manager_block_size", dense_cache.shape[1])
        return (
            dense_cache.as_strided(
                ((dense_cache.shape[0] - 1) // stride + 1, manager_size, *dense_cache.shape[2:]),
                (dense_cache.stride(0) * stride, *dense_cache.stride()[1:]),
            ),
        )
    return tuple(caches)


def hisparse_indexer_zero_views(caches: Sequence[torch.Tensor], layer: Any) -> tuple[torch.Tensor, ...]:
    stride = layer.hisparse_block_stride
    if len(caches) == 1:
        return hisparse_indexer_transfer_views(caches, layer)
    # Expanded C8 pages interleave K and scale per kernel page. Zero exactly
    # the combined payload of each manager page, preserving neighboring layers.
    key = caches[0].view(torch.uint8)
    pages_per_block = layer.hisparse_manager_block_size // key.shape[1]
    kernel_bytes = key.stride(0)
    return (
        torch.as_strided(
            key,
            ((key.shape[0] - 1) // stride + 1, pages_per_block * kernel_bytes),
            (stride * kernel_bytes, 1),
        ),
    )


def _validate_indexer_spec(spec: AscendSFAIndexerCacheSpec) -> None:
    if spec.cache_sparse_li_c4:
        raise ValueError("HiSparse indexer C4 is not supported by this adapter.")
    if spec.cache_sparse_li_c8 or spec.cache_sparse_li_mxfp8:
        formats = (
            ((torch.float8_e4m3fn, torch.float8_e8m0fnu, 4),)
            if spec.cache_sparse_li_mxfp8
            else ((torch.int8, torch.float16, 1), (torch.float8_e4m3fn, torch.float32, 1))
        )
        if not (
            (spec.dtype, spec.scale_dtype, spec.scale_dim) in formats
            and spec.num_kv_heads == 1
            and spec.head_size == 128
            and spec.block_size > 0
            and spec.block_size % 128 == 0
            and spec.sfa_dcp_replicated_indexer_size == 1
        ):
            raise ValueError("HiSparse quantized indexer requires supported K128 scales and whole 128-token pages.")
    elif spec.scale_dim:
        raise ValueError("HiSparse indexer scales require an explicit supported quantization format.")


def _quantized_indexer_views(cache: torch.Tensor, spec: AscendSFAIndexerCacheSpec, block: int):
    """Alias the current Core allocation; retain no additional storage owner."""
    pages, heads, manager_size, row_bytes = cache.shape
    stride = cache.stride(0)
    width = spec.head_size
    key_bytes = block * heads * width
    scale_size = spec.scale_dtype.itemsize
    scale_dim = spec.scale_dim
    scale_row_bytes = scale_dim * scale_size
    scale_bytes = block * heads * scale_row_bytes
    offset = cache.storage_offset()
    # Core's view covers all bytes reserved for each token. The Indexer
    # kernels use a page with contiguous K followed by contiguous scales.
    if (
        cache.dtype != spec.dtype
        or (heads, manager_size, row_bytes) != (1, spec.block_size, spec.state_content_size_bytes)
        or manager_size % block
        or cache.stride()[2:] != (row_bytes, 1)
        or pages <= 0
        or stride < manager_size * row_bytes
        or stride % width
        or (offset + key_bytes) % scale_row_bytes
        or stride % scale_row_bytes
        or offset + (pages - 1) * stride + manager_size * row_bytes > cache.untyped_storage().nbytes()
    ):
        raise ValueError("Invalid HiSparse C8 indexer K/scale page geometry.")
    block_stride = 1
    if manager_size != block:
        # Store contiguous K and scale for each 128-token subpage. The
        # expanded aliases span slab gaps, which are skipped by physical IDs.
        kernel_bytes = key_bytes + scale_bytes
        block_stride, remainder = divmod(stride, kernel_bytes)
        if remainder:
            raise ValueError("HiSparse C8 Indexer slab stride must cover whole kernel pages.")
        pages = (pages - 1) * block_stride + manager_size // block
        stride = kernel_bytes
    key = torch.as_strided(cache, (pages, block, heads, width), (stride, width, width, 1))
    # Reinterpret only a zero-length contiguous alias before constructing the
    # scale view; dtype conversion of a strided tensor would impose unrelated
    # constraints on its last axis. Offsets below are absolute storage offsets.
    raw = torch.as_strided(cache, (0,), (1,), storage_offset=0).view(spec.scale_dtype)
    scale = torch.as_strided(
        raw,
        (pages, block, heads, scale_dim),
        (stride // scale_size, heads * scale_dim, scale_dim, 1),
        storage_offset=(offset + key_bytes) // scale_size,
    )
    if spec.cache_sparse_li_mxfp8:
        scale = scale.view(pages, block, heads, scale_dim // 2, 2)
    return (key, scale), block_stride


def write_hisparse_indexer_c8(key, scale, values, scales, slots) -> None:
    """Write byte-preserving K and scales using this layer's page stride.

    Derive aliases from the current cache tuple, so profiling-cache replacement
    and teardown cannot leave a second set of persistent cache references.
    """
    from vllm_ascend.ops.triton.sfa_indexer_store import store_indexer_key_scale

    block, width = key.shape[1], key.shape[-1]
    count = slots.numel()
    if scale.dtype == torch.float8_e8m0fnu:
        # Store four E8M0 scales as one word, retaining the kernel slot checks.
        if scales.dtype != scale.dtype or scales.numel() != count * 4:
            raise ValueError("HiSparse MXFP8 indexer requires four E8M0 scales per token.")
        scales = scales.contiguous().view(-1, 4).view(torch.int32)
        scale = scale.flatten(-2).view(torch.int32)
    if values.numel() != count * width or scales.numel() != count:
        raise ValueError("HiSparse C8 indexer writes require matching token/slot counts.")
    if (
        values.dtype != key.dtype
        or (key.dtype, scale.dtype)
        not in ((torch.int8, torch.float16), (torch.float8_e4m3fn, torch.float32), (torch.float8_e4m3fn, torch.int32))
        or scales.dtype not in (scale.dtype, torch.float32)
    ):
        raise ValueError("HiSparse C8 indexer writes require matching K and scale dtypes.")
    scale_bits = torch.int16 if scale.dtype == torch.float16 else torch.int32
    store_indexer_key_scale(
        values.contiguous().view(torch.int8).reshape(-1, width),
        scales.to(scale.dtype).contiguous().view(scale_bits).reshape(-1),
        slots.reshape(-1),
        key.view(torch.int8),
        scale.view(scale_bits),
        block_size=block,
        key_block_stride=key.stride(0),
        scale_block_stride=scale.stride(0),
    )


def _bind_indexer_views(
    kv_caches: dict[str, Any], indexer_specs: dict[str, AscendSFAIndexerCacheSpec], forward_context: dict[str, Any]
) -> None:
    from vllm_ascend.attention.indexer import AscendHiSparseIndexerBackend

    (kernel_block_size,) = AscendHiSparseIndexerBackend.get_supported_kernel_block_sizes()
    block_strides = []
    for name, spec in indexer_specs.items():
        cache = kv_caches[name]
        # The indexer kernels address dense pages. Expand the view over the
        # shared slab and let the layer scale its block IDs and write slots.
        if cache.ndim != 4 or cache.shape[1] != spec.num_kv_heads:
            raise ValueError(f"Unexpected HiSparse indexer cache shape for {name}: {tuple(cache.shape)}")
        manager_size = cache.shape[2]
        if spec.cache_sparse_li_c8 or spec.cache_sparse_li_mxfp8:
            kv_caches[name], stride = _quantized_indexer_views(cache, spec, kernel_block_size)
            block_strides.append((forward_context[name], manager_size, stride))
            continue
        block_size = min(kernel_block_size, manager_size)
        page_elements = block_size * spec.num_kv_heads * spec.head_size
        if manager_size % block_size or cache.stride(0) % page_elements:
            raise ValueError("HiSparse indexer slab stride must be a whole number of indexer pages.")
        block_stride = cache.stride(0) // page_elements
        physical_blocks = (cache.shape[0] - 1) * block_stride + manager_size // block_size
        indexer_cache = torch.as_strided(
            cache,
            size=(physical_blocks, block_size, spec.num_kv_heads, spec.head_size),
            stride=(page_elements, spec.num_kv_heads * spec.head_size, spec.head_size, 1),
        )
        block_strides.append((forward_context[name], manager_size, block_stride))
        kv_caches[name] = (indexer_cache,)
    for layer, manager_size, block_stride in block_strides:
        layer.hisparse_manager_block_size = manager_size
        layer.hisparse_block_stride = block_stride


def _bind_glm54_window_views(kv_cache_config, kv_caches, forward_context) -> None:
    from vllm_ascend.hisparse.c8 import C8_ROW_BYTES
    from vllm_ascend.models.glm54.cache_config import Glm54WindowCacheSpec

    for group_id, group in enumerate(kv_cache_config.kv_cache_groups):
        layouts = get_group_layer_layouts(group)
        windows = []
        for name, spec in layouts.items():
            if not isinstance(spec, Glm54WindowCacheSpec):
                continue
            cache = kv_caches[name]
            page_bytes = spec.block_size * C8_ROW_BYTES
            if (
                not spec.uses_packed_sfa_main_cache
                or cache.dtype not in (torch.int8, torch.float8_e4m3fn)
                or cache.ndim != 4
                or cache.shape[1:] != (1, spec.block_size, C8_ROW_BYTES)
                or cache.stride()[2:] != (C8_ROW_BYTES, 1)
                or cache.stride(0) < page_bytes
                or cache.stride(0) % page_bytes
            ):
                raise ValueError(
                    "HiSparse Loop Window requires packed C8 pages with a whole-page stride: "
                    f"shape={tuple(cache.shape)}, stride={cache.stride()}, dtype={cache.dtype}, spec={spec}"
                )
            stride = cache.stride(0) // page_bytes
            pages = (cache.shape[0] - 1) * stride + 1
            kv_caches[name] = (
                torch.as_strided(
                    cache,
                    (pages, spec.block_size, 1, C8_ROW_BYTES),
                    (page_bytes, C8_ROW_BYTES, C8_ROW_BYTES, 1),
                ),
            )
            layer = forward_context[name]
            layer.hisparse_block_stride = stride
            layer.window_prolog_slots = None
            if (
                cache.dtype == torch.float8_e4m3fn
                and stride > 1
                and max(pages, stride) * spec.block_size <= torch.iinfo(torch.int32).max
            ):
                windows.append((layer, spec.block_size, stride))

        # The kernel has a single row stride per group. Reject the entire
        # group if any member uses another layout or has no token mapping.
        if not windows or len(windows) != len(layouts) or not getattr(group, "uses_slot_mapping", False):
            continue
        _, page, stride = windows[0]
        if all((p, s) == (page, stride) for _, p, s in windows):
            mapping = WindowPrologSlots(group_id, page, stride)
            for layer, _, _ in windows:
                layer.window_prolog_slots = mapping
