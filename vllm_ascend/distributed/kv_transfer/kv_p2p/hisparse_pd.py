# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Adapt Mooncake transfers to HiSparse Host Source and NPU Indexer groups."""

import ctypes
import threading
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import Future
from dataclasses import replace
from functools import partial
from itertools import groupby
from typing import Any

import numpy as np
import numpy.typing as npt
import torch
from vllm.config import ModelConfig, VllmConfig
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig

from vllm_ascend.core.kv_cache_compat import UniformTypeKVCacheSpecs, get_group_layout
from vllm_ascend.core.kv_cache_interface import AscendSFAIndexerCacheSpec, AscendSlidingWindowMLASpec
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.base_worker import MooncakeBaseConnectorWorker
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.connector import MooncakePullConnector
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.metadata import (
    MooncakePPTransferMetadata,
    MooncakeTPTransferMetadata,
    MooncakeTransferMetadata,
    MooncakeTransferMetadataGroups,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.pull_worker import (
    MooncakePullRecvingThread,
    _MemFabricPullWorker,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.push_worker import (
    LayerTransferBatch,
    LayerTransferRequest,
    MooncakePushConnectorWorker,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.transport import _MemFabricTransport
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.utils import (
    as_kv_cache_tensors,
    collect_configured_register_regions,
)
from vllm_ascend.distributed.kv_transfer.utils.utils import as_uint64_transfer_array
from vllm_ascend.hisparse.c8 import C8_ROW_BYTES
from vllm_ascend.utils import get_kv_cache_tensor_layers

WriteAddresses = tuple[list[int], list[int], list[int]]


def _contiguous_page_ranges(local_ids: Sequence[int], remote_ids: Sequence[int]):
    """Return the lowest page IDs and page count for each run of matching full pages."""
    local = np.asarray(local_ids, dtype=np.uint64)
    remote = np.asarray(remote_ids, dtype=np.uint64)
    local_steps, remote_steps = np.diff(local.view(np.int64)), np.diff(remote.view(np.int64))
    joins = (local_steps == remote_steps) & (np.abs(local_steps) == 1)
    # Adjacent legal steps in opposite directions would revisit a page.
    turns = joins[1:] & joins[:-1] & (local_steps[1:] != local_steps[:-1])
    joins[1:] &= ~turns
    starts = np.concatenate(([0], np.flatnonzero(~joins) + 1))
    stops = np.concatenate((starts[1:], [local.size]))
    low = np.where(local[starts] <= local[stops - 1], starts, stops - 1)
    return local[low], remote[low], (stops - starts).astype(np.uint64)


def _is_packed_c8_window(spec) -> bool:
    if isinstance(spec, UniformTypeKVCacheSpecs):
        return all(_is_packed_c8_window(layer) for layer in spec.kv_cache_specs.values())
    return (
        isinstance(spec, AscendSlidingWindowMLASpec)
        and getattr(spec, "uses_packed_sfa_main_cache", False)
        and spec.head_size == C8_ROW_BYTES
        and spec.dtype in (torch.int8, torch.float8_e4m3fn)
    )


class _HiSparsePullThread(MooncakePullRecvingThread):
    def _append_spec_transfer_addresses(
        self,
        spec_index,
        remote_pcp_rank,
        remote_tp_rank,
        remote_pcp_size,
        remote_tp_size,
        remote_dcp_size,
        transfer_entries_by_layer,
        remote_metadata,
        src_list,
        dst_list,
        length_list,
    ) -> Callable[[], None] | None:
        if self.pcp_size != 1 or remote_dcp_size != 1:
            raise ValueError("HiSparse Pull requires D PCP=1 and P DCP=1")
        host_layers = {
            pair: entries
            for pair, entries in transfer_entries_by_layer.items()
            if self.kv_cache_config.kv_cache_groups[self.group_indices[pair[0]]].host_resident
        }
        ordinary = {pair: entries for pair, entries in transfer_entries_by_layer.items() if pair not in host_layers}
        if ordinary:
            super()._append_spec_transfer_addresses(
                spec_index,
                remote_pcp_rank,
                remote_tp_rank,
                remote_pcp_size,
                remote_tp_size,
                remote_dcp_size,
                ordinary,
                remote_metadata,
                src_list,
                dst_list,
                length_list,
            )
        if not host_layers:
            return None

        pages_to_reorder: dict[int, tuple[int, int, int]] = {}
        spec = self.kv_cache_specs[spec_index]
        peer = remote_metadata.metadata_by_pcp_rank[remote_pcp_rank].metadata_by_tp_rank[remote_tp_rank]
        for (local_index, remote_index), entries in host_layers.items():
            self._append_host_layer_reads(
                spec,
                local_index,
                remote_index,
                peer.kv_caches_base_addr[remote_index],
                remote_metadata,
                entries,
                local_chunks=src_list,
                remote_chunks=dst_list,
                length_chunks=length_list,
                pages_to_reorder=pages_to_reorder,
            )
        return partial(self._reorder_host_pages, pages_to_reorder) if pages_to_reorder else None

    def _append_host_layer_reads(
        self,
        spec,
        local_index,
        remote_index,
        remote_bases,
        remote_metadata,
        entries,
        *,
        local_chunks,
        remote_chunks,
        length_chunks,
        pages_to_reorder,
    ):
        row_bytes, components = self._host_pull_components(
            spec, local_index, remote_index, remote_bases, remote_metadata
        )
        local_base = self.kv_caches_base_addr[local_index][0]
        local_stride = self.block_strides[local_index][0]
        page_bytes = spec.block_size * row_bytes
        can_coalesce = len(components) == 1 and local_stride == components[0][1] == page_bytes
        local_dsts: list[int] = []
        remote_srcs: list[int] = []
        lengths: list[int] = []
        for _, local_blocks, remote_blocks in entries:
            if can_coalesce:
                if len(local_blocks) != len(remote_blocks):
                    raise ValueError("HiSparse Pull requires matching local and remote block counts")
                if not local_blocks:
                    continue
                remote_base, remote_stride, _, _ = components[0]
                self._append_block_transfer_addresses(
                    _contiguous_page_ranges(local_blocks, remote_blocks),
                    local_base,
                    remote_base,
                    local_stride,
                    remote_stride,
                    page_bytes,
                    local_chunks,
                    remote_chunks,
                    length_chunks,
                )
                continue
            for local_block, remote_block in zip(local_blocks, remote_blocks, strict=True):
                local_page = local_base + local_block * local_stride
                if self._append_host_page_reads(
                    local_page, remote_block, components, spec.block_size, row_bytes, local_dsts, remote_srcs, lengths
                ):
                    pages_to_reorder[local_page] = (spec.block_size, row_bytes, components[0][2])
        if lengths:
            local_chunks.append(as_uint64_transfer_array(local_dsts))
            remote_chunks.append(as_uint64_transfer_array(remote_srcs))
            length_chunks.append(as_uint64_transfer_array(lengths))

    @staticmethod
    def _append_host_page_reads(
        local_page, remote_block, components, tokens_per_page, row_bytes, local_dsts, remote_srcs, lengths
    ):
        remote_pages = [
            (base + remote_block * stride, token_bytes, row_offset)
            for base, stride, token_bytes, row_offset in components
        ]
        # MemFabric READ accepts local destinations before remote sources.
        if len(remote_pages) == 1:
            remote_page, _, _ = remote_pages[0]
            local_dsts.append(local_page)
            remote_srcs.append(remote_page)
            lengths.append(tokens_per_page * row_bytes)
            return
        offset = 0
        for remote_page, token_bytes, _ in remote_pages:
            component_bytes = tokens_per_page * token_bytes
            local_dsts.append(local_page + offset)
            remote_srcs.append(remote_page)
            lengths.append(component_bytes)
            offset += component_bytes
        return True

    @staticmethod
    def _reorder_host_pages(pages: dict[int, tuple[int, int, int]]) -> None:
        scratch = np.empty(max(tokens * row_bytes for tokens, row_bytes, _ in pages.values()), dtype=np.uint8)
        for local_page, (tokens, row_bytes, first_component_bytes) in pages.items():
            page_bytes = tokens * row_bytes
            page = np.frombuffer((ctypes.c_uint8 * page_bytes).from_address(local_page), dtype=np.uint8)
            source = scratch[:page_bytes]
            source[:] = page
            rows = page.reshape(tokens, row_bytes)
            rows[:, :first_component_bytes] = source[: tokens * first_component_bytes].reshape(
                tokens, first_component_bytes
            )
            rows[:, first_component_bytes:] = source[tokens * first_component_bytes :].reshape(
                tokens, row_bytes - first_component_bytes
            )

    def _host_pull_components(self, spec, local_index, remote_index, bases, remote_metadata):
        """Describe P's MLA components and their offsets within a D Host row."""
        if len(self.kv_caches_base_addr[local_index]) != 1 or len(bases) not in (1, 2):
            raise ValueError("HiSparse Pull requires one Host Source and one or two P components")

        return _mla_components(
            spec.block_size,
            bases,
            remote_metadata,
            remote_index,
            self.block_lens[local_index][0],
            spec,
            getattr(self, "model_config", None),
        )


def _mla_components(
    tokens: int,
    bases: Sequence[int],
    source: MooncakeTransferMetadata | MooncakePPTransferMetadata,
    index: int,
    page_bytes: int,
    spec: AttentionSpec,
    model_config: ModelConfig | None,
) -> tuple[int, list[tuple[int, int, int, int]]]:
    sizes = source.block_lens[index]
    strides = source.block_strides[index]
    if len(bases) == 1 and len(source.block_shapes[index][0]) == 1:
        # Component-major MLA is advertised as one flat slot.
        if model_config is None:
            raise ValueError("HiSparse requires a model configuration to unpack a flat MLA slot")
        hf = model_config.hf_text_config
        latent_bytes = tokens * hf.kv_lora_rank * spec.dtype.itemsize
        rope_bytes = tokens * hf.qk_rope_head_dim * spec.dtype.itemsize
        if latent_bytes + rope_bytes > sizes[0]:
            raise ValueError("P MLA slot is smaller than its NoPE/RoPE payload")
        bases = [bases[0], bases[0] + latent_bytes]
        sizes = [latent_bytes, rope_bytes]
        strides = [strides[0], strides[0]]

    total_bytes = sum(sizes)
    if total_bytes != page_bytes:
        raise ValueError(
            f"HiSparse MLA component sizes {sizes} total {total_bytes} bytes, "
            f"but the Host Source page size is {page_bytes} bytes"
        )
    if any(size % tokens for size in sizes):
        raise ValueError(f"HiSparse MLA component sizes {sizes} must each be divisible by {tokens} tokens per page")

    row_offset = 0
    components = []
    for base, stride, size in zip(bases, strides, sizes, strict=True):
        token_bytes = size // tokens
        components.append((base, stride, token_bytes, row_offset))
        row_offset += token_bytes
    return row_offset, components


class _PushResidentImport:
    """Reserve request-owned GPU pages before the proxy dispatches P."""

    def __init__(self, coordinator) -> None:
        self.coordinator = coordinator
        self._pending: dict[str, set[int]] = {}
        self._completing: tuple[str, set[int]] | None = None
        self._finish = coordinator.finish_host_import
        self._plan = getattr(coordinator, "_plan_page_transfer", None)
        self._plan_many = getattr(coordinator, "_plan_page_transfers", None)
        self._promote = getattr(coordinator, "_promote_imported_pages", None)
        coordinator.finish_host_import = self.finish
        if self._plan_many is not None:
            coordinator._plan_page_transfers = self.plan_many
        elif self._plan is not None:
            coordinator._plan_page_transfer = self.plan
        if self._promote is not None:
            coordinator._promote_imported_pages = self.promote

    def reserve(self, request_id: str, start: int, count: int) -> tuple[tuple[int, ...], ...]:
        coordinator = self.coordinator
        managers = coordinator.resident_managers
        pool = coordinator.gpu_pool
        tokens = managers[0].block_size
        host_blocks = coordinator.host_manager.req_to_blocks[request_id]
        state = coordinator._get_request_state(request_id)
        spare = max(0, pool.get_num_free_blocks() - coordinator.transition_watermark)
        # Keep the full row contents of any locally cached partial prefix.
        first = (start + tokens - 1) // tokens
        last = min(
            (start + count + tokens - 1) // tokens,
            len(host_blocks),
            *(len(manager.req_to_blocks.get(request_id, ())) for manager in managers),
        )
        pages = []
        for index in range(last - 1, first - 1, -1):
            if host_blocks[index].is_null or index in state.pending_pages:
                continue
            blocks = [manager.get_resident_page(request_id, index) for manager in managers]
            needed = blocks.count(None)
            if needed > spare:
                continue
            new_blocks = iter(pool.get_new_blocks(needed)) if needed else iter(())
            resident_ids = []
            for manager, block in zip(managers, blocks, strict=True):
                if block is None:
                    block = next(new_blocks)
                    adopt_many = getattr(manager, "adopt_resident_pages", None)
                    adopted = (
                        adopt_many(request_id, (index,), (block,))
                        if adopt_many is not None
                        else manager.adopt_resident_page(request_id, index, block)
                    )
                    assert adopted
                resident_ids.append(block.block_id)
            spare -= needed
            if index < state.synced_pages:
                state.stale_pages.add(index)
            pages.append((index, *resident_ids))
        self._pending[request_id] = {page[0] for page in pages}
        return tuple(pages)

    def finish(self, request_id: str, *, failed: bool, **kwargs) -> None:
        pages = self._pending.pop(request_id, None)
        if (
            pages is not None
            and not failed
            and kwargs.get("restore", True)
            and request_id in self.coordinator._pending_imports
        ):
            self._completing = request_id, pages
        try:
            self._finish(request_id, failed=failed, **kwargs)
            if self._completing is not None and pages:
                coordinator = self.coordinator
                state = coordinator._get_request_state(request_id)
                # Make fully populated GPU copies reclaimable like completed
                # restores. A partial tail is still writable by Decode.
                clean = sorted(pages & state.valid_pages)
                if self._plan_many is not None:
                    state.pinned_clean.update(clean)
                    if coordinator._can_read_from_host(request_id):
                        coordinator._unpin_pages(request_id, state, clean)
                else:
                    for page in clean:
                        coordinator._page_became_clean(request_id, state, page)
        finally:
            self._completing = None

    def plan(self, request_id: str, page_idx: int, **kwargs) -> bool:
        if kwargs.get("restore") and self._completing is not None:
            importing, pages = self._completing
            if importing == request_id and page_idx in pages:
                return False
        assert self._plan is not None
        return self._plan(request_id, page_idx, **kwargs)

    def plan_many(self, request_id: str, page_indices: Iterable[int], budget: int, *, restore: bool = False) -> None:
        if restore and self._completing is not None and self._completing[0] == request_id:
            confirmed = self._completing[1]
            page_indices = (page for page in page_indices if page not in confirmed)
        assert self._plan_many is not None
        self._plan_many(request_id, page_indices, budget, restore=restore)

    def promote(self, request_id: str, num_pages: int, **kwargs) -> list[int]:
        if self._completing is not None and self._completing[0] == request_id:
            return []
        assert self._promote is not None
        return self._promote(request_id, num_pages, **kwargs)


class _HiSparseDestinationCaches(MooncakeBaseConnectorWorker):
    def _register_transfer_buffers(self, ptrs: list[int], lengths: list[int]) -> None:
        # URMA is communication-based: both P sources and D Host/Indexer destinations need MRs.
        regions: dict[int, int] = {}
        for ptr, length in zip(ptrs, lengths, strict=True):
            for base, size in getattr(self, "_host_pool_regions", {}).items():
                if base <= ptr < base + size:
                    if ptr + length > base + size:
                        raise ValueError("HiSparse transfer region exceeds its Host pool")
                    # Register the owner once instead of overlapping per-layer Source views.
                    ptr, length = base, size
                    break
            regions[ptr] = max(regions.get(ptr, 0), length)
        super()._register_transfer_buffers(list(regions), list(regions.values()))

    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor | list[torch.Tensor]]) -> None:
        config = self.kv_cache_config
        transfer_group_ids = set(config.transfer_group_ids)
        if config.hisparse_shared_host_pool and self.tp_rank != 0:
            # TP rank 0 imports the shared Host allocation for all local ranks.
            transfer_group_ids.difference_update(config.host_group_ids)
        excluded_layers = {
            name
            for group_id, group in enumerate(config.kv_cache_groups)
            if group_id not in transfer_group_ids
            for name in group.layer_names
        }
        caches = {name: cache for name, cache in kv_caches.items() if name not in excluded_layers}
        if self.kv_transfer_config.is_kv_consumer:
            self._prepare_destination_caches(caches, transfer_group_ids)

        # Keep group IDs and allocation geometry intact while narrowing the
        # layer list seen by the ordinary Mooncake registration flow.
        tensors = []
        for tensor in config.kv_cache_tensors:
            layers = [name for name in get_kv_cache_tensor_layers(tensor) if name not in excluded_layers]
            if not layers:
                continue
            logical_blocks = config.num_blocks_of(tensor)
            for name in layers:
                for cache in as_kv_cache_tensors(caches.get(name)):
                    if cache.shape[0] % logical_blocks:
                        raise ValueError(
                            f"KV cache layer {name!r} has {cache.shape[0]} physical blocks "
                            f"for {logical_blocks} logical blocks."
                        )
            tensors.append(replace(tensor, layers=layers))

        self.kv_cache_config = replace(config, kv_cache_tensors=tensors)
        try:
            super().register_kv_caches(caches)
        finally:
            self.kv_cache_config = config

    def _prepare_destination_caches(
        self, caches: dict[str, torch.Tensor | list[torch.Tensor]], transfer_group_ids: set[int]
    ) -> None:
        config = self.kv_cache_config
        context = self.vllm_config.compilation_config.static_forward_context
        host_group_ids = transfer_group_ids.intersection(config.host_group_ids)
        self._indexer_pages_per_block = {}
        source_parts = [
            cache
            for group_id in host_group_ids
            for name in config.kv_cache_groups[group_id].layer_names
            for cache in as_kv_cache_tensors(caches[name])
        ]
        if host_group_ids and (not source_parts or any(cache.device.type != "cpu" for cache in source_parts)):
            raise ValueError("HiSparse PD Source must consist of Host tensors")
        self._host_pool_regions = {
            cache.untyped_storage().data_ptr(): cache.untyped_storage().nbytes() for cache in source_parts
        }
        for group_id in transfer_group_ids:
            group = config.kv_cache_groups[group_id]
            if group.role != "hisparse_indexer" and not _is_packed_c8_window(get_group_layout(group)):
                continue
            for name in group.layer_names:
                stride = getattr(context[name], "hisparse_block_stride", 1)
                if stride > 1:
                    parts = as_kv_cache_tensors(caches[name])
                    if group.role == "hisparse_indexer":
                        manager_size = getattr(context[name], "hisparse_manager_block_size", parts[0].shape[1])
                        self._indexer_pages_per_block[name] = manager_size // parts[0].shape[1]
                    caches[name] = [cache[::stride] for cache in parts]

    def _set_host_handshake_layout(self) -> None:
        metadata = self.xfer_handshake_metadata
        assert isinstance(metadata, MooncakeTransferMetadata)
        config = self.kv_cache_config
        host_groups = set(config.host_group_ids)
        host_blocks = config.hisparse_host_num_blocks
        assert host_blocks is not None
        scales = list(metadata.block_size_scales)
        for index, (group_id, name) in enumerate(zip(metadata.group_indices, metadata.layer_names, strict=True)):
            if group_id in host_groups:
                parts = as_kv_cache_tensors(self.kv_caches[name])
                scales[index] = [cache.shape[0] // host_blocks for cache in parts[: len(scales[index])]]
            elif name in getattr(self, "_indexer_pages_per_block", {}):
                scales[index] = [self._indexer_pages_per_block[name]] * len(scales[index])
        host_layers = tuple(sorted(name for i in host_groups for name in config.kv_cache_groups[i].layer_names))
        self.xfer_handshake_metadata = replace(
            metadata,
            block_size_scales=scales,
            hisparse_host_layers=host_layers,
            hisparse_shared_host=config.hisparse_shared_host_pool,
        )


class _HiSparsePDWorker(_HiSparseDestinationCaches, _MemFabricPullWorker):
    receiving_thread_cls = _HiSparsePullThread

    def _create_recving_thread(self, ready_event: threading.Event) -> MooncakePullRecvingThread:
        self._set_host_handshake_layout()
        return super()._create_recving_thread(ready_event)


class _MemFabricPushWorker(_MemFabricTransport, MooncakePushConnectorWorker):
    """Send restored and newly computed P pages while AscendStore holds the layer slot."""

    def _get_remote_metadata(self, params: dict[str, Any]) -> MooncakeTransferMetadataGroups:
        remote = super()._get_remote_metadata(params)
        if any(pp.hisparse_host_layers for pp in remote.metadata_by_pp_rank.values()):
            if self.dcp_size != 1 or remote.dcp_size != 1 or remote.pp_size != 1 or remote.pcp_size != 1:
                raise ValueError("Layerwise HiSparse Push requires DCP=1 and a single D PP/PCP stage")
            # The base Push worker selects an owning P replica for each D cache
            # and resolves its destination by global layer name. A P pipeline
            # stage contributes only the transfer layers registered on that stage.
            layers = set(remote.metadata_by_pp_rank[0].layer_names)
            local_layers = set(self._layer_indices)
            if not local_layers.issubset(layers) or (self.pp_size == 1 and layers != local_layers):
                raise ValueError("P and D layerwise HiSparse transfer layers differ")
        return remote

    def _submit_layer_transfer(self, batch: LayerTransferBatch) -> Future:
        pp = batch.remote_metadata.metadata_by_pp_rank[batch.remote_rank[0]]
        if batch.layer_name not in pp.hisparse_host_layers or not any(req.resident_pages for req in batch.requests):
            return super()._submit_layer_transfer(batch)

        # Queue both writes before the join, even with a single sender thread.
        # DONE and source-slot reuse must wait for both, including on failure.
        assert self._sender_executor is not None
        host = super()._submit_layer_transfer(batch)
        resident = super()._submit_layer_transfer(replace(batch, resident_only=True))
        return self._sender_executor.submit(self._wait_for_transfers, [host, resident])

    def _build_attention_transfer_arrays(
        self,
        batch: LayerTransferBatch,
        local_index: int,
        remote_index: int,
        pp: MooncakePPTransferMetadata,
        worker: MooncakeTPTransferMetadata,
        spec: AttentionSpec,
    ) -> tuple[npt.NDArray[np.uint64], npt.NDArray[np.uint64], npt.NDArray[np.uint64]]:
        host_layer = batch.layer_name in pp.hisparse_host_layers
        if not pp.hisparse_host_layers or (not host_layer and not isinstance(spec, AscendSFAIndexerCacheSpec)):
            return super()._build_attention_transfer_arrays(batch, local_index, remote_index, pp, worker, spec)

        local = self.transfer_metadata
        remote_bases = worker.kv_caches_base_addr[remote_index]
        tokens = local.layer_block_sizes[local_index] // local.block_size_scales[local_index][0]
        if isinstance(spec, AscendSFAIndexerCacheSpec) and not host_layer:
            src, dst, sizes = self._indexer_write_addresses(
                batch.requests, tokens, spec, local_index, pp, remote_index, remote_bases
            )
        else:
            local_bases = local.kv_caches_base_addr[local_index]
            if len(local_bases) not in (1, 2) or len(remote_bases) != 1:
                raise ValueError("HiSparse Push requires one Host Source and one or two P components")
            row_bytes, components = _mla_components(
                tokens,
                local_bases,
                local,
                local_index,
                pp.block_lens[remote_index][0],
                spec,
                self.vllm_config.model_config,
            )
            if not batch.resident_only:
                src, dst, sizes = self._host_write_addresses(
                    batch.requests, tokens, components, row_bytes, remote_bases[0], pp.block_strides[remote_index][0]
                )
            else:
                if self.dcp_size != 1 or batch.remote_metadata.dcp_size != 1:
                    raise ValueError("HiSparse Resident Push requires unsharded KV rows")
                base, stride, group, page_bytes = worker.hisparse_resident[batch.layer_name]
                if page_bytes != tokens * row_bytes:
                    raise ValueError("HiSparse Push Host and Resident page shapes differ")
                resident_requests = []
                for req in batch.requests:
                    first = req.start_token // tokens
                    selected = (
                        (offset, blocks[group])
                        for offset in range(len(req.local_block_ids))
                        if (blocks := req.resident_pages.get(first + offset)) is not None
                    )
                    for _, span in groupby(enumerate(selected), key=lambda item: item[1][0] - item[0]):
                        offsets, blocks = zip(*(entry for _, entry in span), strict=True)
                        start, stop = offsets[0], offsets[-1] + 1
                        resident_requests.append(
                            replace(
                                req,
                                local_block_ids=req.local_block_ids[start:stop],
                                remote_block_ids=blocks,
                                start_token=max(req.start_token, (first + start) * tokens),
                                end_token=min(req.end_token, (first + stop) * tokens),
                            )
                        )
                src, dst, sizes = self._host_write_addresses(
                    resident_requests, tokens, components, row_bytes, base, stride
                )
        return np.asarray(src, dtype=np.uint64), np.asarray(dst, dtype=np.uint64), np.asarray(sizes, dtype=np.uint64)

    @staticmethod
    def _host_write_addresses(
        requests: Sequence[LayerTransferRequest],
        tokens: int,
        components: Sequence[tuple[int, int, int, int]],
        row_bytes: int,
        host_base: int,
        host_stride: int,
    ) -> WriteAddresses:
        """Write only the valid part of each page directly into token-major Host Source."""
        addresses: WriteAddresses = ([], [], [])
        sources, destinations, lengths = addresses
        for req in requests:
            if len(components) == 1:
                base, stride, _, _ = components[0]
                _append_page_writes(req, tokens, (base, stride), (host_base, host_stride), (row_bytes,), addresses)
                continue
            for local_id, remote_id, start, stop in _push_pages(req, tokens):
                host_page = host_base + remote_id * host_stride
                for base, stride, width, offset in components:
                    source_page = base + local_id * stride
                    for row in range(start, stop):
                        sources.append(source_page + row * width)
                        destinations.append(host_page + row * row_bytes + offset)
                        lengths.append(width)
        return addresses

    def _indexer_write_addresses(
        self,
        requests: Sequence[LayerTransferRequest],
        tokens: int,
        spec: AscendSFAIndexerCacheSpec,
        local_index: int,
        pp: MooncakePPTransferMetadata,
        remote_index: int,
        remote_bases: Sequence[int],
    ) -> WriteAddresses:
        widths = [spec.num_kv_heads * spec.head_size * spec.dtype.itemsize]
        if spec.scale_dim:
            widths.append(spec.num_kv_heads * spec.scale_dim * spec.scale_dtype.itemsize)
        sizes = [tokens * width for width in widths]

        def planes(
            metadata: MooncakeTransferMetadata | MooncakePPTransferMetadata, index: int, pointers: Sequence[int]
        ) -> list[tuple[int, int]]:
            regions = list(zip(pointers, metadata.block_strides[index], strict=True))
            if metadata.block_lens[index] == sizes and len(regions) == len(sizes):
                return regions
            if len(regions) == 1 and metadata.block_lens[index] == [sum(sizes)] and len(sizes) == 2:
                base, stride = regions[0]
                return [(base, stride), (base + sizes[0], stride)]
            raise ValueError("HiSparse Push Indexer component sizes differ from the cache spec")

        local = self.transfer_metadata
        local_bases = local.kv_caches_base_addr[local_index]
        sources = planes(local, local_index, local_bases)
        destinations = planes(pp, remote_index, remote_bases)
        remote_scale = pp.block_size_scales[remote_index][0]
        if remote_scale > 1:
            page_bytes = sum(sizes)
            manager_stride = destinations[0][1]
            physical_pages, remainder = divmod(manager_stride, page_bytes)
            if (
                remainder
                or physical_pages < remote_scale
                or any(stride != manager_stride for _, stride in destinations)
            ):
                raise ValueError("HiSparse Push Indexer manager page does not contain whole K/scale pages")
            # Push picks logical 128-token pages, but D advertises one byte
            # stride per manager page. Resolve the slab gap before writing.
            requests = tuple(
                replace(
                    req,
                    remote_block_ids=tuple(
                        block // remote_scale * physical_pages + block % remote_scale for block in req.remote_block_ids
                    ),
                )
                for req in requests
            )
            destinations = [(base, page_bytes) for base, _ in destinations]
        if len(local_bases) == len(remote_bases) == 1:
            transfers = [(sources[0], destinations[0], widths)]
        else:
            transfers = [(s, d, [w]) for s, d, w in zip(sources, destinations, widths, strict=True)]
        addresses: WriteAddresses = ([], [], [])
        for req in requests:
            for source, destination, row_widths in transfers:
                _append_page_writes(req, tokens, source, destination, row_widths, addresses)
        return addresses


def _push_pages(req: LayerTransferRequest, tokens: int) -> Iterator[tuple[int, int, int, int]]:
    page_start = req.start_token // tokens * tokens
    for local_id, remote_id in zip(req.local_block_ids, req.remote_block_ids, strict=True):
        yield local_id, remote_id, max(0, req.start_token - page_start), min(tokens, req.end_token - page_start)
        page_start += tokens


def _full_push_ranges(
    local_ids: Sequence[int],
    remote_ids: Sequence[int],
    source: tuple[int, int],
    destination: tuple[int, int],
    page_bytes: int,
) -> WriteAddresses:
    """Vectorize whole-page descriptors, including descending physical allocations."""
    src_base, src_stride = source
    dst_base, dst_stride = destination
    if src_stride == dst_stride == page_bytes:
        local, remote, counts = _contiguous_page_ranges(local_ids, remote_ids)
        sizes = counts * page_bytes
    else:
        local = np.fromiter(local_ids, dtype=np.uint64)
        remote = np.fromiter(remote_ids, dtype=np.uint64)
        sizes = np.full(len(local), page_bytes, dtype=np.int64)
    sources = np.uint64(src_base) + local * np.uint64(src_stride)
    destinations = np.uint64(dst_base) + remote * np.uint64(dst_stride)
    return sources.tolist(), destinations.tolist(), sizes.tolist()


def _append_page_writes(
    req: LayerTransferRequest,
    tokens: int,
    source: tuple[int, int],
    destination: tuple[int, int],
    widths: Sequence[int],
    addresses: WriteAddresses,
) -> None:
    """Join valid bytes within one request and one registered region on each peer."""
    sources, destinations, lengths = addresses
    first = len(lengths)

    def append(src: int, dst: int, size: int) -> None:
        if len(lengths) > first and sources[-1] + lengths[-1] == src and destinations[-1] + lengths[-1] == dst:
            lengths[-1] += size
        elif len(lengths) > first and src + size == sources[-1] and dst + size == destinations[-1]:
            sources[-1], destinations[-1] = src, dst
            lengths[-1] += size
        else:
            sources.append(src)
            destinations.append(dst)
            lengths.append(size)

    def append_page(index: int, start: int, stop: int) -> None:
        src = source[0] + req.local_block_ids[index] * source[1]
        dst = destination[0] + req.remote_block_ids[index] * destination[1]
        # One packed Indexer slot is [all keys][all scales]. Clip each plane
        # separately on a partial page and send the whole slot on a full page.
        for width in (sum(widths),) if (start, stop) == (0, tokens) else widths:
            append(src + start * width, dst + start * width, (stop - start) * width)
            src += tokens * width
            dst += tokens * width

    count = len(req.local_block_ids)
    if count != len(req.remote_block_ids):
        raise ValueError("HiSparse Push requires matching local and remote block counts")
    if not count:
        return
    head = req.start_token % tokens
    tail = (req.end_token - 1) % tokens + 1
    if count == 1:
        append_page(0, head, tail)
        return
    if head:
        append_page(0, head, tokens)
    full = slice(int(head > 0), count - int(tail < tokens))
    if full.stop - full.start == 1:
        append_page(full.start, 0, tokens)
    elif full.stop > full.start:
        src, dst, size = _full_push_ranges(
            req.local_block_ids[full], req.remote_block_ids[full], source, destination, tokens * sum(widths)
        )
        append(src[0], dst[0], size[0])
        sources.extend(src[1:])
        destinations.extend(dst[1:])
        lengths.extend(size[1:])
    if tail < tokens:
        append_page(-1, 0, tail)


class _HiSparsePushWorker(_HiSparseDestinationCaches, _MemFabricPushWorker):
    """Publish Host Source and the device destinations for layerwise Push."""

    def _register_transfer_buffers(self, ptrs: list[int], lengths: list[int]) -> None:
        if self._resident_regions is not None:
            ptrs, lengths = self._resident_regions.ptrs, self._resident_regions.lengths
        super()._register_transfer_buffers(ptrs, lengths)

    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor | list[torch.Tensor]]) -> None:
        from vllm.v1.hisparse.layout import HISPARSE_RESIDENT_SUFFIX

        validate_hisparse_pd_config(self.kv_transfer_config, self.kv_cache_config)
        resident = {}
        self._resident_regions = None
        config = self.kv_cache_config
        if self.dcp_size == self.pcp_size == self.pp_size == 1 and (
            self.tp_size == 1 or not config.hisparse_shared_host_pool
        ):
            groups = [
                group for group in config.kv_cache_groups if group.layer_names[0].endswith(HISPARSE_RESIDENT_SUFFIX)
            ]
            register_caches = {
                name: kv_caches[name]
                for group_id in config.transfer_group_ids
                for name in config.kv_cache_groups[group_id].layer_names
            }
            for index, group in enumerate(groups):
                for name in group.layer_names:
                    (cache,) = as_kv_cache_tensors(kv_caches[name])
                    page = cache[0]
                    if not page.is_contiguous():
                        raise ValueError("HiSparse Resident Push needs contiguous rows within each page")
                    width = page.numel() * cache.element_size()
                    stride = cache.stride(0) * cache.element_size()
                    base = cache.data_ptr()
                    resident[name.removesuffix(HISPARSE_RESIDENT_SUFFIX)] = (base, stride, index, width)
                    register_caches[name] = cache
            tensors = []
            for tensor in config.kv_cache_tensors:
                layers = [name for name in get_kv_cache_tensor_layers(tensor) if name in register_caches]
                if layers:
                    tensors.append(replace(tensor, layers=layers))
            self._resident_regions = collect_configured_register_regions(
                replace(config, kv_cache_tensors=tensors), register_caches
            )
        try:
            super().register_kv_caches(kv_caches)
        finally:
            self._resident_regions = None
        self._set_host_handshake_layout()
        metadata = self.xfer_handshake_metadata
        assert isinstance(metadata, MooncakeTransferMetadata)
        self.xfer_handshake_metadata = replace(metadata, hisparse_resident=resident)


def validate_hisparse_pd_config(transfer, kv_cache_config: KVCacheConfig) -> None:
    """Validate the ordinary P -> HiSparse D layout before creating the Worker."""
    if transfer.is_kv_consumer:
        if kv_cache_config.hisparse_host_num_blocks is None:
            raise ValueError("Mooncake memfabric consumer requires HiSparse Host Source")
        transferable = [group for group in kv_cache_config.kv_cache_groups if group.enable_kv_transfer]
        if len(transferable) < 2 or not transferable[0].host_resident or transferable[1].role != "hisparse_indexer":
            raise ValueError("Mooncake memfabric requires Host Source and NPU Indexer transfer groups")
        for group in transferable[2:]:
            if group.host_resident or not _is_packed_c8_window(get_group_layout(group)):
                raise ValueError("Mooncake memfabric supports only packed C8 window transfer groups after Indexer")
    elif kv_cache_config.hisparse_host_num_blocks is not None:
        raise ValueError("Mooncake memfabric producer must use ordinary Prefill KV")


class _HiSparseMooncakePullConnector(MooncakePullConnector):
    """Use the HiSparse Worker for MemFabric Pull."""

    def _create_worker(self, vllm_config: VllmConfig, kv_cache_config: KVCacheConfig) -> _HiSparsePDWorker:
        transfer = vllm_config.kv_transfer_config
        assert transfer is not None
        validate_hisparse_pd_config(transfer, kv_cache_config)
        return _HiSparsePDWorker(vllm_config, str(self.engine_id), kv_cache_config)
