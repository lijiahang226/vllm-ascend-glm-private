# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Pull P KV into HiSparse Host Source and device transfer groups."""

import ctypes
import threading
from collections.abc import Callable
from dataclasses import replace
from functools import partial
from typing import cast

import numpy as np
import torch
from vllm.config import VllmConfig
from vllm.v1.kv_cache_interface import KVCacheConfig, UniformTypeKVCacheSpecs

from vllm_ascend.core.kv_cache_interface import AscendSlidingWindowMLASpec
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.connector import MooncakePullConnector
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.metadata import MooncakeTransferMetadata
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.pull_worker import (
    MooncakePullRecvingThread,
    _MemFabricPullWorker,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.utils import (
    as_kv_cache_tensors,
)
from vllm_ascend.hisparse.binding import hisparse_indexer_transfer_views, hisparse_indexer_zero_views
from vllm_ascend.hisparse.c8 import C8_ROW_BYTES
from vllm_ascend.utils import get_kv_cache_tensor_layers


def _is_packed_c8_window(spec) -> bool:
    return (
        isinstance(spec, AscendSlidingWindowMLASpec)
        and getattr(spec, "uses_packed_sfa_main_cache", False)
        and spec.head_size == C8_ROW_BYTES
        and spec.dtype in (torch.int8, torch.float8_e4m3fn)
    )


class _HiSparsePullThread(MooncakePullRecvingThread):
    packed_pages: dict[int, tuple[int, tuple[int, ...]]]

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
        if remote_tp_size != self.tp_size or self.pcp_size != 1 or remote_dcp_size != 1:
            raise ValueError("HiSparse Pull requires equal P/D TP, D PCP=1, and P DCP=1")
        if not transfer_entries_by_layer:
            return None
        spec = self.kv_cache_specs[spec_index]
        peer = remote_metadata.metadata_by_pcp_rank[remote_pcp_rank].metadata_by_tp_rank[remote_tp_rank]
        host_layers = {}
        ordinary = {}
        for pair, entries in transfer_entries_by_layer.items():
            local_index, remote_index = pair
            if local_index in self.packed_pages:
                self._append_packed_reads(
                    local_index,
                    remote_index,
                    peer.kv_caches_base_addr[remote_index],
                    remote_metadata,
                    entries,
                    src_list,
                    dst_list,
                    length_list,
                )
            elif self.kv_cache_config.kv_cache_groups[self.group_indices[local_index]].host_resident:
                host_layers[pair] = entries
            else:
                ordinary[pair] = entries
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
        for (local_index, remote_index), entries in host_layers.items():
            self._append_host_layer_reads(
                spec,
                local_index,
                remote_index,
                peer.kv_caches_base_addr[remote_index],
                remote_metadata,
                entries,
                local_dsts=src_list,
                remote_srcs=dst_list,
                lengths=length_list,
                pages_to_reorder=pages_to_reorder,
            )
        return partial(self._reorder_host_pages, pages_to_reorder) if pages_to_reorder else None

    def _append_packed_reads(
        self, local_index, remote_index, bases, remote_metadata, entries, local_dsts, remote_srcs, lengths
    ):
        # P publishes one address per component. D stores those bytes together
        # in every kernel page, with possible padding between manager pages.
        physical_scale, sizes = self.packed_pages[local_index]
        remote_strides = remote_metadata.block_strides[remote_index]
        if (
            tuple(remote_metadata.block_lens[remote_index]) != sizes
            or len(bases) != len(sizes)
            or any(stride < size for stride, size in zip(remote_strides, sizes, strict=True))
        ):
            raise ValueError("HiSparse Pull C8 page components differ between P and D")
        local_scale = self.block_size_scales[local_index][0]
        remote_scale = remote_metadata.block_size_scales[remote_index][0]
        page_bytes = sum(sizes)
        local_base = self.kv_caches_base_addr[local_index][0]
        manager_stride = self.block_strides[local_index][0]
        transferred = {}
        for _, local_blocks, remote_blocks in entries:
            for local_block, remote_block in zip(local_blocks, remote_blocks, strict=True):
                if 0 <= local_block < local_scale:
                    continue
                if not (
                    local_scale <= local_block < self.local_metadata.num_blocks * local_scale
                    and remote_scale <= remote_block < remote_metadata.num_blocks * remote_scale
                ):
                    raise ValueError("HiSparse Pull C8 page requires matching live pages")
                manager_block, subpage = divmod(local_block, physical_scale)
                if local_block in transferred:
                    if transferred[local_block] != remote_block:
                        raise ValueError("HiSparse Pull C8 page has conflicting P sources")
                    continue
                transferred[local_block] = remote_block
                dst = local_base + manager_block * manager_stride + subpage * page_bytes
                for base, stride, size in zip(bases, remote_strides, sizes, strict=True):
                    local_dsts.append(dst)
                    remote_srcs.append(base + remote_block * stride)
                    lengths.append(size)
                    dst += size

    def _append_host_layer_reads(
        self,
        spec,
        local_index,
        remote_index,
        remote_bases,
        remote_metadata,
        entries,
        *,
        local_dsts,
        remote_srcs,
        lengths,
        pages_to_reorder,
    ):
        row_bytes, components = self._host_pull_components(
            spec, local_index, remote_index, remote_bases, remote_metadata
        )
        local_base = self.kv_caches_base_addr[local_index][0]
        local_stride = self.block_strides[local_index][0]
        for _, local_blocks, remote_blocks in entries:
            for local_block, remote_block in zip(local_blocks, remote_blocks, strict=True):
                local_page = local_base + local_block * local_stride
                if self._append_host_page_reads(
                    local_page, remote_block, components, spec.block_size, row_bytes, local_dsts, remote_srcs, lengths
                ):
                    pages_to_reorder[local_page] = (spec.block_size, row_bytes, components[0][2])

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

        tokens = spec.block_size
        sizes = remote_metadata.block_lens[remote_index]
        strides = remote_metadata.block_strides[remote_index]
        if len(bases) == 1 and len(remote_metadata.block_shapes[remote_index][0]) == 1:
            # Component-major MLA is advertised as one flat slot.
            hf = self.model_config.hf_text_config
            latent_bytes = tokens * hf.kv_lora_rank * spec.dtype.itemsize
            rope_bytes = tokens * hf.qk_rope_head_dim * spec.dtype.itemsize
            if latent_bytes + rope_bytes > sizes[0]:
                raise ValueError("P MLA slot is smaller than its NoPE/RoPE payload")
            bases = [bases[0], bases[0] + latent_bytes]
            sizes = [latent_bytes, rope_bytes]
            strides = [strides[0], strides[0]]

        page_bytes = self.block_lens[local_index][0]
        if sum(sizes) != page_bytes or any(size % tokens for size in sizes):
            raise ValueError("HiSparse Pull MLA component sizes differ from Host Source")

        row_offset = 0
        components = []
        for base, stride, size in zip(bases, strides, sizes, strict=True):
            token_bytes = size // tokens
            components.append((base, stride, token_bytes, row_offset))
            row_offset += token_bytes
        return row_offset, components


class _HiSparsePDWorker(_MemFabricPullWorker):
    receiving_thread_cls = _HiSparsePullThread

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
        self._expanded_indexers: dict[str, tuple[int, tuple[int, ...]]] = {}
        for group_id in transfer_group_ids:
            group = config.kv_cache_groups[group_id]
            if group.role == "hisparse_indexer":
                for name in group.layer_names:
                    parts = as_kv_cache_tensors(caches[name])
                    layer = context[name]
                    if len(parts) == 2 and getattr(layer, "hisparse_block_stride", 1) > 1:
                        scale = layer.hisparse_manager_block_size // parts[0].shape[1]
                        sizes = tuple(part[0].numel() * part.element_size() for part in parts)
                        self._expanded_indexers[name] = (scale, sizes)
                        caches[name] = list(hisparse_indexer_zero_views(parts, layer))
                    else:
                        caches[name] = list(hisparse_indexer_transfer_views(parts, layer))

    def _create_recving_thread(self, ready_event: threading.Event) -> MooncakePullRecvingThread:
        from vllm_ascend.attention.sfa_v1 import AscendSFABackend

        metadata = self.xfer_handshake_metadata
        assert isinstance(metadata, MooncakeTransferMetadata)
        config = self.kv_cache_config
        host_groups = set(config.host_group_ids)
        host_blocks = config.hisparse_host_num_blocks
        assert host_blocks is not None
        scales = list(metadata.block_size_scales)
        packed_pages = {}
        for index, (group_id, name) in enumerate(zip(metadata.group_indices, metadata.layer_names, strict=True)):
            spec = self.kv_cache_specs[self.layer_name_to_spec_index[name]]
            if group_id in host_groups:
                parts = as_kv_cache_tensors(self.kv_caches[name])
                scales[index] = [cache.shape[0] // host_blocks for cache in parts[: len(scales[index])]]
            elif name in self._expanded_indexers:
                scale, sizes = self._expanded_indexers[name]
                scales[index] = [scale]
                packed_pages[index] = (scale, sizes)
            elif _is_packed_c8_window(spec):
                (kernel_block,) = AscendSFABackend.get_supported_kernel_block_sizes(spec)
                (page_bytes,) = metadata.block_lens[index]
                scale, remainder = divmod(page_bytes, kernel_block * C8_ROW_BYTES)
                if remainder or scale < 1 or scale * scales[index][0] * kernel_block != spec.block_size:
                    raise ValueError("Invalid HiSparse Pull C8 window page geometry")
                scales[index] = [scale * scales[index][0]]
                packed_pages[index] = (scale, (page_bytes // scale,))

        self.xfer_handshake_metadata = replace(metadata, block_size_scales=scales)
        thread = cast(_HiSparsePullThread, super()._create_recving_thread(ready_event))
        thread.packed_pages = packed_pages
        return thread


def validate_hisparse_pd_config(transfer, kv_cache_config: KVCacheConfig) -> None:
    """Validate the ordinary P -> HiSparse D layout before creating the Worker."""
    if transfer.is_kv_consumer:
        if kv_cache_config.hisparse_host_num_blocks is None:
            raise ValueError("Mooncake memfabric consumer requires HiSparse Host Source")
        transferable = [group for group in kv_cache_config.kv_cache_groups if group.enable_kv_transfer]
        if len(transferable) < 2 or not transferable[0].host_resident or transferable[1].role != "hisparse_indexer":
            raise ValueError("Mooncake memfabric requires Host Source and NPU Indexer transfer groups")
        for group in transferable[2:]:
            spec = group.kv_cache_spec
            windows = spec.kv_cache_specs.values() if isinstance(spec, UniformTypeKVCacheSpecs) else (spec,)
            if group.host_resident or not all(_is_packed_c8_window(window) for window in windows):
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
