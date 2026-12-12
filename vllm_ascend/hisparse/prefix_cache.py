# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
from __future__ import annotations

from collections.abc import Sequence
from functools import wraps
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm.v1.core.kv_cache_utils import KVCacheBlock
    from vllm.v1.request import Request


def install_prefix_cache_adapters() -> bool:
    """Install before Push admits requests, including in EngineCore processes.

    All adaptations live in Ascend. Window managers without an explicit
    connector checkpoint delegate to Core. Metadata is initialized lazily
    because the scheduler may already have constructed its cache managers.
    No module-global mutable request state is introduced.
    """
    try:
        from vllm.v1.core.kv_cache_manager import KVCacheManager
        from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager
        from vllm.v1.hisparse.coordinator import HiSparseCoordinator
    except ImportError:
        return False
    if not hasattr(SlidingWindowManager, "allocate_external_computed_blocks"):
        return False
    if getattr(SlidingWindowManager, "_ascend_prefix_checkpoint_patch", False):
        return True

    original_get_num_blocks_to_allocate = SlidingWindowManager.get_num_blocks_to_allocate
    original_add_local_computed_blocks = SlidingWindowManager.add_local_computed_blocks
    original_allocate_external_computed_blocks = SlidingWindowManager.allocate_external_computed_blocks
    original_remove_skipped_blocks = SlidingWindowManager.remove_skipped_blocks
    original_pop_blocks_for_free = SlidingWindowManager.pop_blocks_for_free

    def set_prefix_cache_checkpoint(self, request_id: str, num_tokens: int) -> None:
        """Keep a connector-populated replay window at an aligned prefix end."""
        if num_tokens <= 0 or num_tokens % self.block_size:
            raise ValueError("Window prefix checkpoint must be block aligned")
        if not hasattr(self, "_prefix_checkpoints"):
            self._prefix_checkpoints = {}
        self._prefix_checkpoints[request_id] = range(
            max(0, (num_tokens - self.num_retained_tokens) // self.block_size),
            num_tokens // self.block_size,
        )

    def get_num_blocks_to_allocate(
        self,
        request_id: str,
        num_tokens: int,
        new_computed_blocks: Sequence[KVCacheBlock],
        total_computed_tokens: int,
        num_local_computed_tokens: int,
        num_tokens_main_model: int,
        apply_admission_cap: bool = False,
        prefill_end: int = 0,
    ) -> int:
        needed = original_get_num_blocks_to_allocate(
            self,
            request_id,
            num_tokens,
            new_computed_blocks,
            total_computed_tokens,
            num_local_computed_tokens,
            num_tokens_main_model,
            apply_admission_cap,
            prefill_end,
        )
        checkpoint = getattr(self, "_prefix_checkpoints", {}).get(request_id, ())
        if apply_admission_cap:
            return needed + len(checkpoint)
        skipped = self.get_num_skipped_tokens(total_computed_tokens) // self.block_size
        held = self.req_to_blocks.get(request_id, ())
        for index in checkpoint:
            if index >= skipped or (index < len(held) and not held[index].is_null):
                continue
            if index < len(new_computed_blocks) and not new_computed_blocks[index].is_null:
                needed += int(new_computed_blocks[index].ref_cnt == 0)
            elif total_computed_tokens > num_local_computed_tokens:
                needed += 1
        return needed

    def add_local_computed_blocks(
        self,
        request_id: str,
        new_computed_blocks: Sequence[KVCacheBlock],
        num_local_computed_tokens: int,
        num_external_computed_tokens: int,
    ) -> None:
        skipped = (
            self.get_num_skipped_tokens(num_local_computed_tokens + num_external_computed_tokens) // self.block_size
        )
        retained = {
            index: new_computed_blocks[index]
            for index in getattr(self, "_prefix_checkpoints", {}).get(request_id, ())
            if index < skipped and index < len(new_computed_blocks) and not new_computed_blocks[index].is_null
        }
        self.block_pool.touch(retained.values())
        original_add_local_computed_blocks(
            self,
            request_id,
            new_computed_blocks,
            num_local_computed_tokens,
            num_external_computed_tokens,
        )
        for index, block in retained.items():
            self.req_to_blocks[request_id][index] = block

    def allocate_external_computed_blocks(
        self,
        request_id: str,
        num_local_computed_tokens: int,
        num_external_computed_tokens: int,
        record_for_zeroing: bool = True,
        num_tokens_main_model: int = 0,
    ) -> None:
        original_allocate_external_computed_blocks(
            self,
            request_id,
            num_local_computed_tokens,
            num_external_computed_tokens,
            record_for_zeroing,
            num_tokens_main_model,
        )
        blocks = self.req_to_blocks[request_id]
        for index in getattr(self, "_prefix_checkpoints", {}).get(request_id, ()):
            if index >= len(blocks) or not blocks[index].is_null:
                continue
            if (index + 1) * self.block_size <= num_local_computed_tokens:
                raise RuntimeError("A local Window hit lost its prefix checkpoint")
            blocks[index] = self.block_pool.get_new_blocks(1)[0]
            if self._record_new_block_ids and record_for_zeroing:
                self.new_block_ids.append(blocks[index].block_id)
            # The connector fills this older page before publishing the load.
            self.num_cached_block[request_id] = min(self.num_cached_block.get(request_id, index), index)

    def remove_skipped_blocks(
        self,
        request_id: str,
        processed_computed_tokens: int,
        num_prompt_tokens: int | None = None,
    ) -> None:
        checkpoint = getattr(self, "_prefix_checkpoints", {}).get(request_id)
        if checkpoint is None:
            return original_remove_skipped_blocks(self, request_id, processed_computed_tokens, num_prompt_tokens)
        skipped = self.get_num_skipped_tokens(processed_computed_tokens) // self.block_size
        self._remove_blocks_in_range(request_id, 0, min(skipped, checkpoint.start))
        self._remove_blocks_in_range(request_id, checkpoint.stop, skipped)

    def pop_blocks_for_free(self, request_id: str) -> list[KVCacheBlock]:
        getattr(self, "_prefix_checkpoints", {}).pop(request_id, None)
        return original_pop_blocks_for_free(self, request_id)

    def _prepare_prefix_cache_checkpoint(self, request: Request) -> int:
        """Retain a replay window explicitly requested by a KV connector.

        The connector must populate newly allocated checkpoint pages before
        reporting its load complete. The same boundary caps the producer's
        local hit so a missing checkpoint is recomputed rather than invented.
        """
        params = request.kv_transfer_params
        if not self.enable_caching or not params:
            return 0
        checkpoint = params.get("prefix_cache_checkpoint_tokens", 0)
        if not checkpoint:
            return 0
        if type(checkpoint) is not int or not 0 < checkpoint <= request.num_prompt_tokens:
            raise ValueError("Invalid KV-transfer prefix cache checkpoint")
        for manager in self.coordinator.single_type_managers:
            if isinstance(manager, SlidingWindowManager) and manager.prefix_cacheable(manager.manager_config):
                manager.set_prefix_cache_checkpoint(request.request_id, checkpoint)
        return checkpoint

    original_get_computed_blocks = KVCacheManager.get_computed_blocks
    original_allocate_slots = KVCacheManager.allocate_slots
    original_cache_blocks_on_free = SlidingWindowManager.cache_blocks_on_free

    def publish_window_checkpoint(self, request, num_tokens):
        checkpoint = getattr(self, "_prefix_checkpoints", {}).get(request.request_id)
        if not self.enable_caching or not checkpoint or num_tokens < checkpoint.stop * self.block_size:
            return
        blocks = self.req_to_blocks.get(request.request_id, ())
        # P may receive only the matched D prefix, ending exactly at the
        # checkpoint. Transfer its KV, but wait for MTP's lookahead before
        # publishing a hash for the final block.
        hashed_blocks = len(request.block_hashes) * self.block_pool.hash_block_size // self.block_size
        for index in range(checkpoint.start, min(checkpoint.stop, hashed_blocks)):
            if index >= len(blocks) or blocks[index].is_null or blocks[index].block_hash is not None:
                continue
            # Publish exactly the extra connector checkpoint, without rewinding
            # Core's normal cursor or re-hashing already cached current tails.
            self.block_pool.cache_full_blocks(
                request=request,
                blocks=blocks,
                num_cached_blocks=index,
                num_full_blocks=index + 1,
                block_size=self.block_size,
                kv_cache_group_id=self.kv_cache_group_id,
                block_mask=[True],
            )

    original_window_cache_blocks = SlidingWindowManager.cache_blocks

    @wraps(original_window_cache_blocks)
    def cache_blocks(self, request, num_tokens, retention_interval=None, *, replay_boundaries):
        original_window_cache_blocks(self, request, num_tokens, retention_interval, replay_boundaries=replay_boundaries)
        publish_window_checkpoint(self, request, num_tokens)

    def cache_blocks_on_free(self, request):
        publish_window_checkpoint(self, request, request.num_computed_tokens)
        return original_cache_blocks_on_free(self, request)

    @wraps(original_get_computed_blocks)
    def get_computed_blocks(self, request, max_cache_hit_length=None):
        checkpoint = _prepare_prefix_cache_checkpoint(self, request)
        if checkpoint:
            max_cache_hit_length = min(request.get_max_cache_hit_length(max_cache_hit_length), checkpoint)
        return original_get_computed_blocks(self, request, max_cache_hit_length)

    @wraps(original_allocate_slots)
    def allocate_slots(self, request, *args, **kwargs):
        _prepare_prefix_cache_checkpoint(self, request)
        return original_allocate_slots(self, request, *args, **kwargs)

    def complete_host_import(self, request_id: str, num_computed_tokens: int, *, restore: bool = True) -> None:
        """Publish externally populated host pages after connector completion."""
        if not self.resident_managers:
            return
        block_size = self.resident_managers[0].block_size
        num_pages = num_computed_tokens // block_size
        state = self._get_request_state(request_id)
        cached_prefix_pages = state.ready_prefix_pages
        state.valid_pages = set(range(num_pages))
        state.ready_prefix_pages = num_pages
        if not restore:
            # Publish the host prefix after cancellation, but skip these pages
            # when indexing GPU copies: their landing blocks were never filled.
            state.copies_recorded_blocks = max(state.copies_recorded_blocks, num_pages)
        elif num_computed_tokens:
            # A local prefix hit's surviving GPU copies cost no copy, so adopt
            # them before promoting the rest.
            self._adopt_pending_copies(request_id, state)
            tail_page = (num_computed_tokens - 1) // block_size
            pages = (
                tail_page,
                *self._promote_imported_pages(request_id, tail_page, start_page=cached_prefix_pages),
            )
            self._plan_page_transfers(request_id, pages, budget=len(pages), restore=True)
        self._publish_host_blocks_if_ready(request_id)

    def _promote_imported_pages(self, request_id: str, num_pages: int, *, start_page: int = 0) -> list[int]:
        """Back an import's first `num_pages` host pages with new GPU pages.

        Imports land in the host tier. While the GPU pool has room above the
        transition watermark, the imported pages are restored into resident
        pages too, so decode reads them like a locally computed prefix. They are
        clean copies of durable host pages: the residency policy unpins them,
        and the pool reclaims them only after every other free block.
        """
        assert self.host_manager is not None
        num_managers = len(self.resident_managers)
        spare = self.gpu_pool.get_num_free_blocks() - self.transition_watermark
        host_blocks = self.host_manager.req_to_blocks[request_id]
        num_pages = min(num_pages, len(host_blocks), self._num_resident_pages(request_id))
        state = self._get_request_state(request_id)
        candidates = [
            page_idx
            for page_idx in range(start_page, num_pages)
            if not host_blocks[page_idx].is_null and page_idx not in state.pending_pages
        ]
        columns = [manager.get_residency_pages(request_id, candidates) for manager in self.resident_managers]
        pages = [
            page_idx for page_idx, blocks in zip(candidates, zip(*columns)) if all(block.is_null for block in blocks)
        ][: max(spare, 0) // num_managers]
        if not pages:
            return []
        blocks = self.gpu_pool.get_new_blocks(len(pages) * num_managers)
        for slot, manager in enumerate(self.resident_managers):
            adopted = manager.adopt_resident_pages(request_id, pages, blocks[slot::num_managers])
            assert len(adopted) == len(pages), f"Cannot promote pages of {request_id}"
        state.stale_pages.update(page_idx for page_idx in pages if page_idx < state.synced_pages)
        return pages

    SlidingWindowManager.set_prefix_cache_checkpoint = set_prefix_cache_checkpoint
    SlidingWindowManager.get_num_blocks_to_allocate = get_num_blocks_to_allocate
    SlidingWindowManager.add_local_computed_blocks = add_local_computed_blocks
    SlidingWindowManager.allocate_external_computed_blocks = allocate_external_computed_blocks
    SlidingWindowManager.remove_skipped_blocks = remove_skipped_blocks
    SlidingWindowManager.pop_blocks_for_free = pop_blocks_for_free
    KVCacheManager.get_computed_blocks = get_computed_blocks
    SlidingWindowManager.cache_blocks = cache_blocks
    SlidingWindowManager.cache_blocks_on_free = cache_blocks_on_free
    KVCacheManager.allocate_slots = allocate_slots
    HiSparseCoordinator.complete_host_import = complete_host_import
    HiSparseCoordinator._promote_imported_pages = _promote_imported_pages
    SlidingWindowManager._ascend_prefix_checkpoint_patch = True
    return True
