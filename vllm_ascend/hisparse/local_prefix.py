# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

from dataclasses import replace

from vllm.v1.core.single_type_kv_cache_manager import HiSparseHotManager, HiSparseSourceManager


class LocalPrefixSourceManager(HiSparseSourceManager):
    """Keep a complete local prefix pinned instead of reserving Hot on every hit."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.pinned: set[str] = set()
        self.candidate = None

    def get_num_blocks_to_allocate(
        self,
        request_id,
        num_tokens,
        new_computed_blocks,
        total_computed_tokens,
        num_local_computed_tokens,
        num_tokens_main_model,
        apply_admission_cap=False,
        prefill_end=0,
    ):
        # Core prices Source before Hot, twice for full-sequence admission. Only
        # commit the last estimate when the scheduler actually allocates slots.
        self.candidate = None
        cost = super().get_num_blocks_to_allocate(
            request_id,
            num_tokens,
            new_computed_blocks,
            total_computed_tokens,
            num_local_computed_tokens,
            num_tokens_main_model,
            apply_admission_cap=apply_admission_cap,
            prefill_end=prefill_end,
        )
        coordinator = self.coordinator
        if cost or total_computed_tokens != num_local_computed_tokens or not coordinator.resident_managers:
            return cost

        # The uncomputed suffix can include an Indexer alignment tail and
        # MTP lookahead. Only the matched prefix must be wholly resident.
        if not new_computed_blocks or len(new_computed_blocks) * self.block_size != total_computed_tokens:
            return 0
        pins = 0
        for block in new_computed_blocks:
            copies = coordinator.copies.get(block.block_hash)
            if copies is None:
                return 0
            pins += sum(b.ref_cnt == 0 for b in copies)
        if coordinator.gpu_pool.get_num_free_blocks() >= pins + coordinator.transition_watermark:
            self.candidate = request_id
            return pins
        return 0

    def allocate_new_blocks(self, request_id, num_tokens, num_tokens_main_model):
        coordinator = self.coordinator
        if self.candidate == request_id:
            # All groups have attached their prefix. Pin copies before the
            # first device allocation can evict one of them.
            coordinator._adopt_pending_copies(request_id, coordinator.request_states[request_id])
            self.pinned.add(request_id)
        elif request_id in self.pinned and num_tokens > len(self.req_to_blocks[request_id]) * self.block_size:
            # Only scan clean pages on page growth, not every token. Core
            # only preallocates all Hot groups if exclusive clean blocks pay
            # for them immediately. Shared pages cannot be counted twice.
            free = coordinator.gpu_pool.get_num_free_blocks()
            if free < coordinator.transition_watermark:
                coordinator.try_preallocate_hot(request_id, shortfall=0, available=free)
        self.candidate = None
        return super().allocate_new_blocks(request_id, num_tokens, num_tokens_main_model)

    def pop_blocks_for_free(self, request_id):
        self.pinned.discard(request_id)
        return super().pop_blocks_for_free(request_id)


class LocalPrefixHotManager(HiSparseHotManager):
    def get_num_blocks_to_allocate(self, request_id, *args, **kwargs):
        if self.coordinator.host_manager.candidate == request_id:
            return 0
        return super().get_num_blocks_to_allocate(request_id, *args, **kwargs)

    def require_hot(self, request_id):
        # Defer Core's admission-window and low-watermark requests. A pinned
        # prefix is not evictable until all Hot groups have been allocated.
        source = self.coordinator.host_manager
        if request_id != source.candidate and request_id not in source.pinned:
            super().require_hot(request_id)

    def preallocate(self, request_id):
        # Core's reclaim hook has already checked the full cost and shortfall.
        self.coordinator.host_manager.pinned.discard(request_id)
        super().preallocate(request_id)


def use_local_prefix_managers(groups):
    managers = {HiSparseSourceManager: LocalPrefixSourceManager, HiSparseHotManager: LocalPrefixHotManager}
    if not groups or groups[0].manager_cls is not HiSparseSourceManager:
        return groups
    return [
        replace(group, manager_config=replace(group.manager_config, manager_cls=managers[group.manager_cls]))
        if group.manager_cls in managers
        else group
        for group in groups
    ]
