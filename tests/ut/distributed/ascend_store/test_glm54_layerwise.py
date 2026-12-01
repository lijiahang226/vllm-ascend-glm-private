# SPDX-License-Identifier: Apache-2.0

import ctypes
from threading import Event, Lock
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from vllm.v1.kv_cache_interface import KVCacheGroupSpec

from tests.ut.distributed.ascend_store.test_pool_worker import make_worker
from vllm_ascend.core.kv_cache_interface import AscendMLAAttentionSpec
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.memcache_backend import MemcacheBackend
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise import pool_worker
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.kv_transfer import (
    KVCacheStoreLayerSendingThread,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.metadata import LayerBatchReqMeta
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.planes.gva import GvaDataPlane
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.pool_scheduler import LayerwiseKVPoolScheduler
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.pool_worker import LayerwiseKVPoolWorker
from vllm_ascend.models.glm54.cache_config import Glm54WindowCacheSpec


@pytest.mark.parametrize("dcp_size", [1, 2, 8])
def test_dcp_windows_keep_one_copy_and_main_keeps_shared_region(monkeypatch, dcp_size):
    plan = NS(
        num_blocks=32,
        hash_block_size=128,
        cache_hit_alignment_tokens=128 * dcp_size,
        prefix_cache_retention_interval=1,
        kv_cache_groups=[
            KVCacheGroupSpec(
                ["model.layers.0.attn"],
                AscendMLAAttentionSpec(
                    block_size=128,
                    num_kv_heads=1,
                    head_size=2,
                    dtype=torch.bfloat16,
                    dcp_sharded=True,
                ),
            ),
            KVCacheGroupSpec(
                ["model.layers.1.window"],
                Glm54WindowCacheSpec(
                    block_size=128,
                    num_kv_heads=1,
                    head_size=2,
                    dtype=torch.bfloat16,
                    sliding_window=128,
                    dcp_sharded=False,
                ),
            ),
        ],
    )
    keys_by_group = [set(), set()]
    owners = [[], []]
    regions = {}
    snapshots = []
    for tp_rank in range(8):
        owner = TestCase()
        try:
            worker = make_worker(
                owner,
                use_layerwise=True,
                use_mla=True,
                tp_size=8,
                tp_rank=tp_rank,
                dcp_size=dcp_size,
                dcp_rank=tp_rank % dcp_size,
                cache_block_size=128,
                kv_cache_config=plan,
                extra_config={"backend": "memcache"},
            )
            assert worker.grouped_block_size == [128 * dcp_size, 128]
            assert worker.group_tp_replication_factors == ((8, 8) if dcp_size == 1 else (1, 8))
            worker.group_block_len = {0: [64, 32], 1: [48]}
            worker.group_num_layers = {0: 1, 1: 1}
            worker.total_layers = 2
            worker.token_database.group_block_len = worker.group_block_len
            worker.token_database.group_block_stride = worker.group_block_len
            worker.token_database.group_layer_cache_entry_offsets = {0: [0, 2], 1: [0, 1]}
            sources = [
                np.full(128, worker.dcp_rank + 1, dtype=np.uint8),
                np.full(64, worker.dcp_rank + 11, dtype=np.uint8),
                np.full(96, 42, dtype=np.uint8),
            ]
            worker.token_database.group_kv_caches_base_addr = {
                0: [sources[0].ctypes.data, sources[1].ctypes.data],
                1: [sources[2].ctypes.data],
            }
            main_size = 96 if dcp_size == 1 else 2 * 1024 * 1024 * dcp_size
            builders = worker._build_group_layer_builders()
            assert [b.page_size_bytes for b in builders] == [main_size, 48]
            expected_offset = 0 if dcp_size == 1 else worker.dcp_rank * 2 * 1024 * 1024
            assert [b.layer_byte_offset for b in builders] == [expected_offset, 0]
            for group_id, builder in enumerate(builders):
                key = worker._make_layerwise_full_key(group_id, "hash")
                keys_by_group[group_id].add(key)
                assert "@dcp_rank:" not in key
                if worker._is_layerwise_save_owner(group_id):
                    owners[group_id].append(tp_rank)
                    region = regions.setdefault(key, ctypes.create_string_buffer(builder.page_size_bytes))
                    addresses, sizes, targets = builder._build_transfer_arrays(
                        np.array([1]), np.array([ctypes.addressof(region)]), 0
                    )
                    for source, size, target in zip(addresses, sizes, targets):
                        payload = ctypes.string_at(int(source), int(size))
                        ctypes.memmove(int(target), int(source), int(size))
                        snapshots.append((int(target), int(size), payload))
            monkeypatch.setattr(MemcacheBackend, "create_scheduler_client", Mock())
            scheduler = LayerwiseKVPoolScheduler(worker.vllm_config, True, plan)
            assert scheduler.grouped_block_size == worker.grouped_block_size
            for group_id in range(2):
                assert scheduler.layerwise_keys.make_hit_check_keys(group_id, "hash", 1) == [
                    worker._make_layerwise_full_key(group_id, "hash")
                ]
        finally:
            owner.doCleanups()
    assert [len(keys) for keys in keys_by_group] == [1, 1]
    assert owners == [list(range(dcp_size)), [0]]
    # Every SFA shard survives writes from other ranks; SWA keeps one full copy.
    for target, size, payload in snapshots:
        assert ctypes.string_at(target, size) == payload


def setup_worker(num_layers=6):
    # Two loop layers repeat at slots 3-4. The coda, if present, starts at slot 5.
    worker = object.__new__(LayerwiseKVPoolWorker)
    worker.num_layers = num_layers
    worker.num_kv_cache_groups = 2
    worker.glm54_window_groups = frozenset({1})
    worker.physical_layer_to_group_layers = {
        slot: [(1, slot - 3)] if slot in (3, 4) else [(0, slot - 2 if slot >= 5 else slot)]
        for slot in range(num_layers)
    }
    worker.current_layer = 0
    worker._masked_runs_cache = {}
    worker._attention_saved_layers = set()
    worker._wait_for_final_layer_save = Mock()
    worker.layerwise_offload = worker.use_block_key_layerwise = worker.block_key_hybrid = False
    worker.sync_save_events = [Mock() for _ in range(num_layers)]
    worker.layer_save_finished_events = [Mock() for _ in range(num_layers)]
    worker.kv_send_thread = Mock(spec=KVCacheStoreLayerSendingThread)
    worker.kv_send_thread.build_shared_data.side_effect = lambda t: NS(save_keys=[f"group-{t.group_id}"])
    worker._data_plane = Mock()
    worker._data_plane.prepare_sessions.return_value = {}
    worker._compute_reachable_store_masks = Mock(return_value=None)
    worker._process_load_for_layer_batch = Mock()
    worker._build_shared_load_data = Mock()
    return worker


def prepare_step(worker, *, empty_last=False):
    request = NS(req_id="r", can_save=True, block_ids_by_group=[[1, 2], [0, 3]])

    def add_task(requests, layer_id, group_id, ordinal):
        if empty_last and layer_id == worker.num_layers - 1:
            return
        worker.layer_save_tasks[layer_id].append(
            NS(
                layer_id=layer_id,
                group_id=group_id,
                layer_idx_in_group=ordinal,
                write_finish_keys=[],
                block_ranges=[NS(request=req) for req in requests],
                shared_block_data=None,
                use_key_major_ranges=False,
            )
        )

    worker._process_save_for_layer_batch = add_task
    worker.process_layer_data([request])
    assert request.store_masks == (None, [False, True])


@pytest.mark.parametrize("num_layers,empty_last", [(5, False), (6, False), (6, True)])
@pytest.mark.parametrize("defer_save", [False, True])
def test_layerwise_tasks_follow_execution_slots(monkeypatch, num_layers, empty_last, defer_save):
    monkeypatch.setattr(pool_worker, "_LW_DEFER_LAST_SAVE", defer_save)
    worker = setup_worker(num_layers)
    prepare_step(worker, empty_last=empty_last)
    expected = [(0, 0, 0), (1, 0, 1), (2, 0, 2), (3, 1, 0), (4, 1, 1), (5, 0, 3)][:num_layers]
    loads = [call.args[1:] for call in worker._process_load_for_layer_batch.call_args_list]
    assert loads == expected
    for slot, group, group_slot in expected:
        assert worker.current_layer == slot
        worker.save_kv_layer(Mock())
        worker.sync_save_events[slot].record.assert_called_once()
        if empty_last and slot == num_layers - 1:
            worker.layer_save_finished_events[slot].set.assert_called_once()
        else:
            (task,) = worker.kv_send_thread.add_request.call_args.args[0]
            assert (task.layer_id, task.group_id, task.layer_idx_in_group) == (slot, group, group_slot)
        if slot < num_layers - 1:
            worker._wait_for_final_layer_save.assert_not_called()
    num_write_layers = num_layers - int(empty_last)
    assert worker.kv_send_thread.add_stored_request.call_count == num_write_layers
    assert worker.kv_send_thread.add_request.call_count == num_write_layers
    assert worker.current_layer == num_layers
    if defer_save:
        worker._wait_for_final_layer_save.assert_not_called()
        worker.wait_for_previous_save()
        worker.wait_for_previous_save()
    worker._wait_for_final_layer_save.assert_called_once_with(num_layers)


def test_empty_metadata_has_one_batch_per_slot(monkeypatch):
    monkeypatch.setattr(pool_worker, "_LW_DEFER_LAST_SAVE", False)
    worker = setup_worker()
    worker.process_layer_data([])
    assert worker.layer_load_tasks == worker.layer_save_tasks == [[] for _ in range(worker.num_layers)]
    for _ in range(worker.num_layers):
        worker.save_kv_layer(Mock())
    worker.kv_send_thread.add_request.assert_not_called()
    worker._wait_for_final_layer_save.assert_called_once_with(worker.num_layers)


def test_sparse_window_does_not_publish_freed_pages():
    worker = setup_worker()
    request = NS(store_masks=(None, [True, False, True, True]), block_ids_by_group=[[1, 2, 3, 4], [0, 8, 9, 10]])
    worker._mask_freed_glm54_window_blocks(request)
    assert request.store_masks == (None, [False, False, True, True])


@pytest.mark.parametrize("failure", ["request", "block", "receiver"])
def test_glm54_rejects_incomplete_resident_prefix(failure):
    worker = setup_worker()
    worker.layer_load_tasks = [[]]
    worker.layer_load_finished_events = [Event()]
    worker.prefetch_layer_map = {}
    worker.external_slot_release_waiter = None
    worker._submit_ready_layer_loads = Mock()
    worker.kv_recv_thread = Mock(load_disabled=Event())
    worker._invalid_block_ids_lock = Lock()
    worker._invalid_block_ids = {1} if failure == "block" else set()
    worker._failed_requests = {"r"} if failure == "request" else set()
    worker._layer_load_aborted = Event()
    if failure == "receiver":
        worker.kv_recv_thread.load_disabled.set()

    with pytest.raises(RuntimeError, match="partially restored KV prefix"):
        worker.wait_for_layer_load()
    assert worker._layer_load_aborted.is_set()


@pytest.mark.parametrize("pcp_rank", range(8))
def test_pcp8_cold_prefix_reads_and_write_ownership(pcp_rank):
    worker = setup_worker()
    worker.pcp_size, worker.pcp_rank = 8, pcp_rank
    worker.tp_rank = worker.pp_rank = worker.dcp_rank = 0
    worker.dcp_size = worker.put_step = 1
    worker.kv_role, worker.save_decode_cache = "kv_both", False
    worker.sharded_mamba_group_ids = set()
    worker.cacheable_group_ids = {0, 1}
    worker.grouped_block_size = [128, 128]
    worker.hash_block_size = 128
    worker.metadata = [NS(head_or_tp_rank=0), NS(head_or_tp_rank=0)]
    worker.layerwise_keys = MemcacheBackend.bind_layerwise_keys(
        vllm_config=NS(parallel_config=NS(pipeline_parallel_size=1, prefill_context_parallel_size=8)),
        kv_cache_config=None,
        model_name="glm54",
        use_hybrid=True,
        grouped_block_size=worker.grouped_block_size,
    )
    worker._compute_reachable_load_masks = Mock(return_value=(None, [False, True]))
    request = NS(
        req_id="cold",
        load_spec=NS(kvpool_cached_tokens=256, pool_hit_tokens=256, vllm_cached_tokens=0),
        block_hashes=["a", "b"],
        block_ids_by_group_np=[np.array([1, 2]), np.array([0, 3])],
    )
    plane = GvaDataPlane(worker)
    groups, keys = plane._plan_load_gvas_for_request(request)
    assert [group.block_indices for group in groups] == [[0, 1], [1]]
    assert set(keys) == {"glm54@0@a@0", "glm54@0@b@0", "glm54@1@b@0"}
    for group_id in worker.cacheable_group_ids:
        assert worker._is_layerwise_save_owner(group_id) == (pcp_rank == 0)

    request.block_ids_by_group_np[1][1] = 0
    assert plane._plan_load_gvas_for_request(request) is None


@pytest.mark.parametrize("fail_final_copy", [False, True])
def test_gva_sender_waits_for_slot_event_and_publishes_after_final_copy(fail_final_copy):
    worker = setup_worker(5)
    prepare_step(worker)
    sender = object.__new__(KVCacheStoreLayerSendingThread)
    sender.done_task_lock = Lock()
    sender.stored_requests = {}
    sender.finished_requests = set()
    sender.request_queue = Mock()
    sender.raise_on_transfer_failure = False
    sender.sync_save_events = worker.sync_save_events
    sender.layer_save_finished_events = worker.layer_save_finished_events
    sender.group_builders = [Mock(), Mock()]
    for builder in sender.group_builders:
        builder.build_addrs.return_value = LayerBatchReqMeta(
            [], 0, addr_array=np.array([100]), size_array=np.array([32]), gvas_array=np.array([200])
        )
    sender.save_disabled = Mock()
    sender.save_disabled.is_set.return_value = False
    sender.max_transfer_blocks = sender.max_transfer_bytes = 0
    sender.write_results = {}
    sender.m_store = Mock()
    sender.m_store.batch_write_finish.return_value = [0, 0]
    sender._batch_copy_with_limits = Mock()
    last = len(worker.layer_save_tasks) - 1
    for slot, tasks in enumerate(worker.layer_save_tasks):
        sender._batch_copy_with_limits.return_value = -1 if slot == last and fail_final_copy else 0
        sender._handle_request(tasks)
        worker.sync_save_events[slot].synchronize.assert_called_once()
        worker.layer_save_finished_events[slot].set.assert_called_once()
        if slot < last or fail_final_copy:
            sender.m_store.batch_write_finish.assert_not_called()
    assert sender.request_queue.task_done.call_count == last + 1
    assert not sender.stored_requests and not sender.finished_requests
    if fail_final_copy:
        sender.save_disabled.set.assert_called_once()
    else:
        sender.save_disabled.set.assert_not_called()
        sender.m_store.batch_write_finish.assert_called_once_with(["group-0", "group-1"], [0, 0])
