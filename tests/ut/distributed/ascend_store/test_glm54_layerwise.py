# SPDX-License-Identifier: Apache-2.0

from threading import Lock
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.kv_transfer import (
    KVCacheStoreLayerSendingThread,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.metadata import LayerBatchReqMeta
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.pool_worker import LayerwiseKVPoolWorker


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
def test_layerwise_tasks_follow_execution_slots(num_layers, empty_last):
    worker = setup_worker(num_layers)
    prepare_step(worker, empty_last=empty_last)
    expected = [(0, 0, 0), (1, 0, 1), (2, 0, 2), (3, 1, 0), (4, 1, 1), (5, 0, 3)][:num_layers]
    loads = [call.args[1:] for call in worker._process_load_for_layer_batch.call_args_list]
    assert loads == expected
    for slot, group, group_slot in expected:
        assert worker.current_layer == slot
        worker.save_kv_layer(Mock())
        if empty_last and slot == num_layers - 1:
            worker.sync_save_events[slot].record.assert_not_called()
            worker.layer_save_finished_events[slot].set.assert_called_once()
        else:
            worker.sync_save_events[slot].record.assert_called_once()
            (task,) = worker.kv_send_thread.add_request.call_args.args[0]
            assert (task.layer_id, task.group_id, task.layer_idx_in_group) == (slot, group, group_slot)
        if slot < num_layers - 1:
            worker._wait_for_final_layer_save.assert_not_called()
    worker.kv_send_thread.add_stored_request.assert_not_called()
    assert worker.current_layer == num_layers
    worker._wait_for_final_layer_save.assert_called_once_with(num_layers)


def test_empty_metadata_has_one_batch_per_slot():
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
