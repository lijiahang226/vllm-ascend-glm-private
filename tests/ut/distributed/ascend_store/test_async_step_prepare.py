from concurrent.futures import ThreadPoolExecutor
from threading import Event, Lock
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise import pool_worker


@pytest.fixture
def step_worker(monkeypatch):
    worker = pool_worker.LayerwiseKVPoolWorker.__new__(pool_worker.LayerwiseKVPoolWorker)
    worker.use_layerwise = True
    worker.layerwise_offload = True
    worker.use_layerwise_transfer = True
    worker.use_block_key_layerwise = False
    worker.block_key_hybrid = False
    worker.use_kvpp = False
    worker.can_put = True
    worker.kv_role = "kv_producer"
    worker.tp_size = worker.pcp_size = 1
    worker.num_layers = 3
    worker.glm54_window_groups = {1}
    worker.prefetch_layer_map = {}
    worker._restore_sources_by_group = {}
    worker._reused_layers_by_group = {1: {1, 2}}
    worker._dflash_draft_start_layer = None
    worker._enable_early_tail_save = False
    worker._enable_async_step_prepare = True
    worker._step_prepare_future = None
    worker._step_prepare_executor = None
    worker._save_disabled = Event()
    worker._layer_load_aborted = Event()
    worker._failed_requests = set()
    worker._invalid_block_ids = set()
    worker._invalid_block_ids_lock = Lock()
    worker.layer_load_tasks = [[], [], []]
    worker.layer_load_finished_events = [Event() for _ in range(worker.num_layers)]
    worker.m_store = Mock()
    worker.kv_recv_thread = Mock()
    worker.kv_recv_thread.load_disabled = Event()
    worker.external_slot_release_waiter = Mock()
    worker._compute_reachable_store_masks = Mock(return_value=None)
    worker._submit_ready_layer_loads = Mock()
    worker._submit_layer_save = Mock()
    gate = Mock()
    monkeypatch.setattr(pool_worker, "reset_attention_load_gate", lambda: gate)
    monkeypatch.setattr(pool_worker, "get_attention_load_gate", lambda: gate)

    entered, release = Event(), Event()

    def prepare(requests, *, store_masks):
        assert len(requests) == len(store_masks)
        entered.set()
        assert release.wait(timeout=5)

    worker.process_layer_data = Mock(side_effect=prepare)
    try:
        yield worker, entered, release, gate
    finally:
        release.set()
        if worker._step_prepare_executor is not None:
            worker._step_prepare_executor.shutdown()


def _bind(worker, load_spec=None):
    request = SimpleNamespace(load_spec=load_spec)
    worker.prepare_layerwise_step(SimpleNamespace(requests=[request], snapshot_batch_id="batch"))


def _observe_join(worker, monkeypatch):
    future = worker._step_prepare_future
    wait_entered = Event()
    result = future.result

    def wait():
        wait_entered.set()
        return result()

    monkeypatch.setattr(future, "result", wait)
    return wait_entered


@pytest.mark.parametrize("continuation", [False, True])
def test_first_layer_can_compute_before_kv_prepare_finishes(step_worker, monkeypatch, continuation):
    worker, entered, release, gate = step_worker
    load = SimpleNamespace(can_load=True, layerwise_previous_step=True) if continuation else None
    _bind(worker, load)
    assert entered.wait(timeout=5)

    worker.wait_for_layer_load()
    assert not worker._step_prepare_future.done()
    worker.external_slot_release_waiter.assert_called_once_with(0)
    worker._submit_ready_layer_loads.assert_not_called()

    wait_entered = _observe_join(worker, monkeypatch)
    with ThreadPoolExecutor(max_workers=1) as runner:
        save = runner.submit(worker.save_kv_layer, None)
        try:
            assert wait_entered.wait(timeout=5)
            worker._submit_layer_save.assert_not_called()
        finally:
            release.set()
        save.result(timeout=5)

    gate.record.assert_called_once_with()
    worker._submit_ready_layer_loads.assert_called_once_with()
    worker._submit_layer_save.assert_called_once_with(0)
    assert worker.current_layer == 1


def test_external_prefix_waits_before_first_layer(step_worker, monkeypatch):
    worker, entered, release, _ = step_worker
    _bind(worker, SimpleNamespace(can_load=True, layerwise_previous_step=False))
    assert entered.wait(timeout=5)
    wait_entered = _observe_join(worker, monkeypatch)

    with ThreadPoolExecutor(max_workers=1) as runner:
        read = runner.submit(worker.wait_for_layer_load)
        try:
            assert wait_entered.wait(timeout=5)
            worker._submit_ready_layer_loads.assert_not_called()
            assert not read.done()
        finally:
            release.set()
        read.result(timeout=5)

    assert not worker._first_layer_prefetch_deferred
    worker._submit_ready_layer_loads.assert_called_once_with(None)


def test_prepare_error_reaches_worker_before_save(step_worker):
    worker, _, _, _ = step_worker
    worker.process_layer_data.side_effect = RuntimeError("prepare failed")
    _bind(worker)

    with pytest.raises(RuntimeError, match="prepare failed"):
        worker.save_kv_layer(None)

    assert worker._layer_load_aborted.is_set()
    assert worker._step_prepare_future is None
    worker._submit_layer_save.assert_not_called()
