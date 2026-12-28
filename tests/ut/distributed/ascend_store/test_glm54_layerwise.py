# SPDX-License-Identifier: Apache-2.0

from contextlib import nullcontext
from dataclasses import replace
from threading import Event, Lock
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from tests.ut.distributed.ascend_store.test_pool_worker import make_worker
from vllm_ascend.core.kv_cache_compat import KVCacheGroupSpec, UniformTypeKVCacheSpecs, get_group_layout
from vllm_ascend.core.kv_cache_interface import AscendMLAAttentionSpec, AscendSFAIndexerCacheSpec
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.memcache_backend import MemcacheBackend
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.mooncake_backend import MooncakeBackend
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.planes.gva import GvaDataPlane
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.pool_scheduler import LayerwiseKVPoolScheduler
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.pool_worker import LayerwiseKVPoolWorker
from vllm_ascend.models.glm54.cache_config import Glm54WindowCacheSpec


def _glm54_plan(dcp_size):
    return NS(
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


@pytest.mark.parametrize("dcp_size", [1, 8])
def test_dcp_scheduler_and_worker_use_each_groups_logical_block_size(monkeypatch, dcp_size):
    plan = _glm54_plan(dcp_size)
    owner = TestCase()
    try:
        worker = make_worker(
            owner,
            use_layerwise=True,
            use_mla=True,
            tp_size=8,
            dcp_size=dcp_size,
            cache_block_size=128,
            kv_cache_config=plan,
            extra_config={"backend": "memcache"},
        )
        monkeypatch.setattr(MemcacheBackend, "create_scheduler_client", Mock())
        scheduler = LayerwiseKVPoolScheduler(worker.vllm_config, True, plan)
        assert scheduler.grouped_block_size == worker.grouped_block_size == [128 * dcp_size, 128]
        for group_id in range(2):
            assert scheduler.layerwise_keys.make_hit_check_keys(group_id, "hash", 1) == [
                worker._make_layerwise_full_key(group_id, "hash")
            ]
    finally:
        owner.doCleanups()


@pytest.mark.parametrize("pcp_size,dcp_size", [(1, 1), (8, 1), (8, 8)])
def test_mooncake_glm54_prefix_requires_only_remote_main_shards_and_live_window(monkeypatch, pcp_size, dcp_size):
    plan = _glm54_plan(dcp_size)
    owner = TestCase()
    try:
        worker = make_worker(
            owner,
            use_layerwise=True,
            use_mla=True,
            pcp_size=pcp_size,
            dcp_size=dcp_size,
            cache_block_size=128,
            kv_cache_config=plan,
            extra_config={"backend": "mooncake", "use_layerwise": True, "load_async": False},
        )
        monkeypatch.setattr(MooncakeBackend, "create_scheduler_client", Mock())
        scheduler = LayerwiseKVPoolScheduler(worker.vllm_config, True, plan)
        assert worker.group_tp_replication_factors == (pcp_size // dcp_size, pcp_size)
        assert scheduler.grouped_block_size == worker.grouped_block_size == [128 * dcp_size, 128]
        span = 128 * dcp_size
        hashes = [f"h{i}".encode() for i in range(2 * dcp_size)]
        request = NS(request_id="prefix", block_hashes=hashes)
        main, window = [scheduler._make_layerwise_hit_check_keys(group, hashes[-1].hex()) for group in range(2)]
        assert len(set(main)) == dcp_size
        assert window == [worker._make_layerwise_full_key(1, hashes[-1].hex())]
        assert main[0] == worker._make_layerwise_full_key(0, hashes[-1].hex())
        readable = set(main + window)
        scheduler.store_scheduler.batch_is_readable.side_effect = lambda keys: [key in readable for key in keys]

        # The first main block is resident in HBM only. The pool holds the
        # second block and the last window page, with no historical SWA pages.
        lookup = scheduler._get_block_key_layerwise_hit_tokens
        assert lookup(request, 2 * span, 0) == 0
        assert lookup(request, 2 * span, span) == 2 * span
        for missing in (main[-1], window[0]):
            readable.remove(missing)
            assert lookup(request, 2 * span, span) <= span
            readable.add(missing)
    finally:
        owner.doCleanups()


def _glm54_indexer_plan(dcp_size):
    plan = _glm54_plan(dcp_size)
    main = get_group_layout(plan.kv_cache_groups[0])
    specs = {
        "model.layers.0.attn": main,
        "model.layers.0.indexer": AscendSFAIndexerCacheSpec(
            block_size=128,
            num_kv_heads=1,
            head_size=2,
            dtype=torch.bfloat16,
            dcp_sharded=True,
            sfa_dcp_replicated_indexer_size=dcp_size,
        ),
    }
    plan.kv_cache_groups[0] = KVCacheGroupSpec(list(specs), UniformTypeKVCacheSpecs.from_specs(specs))
    return plan


def test_mooncake_glm54_mixed_cp_is_limited_to_native_prefill():
    plan = _glm54_indexer_plan(8)
    case = TestCase()
    try:
        worker = make_worker(
            case, use_layerwise=True, use_mla=True, pcp_size=8, dcp_size=8, cache_block_size=128, kv_cache_config=plan
        )
        config = worker.vllm_config

        def bind():
            return MooncakeBackend.bind_layerwise_keys(
                vllm_config=config,
                kv_cache_config=plan,
                model_name=worker.model_name,
                use_hybrid=True,
                grouped_block_size=[1024, 128],
            )

        before = bind()
        config.parallel_config.cp_kv_cache_interleave_size = 128
        after = bind()
        for group in range(2):
            assert set(before.make_hit_check_keys(group, "hash", 1)).isdisjoint(
                after.make_hit_check_keys(group, "hash", 1)
            )
        transfer = config.kv_transfer_config
        transfer.kv_role = "kv_consumer"
        with pytest.raises(ValueError, match="supports PCP or DCP"):
            bind()
        transfer.kv_role = "kv_producer"
        transfer.kv_connector_extra_config["layerwise_num_shared_buffers"] = 2
        with pytest.raises(ValueError, match="supports PCP or DCP"):
            bind()
        del transfer.kv_connector_extra_config["layerwise_num_shared_buffers"]
        window = plan.kv_cache_groups[1]
        plan.kv_cache_groups[1] = KVCacheGroupSpec(
            window.layer_names, replace(get_group_layout(window), dcp_sharded=True)
        )
        with pytest.raises(ValueError, match="supports PCP or DCP"):
            bind()
    finally:
        case.doCleanups()


def setup_worker():
    worker = object.__new__(LayerwiseKVPoolWorker)
    worker.num_layers = 1
    worker.num_kv_cache_groups = 2
    worker.glm54_window_groups = frozenset({1})
    worker.current_layer = 0
    worker.layerwise_offload = False
    worker.use_block_key_layerwise = False
    return worker


@pytest.mark.parametrize("selected", [None, [True, False, True, True]])
def test_sparse_window_masks_freed_pages_before_pool_allocation(selected):
    worker = setup_worker()
    worker._masked_runs_cache = {}
    worker.use_block_key_layerwise = False
    worker._compute_reachable_store_masks = Mock(return_value=(None, selected))
    worker._groups_for_layerwise_transfer = Mock(return_value=[])
    worker._build_shared_save_data = Mock()
    worker._build_shared_load_data = Mock()
    worker._data_plane = Mock()
    request = NS(can_save=True, block_ids_by_group=[[1, 2, 3, 4], [0, 8, 9, 10]])
    expected = [False, True, True, True] if selected is None else [False, False, True, True]

    def prepare(requests):
        assert requests == [request]
        assert request.store_masks == (None, expected)
        return {}

    worker._data_plane.prepare_sessions.side_effect = prepare
    worker.process_layer_data([request])
    worker._data_plane.prepare_sessions.assert_called_once_with([request])


@pytest.mark.parametrize("failure", ["request", "block", "receiver"])
@pytest.mark.parametrize("offload", [False, True])
def test_glm54_memcache_load_failure(failure, offload):
    worker = setup_worker()
    worker.use_layerwise_transfer = True
    worker.layerwise_offload = offload
    worker._save_disabled = Event()
    worker._enable_early_tail_save = False
    worker.use_kvpp = False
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

    with pytest.raises(RuntimeError, match="Layerwise transfer failed") if offload else nullcontext():
        worker.wait_for_layer_load()
    assert worker._layer_load_aborted.is_set() == offload
    if failure == "request":
        assert worker._failed_requests == {"r"}


def test_cold_prefix_requires_live_window_destinations():
    worker = setup_worker()
    worker.pp_rank = worker.dcp_rank = 0
    worker.pcp_rank = 1
    worker.cacheable_group_ids = {0, 1}
    worker.grouped_block_size = [128, 128]
    worker.hash_block_size = 128
    worker.metadata = [NS(head_or_tp_rank=0), NS(head_or_tp_rank=0)]
    worker.layerwise_keys = MemcacheBackend.bind_layerwise_keys(
        vllm_config=NS(
            parallel_config=NS(tensor_parallel_size=1, pipeline_parallel_size=1, prefill_context_parallel_size=8)
        ),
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
    request.block_ids_by_group_np[1][1] = 0
    assert plane._plan_load_gvas_for_request(request) is None
