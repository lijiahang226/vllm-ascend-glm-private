# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""DCP session ownership, publication and byte-exact shard restores."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import tests.ut.distributed.ascend_store._mock_deps  # noqa: F401

# isort: split
from tests.ut.distributed.ascend_store import test_mooncake_hybrid as hybrid_tests
from tests.ut.distributed.ascend_store import test_mooncake_pipeline as pipeline_tests
from tests.ut.distributed.ascend_store.test_glm54_layerwise import _glm54_indexer_plan
from tests.ut.distributed.ascend_store.test_pool_worker import make_worker
from vllm_ascend.core.kv_cache_compat import get_group_layer_layouts
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.mooncake_backend import MooncakeBackend
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.pool_scheduler import LayerwiseKVPoolScheduler
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import LoadSpec, ReqMeta


class TestMooncakeDCP(unittest.TestCase):
    def test_glm54_producer_restores_main_shards_and_replicated_window(self):
        for pcp_size, dcp_size in ((1, 1), (8, 1), (8, 8)):
            with self.subTest(pcp_size=pcp_size, dcp_size=dcp_size):
                self._glm54_roundtrip(pcp_size, dcp_size)

    def _glm54_roundtrip(self, pcp_size, dcp_size):
        class ThreadedRangeStore(hybrid_tests.MemoryRangeStore):
            def close(self):
                pass

        store = ThreadedRangeStore()
        plan = _glm54_indexer_plan(dcp_size)
        hashes = [f"h{i}".encode() for i in range(2 * dcp_size)]
        tokens = len(hashes) * plan.hash_block_size
        # Two logical Main blocks, but only the last SWA page is still live.
        freed = [0] * (len(hashes) - 1)
        workers = {}
        for rank in reversed(range(pcp_size)):
            worker = make_worker(
                self,
                kv_role="kv_producer",
                use_layerwise=True,
                use_mla=True,
                cache_block_size=128,
                kv_cache_config=plan,
                pcp_size=pcp_size,
                pcp_rank=rank,
                dcp_size=dcp_size,
                dcp_rank=rank % dcp_size,
            )
            self.assertFalse(worker.layerwise_offload)
            worker.max_model_len = worker.vllm_config.model_config.max_model_len = tokens + 1
            worker.m_store = store
            self.addCleanup(worker.shutdown)
            # Distinct rank, block and layer bytes, with padding between pages.
            rng = np.random.default_rng(rank)
            pages = {}
            for group in plan.kv_cache_groups:
                for name, spec in get_group_layer_layouts(group).items():
                    width = spec.page_size_bytes
                    pages[name] = rng.integers(0, 256, (plan.num_blocks, width + 7), dtype=np.uint8)[:, :width]
            with patch.object(worker, "_align_kv_ptrs"):
                worker.register_kv_caches({name: (hybrid_tests.cpu_cache(page),) for name, page in pages.items()})
            save = ReqMeta(
                "save",
                token_len_chunk=tokens,
                block_ids_by_group=[[1, 2], [*freed, 3]],
                block_hashes=hashes,
                can_save=True,
                is_last_chunk=True,
            )
            pipeline_tests.TestMooncakePipeline.run_step(worker, save)
            worker.wait_for_previous_save()
            workers[rank] = (worker, pages)

        self.assertEqual(len(store.complete), 2 * dcp_size + 1)
        with patch.object(MooncakeBackend, "create_scheduler_client", return_value=store):
            scheduler = LayerwiseKVPoolScheduler(workers[0][0].vllm_config, True, plan)
        request = SimpleNamespace(request_id="hit", block_hashes=hashes)
        hit_tokens = scheduler._get_block_key_layerwise_hit_tokens(request, tokens, 0)
        self.assertEqual(hit_tokens, tokens)
        # PCP replicas share rank zero's pages unless DCP shards Main.
        saved_main = [
            {name: workers[rank][1][name][[1, 2]] for name in plan.kv_cache_groups[0].layer_names}
            for rank in range(dcp_size)
        ]
        saved_window = workers[0][1]["model.layers.1.window"][3].copy()
        last = plan.num_blocks - 1
        for worker, pages in workers.values():
            expected = {name: np.zeros_like(page) for name, page in pages.items()}
            for name, data in saved_main[worker.dcp_rank].items():
                expected[name][[last, 4]] = data
            expected["model.layers.1.window"][last - 1] = saved_window
            for page in pages.values():
                page.fill(0)
            hit = ReqMeta(
                "hit",
                token_len_chunk=tokens,
                block_ids_by_group=[[last, 4], [*freed, last - 1]],
                block_hashes=hashes,
                load_spec=LoadSpec(0, hit_tokens, can_load=True),
                can_save=True,
                is_last_chunk=True,
            )
            pipeline_tests.TestMooncakePipeline.run_step(worker, hit)
            worker.wait_for_previous_save()
            for name, page in pages.items():
                np.testing.assert_array_equal(page, expected[name])
        self.assertFalse(store.open_reads)

    def test_single_group_dcp_roundtrip_and_incomplete_rank_miss(self):
        store = hybrid_tests.MemoryRangeStore()
        workers = []
        for stage in range(2):
            for dcp_rank in range(2):
                worker, arrays = pipeline_tests.TestMooncakePipeline.make_stage(
                    self,
                    stage,
                    store,
                    hybrid=False,
                    draft=False,
                    mla=True,
                    tp_rank=dcp_rank,
                    dcp_size=2,
                    dcp_rank=dcp_rank,
                )
                # Each DCP rank owns a distinct shard.
                for array in arrays.values():
                    array ^= np.uint8(41 * dcp_rank)
                workers.append((worker, arrays, {name: array.copy() for name, array in arrays.items()}))

        scheduler = pipeline_tests.TestMooncakePipeline.make_scheduler(self, workers[0][0], store)
        keys = scheduler._make_layerwise_hit_check_keys(0, b"h0".hex())
        self.assertEqual(len(set(keys)), 4)
        for worker, _, _ in workers:
            self.assertIn(worker._make_layerwise_full_key(0, b"h0".hex()), keys)

        save_request = ReqMeta(
            "save",
            token_len_chunk=64,
            block_ids=[1, 2],
            block_hashes=[b"h0", b"h1"],
            can_save=True,
            is_last_chunk=True,
        )
        for index, (worker, _, _) in enumerate(workers):
            pipeline_tests.TestMooncakePipeline.run_step(worker, save_request)
            worker._drain_deferred_last_save()
            # Every PP stage and DCP shard is required for a complete block.
            self.assertEqual(scheduler._query_layerwise_block_hits([keys]), [index == len(workers) - 1])

        # Different block IDs prove each rank restores its own shard.
        for worker, arrays, saved in workers:
            for array in arrays.values():
                array.fill(0)
            worker.kv_role = "kv_consumer"
            load_request = ReqMeta(
                "load",
                token_len_chunk=64,
                block_ids=[3, 4],
                block_hashes=[b"h0", b"h1"],
                load_spec=LoadSpec(0, 64, can_load=True),
                is_last_chunk=True,
            )
            pipeline_tests.TestMooncakePipeline.run_step(worker, load_request)
            for name, array in arrays.items():
                np.testing.assert_array_equal(array[[3, 4]], saved[name][[1, 2]])
        self.assertFalse(store.open_reads)

    def test_gqa_roundtrip_and_incomplete_rank_miss(self):
        store = hybrid_tests.MemoryRangeStore()
        tp_size, dcp_size = 4, 2
        workers = []
        # GQA TP=4 / 2 KV heads: put_step=2, covering DCP=2 with one writer per class.
        for stage in range(2):
            for tp_rank in range(tp_size):
                dcp_rank = tp_rank % dcp_size
                worker, arrays = pipeline_tests.TestMooncakePipeline.make_stage(
                    self,
                    stage,
                    store,
                    hybrid=False,
                    draft=False,
                    mla=False,
                    tp_rank=tp_rank,
                    tp_size=tp_size,
                    num_kv_heads=2,
                    dcp_size=dcp_size,
                    dcp_rank=dcp_rank,
                )
                for array in arrays.values():
                    array ^= np.uint8(53 * tp_rank + 29 * stage)
                workers.append((worker, arrays, {name: array.copy() for name, array in arrays.items()}))

        scheduler = pipeline_tests.TestMooncakePipeline.make_scheduler(self, workers[0][0], store)
        keys = scheduler._make_layerwise_hit_check_keys(0, b"h0".hex())
        # PP=2 stages x DCP=2 shards x 2 saving heads.
        self.assertEqual(len(set(keys)), 8)
        for worker, _, _ in workers:
            self.assertIn(worker._make_layerwise_full_key(0, b"h0".hex()), keys)

        save_request = ReqMeta(
            "save",
            token_len_chunk=64,
            block_ids=[1, 2],
            block_hashes=[b"h0", b"h1"],
            can_save=True,
            is_last_chunk=True,
        )
        for index, (worker, _, _) in enumerate(workers):
            pipeline_tests.TestMooncakePipeline.run_step(worker, save_request)
            worker._drain_deferred_last_save()
            self.assertEqual(scheduler._query_layerwise_block_hits([keys]), [index == len(workers) - 1])

        for worker, arrays, saved in workers:
            for array in arrays.values():
                array.fill(0)
            worker.kv_role = "kv_consumer"
            load_request = ReqMeta(
                "load",
                token_len_chunk=64,
                block_ids=[3, 4],
                block_hashes=[b"h0", b"h1"],
                load_spec=LoadSpec(0, 64, can_load=True),
                is_last_chunk=True,
            )
            pipeline_tests.TestMooncakePipeline.run_step(worker, load_request)
            for name, array in arrays.items():
                np.testing.assert_array_equal(array[[3, 4]], saved[name][[1, 2]])
        self.assertFalse(store.open_reads)

    def test_inconsistent_dcp_rank_is_rejected(self):
        store = hybrid_tests.MemoryRangeStore()
        with self.assertRaisesRegex(ValueError, "DCP rank mapping mismatch"):
            pipeline_tests.TestMooncakePipeline.make_stage(
                self,
                0,
                store,
                hybrid=False,
                draft=False,
                mla=True,
                tp_rank=0,
                dcp_size=2,
                dcp_rank=1,
            )


if __name__ == "__main__":
    raise SystemExit(__import__("pytest").main([__file__, "-v"]))
