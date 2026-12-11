# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import Mock

import pytest
import torch
from vllm.sampling_params import SamplingParams
from vllm.v1.request import Request

from tests.ut.distributed.ascend_store.test_pool_worker import make_worker
from vllm_ascend.core.kv_cache_compat import KVCacheGroupSpec
from vllm_ascend.core.kv_cache_interface import AscendMLAAttentionSpec
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.memcache_backend import MemcacheBackend
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.pool_scheduler import LayerwiseKVPoolScheduler
from vllm_ascend.models.glm54.cache_config import Glm54WindowCacheSpec


@pytest.mark.parametrize("checkpoint", [0, 130816])
@pytest.mark.parametrize("computed", [0, 130816])
def test_pool_lookup_stops_before_unpopulated_push_checkpoint(monkeypatch, checkpoint, computed):
    plan = NS(
        num_blocks=32,
        hash_block_size=128,
        cache_hit_alignment_tokens=128,
        prefix_cache_retention_interval=0,
        kv_cache_groups=[
            KVCacheGroupSpec(
                ["model.layers.0.attn"],
                AscendMLAAttentionSpec(block_size=128, num_kv_heads=1, head_size=2, dtype=torch.bfloat16),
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
    owner = TestCase()
    try:
        worker = make_worker(
            owner,
            use_layerwise=True,
            use_mla=True,
            cache_block_size=128,
            kv_cache_config=plan,
            extra_config={"backend": "memcache"},
        )
        monkeypatch.setattr(MemcacheBackend, "create_scheduler_client", Mock())
        scheduler = LayerwiseKVPoolScheduler(worker.vllm_config, True, plan)
        # Model an external store containing every whole page up to the probe.
        lookup = Mock(side_effect=lambda request, end, start: end // 128 * 128)
        monkeypatch.setattr(scheduler, "_get_layerwise_hit_tokens", lookup)
        request = Request(
            request_id="p",
            prompt_token_ids=list(range(131074)),
            sampling_params=SamplingParams(max_tokens=1),
            pooling_params=None,
        )
        request.kv_transfer_params = {"do_remote_decode": True, "prefix_cache_checkpoint_tokens": checkpoint}
        result = scheduler._lookup_external_hit_tokens_bounded(request, computed)
        if checkpoint and computed >= checkpoint:
            assert result is None
            lookup.assert_not_called()
        elif checkpoint:
            assert result.hit_length <= checkpoint
            assert lookup.call_args.args[1] == checkpoint
        else:
            assert result.hit_length > 130816
    finally:
        owner.doCleanups()
