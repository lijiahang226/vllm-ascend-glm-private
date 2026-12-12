# SPDX-License-Identifier: Apache-2.0
import pytest
import torch
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheGroup
from vllm.v1.request import Request

from vllm_ascend.hisparse.prefix_cache import install_prefix_cache_adapters


@pytest.mark.parametrize("retention_interval", [0, 4, None])
def test_producer_checkpoint_is_published_when_request_finishes(retention_interval):
    assert install_prefix_cache_adapters()
    layer = SlidingWindowManager.layer_config(
        AttentionSpec(block_size=4, num_kv_heads=1, head_size=1, dtype=torch.float32), sliding_window=4
    )
    pool = BlockPool(num_gpu_blocks=50, enable_caching=True, hash_block_size=4)
    manager = SlidingWindowManager(
        KVCacheGroup({"window": layer.spec}, layer.manager_config, 4, False),
        block_pool=pool,
        enable_caching=True,
        kv_cache_group_id=0,
        scheduler_block_size=4,
        retention_interval=retention_interval,
    )
    init_none_hash(sha256)
    request = Request(
        request_id="producer",
        prompt_token_ids=list(range(22)),
        sampling_params=SamplingParams(max_tokens=1),
        pooling_params=None,
        block_hasher=get_request_block_hasher(4, sha256),
    )
    manager.set_prefix_cache_checkpoint(request.request_id, 12)
    manager.allocate_new_blocks(request.request_id, 22, 22)
    manager.cache_blocks(request, 21, retention_interval=retention_interval, replay_boundaries=(21,))
    manager.remove_skipped_blocks(request.request_id, 21)
    request.num_computed_tokens = 21
    manager.cache_blocks_on_free(request)
    checkpoint = manager.req_to_blocks[request.request_id][2]
    assert checkpoint.block_hash is not None
    manager.free(request.request_id)
    _, hit = manager.find_longest_cache_hit(request.block_hashes, 12, [0], pool, 4, layer.manager_config, 4)
    assert hit == 12


def test_producer_checkpoint_at_hash_lookahead_boundary():
    assert install_prefix_cache_adapters()
    layer = SlidingWindowManager.layer_config(
        AttentionSpec(block_size=8, num_kv_heads=1, head_size=1, dtype=torch.float32), sliding_window=8
    )
    pool = BlockPool(num_gpu_blocks=32, enable_caching=True, hash_block_size=4)
    manager = SlidingWindowManager(
        KVCacheGroup({"window": layer.spec}, layer.manager_config, 8, False),
        block_pool=pool,
        enable_caching=True,
        kv_cache_group_id=0,
        scheduler_block_size=8,
    )
    init_none_hash(sha256)
    request = Request(
        request_id="producer-no-lookahead",
        prompt_token_ids=list(range(16)),
        sampling_params=SamplingParams(max_tokens=1),
        pooling_params=None,
        block_hasher=get_request_block_hasher(4, sha256, num_hash_lookahead_tokens=1),
    )
    manager.set_prefix_cache_checkpoint(request.request_id, 16)
    manager.allocate_new_blocks(request.request_id, 16, 16)
    request.num_computed_tokens = 16
    window = manager.req_to_blocks[request.request_id][1]
    assert not window.is_null
    manager.cache_blocks_on_free(request)
    assert window.block_hash is None
    request.append_output_token_ids(16)
    manager.cache_blocks_on_free(request)
    assert window.block_hash is not None
