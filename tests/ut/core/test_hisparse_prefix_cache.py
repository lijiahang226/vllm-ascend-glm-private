# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
import pytest
import torch
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, SlidingWindowManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheGroup
from vllm.v1.request import Request

from vllm_ascend.hisparse.prefix_cache import install_prefix_cache_adapters


@pytest.fixture(autouse=True)
def prefix_cache_adapters():
    assert install_prefix_cache_adapters()


def new_kv_cache_group(names, layer):
    return KVCacheGroup(
        dict.fromkeys(names, layer.spec), layer.manager_config, layer.spec.block_size, layer.spec.dcp_sharded
    )


@pytest.mark.parametrize("full_block_size", [4, 12])
def test_external_hybrid_prefix_hit_after_window_has_advanced(full_block_size):
    """A coarse full-cache page must not make an imported SWA prefix miss."""

    def attention(size):
        return AttentionSpec(block_size=size, num_kv_heads=1, head_size=1, dtype=torch.float32)

    config = KVCacheConfig(
        num_blocks=80,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(["indexer"], FullAttentionManager.layer_config(attention(full_block_size))),
            new_kv_cache_group(["window"], SlidingWindowManager.layer_config(attention(4), sliding_window=4)),
        ],
    )
    manager = KVCacheManager(
        config,
        max_model_len=64,
        max_in_flight_tokens=8,
        scheduler_block_size=full_block_size,
        hash_block_size=4,
        enable_caching=True,
    )
    init_none_hash(sha256)
    request = Request(
        request_id="imported",
        prompt_token_ids=list(range(22)),
        sampling_params=SamplingParams(max_tokens=4),
        pooling_params=None,
        block_hasher=get_request_block_hasher(4, sha256),
    )
    request.kv_transfer_params = {"prefix_cache_checkpoint_tokens": 12}
    assert manager.allocate_slots(request, 1, num_external_computed_tokens=21, delay_cache_blocks=True) is not None
    manager.cache_blocks(request, 21)
    manager.remove_skipped_blocks(request.request_id, 48, request.num_prompt_tokens)
    manager.free(request)
    _, hit, _ = manager.get_computed_blocks(request)
    assert hit == 12


@pytest.mark.parametrize("prompt_tokens", [20, 21, 22])
def test_sliding_window_external_prefix_checkpoint_survives_decode(prompt_tokens):
    """An imported replay window must remain reusable after decode moves on."""
    spec = SlidingWindowManager.layer_config(
        AttentionSpec(block_size=4, num_kv_heads=1, head_size=1, dtype=torch.float32),
        sliding_window=4,
    )
    pool = BlockPool(num_gpu_blocks=50, enable_caching=True, hash_block_size=4)
    manager = SlidingWindowManager(
        new_kv_cache_group(["window"], spec),
        block_pool=pool,
        enable_caching=True,
        kv_cache_group_id=0,
        scheduler_block_size=12,
    )
    init_none_hash(sha256)
    request = Request(
        request_id="first",
        prompt_token_ids=list(range(prompt_tokens)),
        sampling_params=SamplingParams(max_tokens=4),
        pooling_params=None,
        block_hasher=get_request_block_hasher(4, sha256),
    )
    manager.set_prefix_cache_checkpoint("first", 12)
    computed = prompt_tokens - 1
    expected = manager.get_num_blocks_to_allocate("first", prompt_tokens, [], computed, 0, prompt_tokens)
    available = pool.get_num_free_blocks()
    manager.add_local_computed_blocks("first", [], 0, computed)
    manager.allocate_external_computed_blocks("first", 0, computed)
    manager.allocate_new_blocks("first", prompt_tokens, prompt_tokens)
    assert available - pool.get_num_free_blocks() == expected
    assert not manager.req_to_blocks["first"][2].is_null
    manager.cache_blocks(request, computed, replay_boundaries=(computed, prompt_tokens))
    manager.remove_skipped_blocks("first", prompt_tokens + 1024)
    assert not manager.req_to_blocks["first"][2].is_null
    manager.free("first")
    assert pool.get_num_free_blocks() == available

    blocks, hit = manager.find_longest_cache_hit(request.block_hashes, computed, [0], pool, 4, spec.manager_config, 12)
    assert hit == 12
    checkpoint = blocks[0][2]
    manager.set_prefix_cache_checkpoint("repeat", 12)
    expected = manager.get_num_blocks_to_allocate("repeat", prompt_tokens, blocks[0], computed, hit, prompt_tokens)
    manager.add_local_computed_blocks("repeat", blocks[0], hit, computed - hit)
    manager.allocate_external_computed_blocks("repeat", hit, computed - hit)
    manager.allocate_new_blocks("repeat", prompt_tokens, prompt_tokens)
    assert available - pool.get_num_free_blocks() == expected
    assert manager.req_to_blocks["repeat"][2] is checkpoint
    assert checkpoint.ref_cnt == 1
    manager.free("repeat")
    assert pool.get_num_free_blocks() == available
