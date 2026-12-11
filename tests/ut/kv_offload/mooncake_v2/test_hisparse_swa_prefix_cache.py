# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Regression tests for HiSparse PD SWA prefix-cache alignment retention."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import BlockHash
from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager
from vllm.v1.kv_cache_interface import KVCacheGroupRole

from vllm_ascend.core.kv_cache_compat import KVCacheGroupSpec, SlidingWindowSpec, UniformTypeKVCacheSpecs
from vllm_ascend.core.kv_cache_config_builder import _retain_hisparse_window_alignment_blocks
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake import push_worker
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.metadata import (
    MooncakeConnectorMetadata,
    MooncakePCPTransferMetadata,
    MooncakePPTransferMetadata,
    MooncakeTPTransferMetadata,
    MooncakeTransferMetadata,
    MooncakeTransferMetadataGroups,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.push_worker import RemoteReqInfo, SendReqInfo
from vllm_ascend.utils import vllm_version_is

from .helpers import make_sliding_spec


def _make_vllm_config(*, enable_prefix_caching=True, is_kv_consumer=True, use_eagle=True):
    spec_config = SimpleNamespace(use_eagle_block_drop=lambda: use_eagle) if use_eagle else None
    return SimpleNamespace(
        cache_config=SimpleNamespace(enable_prefix_caching=enable_prefix_caching),
        kv_transfer_config=SimpleNamespace(is_kv_consumer=is_kv_consumer),
        speculative_config=spec_config,
    )


def _make_hisparse_groups(indexer_block_size: int, swa_block_size: int = 128, sliding_window: int = 128):
    indexer_spec = SimpleNamespace(block_size=indexer_block_size, prefix_cacheable=True)
    swa_spec = replace(make_sliding_spec(swa_block_size), sliding_window=sliding_window, extra_retained_tokens=0)
    indexer_group = KVCacheGroupSpec(["indexer.0"], indexer_spec, role=KVCacheGroupRole.HISPARSE_INDEXER)
    swa_group = KVCacheGroupSpec(
        ["window.0"],
        UniformTypeKVCacheSpecs.from_specs({"window.0": swa_spec}),
        role=KVCacheGroupRole.DEFAULT,
    )
    return [indexer_group, swa_group]


@pytest.mark.parametrize(
    ("use_eagle", "expected_extra"),
    [
        (False, 1792),
        (True, 1792 + 128),
    ],
)
def test_retain_hisparse_window_alignment_blocks_extends_swa_extra_retained(use_eagle, expected_extra):
    groups = _make_hisparse_groups(indexer_block_size=1792)
    vllm_config = _make_vllm_config(use_eagle=use_eagle)

    adapted = _retain_hisparse_window_alignment_blocks(vllm_config, groups)

    swa_spec = adapted[1].kv_cache_spec.kv_cache_specs["window.0"]
    assert swa_spec.extra_retained_tokens == expected_extra


def test_retain_hisparse_window_alignment_blocks_noop_when_aligned_or_producer():
    groups_aligned = _make_hisparse_groups(indexer_block_size=128)
    adapted = _retain_hisparse_window_alignment_blocks(_make_vllm_config(use_eagle=True), groups_aligned)
    assert adapted[1].kv_cache_spec.kv_cache_specs["window.0"].extra_retained_tokens == 0

    groups_expanded = _make_hisparse_groups(indexer_block_size=1792)
    adapted_p = _retain_hisparse_window_alignment_blocks(
        _make_vllm_config(is_kv_consumer=False, use_eagle=True), groups_expanded
    )
    assert adapted_p[1].kv_cache_spec.kv_cache_specs["window.0"].extra_retained_tokens == 0


@pytest.mark.parametrize("prompt_len", [131074, 131072, 3900])
def test_d_side_swa_prefix_cache_recovers_from_zero_with_alignment_retention(prompt_len):
    """Reproduces D-side 0% prefix-cache hit at alignment=1792 and verifies recovery."""
    alignment = 1792
    block_size = 128
    groups = _make_hisparse_groups(indexer_block_size=alignment, swa_block_size=block_size, sliding_window=128)
    adapted = _retain_hisparse_window_alignment_blocks(_make_vllm_config(use_eagle=True), groups)
    fixed_spec = adapted[1].kv_cache_spec.kv_cache_specs["window.0"]
    base_spec = groups[1].kv_cache_spec.kv_cache_specs["window.0"]

    def run_d_roundtrip(spec: SlidingWindowSpec) -> int:
        pool = BlockPool(num_gpu_blocks=200, enable_caching=True, hash_block_size=block_size)
        if vllm_version_is("0.34.0"):
            mgr_kwargs = {"kv_cache_spec": spec}
        else:
            from vllm.v1.kv_cache_interface import KVCacheGroup

            group = KVCacheGroup.from_layers(
                {
                    "window.0": SlidingWindowManager.layer_config(
                        spec,
                        sliding_window=spec.sliding_window,
                        extra_retained_tokens=spec.extra_retained_tokens,
                    )
                }
            )
            mgr_kwargs = {"kv_cache_group": group}
        mgr = SlidingWindowManager(
            block_pool=pool,
            enable_caching=True,
            kv_cache_group_id=0,
            scheduler_block_size=alignment,
            **mgr_kwargs,
        )
        mgr.use_eagle = True
        mgr.cache_hit_alignment_tokens = alignment

        hashes = [BlockHash(f"blk-{i}".encode()) for i in range(prompt_len // block_size)]
        req = SimpleNamespace(
            request_id="req-1",
            num_prompt_tokens=prompt_len,
            block_hashes=hashes,
            shared_prefix_boundary=0,
        )
        ext_tokens = prompt_len - 1
        mgr.add_local_computed_blocks("req-1", [], 0, ext_tokens)
        mgr.allocate_external_computed_blocks("req-1", 0, ext_tokens)

        aligned = (prompt_len // alignment) * alignment
        cacheable = min(prompt_len, aligned + block_size) if aligned > 0 else 0
        mgr.cache_blocks(req, cacheable, retention_interval=None, replay_boundaries=(aligned,))
        mgr.free("req-1")

        if vllm_version_is("0.34.0"):
            _, hit_len = SlidingWindowManager.find_longest_cache_hit(
                block_hashes=hashes,
                max_length=prompt_len - 1,
                kv_cache_group_ids=[0],
                block_pool=pool,
                kv_cache_spec=spec,
                drop_eagle_block=True,
                alignment_tokens=alignment,
            )
        else:
            _, hit_len = SlidingWindowManager.find_longest_cache_hit(
                block_hashes=hashes,
                max_length=prompt_len - 1,
                kv_cache_group_ids=[0],
                block_pool=pool,
                block_size=block_size,
                manager_config=group.manager_config,
                alignment_tokens=alignment,
            )
        return hit_len

    assert run_d_roundtrip(base_spec) == 0
    if vllm_version_is("0.34.0") and (prompt_len - 1) % alignment < block_size:
        expected_hit = ((prompt_len // alignment) - 1) * alignment
    else:
        expected_hit = (prompt_len // alignment) * alignment
    assert run_d_roundtrip(fixed_spec) == expected_hit


def _make_push_worker_for_swa(local_blocks, remote_blocks, remote_indexer_block_size=1792):
    worker = push_worker.MooncakePushConnectorWorker.__new__(push_worker.MooncakePushConnectorWorker)
    spec = Mock(spec=SlidingWindowSpec)
    spec.sliding_window = 128
    spec.num_retained_tokens = 127
    spec.is_circular = False
    worker.kv_cache_specs = [spec]
    worker._layer_indices = {"window.0": 0}
    worker.layer_name_to_spec_index = {"window.0": 0}
    worker.dcp_size = 1
    worker.dcp_rank = 0
    worker.tp_size = 1
    worker.tp_rank = 0
    worker.pcp_size = 1
    worker.pcp_rank = 0
    worker.transfer_metadata = MooncakeTransferMetadata(
        engine_id="p",
        local_ip="127.0.0.1",
        te_rpc_port=9000,
        block_size=128,
        cp_kv_cache_interleave_size=128,
        num_blocks=100,
        layer_names=["window.0"],
        layer_block_sizes=[128],
        group_indices=[0],
        kv_caches_base_addr=[[1000]],
        block_strides=[[128]],
        block_lens=[[128]],
        block_shapes=[[(1, 128, 1)]],
        block_size_scales=[[1]],
        indexer_replication_sizes=[0],
        dcp_sharded=[False],
    )
    remote = MooncakeTransferMetadataGroups(
        engine_id="d",
        scheduler_host="127.0.0.1",
        scheduler_port=9001,
        pp_size=1,
        pcp_size=1,
        dcp_size=1,
        tp_size=1,
        use_kv_pp=False,
        metadata_by_pp_rank={
            0: MooncakePPTransferMetadata(
                block_size=128,
                cp_kv_cache_interleave_size=128,
                num_blocks=100,
                layer_names=["indexer.0", "window.0"],
                layer_block_sizes=[remote_indexer_block_size, 128],
                group_indices=[0, 1],
                block_strides=[[128], [128]],
                block_lens=[[128], [128]],
                block_shapes=[[(1, 128, 1)], [(1, 128, 1)]],
                block_size_scales=[[1], [1]],
                indexer_replication_sizes=[0, 0],
                dcp_sharded=[False, False],
                metadata_by_pcp_rank={
                    0: MooncakePCPTransferMetadata(
                        {0: MooncakeTPTransferMetadata(1, [0], [[1000], [2000]], "127.0.0.1", 9002)}
                    )
                },
            )
        },
    )
    worker._get_layer_dcp_sizes = lambda *args, **kwargs: (1, 1)

    meta = MooncakeConnectorMetadata()
    meta.add_new_push_send_req(
        "p-req",
        (local_blocks,),
        len(local_blocks) * 128,
        0,
        len(local_blocks) * 128,
        {
            "remote_request_id": "d-req",
            "remote_engine_id": "d",
            "remote_host": "127.0.0.1",
            "remote_port": 9001,
            "remote_block_ids": ([], remote_blocks),
            "remote_num_computed_tokens": 0,
            "remote_num_external_tokens": len(local_blocks) * 128,
            "remote_worker_addresses": [[0, 0, 0, "tcp://127.0.0.1:9003"]],
        },
    )
    req_meta = next(iter(meta.push_send_requests.values()))
    future = Mock()
    future.result.return_value = remote
    dest = RemoteReqInfo(
        transfer_params={
            "consumer_rank": (0, 0, 0),
            "block_ids": ([], remote_blocks),
            "num_computed_tokens": 0,
            "num_external_tokens": len(local_blocks) * 128,
        },
        metadata_future=future,
    )
    state = SendReqInfo(local_request_id="p-req", metadata=req_meta, destinations={(0, 0, 0): dest})
    return worker, state, dest


def test_push_worker_streams_swa_alignment_blocks_per_chunk_and_skips_p_warm_nulls():
    # 20 blocks (2560 tokens): D retains blocks 14..19 (null prefix 0..13).
    local_blocks = list(range(1, 21))
    remote_blocks = [0] * 14 + list(range(101, 107))
    worker, state, dest = _make_push_worker_for_swa(local_blocks, remote_blocks, remote_indexer_block_size=1792)

    # Chunk 1 covers blocks 0..15 (2048 tokens < prompt 2560): pushes blocks 14..15 immediately.
    state.available_layers["window.0"] = (2048, object())
    built = worker._build_layer_transfer_request("p-req", state, dest, "window.0")
    assert built is not None
    req, _ = built
    assert req.local_block_ids == (15, 16)
    assert req.remote_block_ids == (101, 102)
    dest.sent_tokens["window.0"] = req.end_token

    # Chunk 2 covers blocks 16..19 (final chunk): pushes blocks 16..19.
    state.available_layers["window.0"] = (2560, object())
    built2 = worker._build_layer_transfer_request("p-req", state, dest, "window.0")
    assert built2 is not None
    req2, _ = built2
    assert req2.local_block_ids == (17, 18, 19, 20)
    assert req2.remote_block_ids == (103, 104, 105, 106)

    # P-warm + D-cold: earlier alignment blocks (14..17) are null on P, tail window (18..19) resident -> no crash.
    p_warm_local = [0] * 18 + [19, 20]
    worker2, state2, dest2 = _make_push_worker_for_swa(p_warm_local, remote_blocks, remote_indexer_block_size=1792)
    state2.available_layers["window.0"] = (2560, object())
    built3 = worker2._build_layer_transfer_request("p-req", state2, dest2, "window.0")
    assert built3 is not None
    req3, _ = built3
    assert req3.local_block_ids == (19, 20)
    assert req3.remote_block_ids == (105, 106)
