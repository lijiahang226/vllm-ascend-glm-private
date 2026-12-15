# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.gpu.input_batch import InputBuffers

from vllm_ascend.attention.attention_v1 import AscendAttentionState
from vllm_ascend.attention.utils import has_requests_to_run_as_prefill
from vllm_ascend.worker.v2.input_batch import AscendInputBatch, AscendInputBuffers
from vllm_ascend.worker.v2.pcp_manager import AscendPCPManager
from vllm_ascend.worker.v2.spec_decode.mtp.speculator import AscendMTPSpeculator
from vllm_ascend.worker.v2.spec_decode.target_dependent_ar.aclgraph import (
    AutoRegressiveAclGraphManager,
    dispatch_draft_prefill_cg_and_sync_dp,
)


def make_manager():
    manager = object.__new__(AutoRegressiveAclGraphManager)
    manager.pcp_model_only = True
    manager.use_breakable_cg = False
    manager.model_replay_desc = None
    manager.model_graph_outputs = {}
    manager.is_draft_model_prefill = True
    manager.max_num_reqs = 4
    manager.vllm_config = SimpleNamespace(parallel_config=SimpleNamespace(data_parallel_size=1))
    return manager


@pytest.mark.parametrize("local_tokens, upstream_uniform", [(6, 6), (6, None), (12, None)])
def test_dispatch_uses_global_phase_and_local_padded_requests(local_tokens, upstream_uniform):
    manager = make_manager()
    batch = SimpleNamespace(
        num_reqs=16,
        num_tokens=96,
        num_scheduled_tokens=np.full(16, 6),
        decode_graph_eligible=True,
    )
    manager.speculator = SimpleNamespace(input_batch=batch)
    with patch("vllm_ascend.worker.v2.spec_decode.target_dependent_ar.aclgraph.dispatch_cg_and_sync_dp") as dispatch:
        result = dispatch_draft_prefill_cg_and_sync_dp(
            manager, 16, local_tokens, upstream_uniform, dp_size=2, dp_rank=0, max_query_len=6
        )
    dispatch.assert_called_once_with(manager, local_tokens // 6, local_tokens, 6, dp_size=2, dp_rank=0, max_query_len=6)
    assert result is dispatch.return_value
    assert batch.num_reqs == 16


@pytest.mark.parametrize("eligible, need_eager", [(False, False), (True, True)])
def test_dispatch_preserves_prefill_and_profiling_fallback(eligible, need_eager):
    manager = make_manager()
    manager.speculator = SimpleNamespace(
        input_batch=SimpleNamespace(
            num_reqs=16,
            num_tokens=96,
            num_scheduled_tokens=np.full(16, 6),
            decode_graph_eligible=eligible,
        )
    )
    with patch("vllm_ascend.worker.v2.spec_decode.target_dependent_ar.aclgraph.dispatch_cg_and_sync_dp") as dispatch:
        dispatch_draft_prefill_cg_and_sync_dp(manager, 16, 12, None, need_eager=need_eager)
    dispatch.assert_called_once_with(manager, 16, 12, None, need_eager=need_eager)


@pytest.mark.parametrize("separate_feedback", [False, True])
def test_replay_runs_upstream_restore_and_sampling_with_current_indices(separate_feedback):
    manager = make_manager()
    spec = object.__new__(AscendMTPSpeculator)
    manager.speculator = spec
    spec.prefill_cudagraph_manager = manager
    spec.input_batch = SimpleNamespace(num_reqs=2)
    spec.input_buffers = InputBuffers(4, 8, torch.device("cpu"))
    spec.model_state = SimpleNamespace(attn_metadata={})
    spec.draft_attn_layer_names = set()
    spec.idx_mapping = torch.tensor([2, 1, 0, 0])
    spec.last_token_indices = torch.tensor([1, 3, 0, 0])
    spec.hidden_states = torch.zeros(8, 1)
    spec.draft_tokens = torch.zeros(4, 5, dtype=torch.int64)
    spec.sample_src_positions = torch.zeros(4, dtype=torch.int64)
    spec.temperature = spec.seeds = spec.current_draft_step = spec.draft_logits = None
    spec.sample_draft = MagicMock(side_effect=lambda states, *args: states[:, 0].long())
    local = torch.arange(8, dtype=torch.float32).view(8, 1)
    feedback = local + 100 if separate_feedback else local
    pcp = spec.pcp_manager = object.__new__(AscendPCPManager)
    pcp._draft_input_ids_stash = torch.empty(8, dtype=torch.int32)
    pcp._draft_positions_stash = torch.empty(8, dtype=torch.int64)
    pcp._draft_is_padding_stash = torch.empty(8, dtype=torch.bool)

    def replay(_):
        assert spec.input_buffers.input_ids[:8].tolist() == list(range(8))
        assert spec.input_buffers.positions[:8].tolist() == list(range(100, 108))
        assert pcp._staged_draft_inputs is not None
        return local, feedback

    manager.run_model_fullgraph = MagicMock(side_effect=replay)
    desc = SimpleNamespace(num_tokens=8, num_reqs=4, cg_mode=CUDAGraphMode.FULL)
    for order, positions in [([3, 2, 1, 0], [10, 11, 20, 21]), ([0, 1, 2, 3], [30, 31, 40, 41])]:
        spec.input_buffers.positions[:4] = torch.tensor(positions)
        spec.input_buffers.input_ids.fill_(77)
        spec.input_buffers.is_padding.fill_(True)
        pcp.draft_prefill_batch = SimpleNamespace(
            num_tokens_after_padding=8,
            input_ids=torch.arange(8),
            positions=torch.arange(100, 108),
            is_padding=torch.zeros(64, dtype=torch.bool),
        )
        pcp.restore_hidden_states = MagicMock(side_effect=lambda values, order=order: values[order])
        with patch.object(spec, "_lmhead_pad_size_context", return_value=nullcontext()):
            manager.run_fullgraph(desc)
        indices = torch.tensor(order)[[1, 3]]
        assert torch.equal(spec.draft_tokens[:2, 0], indices)
        assert torch.equal(spec.hidden_states[:2, 0], indices.float() + (100 if separate_feedback else 0))
        assert spec.sample_src_positions[:2].tolist() == [positions[1] + 1, positions[3] + 1]
        assert pcp.restore_hidden_states.call_count == (2 if separate_feedback else 1)
        assert pcp._staged_draft_inputs is None
        assert pcp.draft_prefill_batch is None
        assert spec.input_buffers.input_ids.tolist() == [77] * 8
        assert spec.input_buffers.is_padding.all()
        assert spec.input_buffers.positions[2:4].tolist() == positions[2:4]
        assert manager.model_replay_desc is None
    assert manager.run_model_fullgraph.call_count == 2


def test_replay_cleans_up_after_error():
    manager = make_manager()
    source = InputBuffers(4, 8, torch.device("cpu"))
    source.input_ids.copy_(torch.arange(8))
    source.positions.copy_(torch.arange(8) + 17)
    source.is_padding.fill_(True)
    pcp = SimpleNamespace(draft_prefill_batch=None)
    manager.speculator = SimpleNamespace(
        pcp_manager=pcp,
        input_buffers=source,
        input_batch=SimpleNamespace(num_reqs=1),
        model_state=SimpleNamespace(attn_metadata={}),
        _prefill=MagicMock(side_effect=RuntimeError("forward failed")),
    )
    with pytest.raises(RuntimeError, match="forward failed"):
        manager.run_fullgraph(SimpleNamespace(num_tokens=8))
    assert manager.model_replay_desc is None


@pytest.mark.parametrize("warmup", [False, True])
def test_capture_returns_model_outputs_and_preserves_pcp_runtime_state(warmup):
    manager = make_manager()
    previous = object()
    pcp = object.__new__(AscendPCPManager)
    pcp.draft_prefill_batch = previous
    pcp._moe_is_padding = torch.empty(64, dtype=torch.bool)
    pcp.pcp_world_size = 8
    buffers = InputBuffers(4, 8, torch.device("cpu"))
    outputs = (torch.ones(8, 1), torch.zeros(8, 1))

    def run_model(*args):
        inputs, mask = pcp.get_draft_input_buffers(buffers, 8)
        assert inputs is buffers
        assert mask.shape == (64,)
        assert pcp._staged_draft_inputs is None
        return outputs

    manager.speculator = SimpleNamespace(_run_model=MagicMock(side_effect=run_model), input_buffers=buffers)
    desc = BatchExecutionDescriptor(num_tokens=8, num_reqs=2, cg_mode=CUDAGraphMode.FULL, max_query_len=4)
    prefix = "vllm_ascend.worker.v2.spec_decode.target_dependent_ar.aclgraph."

    def capture(_, create_forward_fn, **kwargs):
        fn = create_forward_fn(desc, warmup)
        assert fn(CUDAGraphMode.FULL) is outputs
        assert pcp.draft_prefill_batch is previous
        assert pcp.draft_model_graph_inputs is None

    full_prefill = MagicMock()
    with (
        patch(prefix + "communicator_switch", return_value=nullcontext()),
        patch(prefix + "model_capture_wrapper", return_value=nullcontext()),
        patch(prefix + "prepare_inputs_to_capture", return_value=({}, {})),
        patch(prefix + "CudaGraphManager.capture", side_effect=capture),
    ):
        manager.capture(full_prefill, None, None, None, None, None, pcp_manager=pcp)
    full_prefill.assert_not_called()
    manager.speculator._run_model.assert_called_once()
    if not warmup:
        assert manager.model_graph_outputs[desc] is outputs
    else:
        assert not manager.model_graph_outputs


@pytest.mark.parametrize("piecewise_num_reqs", [None, 2])
def test_capture_marks_only_the_long_draft_batch_as_pcp_prefill(piecewise_num_reqs):
    device = torch.device("cpu")
    manager = make_manager()
    manager.use_breakable_cg = True
    pcp_size = 8
    local_tokens = 2048
    max_tokens = local_tokens * pcp_size
    pcp = AscendPCPManager(pcp_size, 0, device, max_num_reqs=4, max_num_tokens=max_tokens)
    pcp.vllm_config = SimpleNamespace(parallel_config=SimpleNamespace(pcp_shard_decode_requests=True))
    pcp.global_input_buffers = AscendInputBuffers(4, max_tokens, device)
    pcp._local_block_tables = ()
    pcp._block_tables = SimpleNamespace(get_dummy_block_tables=lambda num_reqs: ())
    pcp._gathered_kv_slot_mappings = torch.empty((0, max_tokens), dtype=torch.int64)
    pcp._global_batch_slot_mappings = torch.empty_like(pcp._gathered_kv_slot_mappings)
    target_buffers = AscendInputBuffers(4, max_tokens, device)
    draft_buffers = AscendInputBuffers(4, max_tokens, device)
    manager.speculator = SimpleNamespace(input_buffers=draft_buffers)
    piecewise = BatchExecutionDescriptor(
        cg_mode=CUDAGraphMode.PIECEWISE, num_tokens=local_tokens, num_reqs=piecewise_num_reqs
    )
    full = BatchExecutionDescriptor(cg_mode=CUDAGraphMode.FULL, num_tokens=2, num_reqs=1, uniform_token_count=2)

    prepared_batches = []

    def prepare_attn(batch, _, block_tables, slot_mappings, *args, for_capture):
        pcp_context = pcp.build_attention_context(batch, block_tables, slot_mappings)
        prepared_batches.append((for_capture, batch, pcp_context.global_batch))
        return {}

    def capture(_, create_forward_fn, **kwargs):
        create_forward_fn(piecewise, warmup=True)
        create_forward_fn(piecewise, warmup=False)
        create_forward_fn(full, warmup=True)

    prefix = "vllm_ascend.worker.v2.spec_decode.target_dependent_ar.aclgraph."
    with (
        patch(prefix + "communicator_switch", return_value=nullcontext()),
        patch(prefix + "model_capture_wrapper", return_value=nullcontext()),
        patch(prefix + "CudaGraphManager.capture", side_effect=capture),
        patch("vllm.v1.worker.gpu.cudagraph_utils.InputBatch", AscendInputBatch),
        patch("vllm_ascend.worker.v2.input_batch.update_cos_sin"),
        patch("vllm_ascend.worker.v2.pcp_manager.update_cos_sin"),
    ):
        manager.capture(
            MagicMock(),
            SimpleNamespace(prepare_attn=prepare_attn),
            target_buffers,
            SimpleNamespace(cp_size=1),
            [],
            SimpleNamespace(kv_cache_groups=[]),
            pcp_manager=pcp,
        )

    for for_capture, batch, global_batch in prepared_batches[:2]:
        assert not for_capture
        assert batch.num_tokens == local_tokens
        assert batch.num_reqs == (piecewise_num_reqs or manager.max_num_reqs)
        assert batch.attn_state == AscendAttentionState.PrefillNoCache
        assert global_batch is batch
        assert has_requests_to_run_as_prefill(global_batch)
        assert not batch.decode_graph_eligible

    for_capture, batch, global_batch = prepared_batches[2]
    assert for_capture
    assert batch.attn_state == AscendAttentionState.DecodeOnly
    assert global_batch.num_reqs > batch.num_reqs
    assert not has_requests_to_run_as_prefill(global_batch)
    assert batch.decode_graph_eligible


@pytest.mark.parametrize("updatable", [False, True])
def test_model_replay_returns_captured_outputs_when_upstream_replay_returns_none(updatable):
    manager = make_manager()
    manager.update_stream = object()
    manager.speculator = SimpleNamespace(
        attn_backend=object(),
        draft_vllm_config=object(),
        build_draft_attn_metadatas=MagicMock(return_value=[{}]),
    )
    desc = BatchExecutionDescriptor(num_tokens=6, num_reqs=1, cg_mode=CUDAGraphMode.FULL)
    outputs = (torch.ones(6, 1), torch.zeros(6, 1))
    manager.model_graph_outputs[desc] = outputs
    with (
        patch(
            "vllm_ascend.worker.v2.spec_decode.target_dependent_ar.aclgraph.use_updatable_graph",
            return_value=updatable,
        ),
        patch.object(manager, "_updatable_graph_replay", return_value=None),
        patch.object(manager, "_graph_replay", return_value=None),
    ):
        assert manager.run_model_fullgraph(desc) is outputs
