# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import MagicMock, call, patch

import pytest
import torch
from vllm.config import VllmConfig
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import get_request_block_hasher
from vllm.v1.core.sched.request_queue import SchedulingPolicy
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.engine import EngineCoreOutput, EngineCoreOutputs
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.request import Request, RequestStatus
from vllm.v1.structured_output import StructuredOutputManager

from tests.ut.core.test_dyntra_lb_scheduler import create_dyntra_lb_scheduler, make_dyntra_test_config
from tests.ut.core.test_score_encoder_cache_scheduler import _request as make_mm_request
from tests.ut.kv_offload.utils import create_model_runner_output, create_request, create_vllm_config
from vllm_ascend.ascend_config import FinegrainedTPConfig
from vllm_ascend.core.dyntra_lb_scheduler import DyntraLBPolicyMixin
from vllm_ascend.core.kv_cache_compat import FullAttentionSpec, KVCacheGroupSpec, SlidingWindowSpec
from vllm_ascend.core.recompute_scheduler import (
    AsyncDyntraLBRecomputeScheduler,
    AsyncRecomputeScheduler,
    DyntraLBRecomputeScheduler,
    RecomputeReqInfo,
    RecomputeScheduler,
    RecomputeSchedulerConfig,
    _normalize_encoder_schedule_result,
)
from vllm_ascend.ec_manager.score_ec_manager import ScoreEncoderCacheManager
from vllm_ascend.utils import vllm_version_is


@pytest.fixture(autouse=True)
def _finegrained_tp_config(monkeypatch):
    # _preempt_or_recompute reads the live AscendConfig singleton; default it to off.
    finegrained_tp_config = FinegrainedTPConfig()
    monkeypatch.setattr(
        "vllm_ascend.core.recompute_scheduler.get_ascend_config",
        lambda: SimpleNamespace(finegrained_tp_config=finegrained_tp_config),
    )
    return finegrained_tp_config


def _make_preempt_scheduler(*, connector=None):
    scheduler = RecomputeScheduler.__new__(RecomputeScheduler)
    scheduler.connector = connector
    scheduler.vllm_config = SimpleNamespace(model_config=SimpleNamespace(hf_text_config=None))
    scheduler.kv_cache_manager = MagicMock()
    scheduler.kv_cache_manager.get_block_ids.return_value = ([3, 4],)
    scheduler._recomputed_reqs = []
    return scheduler


def test_recompute_scheduler_keeps_local_schedule_for_ascend_spec_padding():
    assert RecomputeScheduler.schedule is not Scheduler.schedule
    assert RecomputeScheduler.update_from_output is not Scheduler.update_from_output


def test_recompute_scheduler_config_picks_sync_and_async_class():
    vllm_config = make_dyntra_test_config()

    vllm_config.scheduler_config.async_scheduling = False
    sync_config = RecomputeSchedulerConfig.initialize_from_config(vllm_config)
    assert sync_config.scheduler_cls == ("vllm_ascend.core.recompute_scheduler.RecomputeScheduler")

    vllm_config.scheduler_config.async_scheduling = True
    async_config = RecomputeSchedulerConfig.initialize_from_config(vllm_config)
    assert async_config.scheduler_cls == ("vllm_ascend.core.recompute_scheduler.AsyncRecomputeScheduler")


def test_preempt_offloads_before_upstream_releases_blocks():
    connector = MagicMock()
    connector.update_state_before_preempt.return_value = True
    scheduler = _make_preempt_scheduler(connector=connector)
    request = SimpleNamespace(
        request_id="req-1",
        client_index=0,
        num_computed_tokens=17,
    )

    def assert_offload_completed_before_release(*args, **kwargs):
        connector.update_state_before_preempt.assert_called_once_with(
            request,
            ([3, 4],),
            17,
        )

    with patch.object(
        Scheduler,
        "_preempt_request",
        side_effect=assert_offload_completed_before_release,
    ) as upstream_preempt:
        locally_preempted = scheduler._preempt_or_recompute(
            request,
            1.5,
            drop_stale_output=True,
        )

    assert locally_preempted
    scheduler.kv_cache_manager.get_block_ids.assert_called_once_with("req-1")
    upstream_preempt.assert_called_once_with(
        request,
        1.5,
        drop_stale_output=True,
    )


@pytest.mark.parametrize("connector", [None, MagicMock(spec=[])])
def test_preempt_without_offload_hook_sends_request_back_to_p(connector):
    scheduler = _make_preempt_scheduler(connector=connector)
    request = SimpleNamespace(
        request_id="req-1",
        client_index=2,
        num_computed_tokens=17,
    )
    scheduler.finish_requests = MagicMock(return_value=[request])

    with (
        patch.object(Scheduler, "_preempt_request") as upstream_preempt,
        patch("vllm_ascend.core.recompute_scheduler.logger.warning") as warning,
    ):
        locally_preempted = scheduler._preempt_or_recompute(
            request,
            1.5,
        )

    assert not locally_preempted
    scheduler.kv_cache_manager.get_block_ids.assert_not_called()
    warning.assert_called_once()
    upstream_preempt.assert_not_called()
    scheduler.finish_requests.assert_called_once_with(
        "req-1",
        RequestStatus.FINISHED_ABORTED,
    )
    assert scheduler._recomputed_reqs == [RecomputeReqInfo("req-1", 2)]


def test_preempt_offload_failure_sends_request_back_to_p():
    connector = MagicMock()
    connector.update_state_before_preempt.return_value = False
    scheduler = _make_preempt_scheduler(connector=connector)
    request = SimpleNamespace(
        request_id="req-1",
        client_index=0,
        num_computed_tokens=17,
    )
    scheduler.finish_requests = MagicMock(return_value=[request])

    with (
        patch.object(Scheduler, "_preempt_request") as upstream_preempt,
        patch("vllm_ascend.core.recompute_scheduler.logger.warning") as warning,
    ):
        locally_preempted = scheduler._preempt_or_recompute(
            request,
            1.5,
        )

    assert not locally_preempted
    warning.assert_called_once()
    upstream_preempt.assert_not_called()
    scheduler.finish_requests.assert_called_once()


@pytest.mark.parametrize(
    "size_field",
    [
        "oproj_tensor_parallel_size",
        "mlp_tensor_parallel_size",
        "shared_expert_tensor_parallel_size",
        "qkv_iproj_tensor_parallel_size",
        "gproj_tensor_parallel_size",
    ],
)
@pytest.mark.parametrize("raises", [False, True])
def test_preempt_offload_failure_aborts_with_graph_required(_finegrained_tp_config, size_field, raises):
    setattr(_finegrained_tp_config, size_field, 2)
    connector = MagicMock()
    # The hook returns False when capacity is insufficient.
    connector.update_state_before_preempt.return_value = False
    if raises:
        connector.update_state_before_preempt.side_effect = RuntimeError("offload failed")
    scheduler = _make_preempt_scheduler(connector=connector)
    scheduler.vllm_config.model_config.hf_text_config = SimpleNamespace(
        model_type="kimi_k31", linear_attn_config={"num_heads": 4}
    )
    request = SimpleNamespace(
        request_id="req-1",
        client_index=0,
        num_computed_tokens=17,
    )
    scheduler.finish_requests = MagicMock(return_value=[request])

    with (
        patch.object(Scheduler, "_preempt_request") as upstream_preempt,
        patch("vllm_ascend.core.recompute_scheduler.logger.error") as error,
    ):
        locally_preempted = scheduler._preempt_or_recompute(
            request,
            1.5,
        )

    assert not locally_preempted
    error.assert_called_once()
    upstream_preempt.assert_not_called()
    scheduler.finish_requests.assert_called_once_with(
        "req-1",
        RequestStatus.FINISHED_ABORTED,
    )
    # Not recorded for recomputation: the request must not be sent back to P.
    assert scheduler._recomputed_reqs == []


def test_reset_preemption_skips_offload():
    connector = MagicMock()
    scheduler = _make_preempt_scheduler(connector=connector)
    request = SimpleNamespace(request_id="req-1", num_computed_tokens=17)

    with patch.object(Scheduler, "_preempt_request") as upstream_preempt:
        scheduler._preempt_request(request, 1.5, drop_stale_output=True)

    connector.update_state_before_preempt.assert_not_called()
    scheduler.kv_cache_manager.get_block_ids.assert_not_called()
    upstream_preempt.assert_called_once_with(
        request,
        1.5,
        drop_stale_output=True,
    )


def test_preempt_without_computed_kv_still_uses_recompute_fallback():
    connector = MagicMock()
    connector.update_state_before_preempt.return_value = False
    scheduler = _make_preempt_scheduler(connector=connector)
    request = SimpleNamespace(
        request_id="req-1",
        client_index=0,
        num_computed_tokens=0,
    )

    scheduler.finish_requests = MagicMock(return_value=[request])

    with patch.object(Scheduler, "_preempt_request") as upstream_preempt:
        locally_preempted = scheduler._preempt_or_recompute(
            request,
            1.5,
        )

    assert not locally_preempted
    connector.update_state_before_preempt.assert_called_once_with(
        request,
        ([3, 4],),
        0,
    )
    upstream_preempt.assert_not_called()
    scheduler.finish_requests.assert_called_once()


def test_preempt_offload_exception_uses_recompute_fallback():
    connector = MagicMock()
    connector.update_state_before_preempt.side_effect = RuntimeError("offload failed")
    scheduler = _make_preempt_scheduler(connector=connector)
    request = SimpleNamespace(
        request_id="req-1",
        client_index=0,
        num_computed_tokens=17,
    )
    scheduler.finish_requests = MagicMock(return_value=[request])

    with (
        patch.object(Scheduler, "_preempt_request") as upstream_preempt,
        patch("vllm_ascend.core.recompute_scheduler.logger.warning") as warning,
    ):
        locally_preempted = scheduler._preempt_or_recompute(request, 1.5)

    assert not locally_preempted
    warning.assert_called_once()
    upstream_preempt.assert_not_called()
    scheduler.finish_requests.assert_called_once()


def test_recomputed_output_precedes_regular_output():
    scheduler = RecomputeScheduler.__new__(RecomputeScheduler)
    scheduler_output = SimpleNamespace(recomputed_reqs=[RecomputeReqInfo("recomputed-request", 0)])
    regular_output = EngineCoreOutput(
        request_id="regular-request",
        new_token_ids=[1],
    )
    upstream_outputs = {0: EngineCoreOutputs(outputs=[regular_output])}

    with patch.object(
        Scheduler,
        "update_from_output",
        return_value=upstream_outputs,
    ):
        outputs = scheduler.update_from_output(
            scheduler_output,
            MagicMock(),
        )

    assert [output.request_id for output in outputs[0].outputs] == [
        "recomputed-request",
        "regular-request",
    ]
    assert outputs[0].outputs[0].stop_reason == "recomputed"


def test_recompute_scheduler_variants_keep_offload_preemption():
    assert issubclass(AsyncRecomputeScheduler, RecomputeScheduler)
    assert issubclass(DyntraLBRecomputeScheduler, RecomputeScheduler)
    assert issubclass(DyntraLBRecomputeScheduler, DyntraLBPolicyMixin)
    assert issubclass(AsyncDyntraLBRecomputeScheduler, AsyncRecomputeScheduler)
    assert issubclass(AsyncDyntraLBRecomputeScheduler, DyntraLBPolicyMixin)


def _make_schedule_test_scheduler():
    config = make_dyntra_test_config()
    config.kv_transfer_config = None
    return create_dyntra_lb_scheduler(config, scheduler_cls=RecomputeScheduler)


@pytest.mark.parametrize("policy", [SchedulingPolicy.FCFS, SchedulingPolicy.PRIORITY])
@pytest.mark.parametrize("pending_connector_free", [False, True])
def test_schedule_does_not_preempt_when_blocks_cannot_be_reused(policy, pending_connector_free):
    scheduler = _make_schedule_test_scheduler()
    requests = [create_request(request_id=i) for i in (1, 2)]
    for request in requests:
        scheduler.add_request(request)
    output = scheduler.schedule()
    scheduler.update_from_output(output, create_model_runner_output(requests))
    scheduler.policy = policy
    scheduler.defer_block_free = True
    scheduler.processed_step_seq = 0
    for request in requests:
        # Test the connector guard and the in-flight-step guard independently.
        request.last_sched_seq = 0 if pending_connector_free else 1
    connector = MagicMock()
    connector.has_pending_block_frees.return_value = pending_connector_free
    scheduler.connector = connector
    original_running = list(scheduler.running)
    original_blocks = [scheduler.kv_cache_manager.get_block_ids(r.request_id) for r in requests]

    with (
        patch.object(scheduler.kv_cache_manager, "allocate_slots", return_value=None),
        patch.object(scheduler, "_preempt_or_recompute") as preempt,
    ):
        output = scheduler.schedule()

    preempt.assert_not_called()
    connector.update_state_before_preempt.assert_not_called()
    assert scheduler.running == original_running
    assert [scheduler.kv_cache_manager.get_block_ids(r.request_id) for r in requests] == original_blocks
    assert all(r.status == RequestStatus.RUNNING for r in requests)
    assert not output.num_scheduled_tokens
    assert not output.recomputed_reqs


@pytest.mark.parametrize("resume_with_retained_kv", [False, True])
def test_schedule_waits_for_encoder_cache_on_running_and_resumed_requests(resume_with_retained_kv):
    scheduler = _make_schedule_test_scheduler()
    request = create_request(request_id=1)
    scheduler.add_request(request)
    output = scheduler.schedule()
    scheduler.update_from_output(output, create_model_runner_output([request]))
    if resume_with_retained_kv:
        scheduler.running.remove(request)
        request.status = RequestStatus.PREEMPTED
        scheduler.waiting.add_request(request)
    else:
        # Async running requests must exclude output placeholders from the offset.
        request.num_output_placeholders = 1
    request.mm_features = [MagicMock()]
    connector = MagicMock()
    connector.ensure_cache_available.return_value = False
    scheduler.ec_connector = connector
    original_computed = request.num_computed_tokens

    with patch.object(scheduler.kv_cache_manager, "allocate_slots") as allocate:
        output = scheduler.schedule()

    allocate.assert_not_called()
    expected_offset = original_computed - request.num_output_placeholders
    connector.ensure_cache_available.assert_called_once_with(request, expected_offset)
    assert request.num_computed_tokens == original_computed
    assert request.request_id not in output.num_scheduled_tokens
    if resume_with_retained_kv:
        assert request in scheduler.kv_holding_waiting
        assert request.status == RequestStatus.PREEMPTED
    else:
        assert request in scheduler.running
        assert request.status == RequestStatus.RUNNING


def test_first_request_preserves_ascend_speculative_padding_without_cached_tokens():
    scheduler = _make_schedule_test_scheduler()
    scheduler.num_spec_tokens = 2
    scheduler.num_lookahead_tokens = 2
    scheduler.dynamic_sd_lookup = None
    request = create_request(request_id=1, num_tokens=1)
    scheduler.add_request(request)

    output = scheduler.schedule()

    assert output.num_scheduled_tokens[request.request_id] == 3
    assert output.scheduled_spec_decode_tokens[request.request_id] == [-1, -1]


@pytest.mark.parametrize("draft", [0, 3, 5])
def test_glm54_local_aligned_prompt_private_tail(draft):
    scheduler = _make_schedule_test_scheduler()
    size = scheduler.block_size
    length = 2 * size
    src = create_request(request_id=1, num_tokens=length, block_size=size)
    scheduler.add_request(src)
    first = scheduler.schedule()
    original = scheduler.kv_cache_manager.get_block_ids(src.request_id)[0]
    scheduler.update_from_output(first, create_model_runner_output([src]))
    assert first.num_scheduled_tokens[src.request_id] == length

    # Keep decoding the original while two identical prompts refill the batch.
    scheduler.vllm_config.kv_transfer_config = SimpleNamespace(kv_role="kv_consumer")
    scheduler.num_spec_tokens = scheduler.num_lookahead_tokens = draft
    scheduler.dynamic_sd_lookup = None
    arrivals = []
    for name in ("next-a", "next-b"):
        req = create_request(request_id=1, num_tokens=length, block_size=size)
        req.request_id = name
        scheduler.add_request(req)
        arrivals.append(req)
    with patch("vllm_ascend.core.recompute_scheduler.is_glm54_model", return_value=True):
        out = scheduler.schedule()
    assert src.request_id in out.num_scheduled_tokens
    assert {r.num_computed_tokens for r in out.scheduled_new_reqs} == {length - 1}
    copies = out.kv_cache_block_copies
    assert len(copies) == 2
    assert {pair.src_block_id for pair in copies} == {original[-1]}
    targets = set()
    for req in arrivals:
        ids = scheduler.kv_cache_manager.get_block_ids(req.request_id)[0]
        assert ids[0] == original[0]
        targets.add(ids[1])
        assert out.num_scheduled_tokens[req.request_id] == 1 + draft
        assert out.scheduled_spec_decode_tokens.get(req.request_id, []) == [-1] * draft
    assert len(targets) == 2
    assert targets.isdisjoint(original)
    assert targets == {pair.dst_block_id for pair in copies}


@pytest.mark.parametrize("case", ["changed", "remote", "bounded", "miss", "unaligned", "producer", "other_model"])
def test_glm54_local_tail_requires_full_local_hit(case):
    scheduler = _make_schedule_test_scheduler()
    size = scheduler.block_size
    length = 2 * size
    src = create_request(request_id=1, num_tokens=length, block_size=size)
    scheduler.add_request(src)
    scheduler.schedule()
    role = "kv_producer" if case == "producer" else "kv_consumer"
    scheduler.vllm_config.kv_transfer_config = SimpleNamespace(kv_role=role)
    req = create_request(request_id=1, num_tokens=length + (case == "unaligned"), block_size=size)
    req.request_id = "arrival"
    if case == "changed":
        req.block_hashes[-1] = create_request(request_id=2, num_tokens=length, block_size=size).block_hashes[-1]
    if case == "remote":
        req.kv_transfer_params = {"do_remote_prefill": True}
    if case == "bounded":
        req.prefix_cache_hit_limit = size
    blocks, hit, _, _ = scheduler._get_local_prefix_cache_hit(req)
    if case == "miss":
        blocks, hit = scheduler.kv_cache_manager.empty_kv_cache_blocks, 0
    with patch("vllm_ascend.core.recompute_scheduler.is_glm54_model", return_value=case != "other_model"):
        result, length_hit = scheduler._reuse_local_prompt_tail(req, blocks, hit)
    assert result is blocks and length_hit == hit


def _make_tail_scheduler(draft=3, *, asynchronous=False, long_context=False):
    def configure(**kwargs):
        spec = kwargs["speculative_config"]
        if spec is not None:
            spec.draft_model_config.hf_config.num_nextn_predict_layers = 1
        kwargs["kv_transfer_config"] = None
        kwargs["scheduler_config"].async_scheduling = asynchronous
        if long_context:
            kwargs["model_config"].max_model_len = 135000
            kwargs["scheduler_config"].max_model_len = 135000
            kwargs["scheduler_config"].max_num_batched_tokens = 360
        return VllmConfig(**kwargs)

    with patch("tests.ut.kv_offload.utils.VllmConfig", new=configure):
        config = create_vllm_config(speculative_method="mtp" if draft else None, num_speculative_tokens=draft)
    config.cache_config.num_gpu_blocks = 4096 if long_context else 512
    args = dict(block_size=128, num_kv_heads=1, head_size=1, dtype=torch.float16)
    groups = [
        KVCacheGroupSpec(["mla"], FullAttentionSpec(**args)),
        KVCacheGroupSpec(["window"], SlidingWindowSpec(**args, sliding_window=128)),
    ]
    cls = AsyncRecomputeScheduler if asynchronous else RecomputeScheduler
    scheduler = cls(
        vllm_config=config,
        kv_cache_config=KVCacheConfig(
            num_blocks=config.cache_config.num_gpu_blocks, kv_cache_tensors=[], kv_cache_groups=groups
        ),
        block_size=128,
        **{"log_stats" if vllm_version_is("0.34.0") else "collect_stats": True},
        structured_output_manager=StructuredOutputManager(config),
    )
    config.kv_transfer_config = SimpleNamespace(kv_role="kv_consumer")
    assert scheduler.num_hash_lookahead_tokens == int(bool(draft))
    return scheduler


def _tail_request(scheduler, name, length, *, last=None, salt=None):
    tokens = list(range(length))
    if last is not None:
        tokens[-1] = last
    params = create_request(1).sampling_params
    return Request(
        request_id=name,
        prompt_token_ids=tokens,
        sampling_params=params,
        pooling_params=None,
        cache_salt=salt,
        block_hasher=get_request_block_hasher(
            scheduler.hash_block_size, sha256, num_hash_lookahead_tokens=scheduler.num_hash_lookahead_tokens
        ),
    )


@pytest.mark.parametrize("draft", [3, 5])
@pytest.mark.parametrize("length", [64, 128, 256, 257, 383, 512])
@pytest.mark.parametrize("asynchronous", [False, True])
def test_glm54_tail_real_mtp_hashes(monkeypatch, draft, length, asynchronous):
    monkeypatch.setattr("vllm_ascend.core.recompute_scheduler.is_glm54_model", lambda _: True)
    scheduler = _make_tail_scheduler(draft, asynchronous=asynchronous)
    warm = _tail_request(scheduler, "warm", length)
    assert len(warm.block_hashes) == (length - 1) // 128
    scheduler.add_request(warm)
    step = scheduler.schedule()
    scheduler.update_from_output(step, create_model_runner_output([warm], use_eos=True))
    for i in range(2):
        arrivals = [_tail_request(scheduler, f"refill-{i}-{j}", length) for j in range(8)]
        for req in arrivals:
            scheduler.add_request(req)
        step = scheduler.schedule()
        assert len(step.scheduled_new_reqs) == len(arrivals)
        assert {r.num_computed_tokens for r in step.scheduled_new_reqs} == {length - 1}
        assert set(step.num_scheduled_tokens.values()) == {1 + draft}
        copies = step.kv_cache_block_copies or ()
        expected = 0 if (length - 1) % 128 == 0 else 2 * len(arrivals)
        assert len(copies) == len({p.dst_block_id for p in copies}) == expected
        assert {p.src_block_id for p in copies}.isdisjoint(p.dst_block_id for p in copies)
        scheduler.update_from_output(step, create_model_runner_output(arrivals, use_eos=True))
    assert all(b.ref_cnt == 0 for b in scheduler.kv_cache_manager.block_pool.blocks if not b.is_null)


@pytest.mark.parametrize("case", ["changed", "salt", "evicted", "reset", "remote", "bounded", "disabled"])
def test_glm54_mtp_tail_requires_same_resident_prompt(monkeypatch, case):
    monkeypatch.setattr("vllm_ascend.core.recompute_scheduler.is_glm54_model", lambda _: True)
    scheduler = _make_tail_scheduler()
    cache = scheduler.kv_cache_manager
    warm = _tail_request(scheduler, "warm", 128)
    scheduler.add_request(warm)
    step = scheduler.schedule()
    window = cache.get_block_ids(warm.request_id)[1][0]  # Exclude the speculative runway.
    scheduler.update_from_output(step, create_model_runner_output([warm], use_eos=True))
    req = _tail_request(
        scheduler, "probe", 128, last=5 if case == "changed" else None, salt="x" if case == "salt" else None
    )
    if case == "evicted":
        cache.block_pool.evict_blocks({window})
    elif case == "reset":
        assert cache.block_pool.reset_prefix_cache()
    elif case == "remote":
        req.kv_transfer_params = {"do_remote_prefill": True}
    elif case == "bounded":
        req.prefix_cache_hit_limit = 64
    elif case == "disabled":
        req.prefix_cache_hit_limit = 0
    blocks, hit, _, _ = scheduler._get_local_prefix_cache_hit(req)
    assert scheduler._reuse_local_prompt_tail(req, blocks, hit) == (blocks, 0)


@pytest.mark.parametrize("draft", [0, 3, 5])
def test_glm54_partial_page_promotion_while_decoding(monkeypatch, draft):
    monkeypatch.setattr("vllm_ascend.core.recompute_scheduler.is_glm54_model", lambda _: True)
    scheduler = _make_tail_scheduler(draft)
    src = _tail_request(scheduler, "source", 254)
    scheduler.add_request(src)
    for _ in range(4):
        step = scheduler.schedule()
        scheduler.update_from_output(step, create_model_runner_output([src]))
    arrival = _tail_request(scheduler, "arrival", 254)
    scheduler.add_request(arrival)
    out = scheduler.schedule()
    assert src.request_id in out.num_scheduled_tokens
    assert out.scheduled_new_reqs[0].num_computed_tokens == 253
    assert len(out.kv_cache_block_copies) == 2


@pytest.mark.parametrize("draft,asynchronous,length", [(3, False, 256), (3, True, 512), (5, True, 256)])
def test_glm54_tail_preserves_sliding_window_hit_under_eviction(monkeypatch, draft, asynchronous, length):
    monkeypatch.setattr("vllm_ascend.core.recompute_scheduler.is_glm54_model", lambda _: True)
    scheduler = _make_tail_scheduler(draft, asynchronous=asynchronous)
    pool = scheduler.kv_cache_manager.block_pool
    # Keep the hot prefix much smaller than the available space, but cycle
    # through enough private CoW pages to evict any stale lookup dependency.
    available = 48
    reserved = pool.get_new_blocks(pool.get_num_free_blocks() - available)
    try:
        for i in range(available + 1):
            req = _tail_request(scheduler, f"repeat-{i}", length)
            scheduler.add_request(req)
            step = scheduler.schedule()
            assert len(step.scheduled_new_reqs) == 1
            assert step.scheduled_new_reqs[0].num_computed_tokens == (length - 1 if i else 0)
            scheduler.update_from_output(step, create_model_runner_output([req], use_eos=True))
            assert pool.get_num_free_blocks() == available
    finally:
        pool.free_blocks(reserved)
    assert all(b.ref_cnt == 0 for b in pool.blocks if not b.is_null)


@pytest.mark.parametrize("draft,length", [(3, 16384), (5, 131072), (3, 131072)])
def test_glm54_tail_chunked_warmup(monkeypatch, draft, length):
    monkeypatch.setattr("vllm_ascend.core.recompute_scheduler.is_glm54_model", lambda _: True)
    scheduler = _make_tail_scheduler(draft, asynchronous=True, long_context=True)
    warm = _tail_request(scheduler, "warm", length)
    scheduler.add_request(warm)
    for _ in range(length // 128 + 1):
        step = scheduler.schedule()
        assert 0 < step.num_scheduled_tokens[warm.request_id] <= 360
        output = create_model_runner_output([warm], use_eos=True)
        if warm.num_computed_tokens < length:
            output.sampled_token_ids = [[]]
        scheduler.update_from_output(step, output)
        if warm.is_finished():
            break
    assert warm.is_finished()
    arrivals = [_tail_request(scheduler, f"arrival-{i}", length) for i in range(8)]
    for req in arrivals:
        scheduler.add_request(req)
    out = scheduler.schedule()
    assert len(out.scheduled_new_reqs) == 8
    assert {r.num_computed_tokens for r in out.scheduled_new_reqs} == {length - 1}
    assert set(out.num_scheduled_tokens.values()) == {1 + draft}
    assert len(out.kv_cache_block_copies) == 16


def _make_mm_recompute_scheduler():
    config = make_dyntra_test_config(block_size=16)
    config.kv_transfer_config = None
    config.cache_config.enable_prefix_caching = False
    scheduler = create_dyntra_lb_scheduler(config, scheduler_cls=RecomputeScheduler)
    config.model_config.hf_config.vision_config = SimpleNamespace(num_heads=1, hidden_size=1, intermediate_size=1)
    config.ec_manager_config.manager_config = {"cpu_cache_slots": 8}
    scheduler.encoder_cache_manager = ScoreEncoderCacheManager(8, config)
    scheduler.max_num_encoder_input_tokens = 32
    return scheduler


def _capture_recompute_encoder_refs(scheduler, request, captured):
    update = scheduler._update_after_schedule

    def record(output):
        cached = scheduler.encoder_cache_manager.request_cached_ids.get(request.request_id, set())
        captured.append(set(cached))
        return update(output)

    return patch.object(scheduler, "_update_after_schedule", side_effect=record)


@pytest.mark.skipif(
    not hasattr(Scheduler, "_allocate_encoder_inputs"), reason="Requires the main duplicate-reference API"
)
def test_waiting_multimodal_duplicate_cache_tracking():
    scheduler = _make_mm_recompute_scheduler()
    scheduler.max_num_scheduled_tokens = 8
    request = make_mm_request("mm", [("shared", [True, True]), ("shared", [True, True])])
    scheduler.add_request(request)

    refs_before_update: list[set[int]] = []
    with _capture_recompute_encoder_refs(scheduler, request, refs_before_update):
        output = scheduler.schedule()

    assert output.scheduled_encoder_inputs[request.request_id] == [0]
    manager = scheduler.encoder_cache_manager
    assert refs_before_update == [{0, 1}]
    assert manager.cpu_num_free_slots == 6
    # Diagnostic manager payload, not a field transported by native MRv2.
    output.ec_manager_metadata = manager.get_manager_metadata()
    assert output.ec_manager_metadata.cpu_get_encoder_mm_hashes == []
    manager._check_invariant()
    scheduler.finish_requests(request.request_id, RequestStatus.FINISHED_ABORTED)
    assert request.request_id not in manager.request_cached_ids
    assert not manager.cached["shared"]
    manager._check_invariant()


@pytest.mark.skipif(
    not hasattr(Scheduler, "_allocate_encoder_inputs"), reason="Requires the main duplicate-reference API"
)
def test_running_multimodal_duplicate_cache_tracking():
    scheduler = _make_mm_recompute_scheduler()
    scheduler.max_num_scheduled_tokens = 2
    request = make_mm_request("mm", [("first", [True, True]), ("shared", [True, True]), ("shared", [True, True])])
    scheduler.add_request(request)
    first = scheduler.schedule()
    assert first.scheduled_encoder_inputs[request.request_id] == [0]
    runner_output = create_model_runner_output([request])
    runner_output.sampled_token_ids = [[]]
    scheduler.update_from_output(first, runner_output)
    assert request in scheduler.running
    scheduler.max_num_scheduled_tokens = 4
    refs_before_update: list[set[int]] = []
    with (
        patch.object(scheduler, "_allocate_encoder_inputs", wraps=scheduler._allocate_encoder_inputs) as allocate,
        _capture_recompute_encoder_refs(scheduler, request, refs_before_update),
    ):
        output = scheduler.schedule()

    assert output.scheduled_encoder_inputs[request.request_id] == [1]
    allocate.assert_called_once_with(request, [1], [2])
    manager = scheduler.encoder_cache_manager
    assert {1, 2} <= refs_before_update[0]
    manager._check_invariant()
    scheduler.finish_requests(request.request_id, RequestStatus.FINISHED_ABORTED)
    assert request.request_id not in manager.request_cached_ids
    assert not manager.cached["shared"]
    manager._check_invariant()


@pytest.mark.parametrize("result", [([1], 8, 16, [2]), ([1], 8, 16, [2], [3])])
def test_normalize_encoder_schedule_result_preserves_contract(result):
    normalized = _normalize_encoder_schedule_result(result)
    assert normalized[:4] == result[:4]
    assert normalized[4] == (result[4] if len(result) == 5 else [])
    if len(result) == 5:
        assert normalized is result


@pytest.mark.parametrize("with_connector", [False, True])
def test_release_encoder_allocation_preserves_notifications(monkeypatch, with_connector):
    monkeypatch.setattr(Scheduler, "_allocate_encoder_inputs", None, raising=False)
    scheduler = RecomputeScheduler.__new__(RecomputeScheduler)
    scheduler.encoder_cache_manager = MagicMock()
    scheduler.ec_connector = MagicMock() if with_connector else None
    request = SimpleNamespace(request_id="mm")

    scheduler._allocate_encoder_inputs(request, [0, 2], [])

    assert scheduler.encoder_cache_manager.allocate.call_args_list == [call(request, 0), call(request, 2)]
    if scheduler.ec_connector is not None:
        assert scheduler.ec_connector.update_state_after_alloc.call_args_list == [call(request, 0), call(request, 2)]


@pytest.mark.parametrize("running", [False, True])
def test_release_encoder_contract_in_both_schedule_paths(monkeypatch, running):
    original_schedule = Scheduler._try_schedule_encoder_inputs

    def release_schedule(*args, **kwargs):
        result = original_schedule(*args, **kwargs)
        if len(result) == 5:
            assert result[4] == []
        return result[:4]

    monkeypatch.setattr(Scheduler, "_try_schedule_encoder_inputs", release_schedule)
    monkeypatch.setattr(Scheduler, "_allocate_encoder_inputs", None, raising=False)
    scheduler = _make_mm_recompute_scheduler()
    scheduler.max_num_scheduled_tokens = 2 if running else 8
    request = make_mm_request("mm", [("first", [True, True]), ("second", [True, True])])
    scheduler.add_request(request)
    refs_before_update: list[set[int]] = []
    with _capture_recompute_encoder_refs(scheduler, request, refs_before_update):
        output = scheduler.schedule()
    if running:
        assert output.scheduled_encoder_inputs[request.request_id] == [0]
        runner_output = create_model_runner_output([request])
        runner_output.sampled_token_ids = [[]]
        scheduler.update_from_output(output, runner_output)
        assert request in scheduler.running
        scheduler.max_num_scheduled_tokens = 4
        with _capture_recompute_encoder_refs(scheduler, request, refs_before_update):
            output = scheduler.schedule()
    assert output.scheduled_encoder_inputs[request.request_id] == ([1] if running else [0, 1])
    manager = scheduler.encoder_cache_manager
    assert 1 in refs_before_update[-1]
    manager._check_invariant()
    scheduler.finish_requests(request.request_id, RequestStatus.FINISHED_ABORTED)
    assert request.request_id not in manager.request_cached_ids
    manager._check_invariant()


def test_main_encoder_allocation_uses_native_helper(monkeypatch):
    native_allocate = MagicMock()
    monkeypatch.setattr(Scheduler, "_allocate_encoder_inputs", native_allocate, raising=False)
    scheduler = RecomputeScheduler.__new__(RecomputeScheduler)
    scheduler.encoder_cache_manager = MagicMock()
    scheduler.ec_connector = MagicMock()
    request = SimpleNamespace(request_id="mm")

    scheduler._allocate_encoder_inputs(request, [1], [2])

    native_allocate.assert_called_once_with(request, [1], [2])
    scheduler.encoder_cache_manager.allocate.assert_not_called()
    scheduler.ec_connector.update_state_after_alloc.assert_not_called()
