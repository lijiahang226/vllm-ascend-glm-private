# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace as NS
from unittest.mock import patch

import pytest
from vllm.v1.core.sched.scheduler import Scheduler

from vllm_ascend.ascend_config import SchedulerConfig
from vllm_ascend.core.layerwise_offload_scheduler import LayerwiseOffloadSchedulerMixin
from vllm_ascend.core.pd_prefix import lookup_checkpoint, replay_interval
from vllm_ascend.core.recompute_scheduler import AsyncRecomputeScheduler


def request(n, direction="do_remote_prefill"):
    return NS(
        kv_transfer_params={direction: True, "retained_window_start": n - 1},
        num_prompt_tokens=n,
        mm_features=[],
        prompt_embeds=None,
        resumable=False,
        get_max_cache_hit_length=lambda bound: min(n - 1, bound) if bound is not None else n - 1,
    )


def config(enable=True):
    s = SchedulerConfig.from_additional_config({"scheduler_config": {"align_pd_prefix_hits": enable}})
    return patch("vllm_ascend.ascend_config.get_ascend_config", return_value=NS(scheduler_config=s))


@pytest.mark.parametrize("n,expected", [(1, 0), (127, 0), (128, 0), (129, 128), (257, 256), (1024, 896)])
def test_last_token_is_recomputed(n, expected):
    assert lookup_checkpoint(n - 1, 128, int, int) == expected


@pytest.mark.parametrize(
    "hits,limits",
    [([0], [512]), ([256], [512]), ([423, 384], [512, 384]), ([423, 220, 0], [512, 384, 0]), ([32, 0], [512, 0])],
)
def test_requery(hits, limits):
    calls = []

    def query(cap):
        hit = hits[len(calls)]
        calls.append(cap)
        assert hit <= cap
        return hit, object()

    result = lookup_checkpoint(624, 128, query, lambda t: t[0])
    assert calls == limits and result[0] == hits[-1]


@pytest.mark.parametrize(
    "field,value",
    [
        ("resumable", True),
        ("mm_features", [1]),
        ("prompt_embeds", 1),
        ("kv_transfer_params", None),
        ("kv_transfer_params", {"do_virtual": True}),
    ],
)
def test_unrelated_requests(field, value):
    r = request(300)
    setattr(r, field, value)
    scheduler = NS(vllm_config=NS(cache_config=NS(prefix_cache_retention_interval=128)))
    with config():
        assert replay_interval(scheduler, r, "do_remote_prefill") == 0


def test_config():
    assert SchedulerConfig.from_additional_config({}).align_pd_prefix_hits is False
    r = request(300)
    scheduler = NS(vllm_config=NS(cache_config=NS(prefix_cache_retention_interval=128)))
    with config(False):
        assert replay_interval(scheduler, r, "do_remote_prefill") == 0
    with config():
        assert replay_interval(scheduler, r, "do_remote_prefill") == 128
        assert replay_interval(scheduler, r, "do_remote_decode") == 0
        scheduler.vllm_config.cache_config.prefix_cache_retention_interval = None
        assert replay_interval(scheduler, r, "do_remote_prefill") == 0


def test_consumer_uses_fresh_table():
    r = request(999)
    before = r.kv_transfer_params.copy()
    engine = object.__new__(AsyncRecomputeScheduler)
    engine.vllm_config = NS(cache_config=NS(prefix_cache_retention_interval=128))
    pending = [("not-reusable", 411, 0, False), ("right", 384, 0, False)]
    with config(), patch.object(Scheduler, "_get_local_prefix_cache_hit", side_effect=pending) as lookup:
        assert engine._get_local_prefix_cache_hit(r, 663) == pending[1]
        assert [c.args[-1] for c in lookup.call_args_list] == [640, 384]
    assert r.kv_transfer_params == before


def test_producer_caps_external_and_local():
    calls = []

    class Pool:
        def get_local_cache_hit_limit(self, request, cap):
            calls.append(cap)
            return 323 if cap > 323 else cap

    r = request(999, "do_remote_decode")
    r.kv_transfer_params["retained_window_start"] = 501
    before = r.kv_transfer_params.copy()
    engine = LayerwiseOffloadSchedulerMixin()
    engine.vllm_config = NS(cache_config=NS(prefix_cache_retention_interval=128))
    engine.connector = Pool()
    engine.kv_cache_manager = NS(get_computed_blocks=lambda request, cap: ("right", cap, 0))
    with config():
        assert engine._get_local_prefix_cache_hit(r, 980) == ("right", 256, 0, False)
    assert calls == [384, 256] and r.kv_transfer_params == before
