# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Constrain split-prefill replay to a retained checkpoint on both engines."""

from collections.abc import Callable
from typing import TypeVar

_T = TypeVar("_T")


def replay_interval(scheduler, request, direction: str) -> int:
    params = request.kv_transfer_params
    if not params or not params.get(direction) or params.get("do_virtual"):
        return 0
    config = getattr(scheduler, "vllm_config", None)
    cache = getattr(config, "cache_config", None)
    interval = getattr(cache, "prefix_cache_retention_interval", None)
    if not interval:
        return 0

    from vllm_ascend.ascend_config import get_ascend_config

    if not get_ascend_config().scheduler_config.align_pd_prefix_hits:
        return 0
    if request.resumable or request.mm_features or request.prompt_embeds is not None:
        return 0
    return interval


def lookup_checkpoint(maximum: int, interval: int, lookup: Callable[[int], _T], length: Callable[[_T], int]) -> _T:
    """Re-query, never slice a sliding-window table or a prepared offload load.

    A shorter hit may end at another request's semantic boundary. Retry once
    at the preceding checkpoint. If that is gone too, ask for a cold lookup
    to reset any per-request state left by the connector.
    """
    limit = maximum // interval * interval
    result = lookup(limit)
    hit = length(result)
    if hit % interval == 0:
        return result
    limit = hit // interval * interval
    result = lookup(limit)
    if length(result) % interval:
        return lookup(0)
    return result
