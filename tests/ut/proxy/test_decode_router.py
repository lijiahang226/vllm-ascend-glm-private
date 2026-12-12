# SPDX-License-Identifier: Apache-2.0
"""Routing decisions are made once, before D requests the P transfer."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest

from examples.disaggregated_prefill_v1 import load_balance_proxy_layerwise_server_example as proxy
from examples.disaggregated_prefill_v1.decode_router import DecodeLoad, DecodeRouter, estimate_load, parse_metrics


def batch(*pages, output=0):
    prompts = [[1] * (128 * size) for size in pages]
    return estimate_load({"prompt": prompts, "max_tokens": output}, 128)


def test_page_rounding_per_child_and_parallel_copy():
    body = {"prompt": [[5] * 127, [6] * 129], "max_tokens": 1, "max_completion_tokens": 2, "n": 3}
    assert estimate_load(body, 128) == DecodeLoad(6, 9, 15, 12)
    assert estimate_load({"prompt": [99999] * 128}, 128) == DecodeLoad(1, 1, 1, 2)
    assert estimate_load({"prompt": ["x", "y" * 80], "max_tokens": 0}, 16) == DecodeLoad(2, 3, 5, 3)
    assert estimate_load({"messages": [{"content": "hello"}], "n": 2}, 128).sequences == 2


def test_avoid_raising_group_bucket_even_on_the_lighter_rank():
    router = DecodeRouter(2, [1, 2, 4], 12800, 128)
    router.ranks[0].update(batch(1, 1), 1)
    router.ranks[1].update(batch(50), 1)
    assert router.reserve(batch(1)) == 1
    # Both now have two sequences. No choice can avoid the larger bucket.
    assert router.reserve(batch(1)) == 0


def test_use_existing_group_bucket_and_compare_distributions():
    router = DecodeRouter(3, [1, 2, 4], 12800, 128)
    router.ranks[0].update(batch(9, 1), 1)
    router.ranks[1].update(batch(5, 5), 1)
    router.ranks[2].update(batch(9, 9, 9, 9), 1)
    assert router.reserve(batch(1)) == 1
    # Rank 1 can accept more short work within the group-wide bucket.
    assert router.reserve(batch(1)) == 1


def test_kv_budget_trumps_graph_growth_and_accounts_for_output():
    router = DecodeRouter(2, [1, 2, 4], 11 * 128, 128, headroom=1)
    router.ranks[0].update(batch(1, output=8 * 128), 1)
    router.ranks[1].update(batch(4, 4), 1)
    assert router.reserve(batch(1, output=1)) == 1  # exact fit
    assert router.reserve(batch(2)) == 0  # both full, smallest overflow


def test_new_arrivals_and_live_metrics_are_not_double_counted():
    router = DecodeRouter(2, [1, 2, 4], 1280, 128)
    router.ranks[0].update(batch(3, output=128), 1)
    router.observe(
        parse_metrics(
            'vllm:kv_cache_usage_perc{model_name="glm",engine="0"} 0.5\n'
            'vllm:num_requests_running{engine="0"} 1\n'
            'vllm:num_requests_waiting{engine="0"} 1\n'
            'vllm:num_requests_waiting_by_reason{engine="0",reason="capacity"} 1\n'
            'vllm:kv_cache_usage_perc{engine="1"} 0.9\n'
        ),
        None,
    )
    assert router.ranks[0].other_sequences == 1
    assert router.ranks[0].other_pages == 2
    load = batch(4)
    assert router.reserve(load) == 0
    assert router.reserve(load) == 1
    router.release(0, load)
    router.release(1, load)
    # Expired observations disappear but a local reservation survives.
    for rank in router.ranks:
        rank.expires = 0
    assert router.reserve(load) == 1
    assert router.ranks[0].reserved == 4


def test_external_metrics_use_port_and_ignore_bad_samples():
    router = DecodeRouter(2, [1, 2], 1280, 128)
    router.observe(parse_metrics('vllm:kv_cache_usage_perc{engine="7"} 0.95\n'), 0)
    router.observe(
        parse_metrics('vllm:kv_cache_usage_perc{engine="42"} NaN\nvllm:kv_cache_usage_perc{engine="0"} 0\n'), 1
    )
    assert router.reserve(batch(1)) == 1
    with pytest.raises(ValueError, match="one engine"):
        router.observe(
            parse_metrics('vllm:kv_cache_usage_perc{engine="0"} 1\nvllm:kv_cache_usage_perc{engine="1"} 0\n'), 1
        )


@pytest.mark.parametrize("buckets", [[], [0, 1], [2, 1], [1, 1]])
def test_invalid_buckets(buckets):
    with pytest.raises(ValueError):
        DecodeRouter(2, buckets, 1024, 128)


def test_cli_topology_and_opt_in(monkeypatch):
    monkeypatch.setattr("sys.argv", ["proxy"])
    args = proxy.parse_args()
    assert proxy.make_decode_router(args) is None
    args.decode_kv_capacity = 1024
    with pytest.raises(ValueError):
        proxy.make_decode_router(args)
    args.decode_graph_buckets = [1, 2]
    args.decode_dp_size = 2
    assert len(proxy.make_decode_router(args).ranks) == 2
    args.decoder_instances *= 2
    with pytest.raises(ValueError, match="one shared"):
        proxy.make_decode_router(args)
    args.decode_dp_size = None
    with pytest.raises(ValueError, match="distinct"):
        proxy.make_decode_router(args)
    args.decoder_instances[1] = ("localhost", 9999)
    args.decode_kv_headroom = 1024
    with pytest.raises(ValueError, match="KV budget"):
        proxy.make_decode_router(args)


@pytest.mark.parametrize("shared", [True, False])
def test_concurrent_streams_pin_retry_and_release_on_close(monkeypatch, shared):
    async def run():
        requests = []

        def backend(request):
            requests.append((request.url.port, request.headers.get("X-Data-Parallel-Rank")))
            if len(requests) == 2:
                return httpx.Response(503)
            return httpx.Response(200, content=b'data: {"choices":[{"text":"ok"}]}\n\n')

        router = DecodeRouter(2, [1, 2], 1280, 128)
        endpoints = [("localhost", 8001)] if shared else [("localhost", 8001), ("localhost", 8002)]
        state = proxy.ProxyState([], endpoints, router)
        monkeypatch.setattr(proxy, "proxy_state", state)
        args = SimpleNamespace(host="localhost", port=9000, max_retries=2, retry_delay=0)
        monkeypatch.setattr(proxy, "global_args", args, raising=False)
        for server in state.decoders:
            await server.client.aclose()
            server.client = httpx.AsyncClient(transport=httpx.MockTransport(backend), base_url=server.url)

        async def response():
            body = {"prompt": [[4], [7]], "max_tokens": 1, "stream": True}
            req = SimpleNamespace(
                json=AsyncMock(return_value=body), body=AsyncMock(return_value=json.dumps(body).encode())
            )
            return await proxy._handle_completions("/completions", req)

        try:
            first = await response()
            assert not state.req_data_dict
            assert b"ok" in await anext(first.body_iterator)
            second = await response()
            assert b"ok" in await anext(second.body_iterator)
            assert requests == (
                [(8001, "0"), (8001, "1"), (8001, "1")] if shared else [(8001, None), (8002, None), (8002, None)]
            )
            assert len(state.req_data_dict) == 4
            assert [rank.sequences for rank in router.ranks] == [2, 2]
            await first.body_iterator.aclose()
            assert [rank.reserved for rank in router.ranks] == [0, 2]
            assert [chunk async for chunk in second.body_iterator] == []
            assert not state.req_data_dict
            assert not any(rank.reserved for rank in router.ranks)
        finally:
            for server in state.decoders:
                await server.client.aclose()

    asyncio.run(run())


def test_metrics_poll_and_shutdown(monkeypatch):
    async def run():
        polled = asyncio.Event()
        urls = []
        original_client = httpx.AsyncClient

        observe = DecodeRouter.observe

        def record(self, rows, endpoint):
            observe(self, rows, endpoint)
            polled.set()

        monkeypatch.setattr(DecodeRouter, "observe", record)

        def backend(request):
            urls.append(request.url.path)
            return httpx.Response(200, text='vllm:kv_cache_usage_perc{engine="0"} 1.0\n')

        monkeypatch.setattr(
            proxy.httpx,
            "AsyncClient",
            lambda **kwargs: original_client(transport=httpx.MockTransport(backend), **kwargs),
        )
        monkeypatch.setattr(
            "sys.argv",
            ["proxy", "--decode-dp-size", "2", "--decode-kv-capacity", "1024", "--decode-graph-buckets", "1", "2"],
        )
        monkeypatch.setattr(proxy, "global_args", proxy.parse_args(), raising=False)
        monkeypatch.setattr(proxy, "proxy_state", None)
        async with proxy.lifespan(proxy.app):
            state = proxy.proxy_state
            await asyncio.wait_for(polled.wait(), timeout=5)
            assert urls == ["/metrics"]
            assert state.router.reserve(batch(1)) == 1
        assert state.decoders[0].client.is_closed

    asyncio.run(run())


def test_cancelled_decode_releases_reservation(monkeypatch):
    async def run():
        started = asyncio.Event()

        async def stalled(*args, **kwargs):
            started.set()
            await asyncio.Event().wait()
            yield b"never"

        router = DecodeRouter(2, [1, 2], 1024, 128)
        state = proxy.ProxyState([], [("localhost", 8001)], router)
        monkeypatch.setattr(proxy, "proxy_state", state)
        monkeypatch.setattr(proxy, "stream_service_response_with_retry", stalled)
        args = SimpleNamespace(host="localhost", port=9000, max_retries=1, retry_delay=0)
        monkeypatch.setattr(proxy, "global_args", args, raising=False)
        body = {"messages": [{"content": "hi"}], "max_tokens": 1}
        req = SimpleNamespace(json=AsyncMock(return_value=body), body=AsyncMock(return_value=b"{}"))
        try:
            response = await proxy._handle_completions("/chat/completions", req)
            task = asyncio.create_task(anext(response.body_iterator))
            await asyncio.wait_for(started.wait(), timeout=5)
            assert router.ranks[0].reserved == 1
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert not state.req_data_dict
            assert router.ranks[0].reserved == 0
        finally:
            await state.decoders[0].client.aclose()

    asyncio.run(run())
