# SPDX-License-Identifier: Apache-2.0
"""CPU checks of the PA128 graph warmup and launch contract."""

import sys
from importlib import import_module
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch


class _TensorView:
    def __init__(self, tensor, **kwargs):
        self.tensor = tensor
        self.dynamic = False

    def mark_layout_dynamic(self):
        self.dynamic = True
        return self


@pytest.fixture
def graph_decode(monkeypatch):
    def register(name, **attributes):
        module = ModuleType(name)
        module.__dict__.update(attributes)
        monkeypatch.setitem(sys.modules, name, module)
        return module

    source = Path(__file__).resolve().parents[3] / "vllm_ascend/ops/cutlass/quant_lightning_indexer_v2/kernels"
    package = register("_catlass_graph_decode_test", __path__=[str(source)])
    tla = register(
        "catlass.tla",
        kernel=lambda f: f,
        from_dlpack=_TensorView,
        arch=SimpleNamespace(RowMajor=0, ColumnMajor=1, RowMajorMxScaleA=2, ColMajorMxScaleB=3),
        Float8E4M3FN=object(),
        Float8E8M0=object(),
    )
    register("catlass", tla=tla, __path__=[])
    register("torch_npu")
    score, topk = object(), object()
    register(f"{package.__name__}.pa128.score_decode", qli_scores=score)
    register(f"{package.__name__}.pa128.score_decode_ragged", qli_scores=object())
    register(f"{package.__name__}.pa128.topk_radix", qli_topk=topk, FILTER_MIN_KEYS=0, MAX_SHARE=2, N_BINS=64)
    launches = []

    def compile_artifact(*args, **kwargs):
        launch = Mock()
        launches.append(launch)
        return launch

    compile_kernel = Mock(side_effect=compile_artifact)
    register("vllm_ascend.ops.cutlass.compiler", compile_with_cache_lock=compile_kernel)

    stream = Mock(npu_stream=1)
    npu = SimpleNamespace(
        current_stream=Mock(return_value=stream),
        is_current_stream_capturing=Mock(return_value=False),
        get_device_properties=Mock(return_value=SimpleNamespace(cube_core_num=32)),
    )
    monkeypatch.setattr(torch, "npu", npu, raising=False)
    module_name = f"{package.__name__}.pa128.operator"
    try:
        yield import_module(module_name), npu, compile_kernel, score, topk, launches
    finally:
        for name in (
            module_name,
            f"{package.__name__}.pa128.decode_plan",
            f"{package.__name__}.pa128",
            f"{package.__name__}.launch",
        ):
            sys.modules.pop(name, None)


def _run(operator, batch, pages=2, query_len=6, lengths=None, **kwargs):
    rows = query_len * batch
    q = torch.empty((rows, 32, 128), dtype=torch.uint8)
    k = torch.empty((pages, 128, 1, 128), dtype=torch.uint8)
    weights = torch.empty((rows, 32), dtype=torch.float32)
    sq = torch.empty((rows, 32, 4), dtype=torch.uint8)
    sk = torch.empty((pages, 128, 4), dtype=torch.uint8)
    table = torch.zeros((batch, pages), dtype=torch.int32)
    if lengths is None:
        lengths = torch.full((batch,), 128, dtype=torch.int32)
    return operator.run_graph_decode(q, k, weights, sq, sk, table, lengths, **kwargs)


def test_graph_warmup_shares_artifacts_across_batch_sizes(graph_decode):
    operator, npu, compile_kernel, score, topk, launches = graph_decode
    for batch in (60, 59):
        npu.is_current_stream_capturing.return_value = False
        assert _run(operator, batch).shape == (6 * batch, 1, 2048)
        npu.is_current_stream_capturing.return_value = True
        assert _run(operator, batch).shape == (6 * batch, 1, 2048)

    score_call, topk_call = compile_kernel.call_args_list
    assert score_call.args[0] is score
    assert score_call.args[-1] is None
    assert topk_call.args[0] is topk
    assert topk_call.args[-6:] == (None, 256, 2048, 0, True, True)
    assert all(view.dynamic for view in (*score_call.args[1:9], *topk_call.args[1:8]))
    assert [call.args[0].tensor.shape[0] for call in launches[1].call_args_list] == [360, 360, 354, 354]

    npu.current_stream.return_value = Mock(npu_stream=2)
    with pytest.raises(RuntimeError, match="must be warmed on its capture stream"):
        _run(operator, 59)
    assert _run(operator, 59, allow_fallback=True) is None
    assert len(launches[1].call_args_list) == 4
    npu.is_current_stream_capturing.return_value = False
    _run(operator, 59)
    assert compile_kernel.call_count == 2


def test_topk_retains_dense_and_max_context_specializations(graph_decode):
    operator, _, compile_kernel, score, topk, _ = graph_decode
    for batch, pages in ((10, 2), (11, 2), (12, 2), (11, 3)):
        _run(operator, batch, pages)

    assert [call.args[0] for call in compile_kernel.call_args_list] == [score, topk, topk, topk]
    assert [call.args[-6:] for call in compile_kernel.call_args_list[1:]] == [
        (None, 256, 2048, 0, True, False),
        (None, 256, 2048, 0, True, True),
        (None, 384, 2048, 0, True, True),
    ]


@pytest.mark.parametrize("query_len", [1, 3, 4, 5, 6, 8])
def test_page_planner_shares_dynamic_artifacts_across_buckets(graph_decode, query_len):
    operator, npu, compile_kernel, score, _, launches = graph_decode
    npu.get_device_properties.return_value.cube_core_num = 28
    for batch in (1, 2, 12, 28, 29, 60, 100):
        _run(operator, batch, query_len=query_len, plan_cache={})
        visible, tasks, row_map = (v.tensor for v in launches[0].call_args.args[1:])
        assert row_map.numel() == visible.numel() + operator.decode_plan.ROW_HEADER
        topk = launches[-1].call_args
        assert topk.args[2].tensor is row_map
        topk_compile = compile_kernel.call_args_list[-1]
        assert topk_compile.args[-2:] == (True, True)  # compact_decode, indices_only
        assert topk.kwargs["block_num"] == (48 if visible.numel() < 48 else 56)
        assert topk.args[4].tensor.shape == (topk.kwargs["block_num"], 3 * operator.TOPK + 8)
        tiles = batch * (2 if query_len == 8 else 1)
        assert visible.shape[0] == tiles
        assert tasks.shape[1] == 3 and tasks.shape[0] % 28 == 0
        assert tasks.shape[0] >= tiles + 14
        assert launches[0].call_args.kwargs["block_num"] == 1
        assert launches[1].call_args.kwargs["block_num"] == 28
        assert launches[1].call_args.args[6].tensor is tasks
    assert compile_kernel.call_args_list[0].args[0] is operator.decode_plan.qli_decode_plan
    assert all(v.dynamic for v in compile_kernel.call_args_list[0].args[1:5])
    assert compile_kernel.call_args_list[1].args[0] is not score
    assert launches[0].call_count == launches[1].call_count == 7


def test_graph_shares_tasks_only_within_one_capture(graph_decode):
    operator, npu, compile_kernel, score, _, launches = graph_decode
    lengths = torch.tensor([131072] + [4096] * 11, dtype=torch.int32)
    _run(operator, 12, 1024, lengths=lengths)
    assert compile_kernel.call_args_list[0].args[0] is score
    npu.is_current_stream_capturing.return_value = True
    assert _run(operator, 12, 1024, lengths=lengths, plan_cache={}, allow_fallback=True) is None
    npu.is_current_stream_capturing.return_value = False
    cache = {}
    _run(operator, 12, 1024, lengths=lengths, plan_cache=cache)
    assert not cache
    assert compile_kernel.call_count == 5  # Compact and regular TopK use different scratch layouts.
    _, _, planner, ragged, topk = launches
    npu.is_current_stream_capturing.return_value = True
    for _ in range(2):
        _run(operator, 12, 1024, lengths=lengths, plan_cache=cache)
    assert planner.call_count == 2  # One warmup, one recording.
    warm, first, second = (call.args[6].tensor for call in ragged.call_args_list)
    assert first is second and first is not warm
    assert topk.call_args_list[-1].args[1].tensor is topk.call_args_list[-2].args[1].tensor
    assert topk.call_args_list[-1].args[2].tensor is topk.call_args_list[-2].args[2].tensor
    _run(operator, 12, 1024, lengths=lengths.flip(0), plan_cache=cache)
    assert ragged.call_args.args[6].tensor is not first
    _run(operator, 12, 1024, lengths=lengths, plan_cache={})
    assert ragged.call_args.args[6].tensor is not first
    assert planner.call_count == 4


def test_oversize_plan_keeps_regular_scorer(graph_decode):
    batch, width = 100, 10
    operator, _, compile_kernel, score, _, launches = graph_decode
    _run(operator, batch, query_len=width, plan_cache={})
    assert compile_kernel.call_args_list[0].args[0] is score
    assert launches[0].call_args.args[6].tensor.shape == (batch,)


def test_failed_compact_topk_warmup_keeps_ragged_scores_and_regular_offsets(graph_decode):
    operator, npu, compile_kernel, _, topk, launches = graph_decode
    original = compile_kernel.side_effect

    def compile_or_fail(kernel, *args, **kwargs):
        if kernel is topk and args[-5:] == (0, True, True, True, True):
            raise RuntimeError("compact variant unavailable")
        return original(kernel, *args, **kwargs)

    compile_kernel.side_effect = compile_or_fail
    _run(operator, 60, plan_cache={})
    assert compile_kernel.call_count == 4
    npu.is_current_stream_capturing.return_value = True
    _run(operator, 60, plan_cache={})
    assert compile_kernel.call_count == 4
    planner, ragged, regular = launches
    assert ragged.call_args.args[6].tensor is planner.call_args.args[2].tensor
    assert regular.call_args.args[4].tensor.shape == (1, 8)
    assert torch.equal(regular.call_args.args[2].tensor, torch.zeros(360, dtype=torch.int32))


@pytest.mark.parametrize("fail_score", [False, True])
def test_failed_plan_warmup_keeps_regular_scorer_during_capture(graph_decode, fail_score):
    operator, npu, compile_kernel, score, _, launches = graph_decode
    original = compile_kernel.side_effect

    def compile_or_fail(kernel, *args, **kwargs):
        unavailable = (
            operator._kernel("score_decode_ragged", "qli_scores")
            if fail_score
            else operator.decode_plan.qli_decode_plan
        )
        if kernel is unavailable:
            raise RuntimeError("unavailable")
        return original(kernel, *args, **kwargs)

    compile_kernel.side_effect = compile_or_fail
    _run(operator, 2, plan_cache={})
    assert compile_kernel.call_args_list[-2].args[0] is score
    npu.is_current_stream_capturing.return_value = True
    _run(operator, 2, plan_cache={})
    assert compile_kernel.call_count == 3 + int(fail_score)
    assert launches[-2].call_count == 2
    assert launches[-2].call_args.args[6].tensor.shape == (2,)


@pytest.mark.parametrize("query_len, strided, expected", [(4, True, 12), (6, True, 17), (6, False, 19), (5, True, 17)])
def test_host_warmup_covers_live_artifacts_without_launch(graph_decode, monkeypatch, query_len, strided, expected):
    operator, _, compile_kernel, _, _, launches = graph_decode
    kernels = {}
    monkeypatch.setattr(operator, "_kernel", lambda module, entry: kernels.setdefault(module, object()))
    packed = query_len + query_len % 2

    def bind(keys):
        rows = len(keys) * packed
        columns = operator.score_columns(max(keys))
        stub = torch.empty(1)
        # Only descriptor shapes are inspected by the mock compiler.
        inp = dict.fromkeys(("q", "k", "sq", "sk", "table"), stub)
        inp.update(w=torch.empty((rows, 32)), scores=stub.expand(rows, columns))
        if strided:
            inp.update(key_page_stride=16896, scale_page_stride=16896)
        operator._bind_pipeline(inp, packed, keys, stub, (stub, stub), decode=True)

    cases = list(operator.decode_warmup_lengths(query_len, 60, 1048576, strided=strided))
    for keys in cases:
        bind(keys)
    assert compile_kernel.call_count == expected
    assert max(map(len, cases)) <= 20
    assert len(cases) == (11 if strided else 13)
    for length in (16384, 16385, 131071, 131072, 131073, 262144, 262145, 1048576):
        for batch in range(1, 21):
            bind((length,) * batch)
            if batch > 1:
                bind((length,) * (batch - 1) + (length - 1,))
    assert compile_kernel.call_count == expected
    assert all(not launch.called for launch in launches)
    assert not operator._GRAPH_DECODE_KERNELS


def test_host_warmup_respects_limits_and_prefill_dispatch(graph_decode):
    operator = graph_decode[0]
    cases = list(operator.decode_warmup_lengths(6, 2, 131073, strided=False))
    assert {max(keys) for keys in cases} == {16384, 131072, 131073}
    assert max(map(len, cases)) <= 2
    assert not list(operator.decode_warmup_lengths(6, 1, 5, strided=True))
    assert operator._pipeline_variants(256, 16, 262144, False, False, decode=False) == (
        "score_prefill",
        "topk_prefill_long_context",
        (True, True),
    )


def test_host_and_graph_decode_reuse_identical_dynamic_artifacts(graph_decode, monkeypatch):
    operator, _, compile_kernel, score, topk, _ = graph_decode
    # Match the real radix filter and score binding for a four-row query.
    monkeypatch.setattr(sys.modules[operator.__package__ + ".topk_radix"], "FILTER_MIN_KEYS", 262144)
    _run(operator, 2, pages=128, query_len=4)
    assert [call.args[0] for call in compile_kernel.call_args_list] == [score, topk]
    stub = torch.empty(1)
    inp = dict.fromkeys(("q", "k", "sq", "sk", "table"), stub)
    inp.update(w=torch.empty((12, 32)), scores=stub.expand(12, 16384))
    operator._bind_pipeline(inp, 4, (16384,) * 3, stub, (stub, stub), decode=True)
    assert compile_kernel.call_count == 2


@pytest.mark.parametrize("cores", [28, 32])
@pytest.mark.parametrize("planned", [False, True])
@pytest.mark.parametrize("query_len", [1, 4, 6])
def test_fp32_decode_resident_waves_and_cache_isolation(graph_decode, cores, planned, query_len):
    operator, npu, compiler, _, _, launches = graph_decode
    npu.get_device_properties.return_value = SimpleNamespace(cube_core_num=cores, vector_core_num=cores * 2)
    for batch in (1, cores - 1, cores, cores + 1, 60):
        opts = dict(query_len=query_len, plan_cache={} if planned else None)
        npu.is_current_stream_capturing.return_value = False
        _run(operator, batch, **opts)
        _run(operator, batch, **opts, fp32_qk=True)
        args = compiler.call_args_list
        fp32 = [c for c in args if len(c.args) == 18 and c.args[-3:] == (0, 0, True)]
        assert len(fp32) == 1
        score = launches[args.index(fp32[0])]
        npu.is_current_stream_capturing.return_value = True
        prior = compiler.call_count
        _run(operator, batch, **opts, fp32_qk=True)
        assert compiler.call_count == prior
        assert score.call_args.kwargs["block_num"] == cores
        if planned:
            tasks = score.call_args.args[6].tensor
            assert tasks.shape == (operator._plan_slots(batch, cores), 3)
        selector = next(
            launch
            for call, launch in zip(args, launches)
            if call.args[0] is graph_decode[4]
            and call.args[-4:] == (batch * (query_len + query_len % 2) >= 64, planned, True, True)
            and call.args[-5] is True
        )
        assert selector.call_args.kwargs["block_num"] == (48 if batch == 1 else cores * 2)
        before = score.call_count
        _run(operator, batch, **opts)
        assert score.call_count == before
