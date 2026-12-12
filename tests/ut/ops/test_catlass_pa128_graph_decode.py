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
        from_dlpack=_TensorView,
        arch=SimpleNamespace(RowMajor=0, ColumnMajor=1, RowMajorMxScaleA=2, ColMajorMxScaleB=3),
        Float8E4M3FN=object(),
        Float8E8M0=object(),
    )
    register("catlass", tla=tla, __path__=[])
    register("torch_npu")
    score, topk = object(), object()
    register(f"{package.__name__}.pa128.score_decode", qli_scores=score)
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
        for name in (module_name, f"{package.__name__}.pa128", f"{package.__name__}.launch"):
            sys.modules.pop(name, None)


def _run(operator, batch, pages=2, **kwargs):
    rows = 6 * batch
    q = torch.empty((rows, 32, 128), dtype=torch.uint8)
    k = torch.empty((pages, 128, 1, 128), dtype=torch.uint8)
    weights = torch.empty((rows, 32), dtype=torch.float32)
    sq = torch.empty((rows, 32, 4), dtype=torch.uint8)
    sk = torch.empty((pages, 128, 4), dtype=torch.uint8)
    table = torch.zeros((batch, pages), dtype=torch.int32)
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
