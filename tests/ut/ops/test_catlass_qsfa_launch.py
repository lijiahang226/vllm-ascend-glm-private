# SPDX-License-Identifier: Apache-2.0
"""Check QSFA cache hits without importing the NPU runtime."""

import sys
from importlib import import_module
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import pytest


class _Tensor:
    device = SimpleNamespace(type="npu")
    layout = object()
    requires_grad = False

    def __init__(self, ptr):
        self.ptr = ptr

    def data_ptr(self):
        return self.ptr

    def numel(self):
        return 64

    def is_contiguous(self):
        return True

    def is_conj(self):
        return False

    def is_neg(self):
        return False


def _load(version, *, metadata=False):
    # Load a fresh pair for each version without touching the model's module caches.
    package = ModuleType("_test_qsfa")
    package.__path__ = [str(Path(__file__).resolve().parents[3] / "vllm_ascend/ops/cutlass/qsfa/updated")]
    catlass = ModuleType("catlass")
    if not metadata:
        catlass.__version__ = version
    catlass.tla = SimpleNamespace(arch=SimpleNamespace(RowMajor=object()))
    runtime = SimpleNamespace(from_dlpack=Mock())
    compiler = SimpleNamespace(compile_with_cache_lock=Mock(return_value=object()))
    modules = {
        package.__name__: package,
        "catlass": catlass,
        "catlass.tla": catlass.tla,
        "catlass.tla.runtime": runtime,
        "torch": SimpleNamespace(Tensor=_Tensor, strided=_Tensor.layout),
        "torch_npu": SimpleNamespace(get_npu_format=lambda tensor: 2),
        "vllm_ascend.ops.cutlass.compiler": compiler,
    }
    with patch.dict(sys.modules, modules), patch("importlib.metadata.version", return_value=version):
        return import_module("_test_qsfa.qsfa_launch"), import_module("_test_qsfa.qsfa_submit")


@pytest.mark.parametrize(
    "version,flat,payload",
    [
        ("2.2.1", True, True),
        ("2.2.2", False, False),
        ("2.3.0", True, False),
        ("2.3.1.dev20261201", True, False),
        ("2.4.0", False, False),
        ("unknown", False, False),
    ],
)
def test_qsfa_cache_hit(version, flat, payload):
    launch, submit = _load(version)
    typed = launch.from_dlpack.return_value.mark_layout_dynamic.return_value
    typed.build_memref_launch_fields.return_value = (128, 128, 0, 64, 1, 1, 1, 1, 1, 1, 1, 64, 1)
    cache = {}
    kernel = object()
    with patch.object(submit, "_Plan", side_effect=AttributeError) as plan:
        executor, cold = submit.launch_args(cache, "key", kernel, (_Tensor(128),), (7,), (), "arch")
        cached, warm = submit.launch_args(cache, "key", kernel, (_Tensor(256),), (7,), (), "arch")
    assert executor is cached
    assert cold == (typed, 7)
    assert warm[1] == 7
    assert plan.call_count == int(payload)
    if flat:
        launch.from_dlpack.assert_called_once()
        assert isinstance(warm[0], launch.FlatBinding)
        assert warm[0].build_memref_launch_fields()[:2] == (256, 256)
    else:
        assert warm[0] is typed
        assert launch.from_dlpack.call_count == 2


def test_qsfa_metadata_version_with_incompatible_fields():
    launch, _ = _load("2.3.1", metadata=True)
    typed = launch.from_dlpack.return_value.mark_layout_dynamic.return_value
    typed.build_memref_launch_fields.return_value = (0,)
    args = ({}, "key", object(), (_Tensor(128),), (), (), "arch")
    launch.launch_args(*args)
    _, warm = launch.launch_args(*args)
    typed.build_memref_launch_fields.assert_called_once()
    assert warm == (typed,)
    assert launch.from_dlpack.call_count == 2
