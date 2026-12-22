# SPDX-License-Identifier: Apache-2.0
"""Check QSFA cache hits without importing the NPU runtime."""

import struct
import sys
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import pytest


class _Tensor:
    device = SimpleNamespace(type="npu")
    layout = object()
    requires_grad = False

    def __init__(self, ptr, size=64):
        self.ptr = ptr
        self.size = size

    def data_ptr(self):
        return self.ptr

    def numel(self):
        return self.size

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
    catlass.tla = SimpleNamespace(arch=SimpleNamespace(RowMajor=object()), Int32=int, Float32=float)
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
        ("2.3.1.dev20261201", True, True),
        ("2.3.1.dev20261202", True, False),
        ("2.3.1", True, False),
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


@dataclass(frozen=True)
class _Module:
    execution_args: object


def _compiled(n, pack):
    runs = tuple(SimpleNamespace(logical_index=i, start=i * 24, value_indices=None) for i in range(n))
    binder = SimpleNamespace(
        abi_packer=SimpleNamespace(memref_runs=runs), generate_launch_payload=Mock(side_effect=pack)
    )
    compiled = Mock(execution_args=binder)
    compiled._get_executor.return_value = SimpleNamespace(jit_module=_Module(binder))
    return compiled


@pytest.mark.parametrize("n", [5, 11])
def test_payload_reuses_template_and_rebinds_each_pointer(n):
    launch, submit = _load("2.3.1.dev20261201")

    def scalars(pages):
        if n == 5:
            return submit.page_scalars(1280, 640, 80, pages)
        return submit.attention_scalars(0.0625, 1280, 2, 640, pages, 80)

    def pack(args):
        descriptors = b"".join(
            struct.pack("<QQQ", *b.build_memref_launch_fields()[:2], b.tensor.numel()) for b in args[:n]
        )
        return descriptors + struct.pack("<4i" if n == 5 else "<f5i", *args[n:])

    compiled = _compiled(n, pack)
    cache = {"kernel": (compiled, launch.warm_binding)}

    def run(base, size, pages):
        tensors = tuple(_Tensor(base + i * 16, size) for i in range(n))
        args = scalars(pages)
        executor, (payload,) = submit.launch_args(cache, "kernel", None, tensors, args, (), "arch")
        assert executor is not compiled
        assert type(payload) is bytes
        assert executor.jit_module.execution_args.generate_launch_payload((payload,)) == pack(
            tuple(map(launch.FlatBinding, tensors)) + args
        )
        return payload

    first = run(128, 64, 80)
    assert run(256, 64, 80) != first
    assert run(128, 64, 80) == first
    binder = compiled.execution_args
    assert binder.generate_launch_payload.call_count == 1
    assert run(128, 64, 640) != first
    assert run(128, 128, 80) != first
    assert binder.generate_launch_payload.call_count == 3
    assert compiled._get_executor().jit_module.execution_args is binder
    for pages in range(1, 40):
        run(512, 64, pages)
    assert len(submit._PLANS[compiled].shapes) <= submit._MAX_SHAPES
    assert run(128, 64, 80) == first


def test_attention_scalar_cache_distinguishes_scale_bits_and_extents():
    _, submit = _load("2.3.1.dev20261201")
    args = (1280, 2, 640, 640, 80)
    zero = submit.attention_scalars(0.0, *args)
    assert zero is submit.attention_scalars(0.0, *args)
    assert zero is not submit.attention_scalars(-0.0, *args)
    assert zero is not submit.attention_scalars(0.125, *args)
    for i in range(len(args)):
        changed = (*args[:i], args[i] + 1, *args[i + 1 :])
        assert zero is not submit.attention_scalars(0.0, *changed)


@pytest.mark.parametrize("offset", [-1, 0, 16])
def test_incompatible_payload_falls_back_to_flat_bindings(offset):
    launch, submit = _load("2.3.1.dev20261201")
    compiled = _compiled(1, lambda args: bytes(16))
    compiled.execution_args.abi_packer.memref_runs[0].start = offset
    cache = {"key": (compiled, launch.warm_binding)}
    tensor = _Tensor(128)
    executor, args = submit.launch_args(cache, "key", None, (tensor,), (1,), (), "arch")
    assert executor is compiled and args[0].tensor is tensor and args[1] == 1
    tensor.requires_grad = True
    executor, args = submit.launch_args(cache, "key", None, (tensor,), (1,), (), "arch")
    assert executor is compiled and args[0] is launch.from_dlpack.return_value.mark_layout_dynamic.return_value
