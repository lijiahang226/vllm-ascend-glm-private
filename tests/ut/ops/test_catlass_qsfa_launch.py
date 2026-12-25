# SPDX-License-Identifier: Apache-2.0
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.ops.cutlass import _launcher
from vllm_ascend.ops.cutlass import quant_lightning_indexer as qli


def test_local_extension_does_not_reuse_flashinfer_launcher(monkeypatch):
    upstream_name = "_flashinfer_catlass_dsl_launcher"
    monkeypatch.setenv("ASCEND_HOME_PATH", "/opt/ascend")
    monkeypatch.setitem(sys.modules, upstream_name, SimpleNamespace(launch=Mock()))

    def ext(name, sources):
        return SimpleNamespace(name=name, sources=sources, include_dirs=[], library_dirs=[])

    monkeypatch.setitem(sys.modules, "torch_npu.utils.cpp_extension", SimpleNamespace(NpuExtension=ext))
    load = Mock()
    monkeypatch.setitem(sys.modules, "torch.utils.cpp_extension", SimpleNamespace(load=load))
    _launcher._load_launcher.__wrapped__()
    kwargs = load.call_args.kwargs
    assert kwargs["name"] != upstream_name
    assert f"-D{upstream_name}=TORCH_EXTENSION_NAME" in kwargs["extra_cflags"]


def test_compile_only_never_queues_dummy_packets(monkeypatch):
    launch, pack = Mock(), Mock(return_value=b"payload")
    monkeypatch.setattr(_launcher, "_load_launcher", lambda: SimpleNamespace(launch=launch))
    config = SimpleNamespace(
        uses_scalar_print=False, uses_tensor_print=False, simt_print_formats=None, print_argument_layout=False
    )
    compiled = SimpleNamespace(
        jit_module=SimpleNamespace(ub_dynamic_base=-1, print_config=config),
        execution_args=SimpleNamespace(generate_launch_payload=pack),
        entrypoint="online_attention_kernel",
        _get_executor=lambda: SimpleNamespace(function_handle=39),
    )
    submit = _launcher.PreparedLaunch(compiled)
    with pytest.raises(ValueError), _launcher.compile_only():
        with _launcher.compile_only():
            submit((1,), (), block_num=4)
        submit((2,), (), block_num=4)
        raise ValueError
    launch.assert_not_called()
    pack.assert_not_called()
    submit((3,), (), block_num=4)
    pack.assert_called_once_with((3,))
    launch.assert_called_once_with("online_attention_kernel", 39, 4, b"payload", ())


@pytest.mark.parametrize("pages", [4, 128, 1024, 8192])
def test_qli_warmup_uses_the_inference_runner(monkeypatch, pages):
    calls = []

    def runner(*args, **kwargs):
        assert _launcher._COMPILING.get()
        calls.append((args[0].shape[0], args[7].shape[1]))

    monkeypatch.setattr(qli, "_runner", lambda: runner)
    key = torch.empty(8, 128, 1, 128, dtype=torch.float8_e4m3fn, device="meta")
    scale = torch.empty(8, 128, 1, 2, 2, dtype=torch.float8_e8m0fnu, device="meta")
    count = qli.warmup(key, scale, pages * 128, (1, 6, 4096))
    assert set(calls) == {(rows, width) for rows in (1, 6, 4096) for width in (pages, min(128, pages))}
    assert count == len(calls)
    assert not _launcher._COMPILING.get()
    assert qli.warmup(key[:, :64], scale, 512, (1,)) == 0
