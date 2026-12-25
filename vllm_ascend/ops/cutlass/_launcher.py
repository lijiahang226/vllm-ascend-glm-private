# SPDX-License-Identifier: CANN-OFL-2.0
"""TorchNPU task queue from FlashInfer Ascend, built within the vLLM wheel."""

import os
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
from pathlib import Path
from threading import Lock

_launcher_lock = Lock()
_COMPILING = ContextVar("catlass_compile_only", default=False)


@contextmanager
def compile_only():
    """Build the normal kernel cache without enqueuing work on dummy inputs."""
    token = _COMPILING.set(True)
    try:
        yield
    finally:
        _COMPILING.reset(token)


@lru_cache(maxsize=1)
def _load_launcher():
    from torch.utils.cpp_extension import load
    from torch_npu.utils.cpp_extension import NpuExtension

    cann = Path(os.environ["ASCEND_HOME_PATH"])
    # PR 198 has a different launch ABI. Keep the local HiSparse extension
    # out of FlashInfer's module namespace without editing either kernel.
    ext = NpuExtension("_vllm_ascend_catlass_dsl_launcher", [str(Path(__file__).with_name("launcher.cpp"))])
    return load(
        name=ext.name,
        sources=ext.sources,
        extra_include_paths=[*ext.include_dirs, str(cann / "include")],
        extra_cflags=[
            "-O2", "-g0", "-fvisibility=hidden",
            "-D_flashinfer_catlass_dsl_launcher=TORCH_EXTENSION_NAME",
        ],
        extra_ldflags=[*(f"-L{path}" for path in ext.library_dirs), f"-L{cann}/lib64", "-ltorch_npu", "-lascendcl"],
        with_cuda=False,
    )


class PreparedLaunch:
    """Bind a compiled DSL kernel on the currently selected NPU device."""

    def __init__(self, compiled):
        module = compiled.jit_module
        config = module.print_config
        if (
            module.ub_dynamic_base >= 0
            or config.uses_scalar_print
            or config.uses_tensor_print
            or config.simt_print_formats is not None
            or config.print_argument_layout
        ):
            raise RuntimeError("CATLASS DSL queued launch requires static UB and no device printing")
        with _launcher_lock:
            self._launch = _load_launcher().launch
        # The pinned CATLASS DSL runtime lazily loads the binary per device.
        self._executor = compiled._get_executor()
        self._pack = compiled.execution_args.generate_launch_payload
        self._name = compiled.entrypoint

    def __call__(self, arguments, tensors, *, block_num):
        if _COMPILING.get():
            return
        self._launch(self._name, self._executor.function_handle, block_num, self._pack(arguments), tensors)
