# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Load the bundled DeepGEMM-Ascend extension on demand."""

import importlib
import importlib.util
import inspect
import os
import sys
from functools import cache
from pathlib import Path

from vllm.logger import logger

_BUNDLED = "vllm_ascend.third_party.deep_gemm"


@cache
def has_bundled_deepgemm() -> bool:
    """Check optional runtime packages without registering a native extension."""
    return importlib.util.find_spec(_BUNDLED) is not None


def get_megamoe_num_cores() -> int:
    """Local limit for the initial symmetric buffer registration."""
    return _load_deepgemm()[1]


def load_deepgemm():
    """Return the bundled module without changing global DeepGEMM settings."""
    return _load_deepgemm()[0]


@cache
def _load_deepgemm():
    """Resolve once after device binding and before any weight conversion."""
    import torch_npu
    from vllm import envs as vllm_envs

    from vllm_ascend import envs

    requested = envs.VLLM_ASCEND_DEEPINFER_NUM_AICORES or "auto"
    if requested != "auto" and not (requested.isascii() and requested.isdecimal() and int(requested) > 0):
        raise ValueError(f"VLLM_ASCEND_DEEPINFER_NUM_AICORES must be auto or a positive integer, got {requested!r}")
    properties = torch_npu.npu.get_device_properties(torch_npu.npu.current_device())
    available = getattr(properties, "cube_core_num", None)
    if available is not None and available <= 0:
        raise RuntimeError(f"Invalid Ascend Cube core count {available}")
    if requested != "auto" and available is not None and int(requested) > available:
        raise RuntimeError(
            f"DeepInfer MegaMoE requested {requested} AI cores but only {available} Cube cores are available"
        )
    # Both forks register global pybind11 types. Do not load two extensions
    # into one process, even if the other package also targets NPU.
    if "deep_gemm" in sys.modules:
        raise RuntimeError("An external deep_gemm is already loaded; the bundled Ascend backend is required")
    if not os.environ.get("DG_JIT_CACHE_DIR") and not os.environ.get("DJ_JIT_CACHE_DIR"):
        cache_dir = Path(vllm_envs.VLLM_CACHE_ROOT) / "deep_gemm" / "ascend"
        cache_dir.mkdir(parents=True, exist_ok=True)
        os.environ["DG_JIT_CACHE_DIR"] = str(cache_dir)
    try:
        module = importlib.import_module(_BUNDLED)
    except ModuleNotFoundError as exc:
        if exc.name == "tilelang":
            raise RuntimeError("Install vllm-ascend[deepgemm] to provide DeepGEMM's TileLang dependency.") from exc
        if exc.name is None or not _BUNDLED.startswith(exc.name):
            raise
        raise RuntimeError(
            "Ascend DeepGEMM was not built. Reinstall vLLM Ascend with its Ascend 950 native backend."
        ) from exc
    if "cann_compatible" not in inspect.signature(module.fp8_fp4_mega_moe).parameters or "cann_compatible" not in (
        module._C.fp8_fp4_mega_moe.__doc__ or ""
    ):
        raise RuntimeError("Bundled DeepGEMM lacks the W8A8 extension; rebuild vLLM Ascend for Ascend 950.")
    if (
        not hasattr(module._C, "get_mega_moe_core_limit")
        or "num_ai_cores" not in inspect.signature(module.SymmBuffer).parameters
    ):
        raise RuntimeError("Bundled DeepGEMM lacks dynamic num_ai_cores support; rebuild vLLM Ascend for Ascend 950.")
    # ACL also checks the two vector cores per Cube needed by the mixed kernel.
    limit = module._C.get_mega_moe_core_limit()
    if available is not None:
        limit = min(limit, available)
    if limit <= 0:
        raise RuntimeError("No AI cores available for DeepInfer MegaMoE")
    cores = limit if requested == "auto" else int(requested)
    if cores > limit:
        raise RuntimeError(f"DeepInfer MegaMoE requested {cores} AI cores but DeepGEMM allows only {limit}")
    logger.info(
        "Loaded bundled NPU DeepGEMM %s from %s, local MegaMoE AI cores=%d", module.__version__, module.__file__, cores
    )
    return module, cores
