# SPDX-License-Identifier: Apache-2.0
"""GLM decode MLA graph bindings. No compilation, allocation of graphs or CPU reads during forward."""

from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field

import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import get_forward_context
from vllm.logger import logger

# Only the target worker's capture_model call sets this. V2 reports NONE
# during both its warm forward and the actual recording.
_FULL_CAPTURE: ContextVar["MlaSession | None"] = ContextVar("mla_full_capture", default=None)


@dataclass
class MlaSession:
    rank: int
    buckets: frozenset[int]
    valid: bool = True
    routes: Counter = field(default_factory=Counter)
    layers: list = field(default_factory=list)

    def check(self):
        if not self.valid:
            raise RuntimeError("MLA weights or KV storage changed. Rewarm and recapture the model before replay.")


@contextmanager
def mla_capture(session):
    token = _FULL_CAPTURE.set(session)
    try:
        yield
    finally:
        _FULL_CAPTURE.reset(token)
        if session is not None:
            logger.info(
                "FlashInfer MLA rank=%s FULL routes (rows, recording, layout, backend)=%s",
                session.rank,
                dict(session.routes),
            )


def capture_session():
    return _FULL_CAPTURE.get()


def full_graph_requested(owner):
    # A NONE warmup is eligible only inside the explicitly scoped target capture.
    if capture_session() is None and getattr(owner, "_flashinfer_mla_graph", None) is None:
        return False
    mode = get_forward_context().cudagraph_runtime_mode
    return mode == CUDAGraphMode.FULL or (mode == CUDAGraphMode.NONE and capture_session() is not None)


def _storage(tensor):
    if tensor is None:
        return None
    return tensor.data_ptr(), tensor.device, tensor.dtype, tuple(tensor.shape), tensor.stride()


def binding_key(cache, common, scales, layout):
    # Scale and gamma views are recreated by SFA. Compare storage, not Python
    # object identity. The epoch is retired before repacking even at equal addresses.
    weights = ("weight_dq", "weight_uq_qr", "weight_uk", "weight_dkv_kr", "rmsnorm_gamma_cq", "rmsnorm_gamma_ckv")
    names = ("dequant_scale_w_dq", "dequant_scale_w_uq_qr", "dequant_scale_w_dkv_kr")
    return (
        layout,
        _storage(cache),
        tuple(_storage(common[k]) for k in weights),
        tuple(_storage(scales[k]) for k in names),
        common["rmsnorm_epsilon_cq"],
        common["rmsnorm_epsilon_ckv"],
    )


@dataclass
class MlaBinding:
    session: MlaSession
    key: tuple
    layout: int
    kernel: object

    def record(self, owner, rows, recording):
        self.session.routes[rows, recording, self.layout, "flashinfer"] += 1
        logger.debug(
            "FlashInfer MLA rank=%s layer=%s rows=%s recording=%s layout=%s",
            self.session.rank,
            getattr(owner, "layer_name", None),
            rows,
            recording,
            self.layout,
        )


def invalidate_mla_graph(owner):
    binding = getattr(owner, "_flashinfer_mla_graph", None)
    if isinstance(binding, MlaBinding):
        binding.session.valid = False
    owner._flashinfer_mla_graph = None


def retire_mla_session(worker):
    session = getattr(worker, "_flashinfer_mla_session", None)
    if isinstance(session, MlaSession):
        session.valid = False
        for owner in session.layers:
            owner._flashinfer_mla_graph = None
        session.layers.clear()
        worker._flashinfer_mla_session = None


def matches_graph(owner, config, token_x, cache, common, scales):
    from vllm_ascend.attention.glm54_mla_prolog import _load_kernel, glm54_query_layout

    binding = getattr(owner, "_flashinfer_mla_graph", None)
    return (
        isinstance(binding, MlaBinding)
        and binding.session.valid
        and (capture_session() is None or capture_session() is binding.session)
        and config.model_config.hf_text_config.model_type == "glm_loop_text"
        and not getattr(owner, "_is_mtp_layer", False)
        and not getattr(owner, "rl_weight_update_enabled", False)
        and not getattr(get_forward_context(), "is_draft_model", False)
        and token_x.ndim == 2
        and token_x.shape[0] in binding.session.buckets
        and token_x.shape[1] == 6144
        and _load_kernel() is binding.kernel
        and binding.key == binding_key(cache, common, scales, glm54_query_layout(owner, 64))
    )


def record_native(owner, rows):
    session = capture_session()
    if session is not None:
        binding = getattr(owner, "_flashinfer_mla_graph", None)
        layout = binding.layout if isinstance(binding, MlaBinding) else None
        recording = torch.npu.is_current_stream_capturing()
        session.routes[rows, recording, layout, "native"] += 1
        logger.debug(
            "Native MLA rank=%s layer=%s rows=%s recording=%s",
            session.rank,
            getattr(owner, "layer_name", None),
            rows,
            recording,
        )
