# SPDX-License-Identifier: Apache-2.0
"""GLM MLA graph bindings. No compilation, allocation of graphs or CPU reads during forward."""

from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field

import torch
import torch_npu
from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import get_forward_context
from vllm.logger import logger

from vllm_ascend.attention.glm54_sparse_decode import _is_eager_npu
from vllm_ascend.utils import weak_ref_tensors

PREFILL_ROWS = 2048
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
    segment: "PrefillSegment | None" = None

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
        and binding.segment is None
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


def quantize_mla(hidden):
    token_x, ds = torch_npu.npu_dynamic_mx_quant(hidden, dst_type=torch.float8_e4m3fn)
    return token_x, ds.reshape(token_x.shape[0], -1).view(torch.float8_e8m0fnu)


class PrefillWorkspace:
    """One serial PCP worker stream owns the bucket's input slots and graph pool."""

    def __init__(self, device):
        self.pool = torch.npu.graph_pool_handle()
        self.capture_stream = torch.npu.Stream(device=device)
        self.replay_stream = None
        self.hidden = torch.zeros((PREFILL_ROWS, 6144), dtype=torch.bfloat16, device=device)
        self.sin = torch.zeros((PREFILL_ROWS, 64), dtype=torch.bfloat16, device=device)
        self.cos = torch.ones_like(self.sin)
        self.slots = torch.full((PREFILL_ROWS,), -1, dtype=torch.int32, device=device)


class PrefillSegment:
    """Only local MX quantization and Prolog. All collectives stay outside."""

    def __init__(self, workspace, run, args, layout):
        from vllm_ascend.attention.glm54_mla_prolog import launch_mla

        self.workspace = workspace
        self.graph = torch.npu.NPUGraph()
        self.replays = 0
        # Save the external weights and cache backing the graph, including
        # the empty RoPE cache. The T=1 compile-only inputs are not replayed.
        self.fixed = args[1:7], args[9:11], args[13:]
        with torch.npu.graph(self.graph, pool=workspace.pool, stream=workspace.capture_stream):
            x, ds = quantize_mla(workspace.hidden)
            call = (
                x,
                *self.fixed[0],
                workspace.sin,
                workspace.cos,
                *self.fixed[1],
                workspace.slots,
                ds,
                *self.fixed[2],
            )
            # Keep non-owning output views as in ACLGraphWrapper. Holding the
            # packed 144 MiB Q for every layer would defeat graph-pool reuse.
            self.outputs = weak_ref_tensors(launch_mla(run, call, layout))

    def replay(self, hidden, sin, cos, slots):
        ws = self.workspace
        stream = torch.npu.current_stream(hidden.device)
        if ws.replay_stream is None:
            ws.replay_stream = stream
        if ws.replay_stream != stream:
            return None
        for target, source in ((ws.hidden, hidden), (ws.sin, sin), (ws.cos, cos), (ws.slots, slots)):
            target.copy_(source)
        self.graph.replay()
        self.replays += 1
        return self.outputs


def try_prefill_graph(owner, hidden, sin, cos, slots, cache, common, scales, metadata):
    binding = getattr(owner, "_flashinfer_mla_graph", None)
    if not isinstance(binding, MlaBinding) or binding.segment is None:
        return None
    if (
        not binding.session.valid
        or owner.rl_weight_update_enabled
        or hidden.shape != (PREFILL_ROWS, 6144)
        or hidden.dtype != torch.bfloat16
        or metadata is None
        or metadata.num_prefills != 1
        or metadata.num_decode_tokens != 0
        or metadata.num_input_tokens != PREFILL_ROWS
        or metadata.num_actual_tokens != PREFILL_ROWS
        or slots is not metadata.pcp_prolog_local_slots
        or slots.shape != (PREFILL_ROWS,)
        or slots.dtype not in (torch.int32, torch.int64)
        or sin is None
        or cos is None
        or sin.shape != (PREFILL_ROWS, 64)
        or cos.shape != sin.shape
        or sin.dtype != hidden.dtype
        or cos.dtype != hidden.dtype
        or any(t.device != hidden.device for t in (sin, cos, slots, cache))
        or getattr(owner, "hisparse_cache", None) is not None
        or not _is_eager_npu(hidden)
        or binding.key != binding_key(cache, common, scales, 1)
    ):
        return None
    return binding.segment.replay(hidden, sin, cos, slots)
