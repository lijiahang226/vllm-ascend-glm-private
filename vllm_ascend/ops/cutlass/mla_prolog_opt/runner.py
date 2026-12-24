"""Bind dynamic MLA inputs and reuse compiled Ascend950 MIX launches.

The workspace lock covers all mutable bindings, including replay. Device
dependencies are local imports so catalog discovery works on CPU hosts.
"""

import weakref
from functools import wraps
from threading import RLock

from ..compiler import compile_with_cache_lock

_COMPILED = {}
_WORK = {}
_BOUND = {}
_MODEL_VIEWS = {}
_RUN_LOCK = RLock()
_PLAN = None


def _plan_signature(options, buffers):
    """Snapshot only versioned inputs. Inference tensors must always rebind."""
    import torch

    if any(torch.is_inference(buf) for buf in buffers):
        return None
    return options, tuple((weakref.ref(buf), buf._version, buf.data_ptr(), buf.shape, buf.dtype) for buf in buffers)


def _buffers_match(snapshot, buffers):
    """Avoid rebuilding all descriptors on a hit, including recycled addresses."""
    for buf, (ref, version, ptr, shape, dtype) in zip(buffers, snapshot, strict=True):
        if (
            ref() is not buf
            or buf._version != version
            or buf.data_ptr() != ptr
            or buf.shape != shape
            or buf.dtype != dtype
        ):
            return False
    return True


def _cube_count(device):
    import torch

    return max(1, int(torch.npu.get_device_properties(device).cube_core_num))


def _serialize_workspace(fn):
    @wraps(fn)
    def call(*args, **kwargs):
        with _RUN_LOCK:
            return fn(*args, **kwargs)

    return call


def _ws(name, shape, dtype, device):
    """Reuse one buffer per workspace. A shape change drops the previous buffer."""
    import torch

    shape = tuple(int(v) for v in shape)
    buf = _WORK.get(name)
    if buf is None or tuple(buf.shape) != shape or buf.dtype != dtype or buf.device != device:
        if buf is not None:
            ptr = int(buf.data_ptr())
            for key in [key for key in _BOUND if key[1] == ptr]:
                del _BOUND[key]
        buf = torch.empty(shape, dtype=dtype, device=device)
        _WORK[name] = buf
    return buf


def _cached(buf, kind, builder):
    key = (kind, int(buf.data_ptr()), tuple(int(v) for v in buf.shape), str(buf.dtype))
    found = _BOUND.get(key)
    if found is None:
        found = builder()
        _BOUND[key] = found
    return found


def _static(buf, element_type=None, layout_tag=None, origin_shape=None):
    """Bind compact storage before marking any runtime row dimensions."""
    from catlass import tla
    from catlass.tla.runtime import from_dlpack

    kwargs = {"layout_tag": tla.arch.RowMajor if layout_tag is None else layout_tag}
    if element_type is not None:
        kwargs["element_type"] = element_type
    if origin_shape is not None:
        kwargs["origin_shape"] = origin_shape
    return from_dlpack(buf if buf.is_contiguous() else buf.contiguous(), **kwargs)


def _static_fp8(buf):
    import torch
    from catlass import tla

    buf = buf.contiguous()
    return _static(buf.view(torch.uint8), tla.Float8E4M3FN, origin_shape=tuple(buf.shape))


def _model_view(buf, role, build):
    """Reuse only zero-copy weight and gamma views across token lengths and layers."""
    import torch
    import torch_npu

    if not buf.is_contiguous():
        return build(buf)
    key = (role, id(buf))
    version = None if torch.is_inference(buf) else buf._version
    stamp = (buf.data_ptr(), buf.shape, buf.stride(), buf.dtype, buf.device, torch_npu.get_npu_format(buf), version)
    found = _MODEL_VIEWS.get(key)
    if found is not None and found[0]() is buf and found[1] == stamp:
        return found[2]

    def release(ref):
        with _RUN_LOCK:
            entry = _MODEL_VIEWS.get(key)
            if entry is not None and entry[0] is ref:
                del _MODEL_VIEWS[key]

    # DLPack retains its producer. Detach the view so the cache does not own
    # the original tensor and its weakref can expire when a layer is unloaded.
    view = build(buf.detach())
    _MODEL_VIEWS[key] = (weakref.ref(buf, release), stamp, view)
    return view


def _weight_binding(weight, k, n, layout):
    import torch
    import torch_npu
    from catlass import tla
    from catlass.tla.runtime import from_dlpack

    if not layout:
        return _model_view(weight, "weight_nd", _static_fp8)

    def bind_nz(weight):
        raw = weight.view(torch.uint8)
        if weight.ndim == 2:
            if torch_npu.get_npu_format(weight) != 29 or tuple(weight.shape) != (k, n):
                raise ValueError("NZ weight must be format 29 with logical shape (K, N)")
            raw = torch.utils.dlpack.from_dlpack(torch.utils.dlpack.to_dlpack(raw))
            if raw.data_ptr() != weight.data_ptr():
                raise RuntimeError("NZ weight requires a zero-copy DLPack view")
        elif tuple(weight.shape) != (n // 32, k // 16, 16, 32) or not weight.is_contiguous():
            raise ValueError("packed NZ weight must be contiguous with shape (N/32, K/16, 16, 32)")
        packed = raw.as_strided((n // 32, k * 32), (k * 32, 1))
        return from_dlpack(packed, layout_tag=tla.arch.RowMajor, element_type=tla.Float8E4M3FN)

    return _model_view(weight, ("weight_nz", k, n), bind_nz)


_SCALE = {}


def _prepare_scale_a(scale):
    # Even-group padding stays on the device. A CPU round trip dominated run().
    import torch

    bits = scale.detach().view(torch.uint8)
    if bits.shape[1] % 2:
        bits = torch.nn.functional.pad(bits, (0, 1), value=127)
    # Keep the full (possibly padded) storage alive behind the base view.
    return bits.contiguous()[:1]


def _prepare_scale_b(scale_nk):
    import torch

    bits = scale_nk.detach().view(torch.uint8).transpose(0, 1).contiguous()
    if bits.shape[0] % 2:
        bits = torch.nn.functional.pad(bits, (0, 0, 0, 1), value=127)
    groups, cols = int(bits.shape[0]), int(bits.shape[1])
    return bits.view(groups // 2, 2, cols).permute(0, 2, 1).contiguous().reshape(groups, cols)


def _scale_binding(buf, kind, prepare):
    """Reuse one interleaved scale for this tensor object.

    A later call can reuse the same device address with a new tensor, so the
    key is the object plus _version, not the address.
    """
    import torch
    from catlass import tla

    if torch.is_inference(buf):
        bits = prepare(buf)
        return _static(bits, tla.Float8E8M0, origin_shape=tuple(bits.shape))
    key = (kind, id(buf))
    version = int(buf._version)
    found = _SCALE.get(key)
    if found is not None and found[0]() is buf and found[1] == version:
        return found[3]
    dead = [old for old, item in _SCALE.items() if item[0]() is None]
    for old in dead:
        del _SCALE[old]
    bits = prepare(buf)
    binding = _static(bits, tla.Float8E8M0, origin_shape=tuple(int(v) for v in bits.shape))
    _SCALE[key] = (weakref.ref(buf), version, bits, binding)
    return binding


def _bind_scale_inplace(scale):
    """Bind an E8M0 tensor in place. Scale A is not pair-interleaved."""
    import torch
    from catlass import tla

    bits = scale.view(torch.uint8)
    return _static(bits, tla.Float8E8M0, origin_shape=tuple(int(v) for v in scale.shape))


def _empty_query(tokens, heads, layout, device, head_major=0):
    import torch

    if int(head_major) == 1:
        query = torch.empty(heads, tokens, 576, dtype=torch.bfloat16, device=device)
        query_rope = torch.empty(0, dtype=torch.bfloat16, device=device)
    elif int(layout) == 1:
        query = torch.empty(tokens, heads, 576, dtype=torch.bfloat16, device=device)
        query_rope = torch.empty(0, dtype=torch.bfloat16, device=device)
    else:
        query = torch.empty(tokens, heads, 512, dtype=torch.bfloat16, device=device)
        query_rope = torch.empty(tokens, heads, 64, dtype=torch.bfloat16, device=device)
    return query, query_rope


def _query_head_major(query, query_rope, query_layout, out=None):
    """Concatenate NoPE/RoPE and transpose token/head axes to [N,T,576]."""
    import torch

    if int(query_layout) != 1:
        query = torch.cat((query, query_rope), dim=-1)
    query = query.transpose(0, 1).contiguous()
    if out is None:
        out = query
    else:
        out.copy_(query)
    return out, torch.empty(0, dtype=torch.bfloat16, device=out.device)


def _launch_bound(plan, device):
    import torch

    plan[1](*plan[2], block_num=plan[3])
    torch.npu.synchronize(device)
    outputs = plan[4]
    kernel_query, kernel_rope, query_layout, query_head_major = plan[5]
    if int(query_head_major) == 1:
        _query_head_major(kernel_query, kernel_rope, query_layout, out=outputs[0])
    return outputs


@_serialize_workspace
def replay_if_bound(buffers, previous_query):
    """Replay only the exact plan admitted by the caller for the same attributes."""
    plan = _PLAN
    if plan is None or plan[0] is None or plan[4][0] is not previous_query:
        return None
    if _buffers_match(plan[0][1], buffers) and buffers[9].is_contiguous():
        return _launch_bound(plan, buffers[0].device)
    return None


@_serialize_workspace
def run(
    token_x,
    weight_dq,
    weight_uq_qr,
    weight_uk,
    weight_dkv_kr,
    gamma_cq,
    gamma_ckv,
    rope_sin,
    rope_cos,
    kv_cache,
    kr_cache,
    cache_index,
    scale_x,
    scale_w_dq,
    scale_w_uq_qr,
    scale_w_dkv_kr,
    eps_cq=1e-5,
    eps_ckv=1e-5,
    qc_qr_scale=1.0,
    kc_scale=1.0,
    query_layout=0,
    weight_layout=0,
    query_head_major=0,
    *,
    compile_only=False,
):
    """Compile once per device, model geometry and layout. T and cache capacity are runtime extents."""
    global _PLAN
    device = token_x.device
    buffers = (
        token_x,
        weight_dq,
        weight_uq_qr,
        weight_uk,
        weight_dkv_kr,
        gamma_cq,
        gamma_ckv,
        rope_sin,
        rope_cos,
        kv_cache,
        kr_cache,
        cache_index,
        scale_x,
        scale_w_dq,
        scale_w_uq_qr,
        scale_w_dkv_kr,
    )
    options = (
        int(query_layout),
        int(weight_layout),
        int(query_head_major),
        float(eps_cq),
        float(eps_ckv),
        float(qc_qr_scale),
        float(kc_scale),
    )
    # Only the concrete launch plan depends on the input objects and T.
    # A miss rebuilds the views and reuses the same compiled kernel.
    plan = _PLAN
    if (
        plan is not None
        and plan[0] is not None
        and plan[0][0] == options
        and _buffers_match(plan[0][1], buffers)
        and kv_cache.is_contiguous()
    ):
        if compile_only:
            return None
        return _launch_bound(plan, device)

    import torch

    from .kernels import _CACHE, _D192, _DCP, _GENERIC, _KR, _KV, _LTP, mla_prolog_kernel

    tokens = int(token_x.shape[0])
    hidden = int(token_x.shape[1])
    low_rank = int(gamma_cq.shape[0])
    heads, head_dim, kv_dim = (int(v) for v in weight_uk.shape)
    if low_rank % 32 != 0 or hidden % 32 != 0:
        raise RuntimeError("MX groups must be even")
    if tokens > 0:
        if (
            tuple(rope_sin.shape) != (tokens, _KR)
            or tuple(rope_cos.shape) != (tokens, _KR)
            or tuple(scale_x.shape) != (tokens, hidden // 32)
            or tuple(cache_index.shape) != (tokens,)
        ):
            raise ValueError("RoPE, input scale and cache_index must match the token rows")
        if kv_cache.shape[-1] != _CACHE or kv_cache.element_size() != 1:
            raise ValueError("expected 656 bytes per packed cache slot")
    empty = torch.empty(0, dtype=torch.float32, device=device)
    if tokens == 0:
        if compile_only:
            raise ValueError("compile_only requires a nonempty example")
        query, query_rope = _empty_query(0, heads, query_layout, device, query_head_major)
        query_norm = torch.empty(0, low_rank, dtype=torch.float8_e4m3fn, device=device)
        norm_scale = torch.empty(0, low_rank // 32, dtype=torch.float8_e8m0fnu, device=device)
        return query, query_rope, kv_cache, kr_cache, empty, query_norm, norm_scale

    sig = _plan_signature(options, buffers)
    _PLAN = None
    _BOUND.clear()
    block_num = _cube_count(device)
    family = _GENERIC
    if block_num == 32 and (hidden, low_rank, head_dim, kv_dim) == (7168, 1536, 128, 512):
        family = {12: _DCP, 96: _LTP}.get(heads, _GENERIC)
    if (
        block_num == 32
        and int(query_layout) == 0
        and (hidden, low_rank, heads, head_dim, kv_dim) == (6144, 2048, 64, 192, 512)
    ):
        family = _D192
    # Split-K changes the row widths. Pass flat dynamic storage and recover the
    # logical row views in the matching device branch.
    split_cq = family in (_DCP, _LTP) and tokens <= 256
    split_h_cq = family == _D192 and tokens <= 8
    mm1 = _ws("mm1", (tokens * low_rank * (2 if split_cq or split_h_cq else 1),), torch.float32, device)
    mm2 = _ws("mm2", (tokens * (_KV + _KR) * (2 if split_cq else 1),), torch.float32, device)
    mm3 = _ws("mm3", (tokens, heads * (head_dim + _KR)), torch.bfloat16, device)
    query_norm = torch.empty((tokens, low_rank), dtype=torch.float8_e4m3fn, device=device)
    norm_scale = torch.empty((tokens, low_rank // 32), dtype=torch.float8_e8m0fnu, device=device)
    # The kernel writes only the indexed slots. Untouched rows stay as the caller left them.
    updated = kv_cache if kv_cache.is_contiguous() else kv_cache.contiguous()
    if int(query_layout) == 1:
        query = torch.empty((tokens, heads, _KV + _KR), dtype=torch.bfloat16, device=device)
        query_rope = torch.empty(0, dtype=torch.bfloat16, device=device)
        rope_out = query.view(tokens, heads * query.shape[-1])
    else:
        query = torch.empty((tokens, heads, kv_dim), dtype=torch.bfloat16, device=device)
        query_rope = torch.empty((tokens, heads, _KR), dtype=torch.bfloat16, device=device)
        rope_out = query_rope.view(tokens, heads * _KR)
    query_flat = query.view(tokens, heads * query.shape[-1])
    scalars = _ws("scalars", (8,), torch.float32, device)
    params = torch.tensor(
        [float(eps_cq), float(eps_ckv), float(qc_qr_scale), float(kc_scale), 1.0 / low_rank, 1.0 / _KV, 0, 0],
        dtype=torch.float32,
        device="cpu",
    )
    extents = params.view(torch.int32)
    extents[6] = tokens
    extents[7] = updated.numel() // _CACHE
    scalars.copy_(params)
    if cache_index.dtype == torch.int32 and cache_index.is_contiguous():
        index32 = cache_index
    else:
        index32 = _ws("index32", tuple(cache_index.shape), torch.int32, device)
        index32.copy_(cache_index)
    cache_storage = updated.view(torch.uint8).view(-1, _CACHE)
    # Bind a single row to give CATLASS a fixed layout and GM base pointer.
    # Compact any strided input before slicing so all rows share that storage.
    # Rebuild full views from the two extents in the norm parameter buffer.
    bound = (
        _cached(token_x, "fp8", lambda: _static_fp8(token_x.contiguous()[:1])),
        _weight_binding(weight_dq, hidden, low_rank, weight_layout),
        _weight_binding(weight_dkv_kr, hidden, _KV + _KR, weight_layout),
        _weight_binding(weight_uq_qr, low_rank, heads * (head_dim + _KR), weight_layout),
        _model_view(weight_uk, "uk", lambda t: _static(t.reshape(heads * head_dim, kv_dim))),
        _scale_binding(scale_x, "a", _prepare_scale_a),
        _scale_binding(scale_w_dq, "bdq", _prepare_scale_b),
        _scale_binding(scale_w_dkv_kr, "bdkv", _prepare_scale_b),
        _scale_binding(scale_w_uq_qr, "buq", _prepare_scale_b),
        _model_view(gamma_cq, "gamma", _static),
        _model_view(gamma_ckv, "gamma", _static),
        _cached(rope_sin, "nd", lambda: _static(rope_sin.contiguous()[:1])),
        _cached(rope_cos, "nd", lambda: _static(rope_cos.contiguous()[:1])),
        _cached(index32, "nd", lambda: _static(index32[:1])),
        _cached(scalars, "nd", lambda: _static(scalars)),
        _cached(mm1, "nd", lambda: _static(mm1[:1])),
        _cached(mm2, "nd", lambda: _static(mm2[:1])),
        _cached(mm3, "nd", lambda: _static(mm3[:1])),
        _cached(query_flat, "nd", lambda: _static(query_flat[:1])),
        _cached(rope_out, "nd", lambda: _static(rope_out[:1])),
        _cached(query_norm, "fp8", lambda: _static_fp8(query_norm[:1])),
        _cached(norm_scale, "e8", lambda: _bind_scale_inplace(norm_scale[:1])),
        _cached(cache_storage, "cache", lambda: _static(cache_storage[:1])),
    )
    launch_key = (
        device,
        block_num,
        hidden,
        low_rank,
        heads,
        head_dim,
        kv_dim,
        int(query_layout),
        int(weight_layout),
        weight_uk.dtype,
        gamma_cq.dtype,
        gamma_ckv.dtype,
        rope_sin.dtype,
        rope_cos.dtype,
    )
    artifact = _COMPILED.get(launch_key)
    if artifact is None:
        artifact = compile_with_cache_lock(
            mla_prolog_kernel,
            *bound,
            family,
            low_rank,
            mm3.shape[1],
            rope_out.shape[1],
            bool(weight_layout),
            options="--npu-arch 3510",
        )
        _COMPILED[launch_key] = artifact
    if compile_only:
        return None
    artifact(*bound, block_num=block_num)
    torch.npu.synchronize(device)
    if updated is not kv_cache:
        kv_cache.view(torch.uint8).copy_(updated.view(torch.uint8))
        torch.npu.synchronize(device)
    kernel_query, kernel_rope = query, query_rope
    if int(query_head_major) == 1:
        query, query_rope = _query_head_major(kernel_query, kernel_rope, query_layout)
    outputs = (query, query_rope, kv_cache, kr_cache, empty, query_norm, norm_scale)
    _PLAN = (sig, artifact, bound, block_num, outputs, (kernel_query, kernel_rope, query_layout, query_head_major))
    return outputs


class MlaPrologRunner:
    """Registry adapter for the same serialized launch and replay paths."""

    def __init__(self, descriptor):
        self.kernel_id = descriptor.kernel_id

    def __call__(self, *args, **kwargs):
        try:
            return run(*args, **kwargs)
        except ModuleNotFoundError as error:
            if error.name != "catlass":
                raise
            raise RuntimeError("MLA Prolog requires ascend-catlass. Install the 'catlass-dsl' extra.") from error

    def replay(self, tensors, previous_query):
        return replay_if_bound(tensors, previous_query)
