# SPDX-License-Identifier: Apache-2.0

import torch
import torch.nn.functional as F

from vllm_ascend.hisparse.c8 import c8_storage_view, map_c8_physical_indices

_WINDOW = 128
_ROW_BYTES = 656
_HISTORY_WIDTHS = range(_WINDOW, 2048 + 1, _WINDOW)
# One 32-byte report from each of the two Vector cores.
_REPORT_WORDS = 16


def _window_rows(table, metadata, tokens, cache, *, num_pages):
    starts = metadata.query_start_loc
    lengths = metadata.seq_lens
    requests = metadata.req_id_per_token[:tokens]
    positions = metadata.positions[:tokens] if metadata.uses_pcp_sharded_layout else None
    inputs = (table, starts, lengths, requests, positions)
    key = (
        num_pages,
        tuple(
            (tensor.data_ptr(), tensor.shape, tensor.stride(), tensor.dtype) if tensor is not None else None
            for tensor in inputs
        ),
    )
    if key not in cache:
        rows = torch.arange(tokens, dtype=torch.int32, device=table.device)
        key_lengths = lengths[requests]
        if positions is None:
            positions = key_lengths - starts[requests + 1] + rows
        live = (rows < starts[-1]) & (key_lengths > 0) & (positions >= 0)
        offsets = torch.arange(1 - _WINDOW, 1, dtype=torch.int32, device=table.device)
        window_positions = positions[:, None].to(torch.int32) + offsets
        pages = window_positions // _WINDOW
        physical = table[requests[:, None], pages.clamp(0, table.shape[1] - 1)]
        valid = (
            live[:, None]
            & (window_positions >= 0)
            & (pages < table.shape[1])
            & (physical >= 0)
            & (physical < num_pages)
        )
        window_rows = (physical * _WINDOW + window_positions % _WINDOW).masked_fill(~valid, -1)
        # Retain source views for the duration of the forward.
        cache[key] = inputs, window_rows, live
    return cache[key][1:]


def _launch_prebuilt(query, window_cache, history, desc, scale, *, compile_only=False):
    try:
        import catlass.tla as tla

        from vllm_ascend.ops.cutlass.qsmla_csa_updated import glm_attention as csa
    except ImportError:
        return None

    # Use the Day0 attention stage directly. Its resolver is only needed when
    # the caller starts with logical TopK and request page tables.
    base = csa.base
    rows, heads, _ = query.shape
    if heads != 64:
        query = F.pad(query, (0, 0, 0, 64 - heads))
    blocks = min(rows, base._cube_cores(query.device))
    output = query.new_empty((rows, 64, 512))
    tensors = (
        query,
        window_cache.view(torch.uint8),
        history.view(torch.uint8),
        desc,
        output,
        base._dummy(query.device, torch.float32),
    )
    tiles = desc.shape[1] // _WINDOW
    # Match r4's GLM FP32 scales and non-causal launch. Both banks are already masked.
    constants = (False, False, base._MODE2_GLM_FP32)
    executor, args = csa.launch_args(
        base._EXECUTOR_CACHE,
        (id(csa.csa_kernel), str(query.device), constants),
        csa.csa_kernel,
        tensors,
        (tla.Float32(scale), *map(tla.Int32, (rows, tiles, 0, 1, 0))),
        constants,
        base.NPU_ARCH,
    )
    if not compile_only:
        executor(*args, block_num=blocks)
    return output[:, :heads]


def _launch_pipelined(q, rope, window, history, window_rows, slots, live, scale, *, compile_only=False):
    rows = q.shape[0]
    if (
        not rows
        or q.shape != (rows, 64, 512)
        or q.dtype != torch.bfloat16
        or rope.shape != (rows, 64, 64)
        or rope.dtype != q.dtype
        or slots.ndim != 2
        or slots.shape[0] != rows
        or slots.shape[1] not in _HISTORY_WIDTHS
        or slots.dtype != torch.int32
        or window_rows.shape != (rows, _WINDOW)
        or window_rows.dtype != torch.int32
        or live.shape != (rows,)
        or live.dtype != torch.bool
        or not all(
            t.device == q.device and t.is_contiguous() for t in (q, rope, window, history, window_rows, slots, live)
        )
    ):
        return None
    try:
        import catlass.tla as tla

        from vllm_ascend.ops.cutlass.qsmla_csa_updated import glm_attention as csa
        from vllm_ascend.ops.cutlass.qsmla_csa_updated.decode import csa_decode_kernel
    except ImportError:
        return None

    base = csa.base
    blocks = min(rows, base._cube_cores(q.device))
    output = torch.empty_like(q)
    tensors = (
        q,
        rope,
        window.view(torch.uint8),
        history.view(torch.uint8),
        window_rows,
        slots,
        # Reinterpret the device mask for a signed scalar load on replay.
        live.view(torch.int8),
        slots.new_empty((rows, _REPORT_WORDS)),
        output,
    )
    executor, args = csa.launch_args(
        base._EXECUTOR_CACHE,
        (id(csa_decode_kernel), str(q.device)),
        csa_decode_kernel,
        tensors,
        (tla.Float32(scale), tla.Int32(rows), tla.Int32(slots.shape[1])),
        (),
        base.NPU_ARCH,
    )
    if not compile_only:
        executor(*args, block_num=blocks)
    return output


def try_decode(impl, q_latent, q_rope, metadata, window_cache, window_table, window, cache):
    tokens, heads, latent_dim = q_latent.shape
    if window != _WINDOW or impl.sfa_qsfa_tile_size != _WINDOW or not tokens:
        return None
    if (
        q_latent.device.type != "npu"
        or q_latent.dtype != torch.bfloat16
        or heads not in (8, 64)
        or latent_dim != 512
        or q_rope.shape != (tokens, heads, 64)
        or q_rope.dtype != q_latent.dtype
        or q_rope.device != q_latent.device
        or tokens > 8192
    ):
        return None
    if window_cache.dtype != torch.float8_e4m3fn or not window_cache.is_contiguous():
        return None
    if window_cache.shape[1:] != (_WINDOW, _ROW_BYTES) or impl._loop_decode_kv is None:
        return None
    history, slots = impl._loop_decode_kv
    if (
        history.dtype != torch.float8_e4m3fn
        or slots.ndim != 2
        or slots.shape[0] < tokens
        or slots.shape[1] not in _HISTORY_WIDTHS
    ):
        return None

    history, block, stride, capacity = c8_storage_view(history)
    slots = slots[:tokens]
    if impl.hisparse_cache.runtime.cache_ops.attention_capacity == 0:
        slots = map_c8_physical_indices(slots, block, stride, capacity)
    window_rows, live = _window_rows(window_table, metadata, tokens, cache, num_pages=window_cache.shape[0])
    output = _launch_pipelined(q_latent, q_rope, window_cache, history, window_rows, slots, live, impl.scale)
    if output is not None:
        impl._loop_decode_kv = None
        return output
    desc = torch.cat((window_rows, slots.masked_fill(~live[:, None], -1)), dim=1)
    output = _launch_prebuilt(torch.cat((q_latent, q_rope), dim=-1), window_cache, history, desc, impl.scale)
    if output is None:
        return None
    impl._loop_decode_kv = None
    return output.masked_fill(~live[:, None, None], 0)
