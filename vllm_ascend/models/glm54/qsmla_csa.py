# SPDX-License-Identifier: Apache-2.0

from functools import cache
from importlib.metadata import PackageNotFoundError, version

import torch
import torch.nn.functional as F

from vllm_ascend.hisparse.c8 import c8_storage_view, map_c8_physical_indices

_WINDOW = 128
_ROW_BYTES = 656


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


@cache
def _has_catlass():
    try:
        return version("ascend-catlass-dsl") == "2.2.1"
    except PackageNotFoundError:
        return False


def _launch_prebuilt(query, window_cache, history, desc, scale):
    import catlass.tla as tla

    from vllm_ascend.ops.cutlass import qsmla_csa

    # Use the Day0 attention stage directly. Its resolver is only needed when
    # the caller starts with logical TopK and request page tables.
    base = qsmla_csa.base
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
    if tiles == 17:
        kernel = qsmla_csa.csa_fixed_kernel
        tensors += (query.new_empty((blocks, 16), dtype=torch.float32),)
        constants = (False, False)
    else:
        kernel = qsmla_csa.csa_kernel
        constants = (False,)
    executor, args = qsmla_csa.launch_args(
        base._EXECUTOR_CACHE,
        (id(kernel), str(query.device), *constants),
        kernel,
        tensors,
        (tla.Float32(scale), tla.Int32(rows), tla.Int32(tiles)),
        constants,
        base.NPU_ARCH,
        base._EXECUTOR_CACHE_LIMIT,
    )
    executor(*args, block_num=blocks)
    return output[:, :heads]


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
    if history.dtype != torch.float8_e4m3fn or slots.shape[1] not in range(_WINDOW, 2049, _WINDOW):
        return None

    if not _has_catlass():
        return None

    history, block, stride, capacity = c8_storage_view(history)
    slots = slots[:tokens]
    if impl.hisparse_cache.runtime.cache_ops.attention_capacity == 0:
        slots = map_c8_physical_indices(slots, block, stride, capacity)
    window_rows, live = _window_rows(window_table, metadata, tokens, cache, num_pages=window_cache.shape[0])
    desc = torch.cat((window_rows, slots.masked_fill(~live[:, None], -1)), dim=1)
    output = _launch_prebuilt(torch.cat((q_latent, q_rope), dim=-1), window_cache, history, desc, impl.scale)
    impl._loop_decode_kv = None
    return output.masked_fill(~live[:, None, None], 0)
