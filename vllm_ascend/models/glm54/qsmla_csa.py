# SPDX-License-Identifier: Apache-2.0

import torch
from vllm.logger import logger

from vllm_ascend.attention.glm54_sparse_decode import TOPK, pack_catlass_query, physical_topk_pages
from vllm_ascend.hisparse.c8 import c8_storage_view, map_c8_physical_indices

_WINDOW = 128
_ROW_BYTES = 656
_HISTORY_WIDTHS = range(_WINDOW, TOPK + 1, _WINDOW)


def _window_pages(table, metadata, tokens, cache):
    starts = metadata.query_start_loc
    lengths = metadata.seq_lens
    requests = metadata.req_id_per_token[:tokens]
    positions = metadata.positions[:tokens] if metadata.uses_pcp_sharded_layout else None
    inputs = (table, starts, lengths, requests, positions)
    key = tuple(
        (tensor.data_ptr(), tensor.shape, tensor.stride(), tensor.dtype) if tensor is not None else None
        for tensor in inputs
    )
    if key not in cache:
        rows = torch.arange(tokens, dtype=torch.int32, device=table.device)
        key_lengths = lengths[requests]
        if positions is None:
            positions = key_lengths - starts[requests + 1] + rows
        live = (rows < starts[-1]) & (key_lengths > 0) & (positions >= 0)
        # The right-aligned window spans at most two pages. Rebase its
        # end to the second page and mask the first page at sequence start.
        positions = positions.to(torch.int32)
        current = positions // _WINDOW
        pages = torch.stack((current - 1, current), dim=1)
        physical = table[requests[:, None], pages.clamp(0, table.shape[1] - 1)]
        window = physical.masked_fill((pages < 0) | (pages >= table.shape[1]), -1)
        ends = (positions.remainder(_WINDOW) + _WINDOW + 1).masked_fill(~live, 0)
        # Retain source views for the duration of the forward.
        cache[key] = inputs, window, ends, live
    return cache[key][1:]


def _launch_paged(query, window_cache, history, window_table, ends, slots, scale):
    try:
        from flashinfer import glm_v5
    except ImportError:
        return None

    # Loop1 already applied the causal mask. Each one-token request sees
    # all its retained slots and exactly the live end of its Window bank.
    pages, indices = physical_topk_pages(slots)
    lengths = (ends > 0).to(torch.int32) * (slots.shape[1] * _WINDOW)
    output, _ = glm_v5.mixed_quant_sparse_flash_mla(
        query,
        window_cache.unsqueeze(2),
        history.view(-1, _WINDOW, 1, _ROW_BYTES),
        window_table,
        pages,
        indices,
        ends,
        lengths,
        softmax_scale=scale,
        backend="catlass_dsl",
    )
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
        or slots.dtype != torch.int32
        or slots.ndim != 2
        or slots.shape[0] < tokens
        or slots.shape[1] not in _HISTORY_WIDTHS
    ):
        return None

    history, block, stride, capacity = c8_storage_view(history)
    if history.shape[0] % _WINDOW or not 0 < window_cache.shape[0] < 2**25:
        return None
    slots = slots[:tokens]
    if impl.hisparse_cache.runtime.cache_ops.attention_capacity == 0:
        slots = map_c8_physical_indices(slots, block, stride, capacity)
    pages, ends, live = _window_pages(window_table, metadata, tokens, cache)
    output = _launch_paged(pack_catlass_query(q_latent, q_rope), window_cache, history, pages, ends, slots, impl.scale)
    if output is None:
        return None
    impl._loop_decode_kv = None
    logger.info_once("FlashInfer CATLASS paged QSMLA executed for GLM-5.4 HiSparse decode")
    return output[:, :heads].masked_fill(~live[:, None, None], 0)
