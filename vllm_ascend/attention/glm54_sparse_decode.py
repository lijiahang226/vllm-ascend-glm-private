# SPDX-License-Identifier: Apache-2.0

from functools import lru_cache
from typing import TYPE_CHECKING, NamedTuple

import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import get_forward_context

from vllm_ascend.attention.attention_v1 import AscendAttentionState
from vllm_ascend.attention.short_qli_prefill_geometry import grouped_short_prefill_capacity
from vllm_ascend.device.device_config import is_950

if TYPE_CHECKING:
    from vllm.config import VllmConfig

    from vllm_ascend.attention.utils import AscendCommonAttentionMetadata
    from vllm_ascend.ops.tilelang.qli import Indexer
    from vllm_ascend.ops.tilelang.qsfa import QSFA


PAGE_SIZE = 128
TOPK = 2048
MAX_QUERY_TOKENS = 15
MAX_BATCH = 10000
SMALL_PREFILL_BATCH = 8
QSFA_CHUNK_ROWS = 4096
QSFA_TABLE_WIDTH = 1024
QSFA_SCALE = 0.0625
QLI_KV_LENGTHS = (16384, 921600)


def supports_glm54_sparse_decode(vllm_config: "VllmConfig", *, dcp_qsfa: bool = False) -> bool:
    parallel = vllm_config.parallel_config
    return (
        getattr(vllm_config.model_config.hf_text_config, "model_type", None) == "glm_loop_text"
        and parallel.prefill_context_parallel_size == 1
        and (
            parallel.decode_context_parallel_size > 1
            if dcp_qsfa
            else parallel.tensor_parallel_size == parallel.decode_context_parallel_size == 1
        )
        and is_950()
    )


def _is_unpadded_causal_decode(metadata: "AscendCommonAttentionMetadata") -> bool:
    batch = metadata.num_reqs
    return (
        batch > 0
        and metadata.attn_state in (AscendAttentionState.DecodeOnly, AscendAttentionState.SpecDecoding)
        and metadata.causal is True
        and metadata.num_input_tokens == metadata.num_actual_tokens
        and (metadata.is_prefilling is None or not metadata.is_prefilling[:batch].any())
    )


QueryLengths = int | tuple[int, ...]


def get_decode_query_lengths(metadata: "AscendCommonAttentionMetadata") -> QueryLengths | None:
    batch = metadata.num_reqs
    if (
        not 1 <= batch <= MAX_BATCH
        or not batch <= metadata.num_actual_tokens <= batch * MAX_QUERY_TOKENS
        or not _is_unpadded_causal_decode(metadata)
    ):
        return None
    starts = metadata.query_start_loc_cpu[: batch + 1]
    if starts.shape != (batch + 1,) or starts[0] != 0 or starts[-1] != metadata.num_actual_tokens:
        return None
    counts = starts.diff()
    low, high = torch.aminmax(counts)
    if low < 1 or high > MAX_QUERY_TOKENS:
        return None
    return int(low) if low == high else tuple(counts.tolist())


def get_qsfa_query_lengths(
    metadata: "AscendCommonAttentionMetadata", *, no_speculation: bool = False
) -> QueryLengths | None:
    counts = get_decode_query_lengths(metadata)
    if counts is not None:
        return counts
    batch = metadata.num_reqs
    if (
        not 1 <= batch <= MAX_BATCH
        or not metadata.causal
        or metadata.num_input_tokens != metadata.num_actual_tokens
        or metadata.attn_state not in (AscendAttentionState.ChunkedPrefill, AscendAttentionState.PrefillCacheHit)
        or metadata.is_prefilling is None
        or metadata.is_prefilling.device.type != "cpu"
        or metadata.is_prefilling[:batch].numel() != batch
        or not metadata.is_prefilling[:batch].all()
    ):
        return None
    tokens, extra = divmod(metadata.num_actual_tokens, batch)
    if extra or tokens not in (64, 128, 256, 384, 512):
        return None
    starts = metadata.query_start_loc_cpu[: batch + 1]
    if starts.numel() != batch + 1 or starts[0] != 0 or not (starts.diff() == tokens).all():
        return None
    # A long, cached prefix keeps each row's 2048 sparse slots useful. Device
    # lengths still provide the actual per-row causal limit inside the kernel.
    lengths = metadata.seq_lens_cpu if metadata.seq_lens_cpu_is_exact else None
    if lengths is None and no_speculation:
        # Without draft tokens the single-stage worker schedules the actual
        # query width. The host upper bound is only a scheduling hint here.
        lengths = metadata.seq_lens_cpu_upper_bound
    if lengths is None or lengths.device.type != "cpu" or lengths[:batch].numel() != batch:
        return None
    return tokens if bool((lengths[:batch] >= TOPK + tokens).all()) else None


def qsfa_fits_page_table(metadata: "AscendCommonAttentionMetadata", table_width: int) -> bool:
    lengths = metadata.seq_lens_cpu_upper_bound
    max_length = min(table_width, QSFA_TABLE_WIDTH) * PAGE_SIZE
    return (
        max_length > 0
        and lengths is not None
        and lengths.shape[0] >= metadata.num_reqs
        and bool((lengths[: metadata.num_reqs] <= max_length).all())
    )


def get_catlass_qsfa_query_offsets(
    metadata: "AscendCommonAttentionMetadata", table_width: int
) -> tuple[int, ...] | None:
    if not (table_width > 0 and _is_unpadded_causal_decode(metadata) and qsfa_fits_page_table(metadata, table_width)):
        return None
    num_offsets = metadata.num_reqs + 1
    offsets = tuple(metadata.query_start_loc_cpu[:num_offsets].tolist())
    if (
        len(offsets) == num_offsets
        and offsets[0] == 0
        and offsets[-1] == metadata.num_actual_tokens
        and all(start < end for start, end in zip(offsets, offsets[1:]))
    ):
        return offsets
    return None


def get_qli_decode_shape(metadata: "AscendCommonAttentionMetadata") -> tuple[int, QueryLengths] | None:
    if not metadata.seq_lens_cpu_is_exact or metadata.seq_lens_cpu is None:
        return None
    counts = get_decode_query_lengths(metadata)
    if counts is None:
        return None
    lengths = metadata.seq_lens_cpu[: metadata.num_reqs]
    if lengths.shape != (metadata.num_reqs,):
        return None
    length = int(lengths[0])
    if length in QLI_KV_LENGTHS and bool((lengths == length).all()):
        return length, counts
    return None


class SingleRowPrefillShape(NamedTuple):
    """Every request has exactly one row and its KV length is at most max_length."""

    rows: int
    max_length: int


class PackedPrefillBounds(NamedTuple):
    """Host-validated KV bound for a batch of packed, variable-length requests."""

    batch: int
    max_length: int


def get_short_qli_prefill_shape(metadata: "AscendCommonAttentionMetadata") -> tuple[int, QueryLengths] | None:
    """Prove the packed geometry and KV bounds once when building metadata."""
    batch = metadata.num_reqs
    rows = metadata.num_actual_tokens
    if (
        not 1 <= batch <= MAX_BATCH
        or rows < batch
        or (batch > SMALL_PREFILL_BATCH and rows > batch and grouped_short_prefill_capacity(rows) is None)
        or metadata.attn_state
        not in (
            AscendAttentionState.PrefillNoCache,
            AscendAttentionState.PrefillCacheHit,
            AscendAttentionState.ChunkedPrefill,
        )
        or metadata.causal is not True
        or metadata.num_input_tokens != metadata.num_actual_tokens
    ):
        return None
    if (
        metadata.is_prefilling is None
        or metadata.is_prefilling.device.type != "cpu"
        or metadata.is_prefilling.ndim != 1
        or metadata.is_prefilling[:batch].shape != (batch,)
        or not bool(metadata.is_prefilling[:batch].all())
    ):
        return None
    starts = metadata.query_start_loc_cpu[: batch + 1]
    if starts.device.type != "cpu" or starts.shape != (batch + 1,) or int(starts[0]) != 0 or int(starts[-1]) != rows:
        return None
    bound = (
        metadata.seq_lens_cpu
        if metadata.seq_lens_cpu_is_exact and metadata.seq_lens_cpu is not None
        else metadata.seq_lens_cpu_upper_bound
    )
    if bound is None or bound.device.type != "cpu" or bound.ndim != 1 or bound.numel() < batch:
        return None
    if batch == 1:
        length_bound = int(bound[0])
        return (rows, length_bound) if 0 < rows <= length_bound < TOPK else None
    limits = bound[:batch]
    counts = starts.diff()
    valid_counts = counts == 1 if batch > SMALL_PREFILL_BATCH and rows == batch else counts > 0
    if not bool((valid_counts & (counts <= limits) & (limits < TOPK)).all()):
        return None
    if batch > SMALL_PREFILL_BATCH:
        # All layers share this proof; no layer scans a tuple of per-request bounds.
        max_length = int(limits.max())
        if rows == batch:
            return SingleRowPrefillShape(rows, max_length)
        return rows, PackedPrefillBounds(batch, max_length)
    return rows, tuple(limits.tolist())


def try_short_qli_prefill(
    hidden: torch.Tensor,
    sequence_length: torch.Tensor | None,
    page_table: torch.Tensor,
    shape: tuple[int, QueryLengths],
    query_start_loc: torch.Tensor | None = None,
) -> torch.Tensor | None:
    rows, bounds = shape
    if isinstance(shape, SingleRowPrefillShape):
        batch = rows
        length_bound = shape.max_length
        if not 1 < batch <= MAX_BATCH or length_bound < 1:
            return None
    elif isinstance(bounds, PackedPrefillBounds):
        batch, length_bound = bounds
        if (
            not SMALL_PREFILL_BATCH < batch <= MAX_BATCH
            or not batch < rows <= batch * length_bound
            or grouped_short_prefill_capacity(rows) is None
        ):
            return None
    elif isinstance(bounds, tuple):
        batch = len(bounds)
        if not 2 <= batch <= SMALL_PREFILL_BATCH or not batch <= rows <= sum(bounds) or min(bounds) < 1:
            return None
        length_bound = max(bounds)
    else:
        batch = 1
        length_bound = bounds
        if not 0 < rows <= length_bound:
            return None
    if batch > 1 and (
        query_start_loc is None
        or query_start_loc.shape != (batch + 1,)
        or query_start_loc.dtype != torch.int32
        or query_start_loc.device != hidden.device
        or not query_start_loc.is_contiguous()
    ):
        return None
    if (
        length_bound >= TOPK
        or hidden.shape[0] != rows
        or sequence_length is None
        or sequence_length.shape != (batch,)
        or sequence_length.dtype != torch.int32
        or sequence_length.device != hidden.device
        or page_table.ndim != 2
        or not sequence_length.is_contiguous()
        or page_table.shape[0] != batch
        or page_table.shape[1] * PAGE_SIZE < length_bound
        or page_table.dtype != torch.int32
        or page_table.device != hidden.device
        or not _is_eager_npu(hidden)
    ):
        return None
    from vllm_ascend.ops.tilelang.qli.short_prefill import short_prefill_indices

    # The length buffer can be refilled in place with the same host bound.
    if batch > 1:
        return short_prefill_indices(sequence_length, rows, query_start_loc)
    return short_prefill_indices(sequence_length, rows)


class _SparseDecodeWorkspace:
    def __init__(self) -> None:
        self.qsfa: QSFA | None = None
        self.qsfa_shape: tuple[int, QueryLengths, int, bool] | None = None
        self.qli: Indexer | None = None


@lru_cache(maxsize=1)
def _workspace(stream: torch.npu.Stream) -> _SparseDecodeWorkspace:
    # Sequential layers on a worker stream reuse one workspace per operator.
    # Each call site consumes its result on that stream before reuse.
    return _SparseDecodeWorkspace()


def _is_eager_npu(query: torch.Tensor) -> bool:
    return (
        query.device.type == "npu"
        and get_forward_context().cudagraph_runtime_mode == CUDAGraphMode.NONE
        and not torch.npu.is_current_stream_capturing()
    )


def try_qsfa(
    q_latent: torch.Tensor,
    q_rope: torch.Tensor | None,
    cache: torch.Tensor,
    indices: torch.Tensor,
    table: torch.Tensor,
    lengths: torch.Tensor,
    scale: float,
    *,
    query_lengths: QueryLengths | None = None,
    query_start_loc: torch.Tensor | None = None,
    catlass_query_offsets: tuple[int, ...] | None = None,
    dcp_local: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor] | None:
    if table.ndim != 2 or table.shape[1] == 0:
        return None
    batch = table.shape[0]
    rows = q_latent.shape[0]
    # DCP already gathered complete query heads. Keep its packed view through
    # chunking instead of splitting/re-concatenating the latent and RoPE parts.
    packed = dcp_local and q_rope is None
    if (
        q_latent.shape != (rows, 64, 576 if packed else 512)
        or q_latent.dtype != torch.bfloat16
        or (not packed and (q_rope is None or q_rope.shape != (rows, 64, 64) or q_rope.dtype != torch.bfloat16))
        or indices.ndim != 3
        or indices.shape[:2] != (rows, 1)
        or not 1 <= indices.shape[-1] <= TOPK
        or indices.dtype != torch.int32
        or cache.shape[1:] != (PAGE_SIZE, 1, 656)
        or (dcp_local and (cache.shape[0] == 0 or table.shape[1] > QSFA_TABLE_WIDTH))
        or cache.dtype != torch.float8_e4m3fn
        or not cache.is_contiguous()
        or table.dtype != torch.int32
        or lengths.shape != (batch,)
        or lengths.dtype != torch.int32
        or not _is_eager_npu(q_latent)
    ):
        return None
    if (
        not dcp_local
        and indices.shape[-1] == TOPK
        and catlass_query_offsets is not None
        and len(catlass_query_offsets) == batch + 1
        and catlass_query_offsets[-1] == rows
        and query_start_loc is not None
        and query_start_loc.shape == (batch + 1,)
        and query_start_loc.dtype == torch.int32
        and query_start_loc.device == q_latent.device
    ):
        from vllm_ascend.ops.cutlass.mixed_quant_sparse_flash_mla_quant_mode2 import run

        output, _ = run(
            torch.cat((q_latent, q_rope), dim=-1),
            2,
            ori_kv=cache,
            ori_sparse_indices=indices.contiguous(),
            ori_block_table=table[:, :QSFA_TABLE_WIDTH].contiguous(),
            cu_seqlens_q=query_start_loc.contiguous(),
            seqused_ori_kv=lengths.contiguous(),
            softmax_scale=scale,
            ori_mask_mode=3,
            layout_q="TND",
            layout_kv="PA_BSND",
            query_offsets_cpu=catlass_query_offsets,
        )
        return output
    if query_lengths is None or scale != QSFA_SCALE or not 1 <= batch <= MAX_BATCH:
        return None
    prefill = isinstance(query_lengths, int) and query_lengths > MAX_QUERY_TOKENS
    if dcp_local and prefill:
        return None
    if prefill and (query_lengths > QSFA_CHUNK_ROWS or indices.shape[-1] != TOPK):
        return None
    if isinstance(query_lengths, int):
        if rows != batch * query_lengths:
            return None
    elif len(query_lengths) != batch or rows != sum(query_lengths):
        return None
    workspace = _workspace(torch.npu.current_stream(q_latent.device))
    max_width = query_lengths if isinstance(query_lengths, int) else max(query_lengths)
    chunk_size = batch if rows <= QSFA_CHUNK_ROWS else QSFA_CHUNK_ROWS // max_width
    output = None if chunk_size == batch else q_latent.new_empty((rows, 64, 512))
    lse = q_latent.new_empty((rows, 64, 1), dtype=torch.float32) if dcp_local and output is not None else None
    start = 0
    for first in range(0, batch, chunk_size):
        last = min(first + chunk_size, batch)
        counts = query_lengths if isinstance(query_lengths, int) else query_lengths[first:last]
        end = start + ((last - first) * counts if isinstance(counts, int) else sum(counts))
        query = q_latent[start:end] if packed else torch.cat((q_latent[start:end], q_rope[start:end]), dim=-1)
        ids = indices[start:end]
        pages = table[first:last, :QSFA_TABLE_WIDTH]
        shape = (last - first, counts, ids.shape[-1], dcp_local)
        if workspace.qsfa is None or workspace.qsfa_shape != shape:
            from vllm_ascend.ops.tilelang.qsfa import QSFA

            if dcp_local:
                workspace.qsfa = QSFA(query, ids, stats=True, query_lengths=counts, causal=False)
            elif prefill:
                workspace.qsfa = QSFA(query, ids, query_lengths=counts, prefill=True)
            else:
                workspace.qsfa = QSFA(query, ids, query_lengths=counts)
            workspace.qsfa_shape = shape
        result = workspace.qsfa(query, cache, ids, pages, lengths[first:last])
        if output is None:
            return result
        if dcp_local:
            result, chunk_lse = result
            assert lse is not None
            lse[start:end].copy_(chunk_lse)
        output[start:end].copy_(result)
        start = end
    return (output, lse) if dcp_local else output


def try_qli(
    query: torch.Tensor,
    query_scale: torch.Tensor | None,
    query_shape: torch.Size | tuple[int, ...] | None,
    weights: torch.Tensor,
    key: torch.Tensor,
    key_scale: torch.Tensor,
    table: torch.Tensor,
    length: int,
    topk: int,
    query_lengths: QueryLengths,
) -> torch.Tensor | None:
    if table.ndim != 2:
        return None
    batch = table.shape[0]
    if not 1 <= batch <= MAX_BATCH or (isinstance(query_lengths, tuple) and len(query_lengths) != batch):
        return None
    rows = batch * query_lengths if isinstance(query_lengths, int) else sum(query_lengths)
    width = length // PAGE_SIZE
    if (
        topk != TOPK
        or query_shape != (rows, 32, 128)
        or query.dtype != torch.float8_e4m3fn
        or query_scale is None
        or query_scale.dtype != torch.float32
        or query_scale.numel() != rows * 32
        or weights.shape != (rows, 32)
        or key.shape[1:] != (PAGE_SIZE, 1, 128)
        or key.dtype != torch.float8_e4m3fn
        or not key.is_contiguous()
        or key_scale.shape != (*key.shape[:-1], 1)
        or key_scale.dtype != torch.float32
        or not key_scale.is_contiguous()
        or table.shape[1] < width
        or table.dtype != torch.int32
        or not _is_eager_npu(query)
    ):
        return None
    workspace = _workspace(torch.npu.current_stream(query.device))
    if workspace.qli is None or workspace.qli.length != length or workspace.qli.batch < batch:
        from vllm_ascend.ops.tilelang.qli import Indexer

        workspace.qli = None
        initial_tokens = query_lengths if isinstance(query_lengths, int) else query_lengths[0]
        workspace.qli = Indexer(batch, length, query_tokens=initial_tokens)
    return workspace.qli(
        query.reshape(rows, 32, 128).contiguous(),
        key,
        query_scale.reshape(rows, 32).contiguous(),
        weights.to(torch.float32).contiguous(),
        key_scale.squeeze(-1),
        table[:, :width].contiguous(),
        query_lengths=query_lengths,
    )
