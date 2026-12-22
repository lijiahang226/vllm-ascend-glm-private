# SPDX-License-Identifier: Apache-2.0

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, NamedTuple

import torch
import torch.nn.functional as F
from torch.fx import symbolic_trace, wrap
from torch.fx.subgraph_rewriter import replace_pattern
from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import get_forward_context
from vllm.logger import logger

from vllm_ascend.attention.attention_v1 import AscendAttentionState
from vllm_ascend.attention.utils import apply_prefill_as_decode_mask, has_requests_to_run_as_prefill
from vllm_ascend.device.device_config import is_950
from vllm_ascend.hisparse.c8 import C8_ROW_BYTES, c8_storage_view
from vllm_ascend.ops.cutlass.quant_lightning_indexer_v2.kernels.pa128 import host_variant, is_uniform_short_decode

if TYPE_CHECKING:
    from vllm.config import VllmConfig

    from vllm_ascend.attention.utils import AscendCommonAttentionMetadata
    from vllm_ascend.ops.tilelang.qli import Indexer
    from vllm_ascend.ops.tilelang.qsfa import QSFA

PAGE_SIZE = 128
TOPK = 2048
CATLASS_QLI_MAX_TOPK = 8192
CATLASS_QLI_HEADS = 32
CATLASS_QLI_HEAD_DIM = 128
_CATLASS_QLI_SCORE_WORKSPACE_BYTES = 256 * 1024 * 1024
CATLASS_QLI_PA128_GRAPH_MAX_BATCH = 100
CATLASS_QLI_MAX_CONTEXT_TOKENS = 1_048_576
QSFA_QUERY_TOKENS = 6
QSFA_MAX_BATCH = 50
QSFA_TABLE_WIDTH = 1024
CATLASS_QSFA_TABLE_WIDTH = 8192
_CATLASS_QSFA_L2_PREFILL_MAX_PAGES = 16 * 1024 // PAGE_SIZE
CATLASS_QSFA_HEADS = 64
CATLASS_TP8_HEADS = 8
QSFA_SCALE = 0.0625
QLI_QUERY_TOKENS = 5
QLI_MAX_BATCH = 64
QLI_KV_LENGTHS = (16384, 921600)


def supports_glm54_sparse_decode(
    vllm_config: "VllmConfig", *, allow_pcp: bool = False, allow_tp8: bool = False
) -> bool:
    parallel = vllm_config.parallel_config
    return (
        getattr(vllm_config.model_config.hf_text_config, "model_type", None) == "glm_loop_text"
        and (
            parallel.tensor_parallel_size == 1
            or (allow_tp8 and parallel.tensor_parallel_size == 8 and parallel.prefill_context_parallel_size == 1)
        )
        and (allow_pcp or parallel.prefill_context_parallel_size == 1)
        and parallel.decode_context_parallel_size == 1
        and is_950()
    )


def supports_glm54_catlass_dcp(vllm_config: "VllmConfig") -> bool:
    parallel = vllm_config.parallel_config
    return (
        getattr(vllm_config.model_config.hf_text_config, "model_type", None) == "glm_loop_text"
        and (parallel.tensor_parallel_size, parallel.prefill_context_parallel_size) in ((1, 8), (8, 1))
        and parallel.decode_context_parallel_size == 8
        and parallel.cp_kv_cache_interleave_size == PAGE_SIZE
        and vllm_config.cache_config.cache_dtype == "fp8"
        and is_950()
    )


def get_catlass_dcp_query_offsets(metadata: "AscendCommonAttentionMetadata") -> tuple[int, ...] | None:
    if not metadata.causal or not metadata.num_reqs or not metadata.num_actual_tokens:
        return None
    offsets = tuple(metadata.query_start_loc_cpu[: metadata.num_reqs + 1].tolist())
    if len(offsets) != metadata.num_reqs + 1 or offsets[0] != 0 or offsets[-1] != metadata.num_actual_tokens:
        return None
    return offsets


def is_unpadded_causal_decode(metadata: "AscendCommonAttentionMetadata") -> bool:
    batch = metadata.num_reqs
    return (
        batch > 0
        and metadata.attn_state in (AscendAttentionState.DecodeOnly, AscendAttentionState.SpecDecoding)
        and metadata.causal is True
        and metadata.num_input_tokens == metadata.num_actual_tokens
        and (metadata.is_prefilling is None or not metadata.is_prefilling[:batch].any())
    )


def is_unpadded_pcp_decode(metadata: "AscendCommonAttentionMetadata") -> bool:
    # A rank may see only decode queries while another rank is doing prefill.
    # The decode kernels require request-local queries ending at the live KV length.
    context = getattr(metadata, "pcp_context", None)
    return is_unpadded_causal_decode(metadata) and (
        context is None or not has_requests_to_run_as_prefill(context.global_batch)
    )


def is_uniform_decode(metadata: "AscendCommonAttentionMetadata", query_tokens: int, max_batch: int) -> bool:
    batch = metadata.num_reqs
    if (
        batch > max_batch
        or metadata.num_actual_tokens != batch * query_tokens
        or not is_unpadded_causal_decode(metadata)
    ):
        return False
    starts = metadata.query_start_loc_cpu[: batch + 1]
    return bool((starts.diff() == query_tokens).all())


def qsfa_fits_page_table(
    metadata: "AscendCommonAttentionMetadata", table_width: int, *, max_table_width: int = QSFA_TABLE_WIDTH
) -> bool:
    lengths = metadata.seq_lens_cpu_upper_bound
    max_length = min(table_width, max_table_width) * PAGE_SIZE
    return lengths is not None and bool((lengths[: metadata.num_reqs] <= max_length).all())


def catlass_qsfa_prefill_fits_l2(key_length_bounds: Sequence[int]) -> bool:
    """Check the page budget using one global KV length bound per request."""
    pages = sum((length + PAGE_SIZE - 1) // PAGE_SIZE for length in key_length_bounds)
    return 0 < pages <= _CATLASS_QSFA_L2_PREFILL_MAX_PAGES


def get_catlass_qsfa_query_offsets(
    metadata: "AscendCommonAttentionMetadata",
    table_width: int,
    *,
    allow_pcp_prefill: bool = False,
    allow_unpadded_prefill: bool = False,
) -> tuple[int, ...] | None:
    unpadded_prefill = (
        allow_unpadded_prefill
        and metadata.causal is True
        and 0 < metadata.num_actual_tokens == metadata.num_input_tokens
    )
    if not unpadded_prefill and not is_unpadded_causal_decode(metadata):
        context = metadata.pcp_context if allow_pcp_prefill else None
        if (
            context is None
            or metadata.causal is not True
            or not 0 < metadata.num_actual_tokens <= metadata.num_input_tokens
        ):
            return None
        batch = context.global_batch
        prefills = apply_prefill_as_decode_mask(
            batch.is_prefilling_np, getattr(batch, "prefill_runs_as_decode_np", None)
        )
        if not prefills.size or not prefills.all():
            return None
        # Each rank-local PCP span carries its own page-table row and causal KV end.
    if not (table_width > 0 and qsfa_fits_page_table(metadata, table_width, max_table_width=CATLASS_QSFA_TABLE_WIDTH)):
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


def get_fixed_qli_length(metadata: "AscendCommonAttentionMetadata") -> int | None:
    if not (
        metadata.seq_lens_cpu_is_exact
        and metadata.seq_lens_cpu is not None
        and is_uniform_decode(metadata, QLI_QUERY_TOKENS, QLI_MAX_BATCH)
    ):
        return None
    lengths = metadata.seq_lens_cpu[: metadata.num_reqs]
    length = int(lengths[0])
    if length in QLI_KV_LENGTHS and bool((lengths == length).all()):
        return length
    return None


def _is_long_catlass_qli_decode(queries: tuple[int, ...], keys: tuple[int, ...]) -> bool:
    return max(keys, default=0) == CATLASS_QLI_MAX_CONTEXT_TOKENS and is_uniform_short_decode(queries)


def get_catlass_qli_host_lengths(
    metadata: "AscendCommonAttentionMetadata", *, decode_query_len: int
) -> tuple[tuple[int, ...], tuple[int, ...]] | None:
    batch = metadata.num_reqs
    if not (
        1 <= batch <= CATLASS_QLI_PA128_GRAPH_MAX_BATCH
        and metadata.causal is True
        and metadata.num_input_tokens == metadata.num_actual_tokens
        and metadata.seq_lens_cpu_is_exact
        and metadata.seq_lens_cpu is not None
    ):
        return None

    starts = tuple(metadata.query_start_loc_cpu[: batch + 1].tolist())
    if len(starts) != batch + 1 or starts[0] != 0 or starts[-1] != metadata.num_actual_tokens:
        return None
    queries = tuple(end - start for start, end in zip(starts, starts[1:]))
    keys = tuple(metadata.seq_lens_cpu[:batch].tolist())
    variant = host_variant(queries, keys)
    if variant == "prefill" or (
        decode_query_len > 1
        and all(query == decode_query_len for query in queries)
        and (variant == "decode" or _is_long_catlass_qli_decode(queries, keys))
    ):
        return queries, keys
    # Mixed speculative decode and chunked prefill use the device-length planner.
    if (
        len(keys) == batch
        and max(keys) <= CATLASS_QLI_MAX_CONTEXT_TOKENS
        and queries.count(2048) == 1
        and all(query in (decode_query_len, 2048) for query in queries)
        and all(key >= query for key, query in zip(keys, queries))
    ):
        return queries, keys
    return None


class _SparseDecodeWorkspace:
    def __init__(self) -> None:
        self.qsfa: QSFA | None = None
        self.qli: Indexer | None = None
        self.qli_shape: tuple[int, int] | None = None


@lru_cache(maxsize=1)
def _workspace(stream: torch.npu.Stream) -> _SparseDecodeWorkspace:
    # Sequential layers on a worker stream reuse one workspace per operator.
    # Each call site consumes its result on that stream before reuse.
    return _SparseDecodeWorkspace()


def _is_npu(query: torch.Tensor) -> bool:
    return query.device.type == "npu"


def _is_eager_npu(query: torch.Tensor) -> bool:
    return (
        _is_npu(query)
        and get_forward_context().cudagraph_runtime_mode == CUDAGraphMode.NONE
        and not torch.npu.is_current_stream_capturing()
    )


def _can_run_dynamic_qli_prefill(query: torch.Tensor) -> bool:
    if _is_eager_npu(query):
        return True
    if not _is_npu(query):
        return False
    context = get_forward_context()
    # PCP draft attention runs outside stream capture at the PIECEWISE break.
    # Its startup-warmed dynamic kernel reads the current lengths and pages.
    return (
        context.cudagraph_runtime_mode == CUDAGraphMode.PIECEWISE
        and context.additional_kwargs.get("is_draft_model_prefill", False)
        and not torch.npu.is_current_stream_capturing()
    )


def qsfa_enabled(metadata):
    return (
        getattr(metadata, "catlass_qsfa_query_offsets", None) is not None
        or getattr(metadata, "use_tilelang_qsfa", False) is True
    )


class _GatherQSFAOptions(NamedTuple):
    attention: Callable
    lengths: tuple[torch.Tensor, torch.Tensor] | None
    scale: float
    for_graph: bool
    run_fused: Callable
    refill_inputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    valid_counts: torch.Tensor | None
    num_valid_rows: torch.Tensor | None


@wrap
def _refill_hisparse_cache(cache, plan, ops):
    ops.hisparse_gather_compact(*plan)
    return cache


@wrap
def _native_hisparse_qsfa(query, rope, cache, physical, options):
    return options.attention(query, rope, cache, physical, indices_are_mapped=True, lengths=options.lengths)


def _hisparse_refill_then_qsfa(query, rope, cache, physical, plan, ops, options):
    cache = _refill_hisparse_cache(cache, plan, ops)
    return _native_hisparse_qsfa(query, rope, cache, physical, options)


@wrap
def _run_hisparse_gather_qsfa(query, rope, cache, physical, plan, ops, options):
    rows, _, _, _ = c8_storage_view(cache)
    hot = rows.view(torch.uint8).view(-1, PAGE_SIZE, 1, C8_ROW_BYTES)
    host_cache = plan[0]
    source, destination, miss_counts = options.refill_inputs
    address = ops.host_mapping.address_of(host_cache)
    if options.num_valid_rows is not None:
        from vllm_ascend.ops.cutlass.qsfa_gather_kernel import try_gather_qsfa_decode

        decoded = try_gather_qsfa_decode(
            query,
            rope,
            address,
            host_cache.shape[0],
            hot,
            source,
            destination,
            miss_counts,
            options.num_valid_rows,
            options.scale,
        )
        if decoded is not None:
            return decoded
    decoded = options.run_fused(
        torch.cat((query, rope), dim=-1),
        address,
        host_cache.shape[0],
        hot,
        source,
        destination,
        miss_counts=miss_counts,
        valid_counts=options.valid_counts,
        softmax_scale=options.scale,
        sparse_mode=0,
        decode_batch=True,
        fast_launch=not options.for_graph,
    )
    if options.num_valid_rows is not None:
        # The generic kernel still needs the graph padding mask.
        row_ids = torch.arange(query.shape[0], device=decoded.device)
        decoded = decoded.masked_fill((row_ids >= options.num_valid_rows[-1])[:, None, None], 0)
    return decoded


def _gather_qsfa_replacement(query, rope, cache, physical, plan, ops, options):
    return _run_hisparse_gather_qsfa(query, rope, cache, physical, plan, ops, options)


@lru_cache(maxsize=1)
def compile_hisparse_gather_qsfa():
    # VLLM's model-level FX graph does not expose the two operations inside SFA.
    graph = symbolic_trace(_hisparse_refill_then_qsfa)
    matches = replace_pattern(graph, _hisparse_refill_then_qsfa, _gather_qsfa_replacement)
    assert len(matches) == 1
    return graph


def try_hisparse_qsfa_gather(
    query,
    rope,
    cache,
    physical,
    plan,
    ops,
    attention,
    lengths,
    scale,
    *,
    refill_inputs,
    for_graph=False,
    valid_counts=None,
    num_valid_rows=None,
):
    if (
        rope is None
        or query.dtype != torch.bfloat16
        or rope.dtype != query.dtype
        or rope.shape != (*query.shape[:2], 64)
        or not 0 < query.shape[1] <= CATLASS_QSFA_HEADS
        or query.shape[2] != 512
        or cache.dtype != torch.float8_e4m3fn
        or (not _is_npu(query) if for_graph else not _is_eager_npu(query))
        or physical.shape != (query.shape[0], TOPK)
        or not physical.is_contiguous()
    ):
        return None

    rows, block, _, _ = c8_storage_view(cache)
    if block != PAGE_SIZE or rows.shape[0] % PAGE_SIZE:
        return None

    try:
        from vllm_ascend.ops.cutlass.qsfa_gather_kernel import run_full_miss_fused
    except ImportError:
        return None

    # Compact draft decode has per-row TopK spans, already zero on padding.
    boundary = num_valid_rows if for_graph and valid_counts is None else None
    options = _GatherQSFAOptions(
        attention, lengths, scale, for_graph, run_full_miss_fused, refill_inputs, valid_counts, boundary
    )
    return compile_hisparse_gather_qsfa()(query, rope, cache, physical, plan, ops, options)


def _compact_qsfa_pages(slots, offsets, width):
    tables = []
    indices = torch.empty_like(slots)
    for start, end in zip(offsets, offsets[1:]):
        rows = slots[start:end]
        pages = rows // PAGE_SIZE
        # Padding must not consume a page-table column at the page-table width limit.
        pages = torch.where(rows >= 0, pages, pages.max().clamp_min(0))
        table, columns = torch.unique(pages, return_inverse=True)
        if table.numel() > width:
            return None
        tables.append(table)
        indices[start:end] = torch.where(rows >= 0, columns.int() * PAGE_SIZE + rows % PAGE_SIZE, -1)
    return indices, torch.nn.utils.rnn.pad_sequence(tables, batch_first=True)


def pack_catlass_query(q_latent: torch.Tensor, q_rope: torch.Tensor) -> torch.Tensor:
    query = torch.cat((q_latent, q_rope), dim=-1)
    # The release kernels perform independent attention for each of 64 heads.
    # TP8 owns 8 of those heads and only consumes the corresponding output.
    head_padding = CATLASS_QSFA_HEADS - query.shape[1]
    return F.pad(query, (0, 0, 0, head_padding)) if head_padding else query


@dataclass
class QSFATranslation:
    """One live TopK generation, shared by shallow mRoPE copies of step metadata."""

    buffer: torch.Tensor | None = None
    table: torch.Tensor | None = None
    starts: torch.Tensor | None = None
    lengths: torch.Tensor | None = None
    offsets: tuple[int, ...] | None = None
    pages: int = 0
    slots: torch.Tensor | None = None

    def matches(self, buffer, table, starts, lengths, offsets, pages):
        # KV contents belong to each layer. Only the page numbering and
        # addressable page count must match the writer.
        return (
            self.slots is not None
            and self.buffer is buffer
            and self.table is table
            and self.starts is starts
            and self.lengths is lengths
            and self.offsets == offsets
            and self.pages == pages
        )


def try_qsfa(
    q_latent: torch.Tensor,
    q_rope: torch.Tensor | None,
    cache: torch.Tensor,
    indices: torch.Tensor,
    table: torch.Tensor | None,
    lengths: torch.Tensor,
    scale: float,
    metadata,
    *,
    return_lse: bool = False,
    sparse_mode: int = 3,
    topk_buffer: torch.Tensor | None = None,
    skip_topk: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor] | None:
    physical = table is None
    catlass_query_offsets = getattr(metadata, "catlass_qsfa_query_offsets", None)
    use_tilelang = getattr(metadata, "use_tilelang_qsfa", False) is True
    query_start_loc = metadata.query_start_loc
    if physical:
        if q_latent.shape[1] != CATLASS_QSFA_HEADS:
            return None
        if query_start_loc is None or cache.shape[0] == 0:
            return None
        batch = query_start_loc.numel() - 1
        lengths = lengths.expand(batch)
    else:
        batch = table.shape[0]
    rows = q_latent.shape[0]
    heads = q_latent.shape[1]
    if (
        heads not in (CATLASS_QSFA_HEADS, CATLASS_TP8_HEADS)
        or q_latent.shape != (rows, heads, 512)
        or q_latent.dtype != torch.bfloat16
        or q_rope is None
        or q_rope.shape != (rows, heads, 64)
        or q_rope.dtype != torch.bfloat16
        or indices.shape != (rows, 1, TOPK)
        or indices.dtype != torch.int32
        or cache.shape[1:] != (PAGE_SIZE, 1, 656)
        or cache.dtype != torch.float8_e4m3fn
        or not cache.is_contiguous()
        or (table is not None and table.dtype != torch.int32)
        or lengths.shape != (batch,)
        or lengths.dtype != torch.int32
        or not _is_npu(q_latent)
    ):
        return None
    catlass = (
        not physical
        and catlass_query_offsets is not None
        and len(catlass_query_offsets) == batch + 1
        and catlass_query_offsets[-1] == rows
        and 0 < table.shape[1] <= CATLASS_QSFA_TABLE_WIDTH
        and query_start_loc is not None
        and query_start_loc.shape == (batch + 1,)
        and query_start_loc.dtype == torch.int32
        and query_start_loc.device == q_latent.device
    )
    if catlass:
        try:
            from vllm_ascend.ops.cutlass.qsfa.model_attention import model_attention, model_attention_with_lse
        except ImportError as exc:
            logger.warning_once("CATLASS QSFA import failed (%s); using the existing SFA backend.", str(exc))
            catlass = False
    if not catlass and (
        return_lse
        or sparse_mode != 3
        or not use_tilelang
        or heads != CATLASS_QSFA_HEADS
        or not _is_eager_npu(q_latent)
        or rows != batch * QSFA_QUERY_TOKENS
        or scale != QSFA_SCALE
    ):
        return None
    if physical:
        width = QSFA_TABLE_WIDTH
        if cache.shape[0] <= width:
            table = torch.arange(cache.shape[0], dtype=torch.int32, device=cache.device).expand(batch, -1)
        else:
            # The referenced page count can change on every replay.
            if not _is_eager_npu(q_latent):
                return None
            offsets = range(0, rows + 1, QSFA_QUERY_TOKENS)
            compact = _compact_qsfa_pages(indices, offsets, width)
            if compact is None:
                return None
            indices, table = compact
        # Resolver slots are causal already. Keep every slot and TopK column visible to all six queries.
        lengths = indices.new_full((batch,), max(table.shape[1] * PAGE_SIZE, TOPK) + QSFA_QUERY_TOKENS - 1)
    if catlass:
        if return_lse or sparse_mode != 3:
            output, lse = model_attention_with_lse(
                pack_catlass_query(q_latent, q_rope),
                cache,
                indices.contiguous(),
                table.contiguous(),
                lengths.contiguous(),
                scale,
                query_start_loc.contiguous(),
                catlass_query_offsets,
                sparse_mode,
            )
            return output[:, :heads].contiguous(), lse[:, :heads].contiguous()
        translation = getattr(metadata, "catlass_qsfa_translation", None)
        share = (
            translation is not None
            and topk_buffer is not None
            and topk_buffer.dtype == indices.dtype
            and topk_buffer.shape[-1] == TOPK
            and not getattr(metadata, "catlass_qsfa_cache_prefill_kv", False)
        )
        if share and skip_topk:
            share = (
                translation.matches(topk_buffer, table, query_start_loc, lengths, catlass_query_offsets, cache.shape[0])
                and indices.is_contiguous()
                and indices.data_ptr() == topk_buffer.data_ptr()
            )
            if share:
                indices = translation.slots
        args = (
            pack_catlass_query(q_latent, q_rope),
            cache,
            indices.contiguous(),
            table.contiguous(),
            lengths.contiguous(),
            scale,
            query_start_loc.contiguous(),
            catlass_query_offsets,
        )
        if share:
            from vllm_ascend.ops.cutlass.qsfa.model_attention import shared_model_attention

            output, slots = shared_model_attention(*args, mapped=skip_topk)
            if not skip_topk:
                translation.buffer = topk_buffer
                translation.table = table
                translation.starts = query_start_loc
                translation.lengths = lengths
                translation.offsets = catlass_query_offsets
                translation.pages = cache.shape[0]
                translation.slots = slots
        else:
            output = model_attention(*args, cache_prefill_kv=getattr(metadata, "catlass_qsfa_cache_prefill_kv", False))
        return output if heads == CATLASS_QSFA_HEADS else output[:, :heads].contiguous()
    if getattr(metadata, "catlass_qsfa_requested", False):
        logger.warning_once("CATLASS QSFA is unavailable for this batch; using TileLang QSFA.")
    query = torch.cat((q_latent, q_rope), dim=-1)
    table = table[:, :QSFA_TABLE_WIDTH]
    if table.shape[1] < QSFA_TABLE_WIDTH:
        table = F.pad(table, (0, QSFA_TABLE_WIDTH - table.shape[1]))
    workspace = _workspace(torch.npu.current_stream(query.device))
    if workspace.qsfa is None or workspace.qsfa.batch != batch:
        from vllm_ascend.ops.tilelang.qsfa import QSFA

        workspace.qsfa = QSFA(query, indices)
    return workspace.qsfa(query, cache, indices.contiguous(), table.contiguous(), lengths.contiguous())


def try_catlass_qli(
    query: torch.Tensor,
    query_scale: torch.Tensor,
    weights: torch.Tensor,
    key: torch.Tensor,
    key_scale: torch.Tensor,
    table: torch.Tensor,
    query_start_loc: torch.Tensor | None,
    lengths: torch.Tensor,
    topk: int,
    *,
    host_lengths: tuple[tuple[int, ...], tuple[int, ...]] | None = None,
    prefill_layout: tuple[tuple[int, ...], int] | None = None,
    pa128_graph_decode: bool = False,
    decode_plan_cache: dict | None = None,
    pa128_eager_pages: int | None = None,
    allow_device_lengths: bool = True,
    fp32_qk: bool = False,
    prefill_plan_cache: dict | None = None,
) -> torch.Tensor | None:
    rows = query.shape[0]
    contiguous_cache = key.is_contiguous() and key_scale.is_contiguous()
    graph_pages = CATLASS_QLI_MAX_CONTEXT_TOKENS // PAGE_SIZE
    host_variant_name = host_variant(*host_lengths) if host_lengths is not None else None
    long_eager_decode = (
        not pa128_graph_decode
        and host_lengths is not None
        and topk == TOPK
        and _is_long_catlass_qli_decode(*host_lengths)
        and _is_eager_npu(query)
        and table.ndim == 2
        and rows == table.shape[0] * host_lengths[0][0]
        and table.shape[1] >= (max(host_lengths[1]) + PAGE_SIZE - 1) // PAGE_SIZE
    )
    # Uniform KV-consumer batches can reach eager execution outside a
    # recorded graph. Keep both contiguous and HiSparse pages on the FP32 scorer.
    live_eager_decode = (
        (fp32_qk or not contiguous_cache) and pa128_eager_pages is not None and topk == TOPK and _is_eager_npu(query)
    )
    live_pa128_decode = pa128_graph_decode or long_eager_decode or live_eager_decode
    host_pa128_decode = (
        host_lengths is not None
        and topk == TOPK
        and _is_eager_npu(query)
        and host_variant_name == "decode"
        and table.ndim == 2
        and rows == table.shape[0] * host_lengths[0][0]
        and table.shape[0] == len(host_lengths[0])
        and table.shape[1] >= (max(host_lengths[1]) + PAGE_SIZE - 1) // PAGE_SIZE
    )
    if host_pa128_decode and not pa128_graph_decode:
        live_pa128_decode = fp32_qk
        if fp32_qk:
            pa128_eager_pages = (max(host_lengths[1]) + PAGE_SIZE - 1) // PAGE_SIZE
    if (
        not _is_npu(query)
        or query.shape != (rows, CATLASS_QLI_HEADS, CATLASS_QLI_HEAD_DIM)
        or query.dtype != torch.float8_e4m3fn
        or query_scale.shape != (rows, CATLASS_QLI_HEADS, 2, 2)
        or query_scale.dtype != torch.float8_e8m0fnu
        or weights.shape != (rows, CATLASS_QLI_HEADS)
        or key.shape[1:] != (PAGE_SIZE, 1, CATLASS_QLI_HEAD_DIM)
        or key.dtype != torch.float8_e4m3fn
        or key_scale.shape != (*key.shape[:3], 2, 2)
        or key_scale.dtype != torch.float8_e8m0fnu
        or (
            not contiguous_cache
            and (
                not (live_pa128_decode or host_pa128_decode)
                or key.stride()[1:] != (128, 128, 1)
                or key_scale.stride()[1:] != (4, 4, 2, 1)
                or key.stride(0) < PAGE_SIZE * 128
                or key_scale.stride(0) < PAGE_SIZE * 4
            )
        )
        or table.ndim != 2
        or table.shape[1] == 0
        or table.dtype != torch.int32
        or not 1 <= topk <= CATLASS_QLI_MAX_TOPK
    ):
        return None

    batch = table.shape[0]
    if live_pa128_decode:
        try:
            from vllm_ascend.ops.cutlass.quant_lightning_indexer_v2.kernels.pa128.operator import run_graph_decode
        except ImportError as exc:
            logger.warning_once("CATLASS PA128 QLI import failed (%s); using the existing indexer backend.", str(exc))
            return None

        if not pa128_graph_decode:
            table = table[:, : graph_pages if long_eager_decode else pa128_eager_pages]
        if table.shape[1] > graph_pages:
            return None
        indices = run_graph_decode(
            query.contiguous(),
            key,
            weights.to(torch.float32).contiguous(),
            query_scale.contiguous(),
            key_scale,
            table.contiguous(),
            lengths.to(torch.int32).contiguous(),
            plan_cache=decode_plan_cache if pa128_graph_decode else None,
            allow_fallback=True,
            fp32_qk=fp32_qk,
        )
        if indices is not None and torch.npu.is_current_stream_capturing():
            logger.info_once(
                "CATLASS QLI captured PA128 with live KV lengths (batch=%d, rows=%d, fp32_qk=%s)",
                batch,
                rows,
                fp32_qk,
            )
        return indices

    try:
        from vllm_ascend.ops.cutlass.quant_lightning_indexer_v2.quant_lightning_indexer_v2_single import (
            quant_lightning_indexer_v2_single,
        )
    except ImportError as exc:
        logger.warning_once("CATLASS QLI import failed (%s); using the existing indexer backend.", str(exc))
        return None

    if host_lengths is not None and topk == TOPK and _is_eager_npu(query):
        query_lengths, key_lengths = host_lengths
        pages = (max(key_lengths) + PAGE_SIZE - 1) // PAGE_SIZE
        if (
            batch == len(query_lengths)
            and rows == sum(query_lengths)
            and table.shape[1] >= pages
            and (fp32_qk or host_variant_name is not None)
        ):
            indices, _ = quant_lightning_indexer_v2_single(
                query.contiguous(),
                key,
                weights.to(torch.float32).contiguous(),
                query_scale.contiguous(),
                key_scale,
                cu_seqlens_q=query_start_loc,
                seqused_k=lengths,
                block_table=table[:, :pages].contiguous(),
                query_lengths=query_lengths,
                key_lengths=key_lengths,
                topk=topk,
                quant_mode=3,
                mask_mode=3,
                fp32_qk=fp32_qk,
            )
            return indices.contiguous()

    if (
        (not allow_device_lengths and host_lengths is None)
        or query_start_loc is None
        or query_start_loc.shape != (batch + 1,)
        or lengths.shape != (batch,)
    ):
        return None
    query = query.contiguous()
    query_scale = query_scale.contiguous()
    weights = weights.to(torch.float32).contiguous()
    sequence_tensors = (query_start_loc, lengths)
    query_start_loc = query_start_loc.to(torch.int32).contiguous()
    lengths = lengths.to(torch.int32).contiguous()

    def select(query, query_scale, weights, table, starts, key_lengths, *, partition=None):
        prepared_plans = None
        if prefill_plan_cache is not None:
            # Key by the original tensors so casts and subranges created by
            # each layer still refer to the same immutable sequence metadata.
            prepared_plans = prefill_plan_cache.setdefault((sequence_tensors, partition), {})
        indices, _ = quant_lightning_indexer_v2_single(
            query,
            key,
            weights,
            query_scale,
            key_scale,
            cu_seqlens_q=starts,
            seqused_k=key_lengths,
            block_table=table,
            quant_mode=3,
            topk=topk,
            mask_mode=3,
            fp32_qk=fp32_qk,
            prepared_plans=prepared_plans,
        )
        return indices.contiguous()

    if fp32_qk and topk == TOPK and prefill_layout is not None and _can_run_dynamic_qli_prefill(query):
        from vllm_ascend.ops.cutlass.quant_lightning_indexer_v2.quant_lightning_indexer_v2_single import (
            prepare_qli_v2_pcp_prefill,
        )

        prepared = prepare_qli_v2_pcp_prefill(
            query, key, weights, query_scale, key_scale, table.contiguous(), query_start_loc, lengths, prefill_layout
        )
        if prepared is not None:
            indices, _ = prepared()
            return indices.contiguous()

    if prefill_layout is not None:
        offsets, key_length_bound = prefill_layout
        pages = (key_length_bound + PAGE_SIZE - 1) // PAGE_SIZE
        table = table[:, :pages].contiguous()
        # The UInt16 score workspace rounds the KV capacity to a 256-token tile.
        keys_per_row = (table.shape[1] + 1) // 2 * (2 * PAGE_SIZE)
        rows_per_launch = max(1, _CATLASS_QLI_SCORE_WORKSPACE_BYTES // (2 * keys_per_row))
        if rows > rows_per_launch:
            chunks = []
            for req, (start, stop) in enumerate(zip(offsets, offsets[1:])):
                for lo in range(start, stop, rows_per_launch):
                    hi = min(lo + rows_per_launch, stop)
                    # Keep the same right-aligned causal boundary for each query.
                    chunk_lengths = lengths[req : req + 1] - (stop - hi)
                    chunks.append(
                        select(
                            query[lo:hi],
                            query_scale[lo:hi],
                            weights[lo:hi],
                            table[req : req + 1],
                            query_start_loc.new_tensor((0, hi - lo)),
                            chunk_lengths,
                            partition=(req, lo, hi, stop),
                        )
                    )
            return torch.cat(chunks, dim=0)
    return select(query, query_scale, weights, table.contiguous(), query_start_loc, lengths)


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
) -> torch.Tensor | None:
    batch = table.shape[0]
    rows = batch * QLI_QUERY_TOKENS
    width = length // PAGE_SIZE
    if (
        topk != TOPK
        or query_shape != (rows, 32, 128)
        or query.dtype != torch.float8_e4m3fn
        or query_scale is None
        or query_scale.dtype != torch.float32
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
    if workspace.qli is None or workspace.qli_shape != (batch, length):
        from vllm_ascend.ops.tilelang.qli import Indexer

        workspace.qli = None
        workspace.qli = Indexer(batch, length)
        workspace.qli_shape = (batch, length)
    return workspace.qli(
        query.reshape(rows, 32, 128).contiguous(),
        key,
        query_scale.reshape(rows, 32).contiguous(),
        weights.to(torch.float32).contiguous(),
        key_scale.squeeze(-1),
        table[:, :width].contiguous(),
    )
