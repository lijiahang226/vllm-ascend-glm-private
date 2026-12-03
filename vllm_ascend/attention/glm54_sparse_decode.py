# SPDX-License-Identifier: Apache-2.0

from functools import cache, lru_cache
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import get_forward_context

from vllm_ascend.attention.attention_v1 import AscendAttentionState
from vllm_ascend.device.device_config import is_950

if TYPE_CHECKING:
    from vllm.config import VllmConfig

    from vllm_ascend.attention.utils import AscendCommonAttentionMetadata
    from vllm_ascend.ops.tilelang.qli import Indexer
    from vllm_ascend.ops.tilelang.qsfa import QSFA


PAGE_SIZE = 128
TOPK = 2048
QSFA_QUERY_TOKENS = 6
QSFA_MAX_BATCH = 50
QSFA_TABLE_WIDTH = 1024
CATLASS_QSFA_TABLE_WIDTH = 1280
QSFA_SCALE = 0.0625


def supports_glm54_sparse_decode(vllm_config: "VllmConfig", *, allow_pcp: bool = False) -> bool:
    parallel = vllm_config.parallel_config
    return (
        getattr(vllm_config.model_config.hf_text_config, "model_type", None) == "glm_loop_text"
        and parallel.tensor_parallel_size == 1
        and (allow_pcp or parallel.prefill_context_parallel_size == 1)
        and parallel.decode_context_parallel_size == 1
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


def is_uniform_decode(metadata: "AscendCommonAttentionMetadata", query_tokens: int, max_batch: int) -> bool:
    batch = metadata.num_reqs
    if (
        batch > max_batch
        or metadata.num_actual_tokens != batch * query_tokens
        or not _is_unpadded_causal_decode(metadata)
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


def get_catlass_qsfa_query_offsets(
    metadata: "AscendCommonAttentionMetadata", table_width: int
) -> tuple[int, ...] | None:
    if not (
        table_width > 0
        and _is_unpadded_causal_decode(metadata)
        and qsfa_fits_page_table(metadata, table_width, max_table_width=CATLASS_QSFA_TABLE_WIDTH)
    ):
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


def get_qli_capacity(
    metadata: "AscendCommonAttentionMetadata", *, graph_capture: bool = False, page_size: int = PAGE_SIZE
) -> int | None:
    """Use live CPU bounds in eager mode and the full page table for capture."""
    batch = metadata.num_reqs
    if (
        batch <= 0
        or metadata.attn_state not in (AscendAttentionState.DecodeOnly, AscendAttentionState.SpecDecoding)
        or metadata.causal is not True
        or metadata.num_input_tokens < metadata.num_actual_tokens
        or (metadata.is_prefilling is not None and metadata.is_prefilling[:batch].any())
    ):
        return None
    starts = metadata.query_start_loc_cpu[: batch + 1]
    if (
        starts.numel() != batch + 1
        or int(starts[0]) != 0
        or int(starts[-1]) not in (metadata.num_actual_tokens, metadata.num_input_tokens)
        or bool((starts.diff() < 0).any())
    ):
        return None
    if graph_capture:
        # Dummy capture lengths are not a bound on subsequent decode steps.
        # Device lengths and offsets still determine each row's causal prefix.
        return metadata.block_table_tensor.shape[1] * page_size
    lengths = metadata.seq_lens_cpu_upper_bound
    if lengths is None and metadata.seq_lens_cpu_is_exact:
        lengths = metadata.seq_lens_cpu
    if lengths is None or lengths.numel() < batch or bool((lengths[:batch] < 0).any()):
        return None
    return int(lengths[:batch].max())


class _SparseDecodeWorkspace:
    def __init__(self) -> None:
        self.qsfa: QSFA | None = None
        self.qli: Indexer | None = None


@lru_cache(maxsize=1)
def _workspace(stream: torch.npu.Stream) -> _SparseDecodeWorkspace:
    # Sequential layers on a worker stream reuse one workspace per operator.
    # Each call site consumes its result on that stream before reuse.
    return _SparseDecodeWorkspace()


@cache
def _graph_workspace(stream: torch.npu.Stream) -> _SparseDecodeWorkspace:
    # Captured addresses must survive eager work and captures on other streams.
    # Worker capture streams are bounded and these buffers live with its graphs.
    return _SparseDecodeWorkspace()


def _is_npu(query: torch.Tensor) -> bool:
    return query.device.type == "npu"


def _is_eager_npu(query: torch.Tensor) -> bool:
    return (
        _is_npu(query)
        and get_forward_context().cudagraph_runtime_mode == CUDAGraphMode.NONE
        and not torch.npu.is_current_stream_capturing()
    )


def qsfa_enabled(metadata):
    return (
        getattr(metadata, "use_tilelang_qsfa", False) is True
        or getattr(metadata, "catlass_qsfa_query_offsets", None) is not None
    )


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


def try_qsfa(
    q_latent: torch.Tensor,
    q_rope: torch.Tensor | None,
    cache: torch.Tensor,
    indices: torch.Tensor,
    table: torch.Tensor | None,
    lengths: torch.Tensor,
    scale: float,
    metadata,
) -> torch.Tensor | None:
    physical = table is None
    catlass_query_offsets = getattr(metadata, "catlass_qsfa_query_offsets", None)
    use_tilelang = getattr(metadata, "use_tilelang_qsfa", False) is True
    query_start_loc = metadata.query_start_loc
    if physical:
        if query_start_loc is None or cache.shape[0] == 0:
            return None
        batch = query_start_loc.numel() - 1
        lengths = lengths.expand(batch)
    else:
        batch = table.shape[0]
    rows = q_latent.shape[0]
    if (
        q_latent.shape != (rows, 64, 512)
        or q_latent.dtype != torch.bfloat16
        or q_rope is None
        or q_rope.shape != (rows, 64, 64)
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
        catlass_query_offsets is not None
        and len(catlass_query_offsets) == batch + 1
        and catlass_query_offsets[-1] == rows
        and query_start_loc is not None
        and query_start_loc.shape == (batch + 1,)
        and query_start_loc.dtype == torch.int32
        and query_start_loc.device == q_latent.device
    )
    if not catlass and (
        not use_tilelang or not _is_eager_npu(q_latent) or rows != batch * QSFA_QUERY_TOKENS or scale != QSFA_SCALE
    ):
        return None
    if physical:
        width = CATLASS_QSFA_TABLE_WIDTH if catlass else QSFA_TABLE_WIDTH
        if cache.shape[0] <= width:
            table = torch.arange(cache.shape[0], dtype=torch.int32, device=cache.device).expand(batch, -1)
        else:
            # The referenced page count can change on every replay.
            if not _is_eager_npu(q_latent):
                return None
            offsets = catlass_query_offsets if catlass else range(0, rows + 1, QSFA_QUERY_TOKENS)
            compact = _compact_qsfa_pages(indices, offsets, width)
            if compact is None:
                return None
            indices, table = compact
        if not catlass:
            # Resolver slots are causal already. Keep every slot and TopK column visible to all six queries.
            lengths = indices.new_full((batch,), max(table.shape[1] * PAGE_SIZE, TOPK) + QSFA_QUERY_TOKENS - 1)
    if catlass:
        from vllm_ascend.ops.cutlass.mixed_quant_sparse_flash_mla_quant_mode2 import run

        output, _ = run(
            torch.cat((q_latent, q_rope), dim=-1),
            2,
            ori_kv=cache,
            ori_sparse_indices=indices.contiguous(),
            ori_block_table=table[:, :CATLASS_QSFA_TABLE_WIDTH].contiguous(),
            cu_seqlens_q=query_start_loc.contiguous(),
            seqused_ori_kv=lengths.contiguous(),
            softmax_scale=scale,
            ori_mask_mode=0 if physical else 3,
            layout_q="TND",
            layout_kv="PA_BSND",
            query_offsets_cpu=catlass_query_offsets,
        )
        return output
    query = torch.cat((q_latent, q_rope), dim=-1)
    table = table[:, :QSFA_TABLE_WIDTH]
    if table.shape[1] < QSFA_TABLE_WIDTH:
        table = F.pad(table, (0, QSFA_TABLE_WIDTH - table.shape[1]))
    workspace = _workspace(torch.npu.current_stream(query.device))
    if workspace.qsfa is None or workspace.qsfa.batch != batch:
        from vllm_ascend.ops.tilelang.qsfa import QSFA

        workspace.qsfa = QSFA(query, indices)
    return workspace.qsfa(query, cache, indices.contiguous(), table.contiguous(), lengths.contiguous())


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
    *,
    query_start_loc: torch.Tensor | None,
    seq_lens: torch.Tensor | None,
) -> torch.Tensor | None:
    if query_shape is None or len(query_shape) != 3 or key.ndim != 4 or table.ndim != 2:
        return None
    rows, heads, head_dim = query_shape
    batch = table.shape[0]
    page_size = key.shape[1]
    if (
        topk != TOPK
        or batch < 1
        or not 1 <= heads <= 128
        or head_dim not in (64, 128, 256)
        or page_size not in (64, 128, 256)
        or rows == 0
        or query.numel() != rows * heads * head_dim
        or query.dtype != torch.float8_e4m3fn
        or query_scale is None
        or query_scale.dtype != torch.float32
        or query_scale.numel() != rows * heads
        or weights.shape != (rows, heads)
        or key.shape[2:] != (1, head_dim)
        or key.dtype != torch.float8_e4m3fn
        or not key.is_contiguous()
        or key_scale.shape != (*key.shape[:-1], 1)
        or key_scale.dtype != torch.float32
        or not key_scale.is_contiguous()
        or not 0 <= length <= table.shape[1] * page_size
        or table.dtype != torch.int32
        or query_start_loc is None
        or query_start_loc.shape != (batch + 1,)
        or seq_lens is None
        or seq_lens.shape != (batch,)
        or query_start_loc.dtype not in (torch.int32, torch.int64)
        or seq_lens.dtype not in (torch.int32, torch.int64)
        or not _is_npu(query)
    ):
        return None
    tensors = (query_scale, weights, key, key_scale, table, query_start_loc, seq_lens)
    if any(value.device != query.device for value in tensors):
        return None
    stream = torch.npu.current_stream(query.device)
    workspace = _workspace(stream) if _is_eager_npu(query) else _graph_workspace(stream)
    # The wrapper rounds storage to partition boundaries. Kernel dimensions are
    # dynamic, so a changing host upper bound does not trigger recompilation.
    if workspace.qli is None:
        from vllm_ascend.ops.tilelang.qli import Indexer

        workspace.qli = Indexer(length)
    else:
        # Shrink the active range after long requests leave the batch, retaining
        # allocated storage. This avoids scanning a stale million-token capacity.
        workspace.qli.length = length
    return workspace.qli(
        query.reshape(rows, heads, head_dim).contiguous(),
        key,
        query_scale.reshape(rows, heads).contiguous(),
        weights.to(torch.float32).contiguous(),
        key_scale.squeeze(-1),
        table.contiguous(),
        query_start_loc=query_start_loc.to(torch.int32).contiguous(),
        seq_lens=seq_lens.to(torch.int32).contiguous(),
    )
