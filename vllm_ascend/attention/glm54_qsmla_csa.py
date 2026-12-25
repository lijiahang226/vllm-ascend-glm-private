# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass, field
from functools import lru_cache
from importlib.metadata import PackageNotFoundError, version
from typing import TYPE_CHECKING

import torch
from packaging.version import InvalidVersion, Version
from vllm.logger import logger
from vllm.utils.torch_utils import async_tensor_h2d

from vllm_ascend.attention.glm54_sparse_decode import (
    CATLASS_QSFA_HEADS,
    CATLASS_TP8_HEADS,
    PAGE_SIZE,
    TOPK,
    _is_eager_npu,
    _is_npu,
    get_catlass_qsfa_query_offsets,
    is_unpadded_pcp_decode,
    pack_catlass_query,
)
from vllm_ascend.attention.utils import SFA_QSFA_TILE_SIZE

if TYPE_CHECKING:
    from vllm_ascend.attention.sfa_v1 import AscendSFAMetadata
    from vllm_ascend.attention.utils import AscendCommonAttentionMetadata


CSA_MAX_TABLE_WIDTH = 8192
CSA_MAX_QUERY_LENGTH = 65536
CSA_LATENT_DIM = 512
CSA_ROPE_DIM = 64
CSA_RECORD_BYTES = 656


@dataclass(frozen=True)
class CatlassCsaBatch:
    query_offsets: tuple[int, ...]
    kv_lengths: tuple[int, ...] | None
    # Pass1 and Pass2 can have separate buffers for the same logical batch.
    device_kv_lengths: torch.Tensor | None = field(default=None, compare=False, repr=False)


def get_catlass_csa_batch(
    metadata: "AscendCommonAttentionMetadata",
    table_width: int,
    *,
    speculative: bool,
    pcp: bool = False,
    allow_pcp_prefill: bool = False,
) -> CatlassCsaBatch | None:
    pcp_prefill_offsets = (
        get_catlass_qsfa_query_offsets(metadata, table_width, allow_pcp_prefill=True)
        if pcp and allow_pcp_prefill and not is_unpadded_pcp_decode(metadata)
        else None
    )
    # The normal scheduler lengths are exact without speculative rejection.
    # Speculative batches need the runner's rejection-corrected CPU snapshot.
    if (
        not 1 <= table_width <= CSA_MAX_TABLE_WIDTH
        or not metadata.causal
        or (pcp and pcp_prefill_offsets is None and not is_unpadded_pcp_decode(metadata))
        or metadata.num_reqs == 0
        or (pcp_prefill_offsets is None and metadata.num_actual_tokens != metadata.num_input_tokens)
        or metadata.seq_lens_cpu is None
        or (speculative and pcp_prefill_offsets is None and not metadata.seq_lens_cpu_is_exact)
    ):
        return None

    batch_size = metadata.num_reqs
    offsets = pcp_prefill_offsets or tuple(metadata.query_start_loc_cpu[: batch_size + 1].tolist())
    lengths = metadata.seq_lens_cpu[:batch_size].tolist()
    if (
        len(offsets) != batch_size + 1
        or len(lengths) != batch_size
        or offsets[0] != 0
        or offsets[-1] != metadata.num_actual_tokens
        or any(
            not 0 < end - start <= length <= table_width * PAGE_SIZE
            for start, end, length in zip(offsets, offsets[1:], lengths)
        )
    ):
        return None
    device_kv_lengths = None
    if pcp_prefill_offsets is not None and _is_npu(metadata.seq_lens):
        # Each local PCP span has its own causal end. Upload the validated
        # snapshot once per metadata build, outside the per-layer launch path.
        device_kv_lengths = async_tensor_h2d(lengths, metadata.seq_lens.device, torch.int32)
    return CatlassCsaBatch(offsets, tuple(lengths), device_kv_lengths)


def get_catlass_csa_decode_batch(
    metadata: "AscendCommonAttentionMetadata", table_width: int, *, pcp: bool = False
) -> CatlassCsaBatch | None:
    if not 1 <= table_width <= CSA_MAX_TABLE_WIDTH or (pcp and not is_unpadded_pcp_decode(metadata)):
        return None
    offsets = get_catlass_qsfa_query_offsets(metadata, table_width)
    if offsets is None or any(end - start != offsets[1] for start, end in zip(offsets, offsets[1:])):
        return None
    # Uniform query partition is fixed by the decode capture. KV lengths are
    # read by the resolver from the runner's device buffer on every replay.
    return CatlassCsaBatch(offsets, None)


@lru_cache(maxsize=1)
def _has_catlass_csa() -> bool:
    try:
        import catlass
        import catlass.tla

        loaded_version = getattr(catlass, "__version__", None)
        if loaded_version is None:
            loaded_version = version("ascend-catlass")
    except (ImportError, PackageNotFoundError):
        loaded_version = None
    try:
        # catlass-dist's profiling wheel reports 0.0.0. Require the public
        # profiling and compilation APIs for this development build.
        if loaded_version == "0.0.0":
            experimental = getattr(catlass.tla, "experimental", None)
            if callable(getattr(experimental, "params", None)) and callable(getattr(catlass.tla, "compile", None)):
                return True
        if loaded_version and Version(loaded_version) >= Version("2.3.0"):
            return True
    except InvalidVersion:
        pass
    logger.warning_once(
        "CATLASS QSMLA CSA needs DSL >= 2.3.0 (loaded %r); using the existing Pass2 attention backend.",
        loaded_version,
    )
    return False


def _supported_cache(cache: tuple[torch.Tensor, ...], device: torch.device) -> bool:
    return (
        len(cache) == 1
        and cache[0].shape[1:] == (PAGE_SIZE, 1, CSA_RECORD_BYTES)
        and 0 < cache[0].shape[0] < (1 << 25)
        and cache[0].dtype == torch.float8_e4m3fn
        and cache[0].device == device
        and cache[0].is_contiguous()
    )


def try_catlass_csa(
    q_latent: torch.Tensor,
    q_rope: torch.Tensor,
    main_cache: tuple[torch.Tensor, ...],
    window_cache: tuple[torch.Tensor, ...],
    first_indices: torch.Tensor,
    main_metadata: "AscendSFAMetadata",
    window_metadata: "AscendSFAMetadata",
    window: int,
    scale: float,
    quant_block_size: int | None,
    *,
    dcp: bool = False,
    sharded_main: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor] | None:
    batch = main_metadata.catlass_csa_batch
    window_batch = window_metadata.catlass_csa_batch
    # Both model passes operate at the same logical position in each request.
    if batch is None or batch != window_batch:
        return None

    rows = q_latent.shape[0]
    heads = q_latent.shape[1]
    device = q_latent.device
    graph_decode = batch.kv_lengths is None and (
        not dcp
        or (
            sharded_main
            and all(
                end - start == batch.query_offsets[1]
                for start, end in zip(batch.query_offsets, batch.query_offsets[1:])
            )
        )
    )
    if (
        batch.query_offsets[-1] != rows
        or window != PAGE_SIZE
        or quant_block_size != SFA_QSFA_TILE_SIZE
        or heads not in (CATLASS_QSFA_HEADS, CATLASS_TP8_HEADS)
        or q_latent.shape[1:] != (heads, CSA_LATENT_DIM)
        or q_rope.shape != (rows, heads, CSA_ROPE_DIM)
        or q_latent.dtype != torch.bfloat16
        or q_rope.dtype != torch.bfloat16
        or q_rope.device != device
        or main_metadata.block_size != PAGE_SIZE
        or window_metadata.block_size != PAGE_SIZE
        or (not _is_npu(q_latent) if graph_decode else not _is_eager_npu(q_latent))
        or not _supported_cache(main_cache, device)
        or not _supported_cache(window_cache, device)
        or first_indices.shape not in ((rows, TOPK), (rows, 1, TOPK))
        or first_indices.dtype != torch.int32
        or first_indices.device != device
        or any(
            table.dtype != torch.int32 or table.device != device
            for table in (main_metadata.block_table, window_metadata.block_table)
        )
        or not _has_catlass_csa()
    ):
        return None

    # The window bank uses Pass2 KV and its page table. The sparse bank uses
    # Pass1 KV and the logical Top-K indices from the shared index cache.
    banks = (
        window_cache[0],
        window_metadata.block_table.contiguous(),
        main_cache[0],
        main_metadata.block_table.contiguous(),
    )
    indices = first_indices.contiguous().view(rows, TOPK)
    ori_lengths, cmp_lengths = window_metadata.seq_lens, main_metadata.seq_lens
    # The public two-bank API represents causal ends for both banks.
    # Explicit DCP positions and pre-masked shards require the native path.
    if dcp or sharded_main:
        return None
    from flashinfer import glm_v5

    requests = len(batch.query_offsets) - 1
    if (
        not 0 < requests < 2**31
        or not 0 < rows < 2**31
        or any(end - start > CSA_MAX_QUERY_LENGTH for start, end in zip(batch.query_offsets, batch.query_offsets[1:]))
    ):
        return None
    if graph_decode:
        if any(
            lengths.shape != (requests,) or lengths.device != device or lengths.dtype != torch.int32
            for lengths in (ori_lengths, cmp_lengths)
        ) or any(
            table.ndim != 2 or table.shape[0] != requests or not 1 <= table.shape[1] <= CSA_MAX_TABLE_WIDTH
            for table in (banks[1], banks[3])
        ):
            return None
    else:
        shared_lengths = batch.device_kv_lengths
        if shared_lengths is None or shared_lengths.device != device:
            shared_lengths = torch.tensor(batch.kv_lengths, dtype=torch.int32, device=device)
        ori_lengths = cmp_lengths = shared_lengths
    starts = None
    if any(offset != i * batch.query_offsets[1] for i, offset in enumerate(batch.query_offsets)):
        starts = getattr(main_metadata, "query_start_loc", None)
        if starts is None:
            starts = torch.tensor(batch.query_offsets, dtype=torch.int32, device=device)
        starts = starts.contiguous()
    output, _ = glm_v5.mixed_quant_sparse_flash_mla(
        pack_catlass_query(q_latent, q_rope),
        banks[0],
        banks[2],
        banks[1],
        banks[3],
        indices,
        ori_lengths.contiguous(),
        cmp_lengths.contiguous(),
        cu_seqlens_q=starts,
        softmax_scale=scale,
        backend="catlass_dsl",
    )
    logger.info_once(
        "FlashInfer CATLASS public mixed_quant_sparse_flash_mla executed for GLM-5.4 (PCP prefill=%s)",
        getattr(main_metadata, "pcp_has_global_prefill", False),
    )
    output = output if heads == CATLASS_QSFA_HEADS else output[:, :heads].contiguous()
    return output
