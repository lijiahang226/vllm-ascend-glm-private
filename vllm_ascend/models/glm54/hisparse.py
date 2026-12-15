# SPDX-License-Identifier: Apache-2.0

import torch
import torch.nn.functional as F
from vllm.forward_context import get_forward_context
from vllm.logger import logger

from vllm_ascend.hisparse.c8 import compact_c8_indices
from vllm_ascend.models.glm54.attention import _merge_banks
from vllm_ascend.models.glm54.qsmla import PAGE_SIZE, try_a3_qsmla_hisparse_decode


def two_bank_mla_hisparse(
    q_latent,
    q_rope,
    first_cache,
    local_cache,
    first_indices,
    block_table,
    query_start_loc,
    seq_lens,
    window,
    scale,
    local_block_table=None,
    *,
    quant_block_size,
    sfa_impl,
    metadata,
    physical_selection,
    physical_cache=None,
    qsmla_cache=None,
    prefer_resident_prefill=False,
):
    """Read Main through its existing HiSparse owner and Window through HMA.

    Decode reuses the first-pass residency decision. Prefill reads the Resident
    cache directly when available and otherwise stages one layer at a time.
    Neither path writes Main or advances its index-group swap state again.
    """
    from vllm_ascend.device.device_op import DeviceOperator

    tokens = q_latent.shape[0]
    decode = min(metadata.num_decode_tokens, tokens)
    if decode:
        if physical_selection is None or physical_selection[0].shape[0] != decode:
            raise RuntimeError("Loop decode requires its first-pass HiSparse physical selection")
        indices, mapped = physical_selection
        if physical_cache is None:
            physical_cache = sfa_impl.index_group.physical_kv_cache(sfa_impl.index_group_index)
        if (
            decode == tokens
            and not metadata.num_prefills
            and not metadata.uses_pcp_sharded_layout
            and q_latent.device.type == "npu"
            and physical_cache.dtype == torch.int8
            and window == quant_block_size == PAGE_SIZE
            and local_block_table is not None
        ):
            workspace = get_forward_context().additional_kwargs.setdefault("hisparse_qsmla", {})
            output = try_a3_qsmla_hisparse_decode(
                q_latent,
                q_rope,
                physical_cache if qsmla_cache is None else qsmla_cache,
                indices,
                query_start_loc,
                scale,
                indices_are_mapped=mapped,
                workspace=workspace,
                window_cache=local_cache[0],
                window_table=local_block_table,
                window_lengths=seq_lens,
            )
            if output is not None:
                logger.info_once("GLM-5.4 HiSparse Decode is using fused A3 INT8 QSMLA for main and window attention")
                return output
    if prefer_resident_prefill or metadata.uses_pcp_sharded_layout:
        rows = torch.arange(tokens, device=q_latent.device)
        requests = metadata.req_id_per_token[:tokens]
        if metadata.uses_pcp_sharded_layout:
            positions = metadata.positions[:tokens]
        else:
            positions = seq_lens[requests] - query_start_loc[requests + 1] + rows
        live = (rows < query_start_loc[-1]) & (seq_lens[requests] > 0)
        positions = positions.masked_fill(~live, -1)
    else:
        query_lens = query_start_loc[1:] - query_start_loc[:-1]
        requests = torch.repeat_interleave(
            torch.arange(query_lens.numel(), device=q_latent.device), query_lens, output_size=tokens
        )
        positions = seq_lens[requests] - query_start_loc[requests + 1] + torch.arange(tokens, device=q_latent.device)
    local = positions[:, None] - torch.arange(window - 1, -1, -1, device=q_latent.device)
    local = compact_c8_indices(local.masked_fill(local < 0, -1).to(torch.int32))
    local = F.pad(local, (0, -local.shape[-1] % quant_block_size), value=-1).unsqueeze(1)
    local_result = DeviceOperator.execute_sparse_flash_attention_process(
        sfa_impl,
        q_latent,
        q_rope,
        local_cache,
        local,
        metadata,
        query_start_loc[1:],
        seq_lens,
        block_table=local_block_table,
        sparse_mode=0,
        return_lse=True,
        packed_query=torch.cat((q_latent, q_rope), dim=-1),
    )
    results = []
    if decode:
        results.append(
            sfa_impl._c8_physical_attention(
                q_latent[:decode],
                q_rope[:decode],
                physical_cache,
                indices,
                indices_are_mapped=mapped,
                logical_indices_cache=qsmla_cache,
                return_lse=True,
            )
        )
    if metadata.num_prefills:
        indices = first_indices.reshape(tokens, -1)[decode:]
        indices = indices.masked_fill((indices < 0) | (indices > positions[decode:, None]), -1)
        if metadata.prefill_valid_token_mask is not None:
            indices = torch.where(metadata.prefill_valid_token_mask[decode:tokens], indices, -1)
        prefill_q, prefill_rope = q_latent[decode:], q_rope[decode:]
        resident = sfa_impl._c8_resident_prefill_view(metadata) if prefer_resident_prefill else None
        if resident is None:
            staged, physical = sfa_impl._stage_prefill_topk(indices, metadata)
            results.append(sfa_impl._c8_physical_attention(prefill_q, prefill_rope, staged, physical, return_lse=True))
        else:
            storage, table = resident
            num_decodes = metadata.num_decodes
            results.append(
                DeviceOperator.execute_sparse_flash_attention_process(
                    sfa_impl,
                    prefill_q,
                    prefill_rope,
                    (storage.unsqueeze(2),),
                    compact_c8_indices(indices).to(torch.int32).unsqueeze(1),
                    metadata,
                    query_start_loc[num_decodes + 1 :] - decode,
                    seq_lens[num_decodes:],
                    block_table=table,
                    sparse_mode=0,
                    return_lse=True,
                    packed_query=torch.cat((prefill_q, prefill_rope), dim=-1),
                )
            )
    if not results:
        return torch.zeros_like(q_latent)
    first = (
        results[0]
        if len(results) == 1
        else tuple(torch.cat(parts, dim=axis) for parts, axis in zip(zip(*results), (0, 1, 1)))
    )
    return _merge_banks(first, local_result)
