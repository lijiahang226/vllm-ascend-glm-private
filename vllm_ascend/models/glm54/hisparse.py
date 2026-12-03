# SPDX-License-Identifier: Apache-2.0

import torch
import torch.nn.functional as F

from vllm_ascend.hisparse.c8 import compact_c8_indices
from vllm_ascend.models.glm54.attention import _merge_banks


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
):
    """Read Main through its existing HiSparse owner and Window through HMA.

    Decode reuses the completed first-pass residency decision. Prefill stages
    one layer at a time using Core's original Host/Resident source plan.
    Neither path writes Main or advances its index-group swap state again.
    """
    from vllm_ascend.device.device_op import DeviceOperator

    tokens = q_latent.shape[0]
    rows = torch.arange(tokens, device=q_latent.device)
    requests = metadata.req_id_per_token[:tokens]
    if metadata.uses_pcp_sharded_layout:
        positions = metadata.positions[:tokens]
    else:
        positions = seq_lens[requests] - query_start_loc[requests + 1] + rows
    live = (rows < query_start_loc[-1]) & (seq_lens[requests] > 0)
    positions = positions.masked_fill(~live, -1)
    selected = first_indices.reshape(tokens, -1)
    selected = selected.masked_fill((selected < 0) | (selected > positions[:, None]), -1)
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
    group = sfa_impl.index_group
    layer = sfa_impl.index_group_index
    decode = metadata.num_decode_tokens
    results = []
    if decode:
        if physical_selection is None or physical_selection[0].shape[0] != decode:
            raise RuntimeError("Loop decode requires its first-pass HiSparse physical selection")
        indices, mapped = physical_selection
        results.append(
            sfa_impl._c8_physical_attention(
                q_latent[:decode],
                q_rope[:decode],
                group.physical_kv_cache(layer),
                indices,
                indices_are_mapped=mapped,
                return_lse=True,
            )
        )
    if metadata.num_prefills:
        indices = selected[decode:]
        if metadata.prefill_valid_token_mask is not None:
            indices = torch.where(metadata.prefill_valid_token_mask[decode:tokens], indices, -1)
        staged, physical = sfa_impl._stage_prefill_topk(indices, metadata)
        results.append(
            sfa_impl._c8_physical_attention(q_latent[decode:], q_rope[decode:], staged, physical, return_lse=True)
        )
    if not results:
        return torch.zeros_like(q_latent)
    first = tuple(torch.cat(parts, dim=axis) for parts, axis in zip(zip(*results), (0, 1, 1)))
    return _merge_banks(first, local_result)
