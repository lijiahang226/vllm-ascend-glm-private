# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Real paged SFA regression: valid-prefix padding and a shared softmax."""

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.models.glm_loop.ops import causal_window_indices, merge_attention_banks
from vllm_ascend.utils import enable_custom_op


@pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="Validated A5 SFA/LSE kernel")
@pytest.mark.parametrize("heads", [8, 16, 64])
def test_glm_loop_dual_bank_paged_attention(heads):
    enable_custom_op()
    torch.manual_seed(19)
    device = "npu:0"
    dtype = torch.bfloat16
    dim, rope_dim, block_size = 512, 64, 128
    seq_lens = torch.tensor([3, 133, 141], dtype=torch.int32, device=device)
    query_lens = torch.tensor([3, 5, 8], dtype=torch.int32, device=device)
    positions = torch.tensor([0, 1, 2, 131, 132, 138, 139, 140], dtype=torch.int32, device=device)
    block_table = torch.tensor([[4, 4], [2, 0], [3, 1]], dtype=torch.int32, device=device)
    query = torch.randn(8, heads, dim, device=device, dtype=dtype)
    query_rope = torch.randn(8, heads, rope_dim, device=device, dtype=dtype)
    banks = [
        (
            torch.randn(5, block_size, 1, dim, device=device, dtype=dtype),
            torch.randn(5, block_size, 1, rope_dim, device=device, dtype=dtype),
        )
        for _ in range(2)
    ]
    topk = torch.full((8, 1, 2048), -1, device=device, dtype=torch.int32)
    topk[:, 0, :32] = torch.arange(0, 128, 4, device=device, dtype=torch.int32)
    topk.masked_fill_(topk > positions[:, None, None], -1)
    window = causal_window_indices(positions, 128)
    scale = (192 + rope_dim) ** -0.5
    results = [
        torch.ops._C_ascend.npu_sparse_flash_attention(
            query=query,
            key=bank[0],
            value=bank[0],
            sparse_indices=indices,
            scale_value=scale,
            sparse_block_size=1,
            block_table=block_table,
            actual_seq_lengths_query=query_lens,
            actual_seq_lengths_kv=seq_lens,
            query_rope=query_rope,
            key_rope=bank[1],
            layout_query="TND",
            layout_kv="PA_BSND",
            sparse_mode=0,
            attention_mode=2,
            return_softmax_lse=True,
        )
        for bank, indices in zip(banks, (topk, window))
    ]
    actual = merge_attention_banks(*results).cpu().float()
    q, qr = query.cpu().float(), query_rope.cpu().float()
    cpu_banks = [(k.cpu().float(), r.cpu().float()) for k, r in banks]
    expected = []
    for row in range(8):
        request = 0 if row < 3 else (1 if row < 5 else 2)
        keys, ropes = [], []
        for (key, rope), selected in zip(cpu_banks, (topk.cpu(), window.cpu())):
            ids = selected[row, 0]
            ids = ids[(ids >= 0) & (ids <= positions[row].item())]
            pages = block_table.cpu()[request, ids // block_size].long()
            offsets = (ids % block_size).long()
            keys.append(key[pages, offsets, 0])
            ropes.append(rope[pages, offsets, 0])
        k, kr = torch.cat(keys), torch.cat(ropes)
        logits = (q[row] @ k.T + qr[row] @ kr.T) * scale
        expected.append(logits.softmax(-1) @ k)
    expected = torch.stack(expected)
    torch.testing.assert_close(actual, expected, atol=0.025, rtol=0.025)
