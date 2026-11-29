# SPDX-License-Identifier: Apache-2.0

import pytest
import torch


@pytest.mark.parametrize("query_lengths", [(6,), (6,) * 8, (1, 5, 6)])
def test_cutlass_qsfa_paged_decode(query_lengths):
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available() or "950" not in torch.npu.get_device_name(0):
        pytest.skip("Requires Ascend 950")
    pytest.importorskip("catlass.tla")
    from vllm_ascend.ops.cutlass.mixed_quant_sparse_flash_mla_quant_mode2 import run

    rng = torch.Generator().manual_seed(547)
    pages = 24
    length = pages * 128
    batch = len(query_lengths)
    offsets = (0, *torch.tensor(query_lengths).cumsum(0).tolist())
    q = torch.randn(offsets[-1], 64, 576, generator=rng).bfloat16()
    latent = torch.randn(pages, 128, 512, generator=rng).to(torch.float8_e4m3fn)
    rope = torch.randn(pages, 128, 64, generator=rng).bfloat16()
    scales = 0.5 + torch.rand(pages, 128, 4, generator=rng)
    packed = torch.cat([x.view(torch.uint8) for x in (latent, rope, scales)], dim=-1)
    table = torch.stack([torch.randperm(pages, generator=rng) for _ in range(batch)]).int()
    indices = torch.stack(
        [torch.randperm(length - step + row + 1, generator=rng)[:2048] for step in query_lengths for row in range(step)]
    ).int()
    output, _ = run(
        q.npu(),
        2,
        ori_kv=packed.unsqueeze(2).npu(),
        ori_sparse_indices=indices[:, None].npu(),
        ori_block_table=table.npu(),
        cu_seqlens_q=torch.tensor(offsets, dtype=torch.int32).npu(),
        seqused_ori_kv=torch.full((batch,), length, dtype=torch.int32).npu(),
        rope_head_dim=64,
        softmax_scale=0.0625,
        ori_mask_mode=3,
        layout_q="TND",
        layout_kv="PA_BSND",
        query_offsets_cpu=offsets if batch > 1 else None,
    )
    assert output.shape == (offsets[-1], 64, 512) and output.dtype == torch.bfloat16
    values = (latent.float().view(pages, 128, 4, 128) * scales.unsqueeze(-1)).reshape(-1, 512).bfloat16().float()
    keys = torch.cat([values, rope.float().reshape(-1, 64)], dim=-1)
    output = output.cpu().float()
    for req, (start, end) in enumerate(zip(offsets, offsets[1:])):
        for row in range(start, end):
            logical = indices[row].long()
            physical = table[req, logical // 128].long() * 128 + logical % 128
            ref = ((q[row].float() @ keys[physical].T) * 0.0625).softmax(-1) @ values[physical]
            assert (output[row] - ref).norm() / ref.norm() < 0.008
