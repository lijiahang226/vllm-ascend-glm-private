# SPDX-License-Identifier: Apache-2.0

import pytest
import torch


@pytest.mark.parametrize("batch", [1, 8])
def test_cutlass_qsfa_paged_decode(batch):
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available() or "950" not in torch.npu.get_device_name(0):
        pytest.skip("Requires Ascend 950")
    pytest.importorskip("catlass.tla")
    from vllm_ascend.ops.cutlass.mixed_quant_sparse_flash_mla_quant_mode2 import run

    rng = torch.Generator().manual_seed(547)
    pages = 24
    length = pages * 128
    q = torch.randn(batch * 6, 64, 576, generator=rng).bfloat16()
    latent = torch.randn(pages, 128, 512, generator=rng).to(torch.float8_e4m3fn)
    rope = torch.randn(pages, 128, 64, generator=rng).bfloat16()
    scales = 0.5 + torch.rand(pages, 128, 4, generator=rng)
    packed = torch.cat([x.view(torch.uint8) for x in (latent, rope, scales)], dim=-1)
    table = torch.stack([torch.randperm(pages, generator=rng) for _ in range(batch)]).int()
    indices = torch.stack(
        [torch.randperm(length - 5 + row % 6, generator=rng)[:2048] for row in range(batch * 6)]
    ).int()
    output, _ = run(
        q.npu(),
        2,
        ori_kv=packed.unsqueeze(2).npu(),
        ori_sparse_indices=indices[:, None].npu(),
        ori_block_table=table.npu(),
        cu_seqlens_q=torch.arange(0, 6 * batch + 1, 6, dtype=torch.int32).npu(),
        seqused_ori_kv=torch.full((batch,), length, dtype=torch.int32).npu(),
        rope_head_dim=64,
        softmax_scale=0.0625,
        ori_mask_mode=3,
        layout_q="TND",
        layout_kv="PA_BSND",
    )
    assert output.shape == (batch * 6, 64, 512) and output.dtype == torch.bfloat16
    values = (latent.float().view(pages, 128, 4, 128) * scales.unsqueeze(-1)).reshape(-1, 512).bfloat16().float()
    keys = torch.cat([values, rope.float().reshape(-1, 64)], dim=-1)
    for row in range(batch * 6):
        logical = indices[row].long()
        physical = table[row // 6, logical // 128].long() * 128 + logical % 128
        ref = ((q[row].float() @ keys[physical].T) * 0.0625).softmax(-1) @ values[physical]
        assert (output[row].cpu().float() - ref).norm() / ref.norm() < 0.008
