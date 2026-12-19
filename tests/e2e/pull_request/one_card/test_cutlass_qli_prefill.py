# SPDX-License-Identifier: Apache-2.0

from unittest.mock import patch

import pytest
import torch


@pytest.mark.parametrize("offsets", [(0, 4, 12), (0, 12, 140)])
def test_qli_prefill_private_score_ring(offsets):
    """Cover fewer tiles than cores and a partial second pass with live PCP lengths."""
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available() or "950" not in torch.npu.get_device_name(0):
        pytest.skip("Requires Ascend 950")
    pytest.importorskip("catlass.tla")
    from vllm_ascend.ops.cutlass.quant_lightning_indexer_v2 import quant_lightning_indexer_v2_single as qli

    rows = offsets[-1]
    pages = 18
    generator = torch.Generator().manual_seed(29)
    q = torch.randint(-2, 3, (rows, 32, 128), generator=generator).float()
    k = torch.randint(-2, 3, (pages, 128, 1, 128), generator=generator).float()
    weights = torch.zeros(rows, 32)
    weights[:, 0] = 1
    starts = torch.tensor(offsets, device="npu", dtype=torch.int32)
    lengths = torch.empty(2, device="npu", dtype=torch.int32)
    table = torch.empty(2, pages, device="npu", dtype=torch.int32)

    def fp8(tensor):
        return tensor.to(torch.float8_e4m3fn).view(torch.uint8).npu()

    def unit_scale(tensor):
        return torch.full((*tensor.shape[:-1], 2, 2), 127, dtype=torch.uint8, device="npu")

    args = (fp8(q), fp8(k), weights.npu(), unit_scale(q), unit_scale(k), table, starts, lengths)
    with patch.object(qli, "bind_launch", wraps=qli.bind_launch) as bind:
        launch = qli.prepare_qli_v2_pcp_prefill(*args, (offsets, pages * 128), return_value=True)
    assert launch is not None
    cores = torch.npu.get_device_properties(starts.device).cube_core_num
    assert bind.call_args.kwargs["block_num"] == min(cores, 32, rows // 4)

    for ends in [(127, 2173), (259, 2065)]:
        mapping = torch.stack([torch.randperm(pages, generator=generator) for _ in ends])
        table.copy_(mapping.int())
        lengths.copy_(torch.tensor(ends, dtype=torch.int32))
        indices, values = (t.cpu().squeeze(1) for t in launch())
        for batch, (lo, hi, end) in enumerate(zip(offsets, offsets[1:], ends)):
            keys = k[mapping[batch]].reshape(-1, 128)
            scores = (q[lo:hi, 0] @ keys.T).relu().bfloat16()
            for row in range(lo, hi):
                visible = end - (hi - 1 - row)
                take = min(2048, visible)
                ids = indices[row, :take].long()
                assert ((ids >= 0) & (ids < visible)).all() and ids.unique().numel() == take
                assert (indices[row, take:] == -1).all() and torch.isneginf(values[row, take:]).all()
                expected = scores[row - lo, :visible]
                assert torch.equal(values[row, :take], expected[ids])
                assert torch.equal(values[row, :take].sort(descending=True).values, expected.topk(take).values)


def test_qli_split_m_exact_and_replay():
    """257 rounds to 256 in BF16 and would incorrectly drop key 2048."""
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available() or "950" not in torch.npu.get_device_name(0):
        pytest.skip("Requires Ascend 950")
    pytest.importorskip("catlass.tla")
    from vllm_ascend.ops.cutlass.quant_lightning_indexer_v2 import quant_lightning_indexer_v2_single as qli

    rows, pages = 512, 256
    q = torch.zeros(rows, 32, 128)
    k = torch.zeros(pages * 128, 128)
    q[:, 0, :2] = torch.tensor([16.0, 1.0])
    q[:, 1, 2] = 1
    k[:2047, 0] = 32
    k[2047, 1] = 1.5
    k[2048, :3] = torch.tensor([16.0, 1.0, 256.0])
    k = k.view(pages, 128, 1, 128)
    weights = torch.zeros(rows, 32)
    weights[:, 0] = 1
    weights[:, 1] = -255 / 256
    table = torch.arange(pages, dtype=torch.int32).view(1, pages).npu()
    starts = torch.tensor([0, rows], device="npu", dtype=torch.int32)
    lengths = torch.tensor([2048 + rows], device="npu", dtype=torch.int32)

    def fp8(t):
        return t.to(torch.float8_e4m3fn).view(torch.uint8).npu()

    def unit_scale(t):
        return torch.full((*t.shape[:-1], 2, 2), 127, dtype=torch.uint8, device="npu")

    layout = ((0, rows), pages * 128)
    args = (fp8(q), fp8(k), weights.npu(), unit_scale(q), unit_scale(k), table, starts, lengths, layout)
    with patch.object(qli, "use_split_m_prefill", return_value=False):
        ref = qli.prepare_qli_v2_pcp_prefill(*args, return_value=True)
    with patch.object(qli, "use_split_m_prefill", wraps=qli.use_split_m_prefill) as dispatch:
        opt = qli.prepare_qli_v2_pcp_prefill(*args, return_value=True)
    dispatch.assert_called_once_with((0, rows), pages * 128, qli.prefill_block_limit(starts.device))
    assert qli.use_split_m_prefill(*layout, qli.prefill_block_limit(starts.device))
    assert ref is not None and opt is not None
    for end in (2048 + rows, 24576 + rows, 32767):
        lengths.fill_(end)
        old_idx, old_val = (v.cpu() for v in ref())
        new_idx, new_val = (v.cpu() for v in opt())
        assert torch.equal(old_idx, new_idx)
        assert torch.equal(old_val.view(torch.int16), new_val.view(torch.int16))
        if end == 2048 + rows:
            assert (new_idx[:, 0, -1] == 2048).all()
            assert (new_val[:, 0, -1] == 2).all()
        if end == 24576 + rows:
            table.copy_(table.flip(1))
            args[2].zero_()
