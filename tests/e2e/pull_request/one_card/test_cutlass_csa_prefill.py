# SPDX-License-Identifier: Apache-2.0

import pytest
import torch


def _packed_bank(pages, generator):
    from vllm_ascend.hisparse.c8 import pack_c8_components

    rows = pages * 128
    latent = torch.randn(rows, 512, generator=generator).to(torch.float8_e4m3fn)
    rope = torch.randn(rows, 64, generator=generator).bfloat16()
    scales = torch.rand(rows, 4, generator=generator) + 0.5
    packed = pack_c8_components(latent, rope, scales)
    return packed.view(torch.float8_e4m3fn).reshape(pages, 128, 1, 656).npu()


@pytest.mark.parametrize(
    ("pages", "offsets", "explicit_positions"),
    [
        (1, (0, 32, 64), False),
        (3, (0, 31, 61), False),
        (16, (0, 64, 128), False),
        (19, (0, 33, 66), True),
    ],
)
def test_cutlass_csa_prefill_reuses_joint_kernel(monkeypatch, pages, offsets, explicit_positions):
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available() or "950" not in torch.npu.get_device_name(0):
        pytest.skip("Requires Ascend 950")
    pytest.importorskip("catlass.tla")
    from vllm_ascend.ops.cutlass import _launcher
    from vllm_ascend.ops.cutlass.mixed_quant_sparse_flash_mla import glm_attention as csa

    gen = torch.Generator().manual_seed(173)
    rows = offsets[-1]
    q = torch.randn(rows, 64, 576, generator=gen).bfloat16().npu()
    window, history = _packed_bank(pages, gen), _packed_bank(pages, gen)
    window_table = torch.arange(pages, dtype=torch.int32).repeat(2, 1)
    history_table = window_table.flip(1)
    if pages > 1:
        history_table[:, 1] = -1
    # Two PCP spans of one request have different causal ends. The gathered
    # DCP case supplies explicit window positions and pre-masked TopK instead.
    lengths = torch.tensor([offsets[1], pages * 128], dtype=torch.int32)
    positions = torch.cat((torch.arange(offsets[1]), torch.arange(pages * 128 + offsets[1] - rows, pages * 128)))
    indices = torch.full((rows, 2048), -1, dtype=torch.int32)
    for row, visible in enumerate(positions.tolist()):
        selected = torch.randperm(visible + 1, generator=gen)[:2048]
        indices[row, : len(selected)] = selected
    indices[0].fill_(-1)
    inputs = (
        q,
        window,
        history,
        window_table.npu(),
        history_table.npu(),
        indices.npu(),
        lengths.npu(),
        lengths.npu(),
        offsets,
    )
    options = dict(
        scale=0.0625,
        cmp_causal=not explicit_positions,
        query_positions=positions.int().npu() if explicit_positions else None,
    )
    expected, _ = csa.attention(*inputs, **options)
    original = _launcher.PreparedLaunch.__call__
    launches = []

    def record(self, *args, **kwargs):
        if not _launcher._COMPILING.get():
            launches.append(str(self._name))
        return original(self, *args, **kwargs)

    monkeypatch.setattr(_launcher.PreparedLaunch, "__call__", record)
    csa.attention(*inputs, prefill=True, compile_only=True, **options)
    assert not launches
    actual, lse = csa.attention(*inputs, prefill=True, **options)
    assert len(launches) == 2 and "resolve_model" in launches[0] and "online_attention_kernel" in launches[1]
    assert lse.numel() == 0
    torch.testing.assert_close(actual.cpu(), expected.cpu(), rtol=0, atol=0)
    launches.clear()
    with_lse, lse = csa.attention(*inputs, prefill=True, want_lse=True, **options)
    assert len(launches) == 2 and "resolve_model" in launches[0] and "online_attention_kernel" in launches[1]
    assert lse.shape == (1, rows, 64)
    torch.testing.assert_close(with_lse.cpu(), expected.cpu(), rtol=0, atol=0)


@pytest.mark.parametrize("sharded", [False, True])
def test_csa_ragged_live_offsets_and_empty_shard(sharded):
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available() or "950" not in torch.npu.get_device_name(0):
        pytest.skip("Requires Ascend 950")
    pytest.importorskip("catlass.tla")
    from vllm_ascend.ops.cutlass.mixed_quant_sparse_flash_mla.glm_attention import attention

    # Zero logits give an arithmetic mean across both banks. The middle
    # request has no queries and the last has neither window nor history.
    bank = torch.zeros(4, 128, 1, 656, dtype=torch.uint8)
    for page, value in enumerate((2.0, 6.0, 4.0, 8.0)):
        bank[page, ..., :512] = torch.tensor(value).to(torch.float8_e4m3fn).view(torch.uint8)
    bank[..., 640:] = torch.ones(4).view(torch.uint8)
    bank = bank.npu()
    offsets = (0, 2, 2, 3, 4)
    idx = torch.full((4, 2048), -1, dtype=torch.int32)
    idx[0, :3] = 0
    idx[1, 0] = idx[1, 2] = 0  # First -1 terminates the history.
    table = torch.tensor([[0], [1], [1], [0]], dtype=torch.int32).npu()
    result, lse = attention(
        torch.zeros(4, 64, 576, dtype=torch.bfloat16, device="npu"),
        bank[::2],
        bank[1::2],
        table,
        table,
        idx.npu(),
        torch.tensor([2, 0, 1, 0], dtype=torch.int32).npu(),
        torch.tensor([3, 0, 0, 0], dtype=torch.int32).npu(),
        offsets,
        query_starts=torch.tensor(offsets, dtype=torch.int32).npu(),
        query_positions=torch.tensor([1, 0, 0, 0], dtype=torch.int32).npu() if sharded else None,
        scale=1 / 24,
        want_lse=True,
        cmp_causal=not sharded,
    )
    expected = torch.tensor([22 / 5, 4, 4, 0] if sharded else [14 / 3, 10 / 3, 4, 0], dtype=torch.bfloat16)
    count = torch.tensor([5, 2, 1, 0] if sharded else [3, 3, 1, 1], dtype=torch.float32)
    torch.testing.assert_close(result.cpu(), expected[:, None, None].expand_as(result), atol=0, rtol=0)
    torch.testing.assert_close(lse.cpu(), count.log()[None, :, None].expand_as(lse), atol=1e-6, rtol=0)
