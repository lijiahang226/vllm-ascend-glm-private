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
def test_cutlass_csa_prefill_matches_original(monkeypatch, pages, offsets, explicit_positions):
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available() or "950" not in torch.npu.get_device_name(0):
        pytest.skip("Requires Ascend 950")
    pytest.importorskip("catlass.tla")
    from vllm_ascend.ops.cutlass.qsmla_csa_updated import glm_attention as csa
    from vllm_ascend.ops.cutlass.qsmla_csa_updated.prefill import csa_prefill_kernel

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
    original = csa.launch_args
    launches = []

    def record(cache, key, kernel, *args, **kwargs):
        launches.append(kernel)
        return original(cache, key, kernel, *args, **kwargs)

    monkeypatch.setattr(csa, "launch_args", record)
    csa.attention(*inputs, prefill=True, compile_only=True, **options)
    actual, lse = csa.attention(*inputs, prefill=True, **options)
    parts = 1 if offsets[1] * 2 == rows else 2
    assert launches == [csa.resolve_model, csa_prefill_kernel] * (2 * parts)
    assert lse.numel() == 0
    torch.testing.assert_close(actual.cpu(), expected.cpu(), rtol=0, atol=0)
    launches.clear()
    with_lse, lse = csa.attention(*inputs, prefill=True, want_lse=True, **options)
    assert launches == [csa.resolve_model, csa.csa_kernel] * parts
    assert lse.shape == (1, rows, 64)
    torch.testing.assert_close(with_lse.cpu(), expected.cpu(), rtol=0, atol=0)
