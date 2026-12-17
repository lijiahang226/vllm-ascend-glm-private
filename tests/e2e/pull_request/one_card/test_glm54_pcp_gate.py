# SPDX-License-Identifier: Apache-2.0

"""GLM-5.4 PCP8 router regression for a full chunk and a cached suffix."""

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.device.hardware_profile import WeightFormat, get_current_hardware_profile
from vllm_ascend.ops.fused_moe.gate_linear import _fixed_row_gate_mm


@pytest.mark.skipif(
    not get_current_hardware_profile().supports_weight_format(WeightFormat.MXFP8),
    reason="requires the MXFP8 prefill platform",
)
@torch.inference_mode()
def test_glm54_pcp_gate_rows():
    rows = 1024
    rng = torch.Generator().manual_seed(913)
    x = torch.randn(2049, 6144, generator=rng).bfloat16().npu()
    weight = torch.randn(256, x.shape[1], generator=rng).bfloat16().npu()

    # Three independent full-size GEMMs check row order across tile boundaries.
    data = torch.nn.functional.pad(x, (0, 0, 0, 3 * rows - len(x)))
    expected = torch.cat([torch.mm(block, weight.t(), out_dtype=torch.float32) for block in data.chunk(3)])
    for length in (1, 2, 5, 641, 704, 994, 1023, 1024, 1025, 2048, 2049):
        actual = _fixed_row_gate_mm(x[:length], weight, rows)
        assert actual.shape == (length, weight.shape[0])
        assert actual.dtype == torch.float32
        assert torch.equal(actual, expected[:length]), length

    # PCP moves the same valid row from a chunk tail to the first slot on a hit.
    for pos in (0, 1, 992, 993, 1023, 1024, 2047):
        hot = _fixed_row_gate_mm(x[pos : pos + 1], weight, rows)
        assert torch.equal(hot, expected[pos : pos + 1]), pos
