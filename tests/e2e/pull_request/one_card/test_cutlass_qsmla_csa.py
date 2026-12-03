# SPDX-License-Identifier: Apache-2.0

import math

import pytest
import torch


def _packed_values(values):
    packed = torch.zeros((len(values), 128, 1, 656), dtype=torch.uint8)
    for page, value in enumerate(values):
        packed[page, ..., :512] = torch.tensor(value, dtype=torch.float32).to(torch.float8_e4m3fn).view(torch.uint8)
    packed[..., 640:] = torch.ones(4, dtype=torch.float32).view(torch.uint8)
    return packed.npu()


@pytest.mark.parametrize("use_compile", [False, True])
@pytest.mark.parametrize("cmp_width", [1, 16])
def test_cutlass_csa_model_graph_replays_independent_kv_lengths(use_compile, cmp_width):
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available() or "950" not in torch.npu.get_device_name(0):
        pytest.skip("Requires Ascend 950")
    pytest.importorskip("catlass.tla")
    if use_compile:
        pytest.importorskip("npugraph_ex")
    from vllm_ascend.ops.cutlass.qsmla_csa_model_graph import attention

    q = torch.zeros((2, 64, 576), dtype=torch.bfloat16, device="npu")
    ori, cmp = _packed_values((2, 4)), _packed_values((6, 8))
    ori_table = torch.tensor([[0], [1]], dtype=torch.int32, device="npu")
    cmp_table = ori_table.expand(2, cmp_width).contiguous().clone()
    indices = torch.full((2, 2048), -1, dtype=torch.int32, device="npu")
    indices[:, 0] = 0
    ol = torch.ones(2, dtype=torch.int32, device="npu")
    cl = torch.tensor([1, 0], dtype=torch.int32, device="npu")
    inputs = (q, ori, cmp, ori_table, cmp_table, indices, ol, cl, True)
    with torch.inference_mode():
        attention(*inputs)
        torch.npu.synchronize()
        if use_compile:
            replay = torch.compile(
                attention, backend="npugraph_ex", fullgraph=True, dynamic=False, options={"clone_input": False}
            )
        else:
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph):
                captured = attention(*inputs)

            def replay(*args):
                graph.replay()
                return captured

        output, lse = replay(*inputs)
        torch.testing.assert_close(output, torch.full_like(output, 4), rtol=0, atol=0)
        expected_lse = torch.zeros_like(lse)
        expected_lse[:, 0] = math.log(2)
        torch.testing.assert_close(lse, expected_lse, rtol=0, atol=1e-6)

        ol[0] = 0
        cl[1] = 1
        cmp_table.copy_(cmp_table.flip(0))
        ori_table[1] = -1
        output, lse = replay(*inputs)
        expected = torch.empty_like(output)
        expected[0].fill_(8)
        expected[1].fill_(6)
        torch.testing.assert_close(output, expected, rtol=0, atol=0)
        torch.testing.assert_close(lse, torch.zeros_like(lse), rtol=0, atol=1e-6)

        cl.zero_()
        output, lse = replay(*inputs)
        torch.testing.assert_close(output, torch.zeros_like(output), rtol=0, atol=0)
        torch.testing.assert_close(lse, torch.zeros_like(lse), rtol=0, atol=0)
