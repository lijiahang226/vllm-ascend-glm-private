# SPDX-License-Identifier: Apache-2.0

from importlib import import_module

import pytest
import torch
import torch_npu

from vllm_ascend.utils import bootstrap_custom_op_env


@pytest.mark.parametrize("storage_dtype", [torch.float8_e4m3fn, torch.int8])
@pytest.mark.parametrize("sparse_size", [128, 2048])
def test_quant_sparse_attention_lse_repeats_and_graph(storage_dtype, sparse_size, monkeypatch):
    if not torch.npu.is_available() or not torch.npu.get_device_name(0).startswith("Ascend950"):
        pytest.skip("Packed quantized attention LSE requires Ascend 950")
    bootstrap_custom_op_env()
    import_module("vllm_ascend.vllm_ascend_C")
    monkeypatch.setattr(torch_npu.npu.matmul, "allow_hf32", False)
    torch.manual_seed(43)
    tokens, heads, length, page_size, latent_dim, rope_dim = 128, 64, 4096, 128, 512, 64
    latent = torch.randn(length, 1, latent_dim, device="npu", dtype=torch.bfloat16)
    rotary = torch.randn(length, 1, rope_dim, device="npu", dtype=torch.bfloat16)
    payload, scales = torch_npu.npu_dynamic_block_quant(
        latent, dst_type=storage_dtype, row_block_size=1, col_block_size=128
    )
    packed = torch.cat((payload.view(torch.uint8), rotary.view(torch.uint8), scales.float().view(torch.uint8)), dim=-1)
    cache = packed.reshape(length // page_size, page_size, 1, -1).view(storage_dtype)
    query = torch.randn(tokens, heads, latent_dim + rope_dim, device="npu", dtype=torch.bfloat16)
    if sparse_size == 128:
        positions = torch.arange(length - tokens, length, device="npu", dtype=torch.int32)
        indices = positions[:, None] - sparse_size + 1 + torch.arange(sparse_size, device="npu", dtype=torch.int32)
    else:
        indices = torch.arange(sparse_size, device="npu", dtype=torch.int32).expand(tokens, -1).contiguous()
    table = torch.arange(length // page_size, device="npu", dtype=torch.int32).view(1, -1)
    query_lengths = torch.tensor([tokens], device="npu", dtype=torch.int32)
    kv_lengths = torch.tensor([length], device="npu", dtype=torch.int32)
    scale = (latent_dim + rope_dim) ** -0.5

    def run():
        return torch.ops._C_ascend.npu_kv_quant_sparse_flash_attention_vllm(
            query,
            cache,
            cache,
            indices.unsqueeze(1),
            scale,
            key_quant_mode=2,
            value_quant_mode=2,
            block_table=table,
            actual_seq_lengths_query=query_lengths,
            actual_seq_lengths_kv=kv_lengths,
            sparse_block_size=1,
            layout_query="TND",
            layout_kv="PA_BSND",
            sparse_mode=3,
            attention_mode=2,
            quant_scale_repo_mode=1,
            tile_size=128,
            rope_head_dim=rope_dim,
            return_softmax_lse=True,
        )

    def check_lse(state):
        nope = payload.float().unflatten(-1, (latent_dim // 128, 128)) * scales.float().unsqueeze(-1)
        # The native A5 attention kernel rounds dequantized Cube inputs to BF16.
        key = torch.cat((nope.flatten(-2).to(torch.bfloat16).float(), rotary.float()), dim=-1)
        selected = key[indices.long(), 0]
        scores = torch.einsum("thd,tkd->thk", query.float(), selected) * scale
        expected = scores.logsumexp(dim=-1)
        actual = (state[1] + state[2].log()).reshape(tokens, heads)
        torch.testing.assert_close(actual, expected, atol=0.001, rtol=0.001)

    expected = run()
    torch.npu.synchronize()
    check_lse(expected)
    for _ in range(8):
        actual = run()
        torch.npu.synchronize()
        for value, reference in zip(actual, expected):
            torch.testing.assert_close(value, reference, atol=0, rtol=0)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        captured = [run() for _ in range(4)]
    for _ in range(8):
        graph.replay()
        torch.npu.synchronize()
        for state in captured:
            for value, reference in zip(state, expected):
                torch.testing.assert_close(value, reference, atol=0, rtol=0)
    query.mul_(0.5)
    expected = run()
    torch.npu.synchronize()
    check_lse(expected)
    graph.replay()
    torch.npu.synchronize()
    for state in captured:
        for value, reference in zip(state, expected):
            torch.testing.assert_close(value, reference, atol=0, rtol=0)
