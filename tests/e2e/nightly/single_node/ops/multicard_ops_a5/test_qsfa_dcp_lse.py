# SPDX-License-Identifier: Apache-2.0
"""Run on two Ascend 950 devices with torchrun -m pytest --noconftest."""

import os
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("torch_npu")
from vllm.config.compilation import CUDAGraphMode
from vllm.distributed.parallel_state import (
    destroy_distributed_environment,
    init_distributed_environment,
    init_model_parallel_group,
)

from vllm_ascend.attention import glm54_sparse_decode
from vllm_ascend.attention.context_parallel import sfa_cp


@pytest.fixture(scope="module")
def dcp_group():
    if int(os.environ.get("WORLD_SIZE", "1")) != 2:
        pytest.skip("Requires a two-rank torchrun job")
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(local_rank)
    if "950" not in torch.npu.get_device_name(local_rank):
        pytest.skip("Requires Ascend 950")
    init_distributed_environment(
        world_size=2, rank=rank, local_rank=local_rank, distributed_init_method="env://", backend="hccl"
    )
    group = init_model_parallel_group(
        [[0, 1]], local_rank=local_rank, backend="hccl", group_name="qsfa_dcp", use_device_communicator=False
    )

    try:
        yield group
    finally:
        group.destroy()
        destroy_distributed_environment()


@pytest.mark.parametrize("topk", [128, 2048])
def test_tilelang_qsfa_dcp_matches_unsharded_attention(dcp_group, monkeypatch, topk):
    rank = dcp_group.rank_in_group
    gen = torch.Generator().manual_seed(634)
    q = torch.randn(4, 64, 576, generator=gen, dtype=torch.bfloat16)
    latent = torch.randn(4, 128, 512, generator=gen).to(torch.float8_e4m3fn)
    rope = torch.randn(4, 128, 64, generator=gen, dtype=torch.bfloat16)
    scales = torch.rand(4, 128, 4, generator=gen) + 0.5
    packed = torch.cat([t.view(torch.uint8) for t in (latent, rope, scales)], dim=-1)
    # Global pages alternate between ranks. Reverse physical page slots on each rank.
    cache = packed[[2 + rank, rank]].unsqueeze(2).view(torch.float8_e4m3fn).npu()
    local_heads = slice(32 * rank, 32 * (rank + 1))
    local_query = q[:, local_heads].contiguous().npu()
    table = torch.tensor([[1, 0]], dtype=torch.int32, device=local_query.device)
    local_lengths = torch.tensor([136 if rank == 0 else 128], dtype=torch.int32, device=local_query.device)
    state = sfa_cp.DCPContext(slot_mapping=torch.empty(0), block_table=table, seq_lens=local_lengths)
    metadata = SimpleNamespace(dcp_context=state, tilelang_qsfa_query_lengths=4)
    impl = sfa_cp.AscendSFADCPImpl.__new__(sfa_cp.AscendSFADCPImpl)
    impl.dcp_group, impl.dcp_size, impl.dcp_rank = dcp_group, 2, rank
    impl.qk_rope_head_dim, impl.scale = 64, 0.0625
    impl.enable_sparse_sfa_turboquant = False
    impl.enable_sparse_sfa_c8 = True
    impl._dcp_interleave_size, impl._dcp_index_topk = 128, topk
    impl._local_topk = False
    monkeypatch.setattr(sfa_cp, "get_pcp_group", lambda: SimpleNamespace(world_size=1))
    monkeypatch.setattr(sfa_cp, "enable_sfa_dcp_force_tmajor_restore", lambda: False)
    context = SimpleNamespace(cudagraph_runtime_mode=CUDAGraphMode.NONE)
    monkeypatch.setattr(glm54_sparse_decode, "get_forward_context", lambda: context)

    def unexpected_fallback(*args, **kwargs):
        pytest.fail("Eligible DCP decode fell back to the native attention operator")

    monkeypatch.setattr(sfa_cp.DeviceOperator, "execute_sparse_flash_attention_process", unexpected_fallback)
    # Both ranks, rank 1 only, neither rank, rank 0 only. Row 0 includes
    # rank 1's final local key, which a second right-down causal crop would lose.
    rows = [[127, 128, 255, 260], [129, 253], [], [258, 263]]
    ids = torch.full((4, 1, topk), -1, dtype=torch.int32)
    # Global top-k slots beyond a rank's local KV length can still name a local key.
    slots = [0, 1, 2, 3] if topk == 128 else [2, 64, 159, 201]
    vals = (latent.float().reshape(4, 128, 4, 128) * scales.unsqueeze(-1)).flatten(2).bfloat16().float()
    keys = torch.cat((vals, rope.float()), dim=-1).flatten(0, 1)
    vals = vals.flatten(0, 1)
    want_output = torch.zeros(4, 32, 512)
    want_lse = torch.full((4, 32, 1), -torch.inf)
    for row, selected in enumerate(rows):
        if selected:
            ids[row, 0, slots[: len(selected)]] = torch.tensor(selected, dtype=torch.int32)
            logits = (q[row, local_heads].float() @ keys[selected].T) * impl.scale
            want_output[row] = logits.softmax(-1) @ vals[selected]
            want_lse[row, :, 0] = logits.logsumexp(-1)
    ids = ids.npu()
    end_q = torch.tensor([4], dtype=torch.int32, device=ids.device)
    end_kv = torch.tensor([264], dtype=torch.int32, device=ids.device)
    for return_lse in (True, False):
        result = impl._execute_sparse_flash_attention_process(
            local_query[..., :512],
            local_query[..., 512:],
            (cache,),
            ids,
            metadata,
            end_q,
            end_kv,
            return_lse=return_lse,
        )
        if return_lse:
            output, lse = result
            assert lse.dtype == torch.float32
            lse = lse.cpu()
            torch.testing.assert_close(lse, want_lse, atol=0.015, rtol=0.003)
            finite = want_lse.isfinite()
            print(
                f"rank={rank} topk={topk} max_abs_lse_error={(lse[finite] - want_lse[finite]).abs().max().item():.6g}"
            )
        else:
            output = result
            assert output.dtype == torch.bfloat16
        actual = output.float().cpu()
        assert actual.shape == want_output.shape
        assert torch.count_nonzero(actual[2]) == 0
        relative = (actual - want_output).norm(dim=-1) / want_output.norm(dim=-1).clamp_min(1e-6)
        print(f"rank={rank} topk={topk} return_lse={return_lse} max_relative_output_l2={relative.max().item():.6g}")
        assert relative.max().item() < 0.015
