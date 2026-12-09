# SPDX-License-Identifier: Apache-2.0

from types import MethodType, SimpleNamespace

import pytest
import torch
import torch_npu  # noqa: F401
from vllm.v1.attention.backends.mla.index_group import HiSparseMLAIndexGroup
from vllm.v1.hisparse.runtime import HiSparseRuntime

from vllm_ascend.attention.sfa_hisparse import AscendHiSparseImpl, build_hisparse_prefill_staging_plan
from vllm_ascend.hisparse.backend import AscendHiSparseBackend
from vllm_ascend.hisparse.cache_ops import HiSparseNPUOps
from vllm_ascend.hisparse.host_pool import allocate_mapped_host
from vllm_ascend.models.glm54.attention import two_bank_mla_quant
from vllm_ascend.models.glm54.hisparse import two_bank_mla_hisparse
from vllm_ascend.models.glm54.loop import two_bank_mla
from vllm_ascend.utils import AscendDeviceType, bootstrap_custom_op_env, get_ascend_device_type


@pytest.fixture(autouse=True)
def require_int8_device():
    if get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3):
        pytest.skip("requires the standard INT8 sparse attention backend")
    bootstrap_custom_op_env()
    import vllm_ascend.vllm_ascend_C  # noqa: F401


@pytest.mark.parametrize("query_lens,window", [([1, 0, 1], 128), ([5, 0, 3], 3), ([129, 0, 2], 128)])
@torch.inference_mode()
def test_int8_two_bank_matches_joint_reference(query_lens, window):
    torch.manual_seed(71)
    tokens = sum(query_lens)
    block, pages, heads, topk = 128, 12, 4, 2048
    lengths = torch.tensor([257, 0, 129], dtype=torch.int32)
    starts = torch.tensor([0, query_lens[0], query_lens[0], tokens], dtype=torch.int32)
    banks = []
    for _ in range(2):
        latent = torch.randint(-127, 128, (pages, block, 1, 512), dtype=torch.int8)
        rope = torch.randn(pages, block, 1, 64, dtype=torch.bfloat16)
        scales = torch.rand(pages, block, 1, 4) * 0.02 + 0.001
        banks.append((torch.cat((latent, rope.view(torch.int8), scales.view(torch.int8)), -1),))
    tables = [torch.randperm(pages, dtype=torch.int32).reshape(3, 4) for _ in range(2)]
    q = torch.randn(tokens, heads, 512, dtype=torch.bfloat16)
    qr = torch.randn(tokens, heads, 64, dtype=torch.bfloat16)
    indices = torch.full((tokens, topk), -1, dtype=torch.int32)
    for request, count in enumerate(query_lens):
        for row in range(int(starts[request]), int(starts[request + 1])):
            position = int(lengths[request]) - count + row - int(starts[request])
            selected = torch.randperm(position + 1, dtype=torch.int32)
            # Keep multiplicity and an invalid gap without exceeding the
            # Indexer's per-query candidate-count contract.
            selected[1:2] = selected[:1]
            selected[3::7] = -1
            indices[row, : selected.numel()] = selected
    indices[0] = -1
    scale = 576**-0.5
    # Match the existing INT8 SFA numerical contract: dequantized K/V enter
    # the matrix products as BF16. Keep the joint-softmax reference independent
    # of the two operator calls and their max/sum merge.
    reference_banks = []
    for (packed,) in banks:
        latent, rope, scales = packed.split((512, 128, 16), dim=-1)
        scales = scales.contiguous().view(torch.float32)
        latent = (latent.float().unflatten(-1, (4, 128)) * scales.unsqueeze(-1)).flatten(-2)
        reference_banks.append((latent.to(torch.bfloat16), rope.contiguous().view(torch.bfloat16)))
    expected = two_bank_mla(q, qr, *reference_banks, indices, tables[0], starts, lengths, window, scale, tables[1])
    device_banks = [(bank[0].npu(),) for bank in banks]
    before = [bank[0].clone() for bank in device_banks]
    impl = SimpleNamespace(scale=scale, qk_rope_head_dim=64, sfa_qsfa_tile_size=128, is_kimi_k31=False)
    actual = two_bank_mla_quant(
        q.npu(),
        qr.npu(),
        *device_banks,
        indices.npu(),
        tables[0].npu(),
        starts.npu(),
        lengths.npu(),
        window,
        scale,
        tables[1].npu(),
        quant_block_size=128,
        sfa_impl=impl,
    ).cpu()
    torch.testing.assert_close(actual, expected, atol=0.005, rtol=0.02)
    assert actual.isfinite().all()
    for bank, original in zip(device_banks, before):
        torch.testing.assert_close(bank[0], original, atol=0, rtol=0)


@torch.inference_mode()
def test_two_bank_output_is_invariant_to_window_page_stride():
    torch.manual_seed(83)
    block, pages, tokens = 128, 8, 129
    latent = torch.randint(-127, 128, (pages, block, 1, 512), dtype=torch.int8)
    rope = torch.randn(pages, block, 1, 64, dtype=torch.bfloat16)
    scales = torch.rand(pages, block, 1, 4) * 0.02 + 0.001
    packed = torch.cat((latent, rope.view(torch.int8), scales.view(torch.int8)), -1).npu()
    q = torch.randn(tokens, 4, 512, dtype=torch.bfloat16).npu()
    qr = torch.randn(tokens, 4, 64, dtype=torch.bfloat16).npu()
    indices = torch.full((tokens, 2048), -1, dtype=torch.int32)
    indices[:, :512] = torch.arange(512, dtype=torch.int32)
    indices = indices.npu()
    table = torch.arange(pages, dtype=torch.int32).reshape(1, -1).npu()
    starts = torch.tensor([0, tokens], dtype=torch.int32).npu()
    lengths = torch.tensor([512], dtype=torch.int32).npu()
    impl = SimpleNamespace(scale=576**-0.5, qk_rope_head_dim=64, sfa_qsfa_tile_size=128, is_kimi_k31=False)
    expected = None
    for stride in (1, 5, 28):
        window = torch.full((pages * stride, block, 1, 656), 37, dtype=torch.int8, device=q.device)
        window[::stride].copy_(packed)
        actual = two_bank_mla_quant(
            q,
            qr,
            (packed,),
            (window,),
            indices,
            table,
            starts,
            lengths,
            128,
            impl.scale,
            table * stride,
            quant_block_size=128,
            sfa_impl=impl,
        ).cpu()
        if expected is None:
            expected = actual
        else:
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize(
    "phase,query_lens", [("decode", [1, 0, 1]), ("decode", [3, 0, 2]), ("prefill", [129, 0, 2]), ("mixed", [1, 0, 3])]
)
@torch.inference_mode()
def test_hisparse_matches_joint_reference(monkeypatch, phase, query_lens):
    def hisparse_attention(
        q,
        qr,
        main,
        local,
        selected,
        table,
        starts,
        lengths,
        window,
        scale,
        local_table=None,
        *,
        quant_block_size,
        sfa_impl,
    ):
        requests = torch.repeat_interleave(
            torch.arange(lengths.numel(), device=q.device), starts[1:] - starts[:-1], output_size=q.shape[0]
        )
        safe = selected.clamp_min(0).long()
        physical = table[requests[:, None], safe // 128] * 128 + safe % 128
        physical = physical.masked_fill(selected < 0, -1).int()
        impl = AscendHiSparseImpl.__new__(AscendHiSparseImpl)
        impl.scale, impl.kv_lora_rank = scale, 512
        impl.qk_rope_head_dim = 64
        impl.is_kimi_k31 = False
        impl._c8_length_workspace = lambda: tuple(torch.empty(1, dtype=torch.int32, device=q.device) for _ in range(2))
        impl.index_group_index = 0
        impl.index_group = SimpleNamespace(physical_kv_cache=lambda _: main[0].squeeze(2))
        decodes = lengths.numel() if phase == "decode" else int(phase == "mixed")
        decode_tokens = q.shape[0] if phase == "decode" else int(phase == "mixed")
        metadata = SimpleNamespace(
            num_decode_tokens=decode_tokens,
            num_decodes=decodes,
            num_prefills=lengths.numel() - decodes,
            req_id_per_token=requests,
            prefill_valid_token_mask=None,
            block_size=128,
        )
        host = None
        impl.hisparse_cache = SimpleNamespace()
        try:
            if metadata.num_prefills:
                pages, block, _, width = main[0].shape
                host = allocate_mapped_host(((pages + 1) * block, width), torch.int8)
                host.zero_()
                host[block:].copy_(main[0].cpu().reshape(-1, width))
                resident = host.npu().view(pages + 1, block, width)
                host_table = table + 1
                resident_table = host_table.clone()
                resident_table[:, 1::2] = 0
                # A stale Host copy must not replace the current Resident KV.
                resident_pages = resident_table[decodes:].cpu().flatten()
                for page in resident_pages[resident_pages > 0].tolist():
                    host[page * block : (page + 1) * block].fill_(37)
                runtime = HiSparseRuntime.__new__(HiSparseRuntime)
                runtime._host_cache = host
                runtime.cache_ops = HiSparseNPUOps(host._hisparse_registration)
                runtime.backend = AscendHiSparseBackend()
                runtime.request_state_indices = torch.arange(lengths.numel(), dtype=torch.int32, device=q.device)
                impl.hisparse_cache = SimpleNamespace(
                    runtime=runtime,
                    view=SimpleNamespace(cache=resident, block_size=block),
                    block_table=resident_table,
                )
                impl.index_group.cache = lambda _: impl.hisparse_cache
                impl.index_group.stage_prefill_rows = MethodType(
                    HiSparseMLAIndexGroup.stage_prefill_rows, impl.index_group
                )
                plan = build_hisparse_prefill_staging_plan(
                    host_table[decodes:], lengths[decodes:], block, table.shape[1]
                )
                metadata.prefill = SimpleNamespace(host_staging_plan=plan)
            return two_bank_mla_hisparse(
                q,
                qr,
                main,
                local,
                selected,
                table,
                starts,
                lengths,
                window,
                scale,
                local_table,
                quant_block_size=quant_block_size,
                sfa_impl=impl,
                metadata=metadata,
                physical_selection=(physical[:decode_tokens], False),
            )
        finally:
            if host is not None:
                torch.npu.synchronize()
                host._hisparse_registration.close()

    monkeypatch.setitem(globals(), "two_bank_mla_quant", hisparse_attention)
    test_int8_two_bank_matches_joint_reference(query_lens, 128)
