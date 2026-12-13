# SPDX-License-Identifier: Apache-2.0

import ctypes
import itertools
from importlib.resources import files
from unittest.mock import Mock

import pytest
import torch
import torch_npu

from vllm_ascend.device.device_config import AscendDeviceType, get_ascend_device_type
from vllm_ascend.models.glm54.qsmla import a3_qsmla_available, run_a3_qsmla_csa, try_a3_qsmla_hisparse_decode
from vllm_ascend.utils import bootstrap_custom_op_env


def test_glm54_qsmla_wheel_symbols():
    if get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3):
        pytest.skip("requires arch22")
    vendor = files("vllm_ascend").joinpath("_cann_ops_custom", "vendors", "custom_transformer")
    library = ctypes.CDLL(str(vendor.joinpath("op_api", "lib", "libcust_opapi.so")))
    marker = library.aclnnMixedQuantSparseFlashMlaGlmInt8V8Abi
    marker.restype = ctypes.c_bool
    assert marker()
    assert library.aclnnMixedQuantSparseFlashMlaGlmGetWorkspaceSize
    assert library.aclnnMixedQuantSparseFlashMlaGlm


def _make_bank(lengths, rng):
    page_counts = [(length + 127) // 128 for length in lengths]
    pages = sum(page_counts)
    page_ids = torch.randperm(pages, generator=rng, dtype=torch.int32)
    table = torch.zeros((len(lengths), max(page_counts)), dtype=torch.int32)
    for count, start, row in zip(page_counts, itertools.accumulate(page_counts, initial=0), table):
        row[:count] = page_ids[start : start + count]

    codes = torch.randint(-127, 128, (pages, 128, 1, 512), generator=rng, dtype=torch.int8)
    rope = torch.randn((pages, 128, 1, 64), generator=rng).to(torch.bfloat16)
    scales = torch.rand((pages, 128, 1, 4), generator=rng) * 0.009 + 0.001
    packed = torch.cat((codes, rope.view(torch.int8), scales.view(torch.int8)), dim=-1)
    decoded = (codes.float().unflatten(-1, (4, 128)) * scales.unsqueeze(-1)).flatten(-2)
    return packed, table, torch.cat((decoded.to(torch.bfloat16), rope), dim=-1)


def _gather(bank, table, positions):
    return bank[table[positions // 128], positions % 128, 0].float()


@pytest.mark.parametrize(
    "heads,topk,padding,main_causal,return_lse",
    [
        (64, 2048, 2, True, True),
        (8, 2048, 0, True, True),
        (4, 2048, 0, True, True),
        (12, 512, 2, False, True),
        (32, 2048, 2, True, False),
    ],
)
@pytest.mark.parametrize(
    "query_lens,kv_lens,shared_pages",
    [((1, 3), (129, 258), True), ((5, 2), (2305, 2048), False)],
    ids=["pcp-head-tail", "separate-requests"],
)
@torch.inference_mode()
def test_glm54_a3_qsmla_matches_joint_softmax(
    heads, topk, padding, main_causal, return_lse, query_lens, kv_lens, shared_pages
):
    if get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3):
        pytest.skip("requires arch22")
    if not hasattr(torch.ops._C_ascend, "npu_mixed_quant_sparse_flash_mla_a3"):
        bootstrap_custom_op_env()
        import vllm_ascend.vllm_ascend_C  # noqa: F401
    assert a3_qsmla_available(), "GLM-5.4 signed INT8 QSMLA provider missing from the A2/A3 test environment"

    rng = torch.Generator().manual_seed(71)
    offsets = torch.tensor(list(itertools.accumulate(query_lens, initial=0)), dtype=torch.int32)
    main_lengths = torch.tensor(kv_lens, dtype=torch.int32)
    # A non-owner DCP rank contributes only its sparse Main KV.
    window_lengths = main_lengths if main_causal else torch.zeros_like(main_lengths)
    rows = sum(query_lens)
    bank_lens = (max(kv_lens),) if shared_pages else kv_lens
    window, window_table, window_ref = _make_bank(bank_lens, rng)
    main, main_table, main_ref = _make_bank(bank_lens, rng)
    if shared_pages:
        # The two spans of a PCP request share pages but end at different positions.
        window_table = window_table.expand(len(kv_lens), -1).contiguous()
        main_table = main_table.expand(len(kv_lens), -1).contiguous()
    query = torch.randn((rows + padding, heads, 576), generator=rng).to(torch.bfloat16)
    indices = torch.full((rows + padding, 1, topk), -1, dtype=torch.int32)
    expected, expected_lse = [], []
    scale = 576**-0.5
    for batch, (q_len, kv_len) in enumerate(zip(query_lens, kv_lens)):
        for i in range(q_len):
            row = int(offsets[batch]) + i
            position = kv_len - q_len + i
            if row:
                selected = torch.randperm(kv_len, generator=rng, dtype=torch.int32)[:topk]
                selected[1] = selected[0]
                selected[3::7] = -1
                indices[row, 0, : selected.numel()] = selected
            sparse = indices[row, 0]
            sparse = sparse[(sparse >= 0) & (sparse <= position)] if main_causal else sparse[sparse >= 0]
            window_end = max(0, int(window_lengths[batch]) - q_len + i + 1)
            sliding = torch.arange(max(0, window_end - 128), window_end)
            kv = torch.cat(
                (_gather(window_ref, window_table[batch], sliding), _gather(main_ref, main_table[batch], sparse))
            )
            logits = query[row].float() @ kv.T * scale
            expected.append(logits.softmax(dim=-1) @ kv[:, :512])
            expected_lse.append(logits.logsumexp(dim=-1))

    query, window, main, indices, window_table, main_table, offsets, main_lengths, window_lengths = (
        tensor.npu()
        for tensor in (query, window, main, indices, window_table, main_table, offsets, main_lengths, window_lengths)
    )
    output, lse = run_a3_qsmla_csa(
        query[..., :512],
        query[..., 512:],
        main,
        window,
        indices,
        main_table,
        window_table,
        offsets,
        main_lengths,
        window_lengths,
        scale,
        main_causal=main_causal,
        return_lse=return_lse,
    )
    torch.testing.assert_close(output[:rows].cpu().float(), torch.stack(expected), atol=0.006, rtol=0.02)
    if return_lse:
        torch.testing.assert_close(lse[0, :rows].cpu(), torch.stack(expected_lse), atol=0.02, rtol=0.002)
    else:
        assert lse.shape == (0,)
    if padding:
        assert not output[rows:].count_nonzero().item()
        if return_lse:
            assert lse[:, rows:].isneginf().all().item()


def test_a3_hisparse_single_bank_target(monkeypatch):
    if get_ascend_device_type() != AscendDeviceType.A3:
        pytest.skip("requires A3")
    if not hasattr(torch.ops._C_ascend, "npu_mixed_quant_sparse_flash_mla_a3"):
        bootstrap_custom_op_env()
        import vllm_ascend.vllm_ascend_C  # noqa: F401

    rng = torch.Generator().manual_seed(71)
    packed, _, _ = _make_bank([384], rng)
    # The three logical pages live at physical pages 0, 65 and 130.
    cache = torch.zeros((131, 128, 656), dtype=torch.int8, device="npu")[::65]
    cache.copy_(packed.squeeze(2))
    query = torch.randn((6, 64, 576), generator=rng, dtype=torch.bfloat16).npu()
    indices = torch.full((6, 2048), -1, dtype=torch.int32)
    indices[:4, :5] = torch.tensor([0, 127, 128, 128, 383])
    args = (
        query[..., :512],
        query[..., 512:],
        cache,
        indices.npu(),
        torch.tensor([0, 4], dtype=torch.int32).npu(),
        576**-0.5,
    )
    workspace = {}
    qsfa = Mock(wraps=torch_npu.npu_kv_quant_sparse_flash_attention)
    monkeypatch.setattr(torch_npu, "npu_kv_quant_sparse_flash_attention", qsfa)
    # A six-row Draft still uses QSMLA. Only the Target supplies a query end.
    reference = try_a3_qsmla_hisparse_decode(*args, indices_are_mapped=False, workspace=workspace)
    qsfa.assert_not_called()
    query_end = torch.arange(7, dtype=torch.int32, device="npu")[6:7]
    output = try_a3_qsmla_hisparse_decode(
        *args, indices_are_mapped=False, workspace=workspace, target_query_end=query_end
    )
    qsfa.assert_called_once()
    torch.testing.assert_close(
        qsfa.call_args.kwargs["block_table"].cpu(), torch.tensor([[0, 65, 130]], dtype=torch.int32)
    )
    torch.testing.assert_close(output.float(), reference.float(), atol=0.006, rtol=0.02)
    assert not output[4:].count_nonzero().item()
