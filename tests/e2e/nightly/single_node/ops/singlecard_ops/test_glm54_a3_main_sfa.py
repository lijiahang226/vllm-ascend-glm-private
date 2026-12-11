# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.models.glm54 import loop
from vllm_ascend.utils import enable_custom_op

pytestmark = pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A3, reason="Requires Ascend A3")


def _dense_union(q, qr, main, local, indices, main_table, local_table, lengths, starts):
    """Independent CPU oracle: one softmax over two *distinct* sets of value rows."""
    outputs, main_outputs, main_lses = [], [], []
    tokens = [
        (req, length - end + row + 1)
        for req, (length, start, end) in enumerate(zip(lengths.tolist(), starts[:-1], starts[1:]))
        for row in range(start, end)
    ]
    for row, (req, length) in enumerate(tokens):
        valid = indices[row][(indices[row] >= 0) & (indices[row] < length)].long()
        recent = torch.arange(max(0, length - 128), length)
        main_pages = main_table[req, valid // 128].long()
        local_pages = local_table[req, recent // 128].long()
        latent, rotary = [
            torch.cat((a[main_pages, valid % 128, 0], b[local_pages, recent % 128, 0])).float()
            for a, b in zip(main, local)
        ]
        logits = (q[row].float() @ latent.T + qr[row].float() @ rotary.T) / 24
        outputs.append(logits.softmax(-1) @ latent)
        main_logits = logits[:, : valid.numel()]
        main_outputs.append(main_logits.softmax(-1) @ latent[: valid.numel()])
        main_lses.append(main_logits.logsumexp(-1))
    return torch.stack(outputs), torch.stack(main_outputs), torch.stack(main_lses)


def test_a3_hybrid_attention_replays_live_indices_and_pages():
    enable_custom_op()
    torch.manual_seed(457)
    tokens, heads, pages = 4, 4, 24
    q = torch.randn(tokens, heads, 512, dtype=torch.bfloat16)
    qr = torch.randn(tokens, heads, 64, dtype=torch.bfloat16)
    main = tuple(torch.randn(pages, 128, 1, dim, dtype=torch.bfloat16) for dim in (512, 64))
    local = tuple(torch.randn_like(component) for component in main)
    main[0].add_(1)
    local[0].sub_(1)
    table = torch.stack([torch.randperm(pages, dtype=torch.int32)[:17] for _ in range(tokens)])
    window_table = table.flip(-1).contiguous()
    lengths = torch.tensor([2050, 130, 2, 0], dtype=torch.int32)
    indices = torch.full((tokens, 2048), -1, dtype=torch.int32)
    indices[0] = torch.arange(2048, dtype=torch.int32)
    indices[1, :7] = torch.tensor([129, -1, 127, 99, 130, 99, 0])
    # Third row: window only. Fourth row: a padded query; even a selected 0 is invalid.
    indices[3, 0] = 0
    q_dev, qr_dev = q.npu(), qr.npu()
    main_dev, local_dev = tuple(x.npu() for x in main), tuple(x.npu() for x in local)
    wt_dev, lengths_dev, indices_dev = (x.npu() for x in (window_table, lengths, indices))
    # A sliced block table may retain the scheduler buffer's larger row stride.
    table_dev = torch.empty(tokens, 19, device="npu", dtype=torch.int32)[:, 1:18]
    table_dev.copy_(table)
    starts_cpu = list(range(tokens + 1))
    starts = torch.tensor(starts_cpu, device="npu", dtype=torch.int32)
    impl = SimpleNamespace(scale=1 / 24, qk_rope_head_dim=64)

    def run():
        return loop.two_bank_mla(
            q_dev,
            qr_dev,
            main_dev,
            local_dev,
            indices_dev,
            table_dev,
            starts,
            lengths_dev,
            128,
            impl.scale,
            local_block_table=wt_dev,
            separate_banks=True,
            a3_main_impl=impl,
        )

    def check(actual):
        expected, main_out, main_lse = _dense_union(
            q, qr, main, local, indices, table, window_table, lengths, starts_cpu
        )
        positions = [
            length - end + row
            for length, start, end in zip(lengths.tolist(), starts_cpu[:-1], starts_cpu[1:])
            for row in range(start, end)
        ]
        native_out, native_lse = loop._a3_main_state(
            impl,
            q_dev,
            qr_dev,
            main_dev,
            indices_dev,
            table_dev,
            starts,
            lengths_dev,
            torch.tensor(positions, device="npu"),
        )
        torch.testing.assert_close(native_out.cpu().float(), main_out, atol=0.03, rtol=0.015)
        torch.testing.assert_close(native_lse.cpu().float(), main_lse, atol=0.01, rtol=0.002)
        torch.testing.assert_close(actual.cpu().float(), expected, atol=0.03, rtol=0.015)

    check(run())
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, capture_error_mode="thread_local", auto_dispatch_capture=True):
        captured = run()
    # Mutate inputs, not addresses: change the page and turn an empty main bank into duplicates.
    table[0] = table[0].roll(1)
    table_dev.copy_(table)
    # More than one S-inner tile of identical occurrences in a two-token sequence.
    # The output within main cannot distinguish truncation; its mass in the merge can.
    indices[2, :778] = 1
    indices[2, 40] = -1
    indices_dev.copy_(indices)
    graph.replay()
    torch.npu.synchronize()
    check(captured)

    # Reverse which request is live without recapturing; the former duplicate index is now future.
    lengths[2:] = torch.tensor([1, 5])
    lengths_dev.copy_(lengths)
    indices[3, :6] = torch.tensor([2, -1, 4, 0, -1, 2])
    indices_dev.copy_(indices)
    graph.replay()
    torch.npu.synchronize()
    check(captured)

    # Replay different TND boundaries at the same address, including a zero-query request.
    starts_cpu[:] = [0, 1, 2, 2, 4]
    starts.copy_(torch.tensor(starts_cpu, dtype=torch.int32))
    graph.replay()
    torch.npu.synchronize()
    check(captured)
