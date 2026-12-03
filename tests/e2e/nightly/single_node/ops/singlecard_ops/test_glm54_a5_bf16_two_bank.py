# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.tilelang.two_bank_mla import two_bank_mla_tilelang

pytestmark = pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="Requires Ascend 950")


_PAGE_SIZE = 128
_WINDOW = 128
_SCALE = (512 + 64) ** -0.5


def _cpu_union(q, qr, main, local, indices, main_table, local_table, starts, lengths):
    """One FP32 softmax over logical occurrences (including duplicates) from both banks."""
    out = torch.zeros_like(q, dtype=torch.float32)
    for req, (begin, end, length) in enumerate(zip(starts[:-1].tolist(), starts[1:].tolist(), lengths.tolist())):
        for row in range(begin, end):
            pos = length - (end - row)
            if pos < 0:
                continue
            selected = indices[row, 0].long()
            selected = selected[(selected >= 0) & (selected <= pos)]
            recent = torch.arange(max(0, pos - _WINDOW + 1), pos + 1)
            keys, values = [], []
            for bank, table, logical in ((main, main_table, selected), (local, local_table, recent)):
                pages = table[req, logical // _PAGE_SIZE].long()
                offsets = logical % _PAGE_SIZE
                v = bank[0][pages, offsets, 0].float()
                r = bank[1][pages, offsets, 0].float()
                keys.append(torch.cat((v, r), dim=-1))
                values.append(v)
            query = torch.cat((q[row], qr[row]), dim=-1).float()
            logits = (query @ torch.cat(keys).T) * _SCALE
            out[row] = logits.softmax(-1) @ torch.cat(values)
    return out


@pytest.mark.parametrize("heads", [4, 64])
def test_bf16_tilelang_dual_bank_decode_replays_live_metadata(heads):
    generator = torch.Generator().manual_seed(319)
    tokens, topk = 4, 2048

    def random(shape):
        return torch.randn(shape, generator=generator, dtype=torch.bfloat16)

    q, qr = (random((tokens, heads, dim)) for dim in (512, 64))
    main, local = (tuple(random((12, _PAGE_SIZE, 1, dim)) for dim in (512, 64)) for _ in range(2))
    main[0].add_(1)
    local[0].sub_(1)
    main_table = torch.arange(12, dtype=torch.int32).reshape(4, 3)
    local_table = main_table.flip((0, 1)).contiguous()
    starts = torch.arange(tokens + 1, dtype=torch.int32)
    lengths = torch.tensor([258, 3, 130, 0], dtype=torch.int32)
    indices = torch.full((tokens, 1, topk), -1, dtype=torch.int32)
    indices[0, 0, :6] = torch.tensor([257, -1, 258, 128, 256, 0])
    # Repeated keys after a long invalid gap must survive split-K, not just the first tile.
    indices[1, 0, -257:] = 1
    indices[1, 0, -3:] = torch.tensor([3, -1, 2])
    # Window only on row 2; both banks empty on row 3 despite the nonnegative index.
    indices[3, 0, 0] = 0
    q_dev, qr_dev = q.npu(), qr.npu()
    main_dev, local_dev = (tuple(t.npu() for t in bank) for bank in (main, local))
    host_metadata = (indices, main_table, local_table, starts, lengths)
    device_metadata = tuple(t.npu() for t in host_metadata)
    idx, mt, lt, cu, lens = device_metadata

    def run():
        return two_bank_mla_tilelang(q_dev, qr_dev, main_dev, local_dev, idx, mt, cu, lens, _WINDOW, _SCALE, lt)

    def check(actual):
        expected = _cpu_union(q, qr, main, local, *host_metadata)
        assert actual.dtype == torch.bfloat16
        torch.testing.assert_close(actual.cpu().float(), expected, rtol=0.01, atol=0.004)

    check(run())  # Compile (including split-K merge) before capturing.
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, capture_error_mode="thread_local", auto_dispatch_capture=True):
        captured = run()

    def replay():
        for dest, src in zip(device_metadata, host_metadata):
            dest.copy_(src)
        graph.replay()
        torch.npu.synchronize()
        check(captured)

    # Change each table separately; using one bank's table for both cannot match the oracle.
    main_table.copy_(main_table.roll(1, dims=1))
    replay()
    local_table.copy_(local_table.roll(1, dims=0))
    replay()
    # Exchange the live and padded requests; reuse the original device buffers.
    lengths[1] = 0
    lengths[3] = 4
    indices[3, 0, -5:] = torch.tensor([3, 4, -1, 0, 3])
    replay()
    # A zero-query request and an unused trailing row share the same static graph shape.
    starts.copy_(torch.tensor([0, 1, 1, 2, 3]))
    replay()
