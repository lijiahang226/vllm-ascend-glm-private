# SPDX-License-Identifier: Apache-2.0

import math

import pytest
import torch
import torch_npu

from vllm_ascend.models.glm54.loop import two_bank_mla
from vllm_ascend.ops.tilelang.two_bank_mla import two_bank_mla_tilelang


def cache_bytes(value):
    if value.numel() == 0:
        return value.new_empty((*value.shape[:-1], 0), dtype=torch.uint8)
    if value.dtype in (torch.int8, torch.float8_e4m3fn):
        return value.view(torch.uint8).contiguous()
    return value.contiguous().view(torch.uint8)


def make_bank(pages, page_size, latent_dim, rope_dim, storage_dtype, strided):
    latent = torch.randn(pages, page_size, 1, latent_dim, device="npu", dtype=torch.bfloat16)
    rotary = torch.randn(pages, page_size, 1, rope_dim, device="npu", dtype=torch.bfloat16)
    if storage_dtype is None:
        bank = (latent, rotary)
    else:
        payload, scales = torch_npu.npu_dynamic_block_quant(
            latent.flatten(0, 1), dst_type=storage_dtype, row_block_size=1, col_block_size=128
        )
        packed = torch.cat(
            (
                payload.view(pages, page_size, 1, latent_dim).view(torch.uint8),
                rotary.view(torch.uint8),
                scales.float().reshape(pages, page_size, 1, -1).view(torch.uint8),
            ),
            dim=-1,
        )
        bank = (packed.view(storage_dtype),)
    result = []
    for component in bank:
        byte_tensor = component.view(torch.uint8) if storage_dtype is not None else component
        step = 2 if strided else 1
        backing = torch.full(
            (*byte_tensor.shape[:-1], byte_tensor.shape[-1] * step + 16),
            255 if storage_dtype is not None else torch.nan,
            device="npu",
            dtype=byte_tensor.dtype,
        )
        view = backing[..., : byte_tensor.shape[-1] * step : step]
        view.copy_(byte_tensor)
        result.append(view.view(component.dtype))
    return tuple(result)


@pytest.mark.parametrize(
    "first_dtype,local_dtype,heads,latent_dim,rope_dim,strided,query_lens,dense_query",
    [
        (None, None, 33, 63, 1, False, [1, 0, 2], False),
        (None, None, 17, 64, 0, True, [1, 0, 2], False),
        (torch.float8_e4m3fn, None, 17, 512, 64, False, [1, 0, 2], False),
        (torch.int8, torch.int8, 65, 512, 0, True, [1, 0, 2], False),
        (torch.float8_e4m3fn, torch.int8, 1, 512, 64, True, [1, 0, 2], False),
        (None, torch.float8_e4m3fn, 33, 128, 64, False, [1, 0, 2], False),
        (torch.float8_e4m3fn, torch.float8_e4m3fn, 64, 512, 128, False, [33, 0, 1], False),
        (torch.int8, torch.int8, 65, 512, 0, True, [33, 0, 1], False),
        (torch.float8_e4m3fn, torch.float8_e4m3fn, 64, 512, 128, False, [33, 0, 1], True),
        (torch.int8, torch.int8, 64, 512, 64, False, [33, 0, 1], True),
        (torch.int8, torch.int8, 64, 512, 64, False, [31, 0, 1], True),
        (torch.int8, torch.int8, 64, 512, 64, False, [32, 0, 1], True),
        (torch.float8_e4m3fn, torch.int8, 96, 128, 64, False, [33, 0, 1], True),
        (torch.float8_e4m3fn, torch.float8_e4m3fn, 64, 512, 64, False, [33, 0, 1], True),
        (torch.float8_e4m3fn, torch.int8, 96, 512, 64, False, [33, 0, 1], True),
        (torch.int8, torch.int8, 128, 512, 64, False, [33, 0, 1], True),
        (torch.float8_e4m3fn, torch.int8, 64, 512, 64, False, [33, 0, 1], True),
        (torch.float8_e4m3fn, torch.float8_e4m3fn, 64, 512, 64, False, [3, 0, 1], True),
        (torch.int8, torch.int8, 64, 512, 64, False, [3, 0, 1], True),
        (torch.float8_e4m3fn, torch.int8, 64, 512, 64, False, [3, 0, 1], True),
        (torch.float8_e4m3fn, torch.float8_e4m3fn, 64, 512, 64, False, [2, 0, 1], True),
        (torch.int8, torch.int8, 64, 512, 64, False, [2, 0, 1], True),
        (torch.float8_e4m3fn, torch.int8, 64, 512, 64, False, [2, 0, 1], True),
    ],
)
def test_two_bank_c8_and_c16_graph_replay(
    first_dtype, local_dtype, heads, latent_dim, rope_dim, strided, query_lens, dense_query, monkeypatch
):
    if not torch.npu.is_available() or not torch.npu.get_device_name(0).startswith("Ascend950"):
        pytest.skip("TileLang two-bank MLA requires Ascend 950")
    pytest.importorskip("tilelang")
    monkeypatch.setattr(torch_npu.npu.matmul, "allow_hf32", False)
    torch.manual_seed(43)
    page_size, topk, window = (7, 513, 65) if dense_query else (7, 129, 17)
    tokens = sum(query_lens)
    lengths = torch.tensor([max(17, query_lens[0] + 2), 0, 67], device="npu", dtype=torch.int64)
    starts = torch.tensor([0, query_lens[0], query_lens[0], tokens], device="npu", dtype=torch.int32)
    width = math.ceil(67 / page_size)
    pages = 3 * width + 4
    first = make_bank(pages, page_size, latent_dim, rope_dim, first_dtype, strided)
    local = make_bank(pages + 3, page_size, latent_dim, rope_dim, local_dtype, strided)
    tables = tuple(
        torch.randperm(count, device="npu", dtype=torch.int32)[: 3 * width].reshape(3, width)
        for count in (pages, pages + 3)
    )
    step = 1 if dense_query else 2
    q = torch.randn(tokens, heads, latent_dim * step, device="npu", dtype=torch.bfloat16)[..., ::step]
    qr = torch.randn(tokens, heads, rope_dim, device="npu", dtype=torch.bfloat16)
    indices = torch.randint(-1, 70, (tokens, 1, topk * 2), device="npu", dtype=torch.int32)[..., ::2]
    if dense_query:
        q.mul_(32)
        indices[..., 65:] = -1
        indices[0] = -1
    kwargs = {"quant_block_size": 128} if first_dtype is not None or local_dtype is not None else {}
    args = (q, qr, first, local, indices, tables[0], starts, lengths, window, (latent_dim + rope_dim) ** -0.5)
    before = [cache_bytes(value).clone() for bank in (first, local) for value in bank]
    expected = two_bank_mla(q.float(), qr.float(), *args[2:], tables[1], **kwargs)
    actual = two_bank_mla_tilelang(*args, tables[1], **kwargs)
    torch.testing.assert_close(actual.float(), expected, atol=0.002, rtol=0.02)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        captured = two_bank_mla_tilelang(*args, tables[1], **kwargs)
    q.add_(0.125)
    lengths.sub_(1)
    starts[1:3].add_(1)
    tables[0].copy_(tables[0].flip(1))
    indices.zero_()
    graph.replay()
    torch.npu.synchronize()
    expected = two_bank_mla(q.float(), qr.float(), *args[2:], tables[1], **kwargs)
    torch.testing.assert_close(captured.float(), expected, atol=0.002, rtol=0.02)
    for value, original in zip((value for bank in (first, local) for value in bank), before):
        torch.testing.assert_close(cache_bytes(value), original, atol=0, rtol=0)
    if len(first) == 1:
        first[0].view(torch.uint8)[..., :latent_dim].zero_()
    else:
        first[0].mul_(0.5)
    updated = [cache_bytes(value).clone() for bank in (first, local) for value in bank]
    graph.replay()
    torch.npu.synchronize()
    expected = two_bank_mla(q.float(), qr.float(), *args[2:], tables[1], **kwargs)
    torch.testing.assert_close(captured.float(), expected, atol=0.002, rtol=0.02)
    for value, original in zip((value for bank in (first, local) for value in bank), updated):
        torch.testing.assert_close(cache_bytes(value), original, atol=0, rtol=0)


@pytest.mark.parametrize("storage_dtype", [torch.float8_e4m3fn, torch.int8])
def test_two_bank_c8_fp16_query_graph(storage_dtype, monkeypatch):
    if not torch.npu.is_available() or not torch.npu.get_device_name(0).startswith("Ascend950"):
        pytest.skip("TileLang two-bank MLA requires Ascend 950")
    pytest.importorskip("tilelang")
    monkeypatch.setattr(torch_npu.npu.matmul, "allow_hf32", False)
    torch.manual_seed(43)
    first = make_bank(5, 7, 128, 64, storage_dtype, True)
    local = make_bank(7, 7, 128, 64, storage_dtype, False)
    q = torch.randn(3, 17, 256, device="npu", dtype=torch.float16)[..., ::2]
    qr = torch.randn(3, 17, 64, device="npu", dtype=torch.float16)
    starts = torch.tensor([0, 1, 3], device="npu", dtype=torch.int32)
    lengths = torch.tensor([5, 9], device="npu", dtype=torch.int64)
    table = torch.tensor([[1, 3], [0, 4]], device="npu", dtype=torch.int32)
    indices = torch.randint(-1, 10, (3, 1, 129), device="npu", dtype=torch.int32)
    args = (q, qr, first, local, indices, table, starts, lengths, 5, 0.1)
    expected = two_bank_mla(q.float(), qr.float(), *args[2:], table.flip(1), quant_block_size=128)
    actual = two_bank_mla_tilelang(*args, table.flip(1), quant_block_size=128)
    assert actual.dtype == torch.float16
    torch.testing.assert_close(actual.float(), expected, atol=0.002, rtol=0.02)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        captured = two_bank_mla_tilelang(*args, table.flip(1), quant_block_size=128)
    q.add_(0.125)
    graph.replay()
    torch.npu.synchronize()
    expected = two_bank_mla(q.float(), qr.float(), *args[2:], table.flip(1), quant_block_size=128)
    torch.testing.assert_close(captured.float(), expected, atol=0.002, rtol=0.02)


@pytest.mark.parametrize("tokens", [65, 1023, 1024, 1025])
@pytest.mark.parametrize("cache_offsets", [(0, 0), (4, 12)])
def test_two_bank_fp8_compacted_prefix_graph(tokens, cache_offsets):
    if not torch.npu.is_available() or not torch.npu.get_device_name(0).startswith("Ascend950"):
        pytest.skip("TileLang two-bank MLA requires Ascend 950")
    pytest.importorskip("tilelang")
    torch.manual_seed(43)
    page_size, topk, window = 128, 2048, 128
    query = torch.zeros(tokens, 64, 512, device="npu", dtype=torch.bfloat16)
    rope = torch.zeros(tokens, 64, 64, device="npu", dtype=torch.bfloat16)
    guards = []

    def bank(pages, value, offset):
        payload = torch.full((pages, page_size, 1, 512), value, device="npu", dtype=torch.bfloat16).to(
            torch.float8_e4m3fn
        )
        rotary = torch.zeros(pages, page_size, 1, 64, device="npu", dtype=torch.bfloat16)
        scales = torch.ones(pages, page_size, 1, 4, device="npu", dtype=torch.float32)
        packed = torch.cat((payload.view(torch.uint8), rotary.view(torch.uint8), scales.view(torch.uint8)), -1)
        storage = torch.full((offset + packed.numel() + 16,), 251, device="npu", dtype=torch.uint8)
        view = storage[offset : offset + packed.numel()].view(packed.shape)
        view.copy_(packed)
        guards.append((storage, offset, packed.numel()))
        return (view.view(torch.float8_e4m3fn),)

    global_cache, local_cache = bank(2, 1, cache_offsets[0]), bank(1, 3, cache_offsets[1])
    global_cache[0].view(torch.uint8)[0, :, :, :512].fill_(127)
    global_table = torch.ones(1, 19, device="npu", dtype=torch.int32)
    global_table[:, 0], global_table[:, 18] = -1, 99
    local_table = torch.zeros(1, 32, device="npu", dtype=torch.int32)
    starts = torch.tensor([0, tokens], device="npu", dtype=torch.int32)
    lengths = torch.tensor([4096], device="npu", dtype=torch.int32)
    positions = torch.full((tokens, 2), 4095, device="npu", dtype=torch.int64)[:, 0]
    positions[-1] = -1
    counts = torch.tensor([0, 1, 63, 64, 65, 127, 128, 129, 2047, 2048], device="npu", dtype=torch.int32)
    counts = counts.repeat(math.ceil(tokens / counts.numel()))[:tokens]
    column = torch.arange(topk, device="npu", dtype=torch.int32)
    invalid = torch.where(column % 3 == 0, -1, torch.where(column % 3 == 1, 0, 2304))
    order = torch.randperm(topk, device="npu")
    indices = torch.empty(tokens, 1, topk, device="npu", dtype=torch.int32)

    def set_indices():
        indices.copy_(
            torch.where(column[None, :] < counts[:, None], column[None, :] + page_size, invalid)[..., order][:, None, :]
        )

    def attend():
        return two_bank_mla_tilelang(
            query,
            rope,
            global_cache,
            local_cache,
            indices,
            global_table,
            starts,
            lengths,
            window,
            0.0625,
            local_table,
            quant_block_size=128,
            query_positions=positions,
        )

    def expected(local_count):
        denominator = (counts + local_count).clamp_min(1)
        value = (counts.float() + 3 * local_count) / denominator
        value.masked_fill_(positions < 0, 0)
        return value[:, None, None].expand_as(query)

    def check(actual, local_count):
        reference = expected(local_count)
        error = (actual.float() - reference).square()
        assert torch.isfinite(actual).all()
        assert (error.mean() / reference.square().mean().clamp_min(1e-12)).sqrt() <= 0.005
        assert (error.mean(-1) / reference.square().mean(-1).clamp_min(1e-12)).sqrt().max() <= 0.01
        torch.testing.assert_close(actual, reference.to(query.dtype), atol=0, rtol=0)

    set_indices()
    check(attend(), window)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        captured = attend()
    counts.copy_(counts.flip(0))
    positions.copy_(positions.flip(0))
    local_table.fill_(-1)
    set_indices()
    graph.replay()
    torch.npu.synchronize()
    check(captured, 0)
    for storage, offset, size in guards:
        assert (storage[:offset] == 251).all()
        assert (storage[offset + size :] == 251).all()
