# SPDX-License-Identifier: Apache-2.0

import multiprocessing
import os

import pytest
import torch


@pytest.mark.parametrize("query_lengths", [(6,), (6,) * 8, (1, 5, 6)])
@pytest.mark.parametrize("pages", [24, 1055])
def test_cutlass_qsfa_paged_decode(query_lengths, pages):
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available() or "950" not in torch.npu.get_device_name(0):
        pytest.skip("Requires Ascend 950")
    pytest.importorskip("catlass.tla")
    from vllm_ascend.ops.cutlass.mixed_quant_sparse_flash_mla_quant_mode2 import run

    rng = torch.Generator().manual_seed(547)
    length = pages * 128
    batch = len(query_lengths)
    offsets = (0, *torch.tensor(query_lengths).cumsum(0).tolist())
    q = torch.randn(offsets[-1], 64, 576, generator=rng).bfloat16()
    latent = torch.randn(pages, 128, 512, generator=rng).to(torch.float8_e4m3fn)
    rope = torch.randn(pages, 128, 64, generator=rng).bfloat16()
    scales = 0.5 + torch.rand(pages, 128, 4, generator=rng)
    packed = torch.cat([x.view(torch.uint8) for x in (latent, rope, scales)], dim=-1)
    table = torch.stack([torch.randperm(pages, generator=rng) for _ in range(batch)]).int()
    indices = torch.stack(
        [torch.randperm(length - step + row + 1, generator=rng)[:2048] for step in query_lengths for row in range(step)]
    ).int()
    output, _ = run(
        q.npu(),
        2,
        ori_kv=packed.unsqueeze(2).npu(),
        ori_sparse_indices=indices[:, None].npu(),
        ori_block_table=table.npu(),
        cu_seqlens_q=torch.tensor(offsets, dtype=torch.int32).npu(),
        seqused_ori_kv=torch.full((batch,), length, dtype=torch.int32).npu(),
        rope_head_dim=64,
        softmax_scale=0.0625,
        ori_mask_mode=3,
        layout_q="TND",
        layout_kv="PA_BSND",
        query_offsets_cpu=offsets if batch > 1 else None,
    )
    assert output.shape == (offsets[-1], 64, 512) and output.dtype == torch.bfloat16
    values = (latent.float().view(pages, 128, 4, 128) * scales.unsqueeze(-1)).reshape(-1, 512).bfloat16().float()
    keys = torch.cat([values, rope.float().reshape(-1, 64)], dim=-1)
    output = output.cpu().float()
    for req, (start, end) in enumerate(zip(offsets, offsets[1:])):
        for row in range(start, end):
            logical = indices[row].long()
            physical = table[req, logical // 128].long() * 128 + logical % 128
            ref = ((q[row].float() @ keys[physical].T) * 0.0625).softmax(-1) @ values[physical]
            assert (output[row] - ref).norm() / ref.norm() < 0.008


def test_cutlass_qsfa_graph_replays_live_request_boundaries():
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available() or "950" not in torch.npu.get_device_name(0):
        pytest.skip("Requires Ascend 950")
    pytest.importorskip("catlass.tla")
    from vllm_ascend.ops.cutlass.qsfa.model_attention import model_attention

    rng = torch.Generator().manual_seed(547)
    pages = 24
    q = torch.randn(6, 64, 576, generator=rng).bfloat16().npu()
    latent = torch.randn(pages, 128, 512, generator=rng).to(torch.float8_e4m3fn)
    rope = torch.randn(pages, 128, 64, generator=rng).bfloat16()
    scales = 0.5 + torch.rand(pages, 128, 4, generator=rng)
    cache = torch.cat([x.view(torch.uint8) for x in (latent, rope, scales)], dim=-1).unsqueeze(2).npu()
    table = torch.stack([torch.randperm(pages, generator=rng) for _ in range(2)]).int().npu()
    indices = torch.stack([torch.randperm(2600, generator=rng)[:2048] for _ in range(6)]).int()[:, None].npu()
    starts = torch.tensor([0, 3, 6], dtype=torch.int32).npu()
    lengths = torch.tensor([3000, 3072], dtype=torch.int32).npu()

    def attend(offsets):
        return model_attention(q, cache, indices, table, lengths, 0.0625, starts, offsets)

    attend((0, 3, 6))
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        captured = attend((0, 3, 6))
    # MTP changes live boundaries. PCP graph padding can also leave an empty
    # request; neither case may use the equally spaced capture-time q_span.
    for offsets in ((0, 3, 6), (0, 1, 6), (0, 0, 6)):
        starts.copy_(torch.tensor(offsets, dtype=torch.int32).npu())
        lengths.copy_(torch.tensor([1024, 2800], dtype=torch.int32).npu())
        table.copy_(table.flip(1))
        expected = attend(offsets)
        graph.replay()
        torch.npu.synchronize()
        relative_error = (captured.float() - expected.float()).norm() / expected.float().norm()
        assert relative_error.item() < 0.008


@pytest.mark.parametrize("span", [4, 6])
def test_cutlass_qsfa_shared_topk_replay(span):
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available() or "950" not in torch.npu.get_device_name(0):
        pytest.skip("Requires Ascend 950")
    pytest.importorskip("catlass.tla")
    from vllm_ascend.ops.cutlass.qsfa.model_attention import model_attention, shared_model_attention

    rng = torch.Generator().manual_seed(541)
    rows, pages = span * 2, 32
    q = torch.randn(rows, 64, 576, generator=rng).bfloat16().npu()
    latent = torch.randn(pages, 128, 512, generator=rng).to(torch.float8_e4m3fn)
    rope = torch.randn(pages, 128, 64, generator=rng).bfloat16()
    scales = 0.5 + torch.rand(pages, 128, 4, generator=rng)
    packed = torch.cat([x.view(torch.uint8) for x in (latent, rope, scales)], dim=-1).unsqueeze(2)
    first, second = packed.npu(), packed.flip(0).npu()
    table = torch.stack([torch.randperm(pages, generator=rng) for _ in range(2)]).int().npu()
    logical = torch.randint(-1, pages * 128, (rows, 1, 2048), generator=rng, dtype=torch.int32).npu()
    lengths = torch.tensor([3100, 3900], dtype=torch.int32).npu()
    starts = torch.tensor([0, span, rows], dtype=torch.int32).npu()

    def group():
        args = table, lengths, 0.0625, starts, (0, span, rows)
        a, slots = shared_model_attention(q, first, logical, *args, mapped=False)
        b, _ = shared_model_attention(q, second, slots, *args, mapped=True)
        return a, b, slots

    group()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        a, b, mapped = group()

    for split in (span, 1, 0, rows, span):
        offsets = (0, split, rows)
        starts.copy_(torch.tensor(offsets, dtype=torch.int32).npu())
        lengths.copy_(torch.tensor([1025 + split, 2900 - split], dtype=torch.int32).npu())
        table.copy_(table.flip(1))
        indices = torch.randint(-1, pages * 128, logical.shape, generator=rng, dtype=torch.int32)
        indices[:, :, :4] = torch.tensor([-1, 127, 128, pages * 128])
        logical.copy_(indices.npu())
        graph.replay()
        torch.npu.synchronize()
        # Compute physical rows independently, including causal masking and invalid padding.
        expected = torch.full_like(indices, -1)
        for req, (start, end) in enumerate(zip(offsets, offsets[1:])):
            ids = indices[start:end]
            visible = lengths.cpu()[req] - torch.arange(end - start).flip(0)[:, None, None]
            valid = (ids >= 0) & (ids < visible)
            expected[start:end][valid] = table.cpu()[req, ids[valid] // 128] * 128 + ids[valid] % 128
        assert mapped.shape == (rows, 2048 + 8)
        assert torch.equal(mapped[:, :2048].cpu(), expected[:, 0])
        live = expected.view(rows, 16, 128).ne(-1).any(-1)
        last = torch.where(live, torch.arange(1, 17), 1).amax(-1)
        assert torch.equal(mapped[:, 2048].cpu(), last)
        for actual, cache in ((a, first), (b, second)):
            ref = model_attention(q, cache, logical, table, lengths, 0.0625, starts, offsets)
            torch.testing.assert_close(actual.cpu(), ref.cpu(), rtol=0, atol=0)


@pytest.mark.parametrize("num_requests", [1, 2])
def test_cutlass_qsfa_short_prefill_can_cache_kv_without_changing_output(num_requests):
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available() or "950" not in torch.npu.get_device_name(0):
        pytest.skip("Requires Ascend 950")
    pytest.importorskip("catlass.tla")
    from vllm_ascend.ops.cutlass.qsfa.model_attention import model_attention

    rng = torch.Generator().manual_seed(547)
    rows, pages = 2048, 128
    num_spans = 2 * num_requests
    span = rows // num_spans
    pages_per_request = pages // num_requests
    q = torch.randn(rows, 64, 576, generator=rng).bfloat16().npu()
    latent = torch.randn(pages, 128, 512, generator=rng).to(torch.float8_e4m3fn)
    rope = torch.randn(pages, 128, 64, generator=rng).bfloat16()
    scales = 0.5 + torch.rand(pages, 128, 4, generator=rng)
    cache = torch.cat([x.view(torch.uint8) for x in (latent, rope, scales)], dim=-1).unsqueeze(2).npu()
    table = torch.randperm(pages, generator=rng).int().view(num_requests, pages_per_request)
    table = table.repeat_interleave(2, dim=0).npu()
    lengths = torch.tensor([span, pages_per_request * 128] * num_requests, dtype=torch.int32)
    offsets = tuple(range(0, rows + 1, span))
    starts = torch.tensor(offsets, dtype=torch.int32).npu()
    # Each request's mirrored spans share a page table and exercise both
    # short causal ranges and full TopK against non-contiguous physical pages.
    row = torch.arange(span).repeat(num_spans).unsqueeze(1)
    visible = lengths.repeat_interleave(span).unsqueeze(1) - (span - row - 1)
    slots = torch.arange(2048) * 17 % 2048
    indices = ((slots + row * 13) % visible).masked_fill(slots >= visible, -1)
    args = (q, cache, indices.int().unsqueeze(1).npu(), table, lengths.npu(), 0.0625, starts, offsets)

    expected = model_attention(*args)
    actual = model_attention(*args, cache_prefill_kv=True)
    torch.testing.assert_close(actual.cpu(), expected.cpu(), rtol=0, atol=0)


def test_flashinfer_qsfa_sink_and_empty_rank():
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available() or "950" not in torch.npu.get_device_name(0):
        pytest.skip("Requires Ascend 950")
    pytest.importorskip("catlass.tla")
    from vllm_ascend.ops.cutlass.qsfa.model_attention import model_attention, model_attention_with_lse

    q = torch.zeros(2, 64, 576, dtype=torch.bfloat16, device="npu")
    kv = torch.zeros(1, 128, 1, 656, dtype=torch.uint8)
    kv[..., :512] = torch.tensor(2.0).to(torch.float8_e4m3fn).view(torch.uint8)
    kv[..., 640:] = torch.ones(4).view(torch.uint8)
    ids = torch.full((2, 2048), -1, dtype=torch.int32)
    ids[0, 0] = 0
    table = torch.zeros(2, 1, device="npu", dtype=torch.int32)
    starts = torch.arange(3, device="npu", dtype=torch.int32)
    args = (q, kv.npu(), ids.npu(), table, starts[1:], 0.0625)
    standalone = model_attention(*args)
    glm = model_attention(*args, starts, (0, 1, 2))
    out, lse = model_attention_with_lse(*args, starts, (0, 1, 2), 0)
    torch.testing.assert_close(standalone, glm)
    torch.testing.assert_close(glm[0], torch.full_like(glm[0], 2))
    torch.testing.assert_close(out, glm)
    assert torch.isneginf(lse[1]).all() and (glm[1] == 0).all()


def test_qsfa_sink_free_masked_tiles_and_explicit_sinks():
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available() or "950" not in torch.npu.get_device_name(0):
        pytest.skip("Requires Ascend 950")
    pytest.importorskip("catlass.tla")
    from vllm_ascend.ops.cutlass.qsfa.qsfa import run

    rows = 8
    q = torch.zeros(rows, 64, 576, dtype=torch.bfloat16)
    # With K=2 and scale=1/16 the last logit is -2**101. A finite
    # -1e30 sink would win here, even though there is exactly one key.
    q[-1, :, 0] = -(2.0**104)
    kv = torch.zeros(1, 128, 1, 656, dtype=torch.uint8)
    kv[..., :512] = torch.tensor(2.0).to(torch.float8_e4m3fn).view(torch.uint8)
    kv[..., 640:] = torch.ones(4).view(torch.uint8)
    ids = torch.full((rows, 2048), -1, dtype=torch.int32)
    ids[0, 0] = 0
    ids[1, :2] = torch.arange(2)
    ids[2, 0] = 3  # Causal mask leaves no visible key.
    ids[3, 0] = 128  # Outside the page table.
    # Row four is all padding. Row five starts with a fully masked tile.
    ids[5, 128] = 0
    ids[6, 0] = 0  # TopK length zero.
    ids[7, 0] = 0
    kwargs = dict(
        q=q.npu(),
        quant_mode=2,
        ori_kv=kv.npu(),
        ori_sparse_indices=ids.npu(),
        ori_block_table=torch.zeros(1, 1, dtype=torch.int32, device="npu"),
        cu_seqlens_q=torch.tensor([0, rows], dtype=torch.int32).npu(),
        seqused_ori_kv=torch.tensor([rows], dtype=torch.int32).npu(),
        ori_topk_length=torch.tensor([1, 2, 1, 1, 128, 129, 0, 1], dtype=torch.int32).npu(),
        softmax_scale=0.0625,
        ori_mask_mode=3,
        layout_q="TND",
        layout_kv="PA_BSND",
        return_softmax_lse=True,
    )
    out, lse = run(**kwargs)
    expected = torch.tensor([2, 2, 0, 0, 0, 2, 0, 2], dtype=torch.bfloat16)
    torch.testing.assert_close(out.cpu(), expected[:, None, None].expand_as(out), atol=0, rtol=0)
    expected_lse = torch.tensor([0, 2.0, -torch.inf, -torch.inf, -torch.inf, 0, -torch.inf, -(2.0**101)])
    expected_lse[1] = expected_lse[1].log()
    torch.testing.assert_close(lse.cpu(), expected_lse[None, :, None].expand_as(lse), atol=1e-6, rtol=0)

    # Per-head sinks must keep their original mass and use a distinct compiled launch.
    sinks = torch.linspace(-1, 1, 64)
    explicit_out, explicit_lse = run(**kwargs, sinks=sinks.npu())
    expected_out = (2.0 / (1.0 + sinks.exp())).bfloat16()
    torch.testing.assert_close(explicit_out[0].cpu(), expected_out[:, None].expand(64, 512), rtol=0.008, atol=0)
    torch.testing.assert_close(explicit_lse[0, 0].cpu(), torch.log1p(sinks.exp()), atol=1e-6, rtol=0)
    again, again_lse = run(**kwargs)
    torch.testing.assert_close(again.cpu(), out.cpu(), atol=0, rtol=0)
    torch.testing.assert_close(again_lse.cpu(), lse.cpu(), atol=0, rtol=0)


def _compile_in_worker(cache_dir, barrier):
    # Use CATLASS's existing cache setting to reproduce concurrent cold starts.
    os.environ["CATLASS_DSL_CACHE_DIR"] = cache_dir
    import torch_npu  # noqa: F401

    from vllm_ascend.ops.cutlass.mixed_quant_sparse_flash_mla_quant_mode2 import run

    torch.set_num_threads(1)
    query = torch.zeros(96, 64, 576, dtype=torch.bfloat16, device="npu")
    cache = torch.zeros(1, 128, 1, 656, dtype=torch.uint8, device="npu")
    indices = torch.zeros(96, 1, 2048, dtype=torch.int32, device="npu")
    table = torch.zeros(16, 1055, dtype=torch.int32, device="npu")
    offsets = tuple(range(0, 97, 6))
    starts = torch.tensor(offsets, dtype=torch.int32, device="npu")
    lengths = torch.full((16,), 128, dtype=torch.int32, device="npu")
    barrier.wait(timeout=120)
    output = run(
        query,
        2,
        ori_kv=cache,
        ori_sparse_indices=indices,
        ori_block_table=table,
        cu_seqlens_q=starts,
        seqused_ori_kv=lengths,
        softmax_scale=0.0625,
        ori_mask_mode=3,
        layout_q="TND",
        layout_kv="PA_BSND",
        query_offsets_cpu=offsets,
    )[0]
    assert torch.equal(output.cpu(), torch.zeros(96, 64, 512, dtype=torch.bfloat16))


def test_cutlass_qsfa_concurrent_cold_compile(tmp_path):
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available() or "950" not in torch.npu.get_device_name(0):
        pytest.skip("Requires Ascend 950")
    pytest.importorskip("catlass.tla")
    context = multiprocessing.get_context("spawn")
    barrier = context.Barrier(3)
    workers = [context.Process(target=_compile_in_worker, args=(str(tmp_path), barrier)) for _ in range(3)]
    try:
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join(timeout=180)
            assert worker.exitcode == 0
    finally:
        for worker in workers:
            if worker.is_alive():
                worker.terminate()
            worker.join(timeout=10)


def test_cutlass_qsfa_compiled_model_attention():
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available() or "950" not in torch.npu.get_device_name(0):
        pytest.skip("Requires Ascend 950")
    pytest.importorskip("catlass.tla")
    pytest.importorskip("npugraph_ex")
    from vllm_ascend.ops.cutlass.qsfa.model_attention import model_attention

    q = torch.zeros((2, 64, 576), dtype=torch.bfloat16, device="npu")
    cache = torch.zeros((2, 128, 1, 656), dtype=torch.uint8)
    cache[0, :, :, :512] = torch.tensor(2.0).to(torch.float8_e4m3fn).view(torch.uint8)
    cache[1, :, :, :512] = torch.tensor(4.0).to(torch.float8_e4m3fn).view(torch.uint8)
    cache[..., 640:] = torch.ones(4, dtype=torch.float32).view(torch.uint8)
    cache = cache.npu()
    indices = torch.full((2, 2048), -1, dtype=torch.int32, device="npu")
    indices[:, 0] = 0
    table = torch.tensor([[0], [1]], dtype=torch.int32, device="npu")
    lengths = torch.ones(2, dtype=torch.int32, device="npu")
    inputs = (q, cache, indices, table, lengths, 0.0625)
    with torch.no_grad():
        model_attention(*inputs)
        torch.npu.synchronize()
        compiled = torch.compile(
            model_attention, backend="npugraph_ex", fullgraph=True, dynamic=False, options={"clone_input": False}
        )
        expected = torch.full_like(q[..., :512], 2)
        expected[1].fill_(4)
        torch.testing.assert_close(compiled(*inputs), expected, rtol=0, atol=0)
        table.copy_(table.flip(0))
        lengths[1] = 0
        expected[0].fill_(4)
        expected[1].zero_()
        torch.testing.assert_close(compiled(*inputs), expected, rtol=0, atol=0)
