# SPDX-License-Identifier: Apache-2.0
"""Numerical coverage for the dynamic D192 MLA Prolog on Ascend 950."""

from types import SimpleNamespace

import pytest
import torch


def _relative_error(actual, expected):
    ref = expected.float().reshape(-1)
    return (actual.float().reshape(-1) - ref).norm() / ref.norm()


def test_d192_draft_schedule():
    pytest.importorskip("catlass.tla")
    from vllm_ascend.ops.cutlass.mla_prolog import _d192_schedule

    # Short, split Cq, resident decode.
    for m in range(9, 17):
        assert _d192_schedule(m, 32, True) == (True, False, False)
        assert _d192_schedule(m, 28, True) == (True, True, False)
        assert _d192_schedule(m, 32, False) == (True, False, False)
        assert _d192_schedule(m, 28, False) == (True, False, False)
        assert _d192_schedule(m, 24, True) == (False, False, False)
    for cores in (28, 32):
        assert _d192_schedule(8, cores, True) == (True, True, False)
        assert _d192_schedule(17, cores, True) == (False, False, True)
        assert _d192_schedule(64, cores, True) == (False, False, True)
        assert _d192_schedule(65, cores, True) == (False, False, False)
    assert _d192_schedule(8, 28, False) == (True, False, False)
    assert _d192_schedule(8, 32, False) == (True, True, False)
    assert _d192_schedule(128, 32, False) == (False, False, True)
    assert _d192_schedule(129, 32, False) == (False, False, False)


@pytest.mark.parametrize("rows", [769, 96])
def test_d192_mla_prolog_query_precision(monkeypatch, rows):
    torch_npu = pytest.importorskip("torch_npu")
    if not torch.npu.is_available() or "950" not in torch.npu.get_device_name(0):
        pytest.skip("Requires Ascend 950")
    pytest.importorskip("catlass.tla")
    from vllm_ascend.ops.cutlass import mla_prolog

    rng = torch.Generator().manual_seed(188)
    fp8 = torch.float8_e4m3fn

    def random(*shape, scale=1.0):
        return (torch.randn(*shape, generator=rng) * scale).bfloat16().npu()

    def quantize(x):
        q, scales = torch_npu.npu_dynamic_mx_quant(x, dst_type=fp8)
        return q, scales.reshape(len(x), -1).view(torch.float8_e8m0fnu)

    def weight(k, n):
        q, scales = quantize(random(n, k, scale=k**-0.5))
        return torch_npu.npu_format_cast(q.T.contiguous(), 29), scales

    x, sx = quantize(random(rows, 6144))
    dq, sq = weight(6144, 2048)
    uq, su = weight(2048, 64 * 256)
    dkv, sk = weight(6144, 576)
    uk = random(64, 192, 512, scale=192**-0.5)
    gamma_q, gamma_k = random(2048), random(512)
    angles = torch.randn(rows, 32, generator=rng).repeat(1, 2)
    # Mix short, non-aligned, 16K, 128K and near-1M positions even for small drafts.
    positions = torch.tensor([0, 126, 2048, 16383, 131071, 1048570], dtype=torch.float64)
    frequencies = 10000.0 ** (-torch.arange(32, dtype=torch.float64) / 32)
    angles[:6] = (positions[:, None] * frequencies).repeat(1, 2)
    sin, cos = angles.sin().bfloat16().npu(), angles.cos().bfloat16().npu()
    slots = torch.arange(rows).npu()
    cache = torch.empty((7, 128, 1, 656), dtype=fp8, device="npu")
    eps = 1e-5
    owner = SimpleNamespace()

    def inputs(m):
        return x[:m], dq, uq, uk, dkv, gamma_q, gamma_k, sin[:m], cos[:m], cache

    def execute(m):
        return mla_prolog.run(*inputs(m), slots[:m], sx[:m], sq, su, sk, eps, eps, owner=owner)

    # Keep identical inputs through both tile widths, the chained heads and
    # the long prefill schedule. Compare against an independent fused kernel.
    q, r, _, norm, scales = torch_npu.npu_mla_prolog_v3(
        *inputs(rows),
        kr_cache=torch.empty(0, dtype=torch.bfloat16, device="npu"),
        cache_index=slots,
        dequant_scale_x=sx,
        dequant_scale_w_dq=sq,
        dequant_scale_w_uq_qr=su,
        dequant_scale_w_dkv_kr=sk,
        rmsnorm_epsilon_cq=eps,
        rmsnorm_epsilon_ckv=eps,
        query_norm_flag=True,
        qc_qr_scale=1.0,
        kc_scale=1.0,
        cache_mode="PA_BSND",
        query_quant_mode=0,
        weight_quant_mode=3,
        kv_cache_quant_mode=3,
        ckvkr_repo_mode=1,
        quant_scale_repo_mode=1,
        tile_size=128,
    )
    expected = [v.view(torch.uint8).cpu().view(v.dtype).reshape(rows, -1) for v in (q, r, norm, scales)]
    # Compile the 32-Cube RoPE schedules in prefill warmup order before reuse.
    for m in (1, 9, 17, 33, 65, 129, 512, rows, 513, 32, 6):
        if m > rows:
            continue
        actual = [v.view(torch.uint8).cpu().view(v.dtype).reshape(m, -1) for v in execute(m)]
        # Compare codes separately: a changed MX exponent can hide in the
        # dequantized error, and a premature BF16 cast affects RoPE alone.
        for name, got, ref in zip(("query", "rope", "norm", "scales"), actual, expected):
            error = _relative_error(got, ref[:m])
            assert error < 1e-3, (m, name, error)

    # The MTP draft layer shares HMA pages. Compare draft outputs with V3
    # and verify every byte of the slab after changing the live slot tensor.
    from vllm_ascend.hisparse.c8 import c8_storage_view

    slab = torch.empty((5, 33, 128, 656), dtype=torch.uint8, device="npu")
    view, block, stride, capacity = c8_storage_view(slab[:, 7].view(fp8))

    cubes = torch.npu.get_device_properties(x.device).cube_core_num

    def check_physical(m):
        physical = execute(m)
        for got, ref in zip(physical, expected):
            actual = got.view(torch.uint8).cpu().view(got.dtype).reshape(m, -1)
            assert _relative_error(actual, ref[:m]) < 1e-3, m
        return physical

    # Exercise the tuned FP32 rotary workspace after warming both adjacent schedules.
    for m in (66, 72, 96, 120, 127, 128):
        if m <= rows:
            check_physical(m)

    def check_draft(m, dtype):
        physical = check_physical(m)
        packed = cache.view(torch.uint8).cpu().view(-1, 656)[:m]
        reference = physical
        if 9 <= m <= 16 and (cubes == 32 or (cubes == 28 and rows == 96)):
            # The physical short path now uses SIMD. Compare new drafts with
            # the generic SIMT schedule they replace, including BF16 tie cases.
            with monkeypatch.context() as patch:
                patch.setattr(mla_prolog, "_d192_schedule", lambda *_: (False, False, False))
                reference = execute(m)
        indices = torch.arange(m, device="npu", dtype=dtype)

        def draft():
            return mla_prolog.run(
                *inputs(m)[:-1],
                view,
                indices,
                sx[:m],
                sq,
                su,
                sk,
                eps,
                eps,
                owner=owner,
                draft_layout=(block, stride, capacity),
            )

        draft()
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            outputs = draft()
        for offset in (0, 128):
            dest = torch.arange(m) + offset
            # Reserve page tails for the explicit edge slots, with no duplicate writers.
            dest += dest // 127
            dest[:5] = torch.tensor([-1, capacity - 1, 255, 127, capacity])
            if dtype == torch.int64:
                dest[5] = 2**32
            valid = (dest >= 0) & (dest < capacity)
            slab.fill_(103)
            indices.copy_(dest.to(dtype))
            graph.replay()
            target = torch.full(slab.shape, 103, dtype=torch.uint8)
            target[dest[valid] // block, 7, dest[valid] % block] = packed[valid]
            assert torch.equal(slab.cpu(), target)
            for got, ref, baseline in zip(outputs, expected, reference):
                bits = got.view(torch.uint8).cpu()
                actual = bits.view(got.dtype).reshape(m, -1)
                assert _relative_error(actual, ref[:m]) < 1e-3
                if cubes in (28, 32) and m <= 16:
                    assert torch.equal(bits, baseline.view(torch.uint8).cpu()), (m, dtype, got.shape)

    # With a 96-row random fixture, seed 188 exposes a one-ULP RoPE difference
    # if the 32-Cube draft simply extends the SIMD path past 8 rows.
    if rows == 96 and cubes == 28:
        # Exercise that schedule on 28-Cube CI too. Keep the actual launch width.
        schedule = mla_prolog._d192_schedule
        monkeypatch.setattr(mla_prolog, "_d192_schedule", lambda m, n, draft: schedule(m, 32 if draft else n, draft))

    for m in range(8, 18):
        check_draft(m, torch.int64)
    check_draft(16, torch.int32)
    if rows == 96:
        return
    for m in (6, 36, 60, 64, 65, 66, 96, 192, 360):
        check_draft(m, torch.int64)

    # Physical int32 and int64 slots must write the same bytes and return identical query tensors.
    if cubes in (28, 32):
        for m in (1, 6, 8, 9, 12, 16):
            cache.view(torch.uint8).fill_(103)
            out64 = execute(m)
            expected_cache = cache.view(torch.uint8).cpu()
            cache.view(torch.uint8).fill_(103)
            out32 = mla_prolog.run(*inputs(m), slots[:m].int(), sx[:m], sq, su, sk, eps, eps, owner=owner)
            assert torch.equal(cache.view(torch.uint8).cpu(), expected_cache)
            for a, b in zip(out32, out64):
                assert torch.equal(a.view(torch.uint8).cpu(), b.view(torch.uint8).cpu())

        # Row 162, column 1124 straddles a BF16 rounding boundary with split K.
        # Crossing the 16-row schedule cutoff must preserve the MXFP8 query.
        edge = torch.randn(177, 6144, generator=torch.Generator().manual_seed(25))
        edge_x, edge_sx = quantize(edge[160:].bfloat16().npu())

        def edge_query(m):
            return mla_prolog.run(edge_x[:m], *inputs(m)[1:], slots[:m], edge_sx[:m], sq, su, sk, eps, eps, owner=owner)

        full = edge_query(17)
        for m in (9, 12, 16):
            for got, ref in zip(edge_query(m), full):
                assert torch.equal(got.view(torch.uint8).cpu(), ref[:m].view(torch.uint8).cpu()), m

    # Replay both 32-Cube Cq schedules with live RoPE inputs and physical slots.
    for m in (6, 12):
        slots[:m].copy_(torch.arange(m))
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            captured = execute(m)
        sin[:m].copy_(sin[m : 2 * m])
        eager = execute(m)
        raw = cache.view(torch.uint8).view(-1, 656)
        packed = raw[:m].cpu()
        dest = torch.arange(m)
        dest[:6] = torch.tensor([127, 128, -1, len(raw) - 1, 0, 256])
        slots[:m].copy_(dest)
        raw.fill_(103)
        graph.replay()
        target = torch.full(raw.shape, 103, dtype=torch.uint8)
        valid = dest >= 0
        target[dest[valid]] = packed[valid]
        assert torch.equal(raw.cpu(), target)
        for got, ref in zip(captured, eager):
            assert torch.equal(got.view(torch.uint8).cpu(), ref.view(torch.uint8).cpu())
