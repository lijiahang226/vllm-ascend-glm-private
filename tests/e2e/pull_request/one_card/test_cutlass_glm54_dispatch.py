# SPDX-License-Identifier: Apache-2.0
"""Trace real CATLASS launches through the GLM layer dispatchers on Ascend 950."""

from types import SimpleNamespace

import pytest
import torch


@pytest.fixture
def npu():
    torch_npu = pytest.importorskip("torch_npu")
    if not torch.npu.is_available() or "950" not in torch.npu.get_device_name(0):
        pytest.skip("Requires Ascend 950")
    pytest.importorskip("catlass.tla")
    return torch_npu


def test_glm54_layer_dispatch(npu, monkeypatch):
    from flashinfer.catlass_dsl import _launcher
    from vllm.config import CUDAGraphMode
    from vllm.forward_context import override_forward_context

    from vllm_ascend.attention.glm54_mla_prolog import try_glm54_mla_prolog
    from vllm_ascend.attention.glm54_qsmla_csa import CatlassCsaBatch, try_catlass_csa
    from vllm_ascend.attention.glm54_sparse_decode import pack_catlass_query
    from vllm_ascend.attention.indexer import AscendSFAIndexerBackend
    from vllm_ascend.attention.sfa_v1 import AscendSFAImpl

    launches = []
    launch = _launcher.PreparedLaunch.__call__

    def trace(self, *args, **kwargs):
        launches.append(str(self._name))
        return launch(self, *args, **kwargs)

    monkeypatch.setattr(_launcher.PreparedLaunch, "__call__", trace)
    rng = torch.Generator().manual_seed(788)
    rows = 6
    fp8 = torch.float8_e4m3fn

    def random(*shape, scale=1.0):
        return (torch.randn(*shape, generator=rng) * scale).bfloat16().npu()

    def quantize(x):
        q, scales = npu.npu_dynamic_mx_quant(x, dst_type=fp8)
        return q, scales.reshape(len(x), -1).view(torch.float8_e8m0fnu)

    def weight(k, n):
        q, scales = quantize(random(n, k, scale=k**-0.5))
        return npu.npu_format_cast(q.T.contiguous(), 29), scales

    x, sx = quantize(random(rows, 6144))
    dq, sq = weight(6144, 2048)
    uq, su = weight(2048, 64 * 256)
    dkv, sk = weight(6144, 576)
    common = dict(
        weight_dq=dq,
        weight_uq_qr=uq,
        weight_dkv_kr=dkv,
        weight_uk=random(64, 192, 512, scale=192**-0.5),
        rmsnorm_gamma_cq=random(2048),
        rmsnorm_gamma_ckv=random(512),
        rmsnorm_epsilon_cq=1e-5,
        rmsnorm_epsilon_ckv=1e-5,
    )
    scales = dict(dequant_scale_x=sx, dequant_scale_w_dq=sq, dequant_scale_w_uq_qr=su, dequant_scale_w_dkv_kr=sk)
    config = SimpleNamespace(model_config=SimpleNamespace(hf_text_config=SimpleNamespace(model_type="glm_loop_text")))
    slots = torch.arange(rows, device="npu")
    angles = random(rows, 64)
    cache = torch.zeros((1, 128, 1, 656), dtype=torch.uint8, device="npu").view(fp8)
    starts = torch.tensor([0, rows], dtype=torch.int32).npu()
    lengths = starts[1:].clone()
    table = starts[:1].view(1, 1).clone()
    meta = SimpleNamespace(
        cos=angles.cos(),
        sin=angles.sin(),
        query_start_loc=starts,
        seq_lens=lengths,
        block_table=table,
        block_size=128,
        num_actual_tokens=rows,
        actual_seq_lengths_query=starts[1:],
        actual_seq_lengths_key=lengths,
        cache_scatter_indices=None,
        kv_gather_block_ids=None,
        catlass_qli_requested=True,
        use_catlass_qli=True,
        catlass_qli_pa128_graph=False,
        catlass_qli_host_lengths=None,
        catlass_qli_prefill_layout=None,
        catlass_qli_pa128_eager_pages=None,
        catlass_qsfa_requested=True,
        catlass_qsfa_query_offsets=(0, rows),
        catlass_csa_batch=CatlassCsaBatch((0, rows), None),
        num_prefills=0,
        pcp_has_global_prefill=False,
    )
    owner = SimpleNamespace()
    with override_forward_context(SimpleNamespace(cudagraph_runtime_mode=CUDAGraphMode.NONE)):
        result = try_glm54_mla_prolog(config, x, meta.sin, meta.cos, slots, cache, common, scales, owner=owner)
        assert result is not None
        nope, rope, norm, norm_scales = result
        packed = pack_catlass_query(nope, rope)
        assert packed.is_contiguous() and packed.shape == (rows, 64, 576)
        assert packed.data_ptr() == nope.data_ptr()
        assert rope.data_ptr() == packed[..., 512:].data_ptr()
        # Supply deterministic projected indexer features. Exercise the actual
        # forward selection, then feed its live logical TopK to both passes.
        qi = random(rows * 32, 128)
        qi, qs = quantize(qi)
        qi = qi.view(rows, 32, 128)
        ki, ks = quantize(random(128, 128))
        keys = ki.view(1, 128, 1, 128)
        key_scales = ks.view(1, 128, 1, 2, 2)
        indexer = SimpleNamespace(
            enable_sparse_li_mxfp8=True,
            topk_tokens=2048,
            _sort_native_topk=False,
            _sharded_dcp=None,
            k_cache=SimpleNamespace(kv_cache=(keys, key_scales)),
            wk_weights_proj=True,
            wq_b=True,
            _select_execution_paths=lambda *args: (None, False, False),
            forward_k=lambda *args: (ki[:rows], ks[:rows], torch.ones((rows, 32), device="npu")),
            _gather_cache_inputs=lambda k, s, md: (k, s, slots),
            write_cache=lambda *args: None,
            _forward_q=lambda *args: (qi, qs.view(rows, 32, 2, 2), qi.shape),
        )
        topk = AscendSFAIndexerBackend.forward(indexer, x, (norm, norm_scales), x, meta)
        assert torch.equal((topk.cpu() >= 0).sum((1, 2)), torch.arange(1, rows + 1))
        impl = SimpleNamespace(enable_sparse_sfa_turboquant=False, qk_rope_head_dim=64, scale=0.0625)
        first = AscendSFAImpl._execute_sparse_flash_attention_process(
            impl, nope, rope, (cache,), topk, meta, starts[1:], lengths
        )
        second = try_catlass_csa(nope, rope, (cache,), (cache,), topk, meta, meta, 128, impl.scale, 128)
        assert second is not None
        assert first.shape == second.shape == (rows, 64, 512)
        assert torch.isfinite(first.cpu()).all() and first.cpu().abs().max() > 0
        # Each bank contains the same complete causal prefix. Duplicating every
        # key/value in the softmax leaves the mathematical result unchanged.
        torch.testing.assert_close(first.cpu().float(), second.cpu().float(), atol=0.03, rtol=0.02)
    assert any("qli_v4_" in name for name in launches), launches
    for expected in ("online_attention_kernel", "csa_attention_kernel"):
        assert sum(expected in name for name in launches) == 1, launches
    assert not any("qsfa_translate_paged_topk" in name or "resolve_model" in name for name in launches), launches


def test_hisparse_paged_attention_replay(npu):
    from vllm_ascend.attention.glm54_sparse_decode import try_qsfa
    from vllm_ascend.models.glm54.qsmla_csa import try_decode

    # A zero query makes every visible value equally likely. Use a different
    # value on each physical page so stale tables and lost holes are observable.
    def pool(values):
        raw = torch.zeros((2, 128, 656), dtype=torch.uint8)
        nope = torch.tensor(values).float()[:, None, None].expand(2, 128, 512)
        raw[..., :512] = nope.to(torch.float8_e4m3fn).view(torch.uint8)
        raw[..., 640:] = torch.ones(2, 128, 4).view(torch.uint8)
        return raw.npu().view(torch.float8_e4m3fn)

    window, history = pool([1, 3]), pool([2, 6])
    q = torch.zeros((1, 64, 576), dtype=torch.bfloat16, device="npu")
    slots = torch.full((1, 2048), -1, dtype=torch.int32, device="npu")
    table = torch.tensor([[0, 1]], dtype=torch.int32).npu()
    meta = SimpleNamespace(
        query_start_loc=torch.tensor([0, 1], dtype=torch.int32).npu(),
        req_id_per_token=torch.zeros(1, dtype=torch.int32, device="npu"),
        seq_lens=torch.ones(1, dtype=torch.int32, device="npu"),
        uses_pcp_sharded_layout=False,
        catlass_qsfa_requested=True,
        catlass_qsfa_query_offsets=(0, 1),
    )
    impl = SimpleNamespace(
        scale=0.0625,
        sfa_qsfa_tile_size=128,
        hisparse_cache=SimpleNamespace(runtime=SimpleNamespace(cache_ops=SimpleNamespace(attention_capacity=256))),
    )

    def forward():
        first = try_qsfa(
            q[..., :512], q[..., 512:], history.unsqueeze(2), slots.unsqueeze(1), None, meta.seq_lens, impl.scale, meta
        )
        impl._loop_decode_kv = (history, slots)
        second = try_decode(impl, q[..., :512], q[..., 512:], meta, window, table, 128, {})
        assert first is not None and second is not None and impl._loop_decode_kv is None
        return first, second

    forward()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        outputs = forward()
    for length, pages, topk, expected in (
        (1, [0, 1], [0, -1, 128, 128], (14 / 3, 15 / 4)),
        (129, [1, 0], [128, -1, 0, 0], (10 / 3, (127 * 3 + 1 + 10) / 131)),
        (0, [0, 1], [-1] * 4, (0, 0)),
    ):
        meta.seq_lens.fill_(length)
        table.copy_(torch.tensor([pages], dtype=torch.int32))
        slots[:, :4].copy_(torch.tensor([topk], dtype=torch.int32))
        graph.replay()
        torch.npu.synchronize()
        for actual, value in zip(outputs, expected, strict=True):
            torch.testing.assert_close(actual.cpu().float(), torch.full(actual.shape, float(value)), atol=0.02, rtol=0)


def test_pr149_published_runners(npu):
    from vllm_ascend.ops.cutlass.mixed_quant_sparse_flash_mla.runner import Runner as QSMLA
    from vllm_ascend.ops.cutlass.qsfa.runner import Runner as QSFA

    rows = 6
    q = torch.zeros((rows, 64, 576), dtype=torch.bfloat16, device="npu")
    table = torch.zeros((1, 1), dtype=torch.int32, device="npu")
    lengths = torch.tensor([rows], dtype=torch.int32).npu()
    indices = torch.full((rows, 1, 2048), -1, dtype=torch.int32)
    for i in range(rows):
        indices[i, 0, : i + 1] = torch.arange(i + 1)
    indices = indices.npu()
    out = torch.empty_like(q[:, :, :512].contiguous())
    lse = torch.empty((1, rows, 64), dtype=torch.float32, device="npu")
    payload = torch.zeros((128, 640), dtype=torch.uint8)
    payload[:, :512].view(torch.float8_e4m3fn).fill_(1)
    inline = torch.cat((payload, torch.ones((128, 4)).view(torch.uint8)), dim=1).view(1, 128, 1, 656).npu()
    QSFA(SimpleNamespace(kernel_id="qsfa"))(
        q,
        inline,
        indices,
        table,
        lengths,
        None,
        None,
        None,
        out,
        lse,
        softmax_scale=1 / 24,
        sparse_mode=3,
        return_softmax_lse=True,
    )
    count = torch.arange(1, rows + 1).float()
    torch.testing.assert_close(out.cpu().float(), torch.ones(out.shape), atol=0.01, rtol=0.01)
    torch.testing.assert_close(lse.cpu(), count.log()[None, :, None].expand_as(lse), atol=0.01, rtol=0.01)

    out.zero_()
    starts = torch.tensor([0, rows], dtype=torch.int32, device="npu")
    QSMLA(SimpleNamespace(kernel_id="qsmla"))(
        q,
        inline,
        inline,
        table,
        table,
        indices,
        lengths,
        lengths,
        starts,
        out,
        lse,
        return_softmax_lse=True,
        softmax_scale=1 / 24,
    )
    torch.testing.assert_close(out.cpu().float(), torch.ones(out.shape), atol=0.01, rtol=0.01)
    torch.testing.assert_close(lse.cpu(), (2 * count).log()[None, :, None].expand_as(lse), atol=0.01, rtol=0.01)
