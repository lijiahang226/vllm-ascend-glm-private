# SPDX-License-Identifier: Apache-2.0

import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from vllm_ascend.attention import glm54_qsmla_csa as csa
from vllm_ascend.attention.attention_v1 import AscendAttentionState
from vllm_ascend.attention.glm54_sparse_decode import is_unpadded_pcp_decode
from vllm_ascend.attention.indexer import AscendSFAIndexerMetadataBuilder
from vllm_ascend.attention.sfa_v1 import AscendSFAMetadataBuilder


@pytest.mark.parametrize(
    ("loaded_version", "supported"),
    [("2.2.1", False), ("2.3.0rc1", False), ("2.3.0", True), ("2.3.1.dev20261201", True), ("2.10.0", True)],
)
def test_catlass_csa_minimum_dsl_version(monkeypatch, loaded_version, supported):
    catlass = ModuleType("catlass")
    catlass.__version__ = loaded_version
    catlass.tla = ModuleType("catlass.tla")
    monkeypatch.setitem(sys.modules, "catlass", catlass)
    monkeypatch.setitem(sys.modules, "catlass.tla", catlass.tla)
    check_version = csa._has_catlass_csa.__wrapped__
    warning = Mock()
    monkeypatch.setattr(csa.logger, "warning_once", warning)
    assert check_version() is supported
    assert warning.call_count == int(not supported)


@pytest.mark.parametrize(
    ("params", "compile_api", "supported"), [(None, int, False), (int, None, False), (int, int, True)]
)
def test_catlass_csa_profiling_wheel(monkeypatch, params, compile_api, supported):
    catlass = ModuleType("catlass")
    catlass.__version__ = "0.0.0"
    catlass.tla = ModuleType("catlass.tla")
    catlass.tla.experimental = SimpleNamespace(params=params)
    catlass.tla.compile = compile_api
    monkeypatch.setitem(sys.modules, "catlass", catlass)
    monkeypatch.setitem(sys.modules, "catlass.tla", catlass.tla)
    assert csa._has_catlass_csa.__wrapped__() is supported


@pytest.mark.parametrize(
    ("overrides", "width", "speculative", "expected"),
    [
        ({}, 8192, False, csa.CatlassCsaBatch((0, 1, 4), (1048576, 11))),
        ({"seq_lens_cpu_is_exact": False}, 8192, True, None),
        ({"seq_lens_cpu_is_exact": True}, 8192, True, csa.CatlassCsaBatch((0, 1, 4), (1048576, 11))),
        ({"num_input_tokens": 8}, 8192, False, None),
        ({"causal": False}, 8192, False, None),
        ({}, 8193, False, None),
        ({}, 8191, False, None),
        ({"query_start_loc_cpu": torch.tensor([0, 0, 4])}, 8192, False, None),
    ],
)
def test_catlass_csa_batch(overrides, width, speculative, expected):
    fields = {
        "causal": True,
        "num_reqs": 2,
        "num_actual_tokens": 4,
        "num_input_tokens": 4,
        "seq_lens_cpu": torch.tensor([1048576, 11], dtype=torch.int32),
        "seq_lens_cpu_is_exact": False,
        "query_start_loc_cpu": torch.tensor([0, 1, 4], dtype=torch.int32),
    }
    metadata = SimpleNamespace(**(fields | overrides))
    assert csa.get_catlass_csa_batch(metadata, width, speculative=speculative) == expected


@pytest.mark.parametrize("offsets", [(0, 4, 8), (0, 6, 12), (0, 1, 4)])
@pytest.mark.parametrize("global_prefill", [None, False, True])
def test_catlass_csa_capture_selects_uniform_queries_without_exact_cpu_lengths(offsets, global_prefill):
    common = SimpleNamespace(
        causal=True,
        attn_state=AscendAttentionState.SpecDecoding,
        is_prefilling=None,
        num_reqs=2,
        num_actual_tokens=offsets[-1],
        num_input_tokens=offsets[-1],
        seq_lens_cpu=None,
        seq_lens_cpu_upper_bound=torch.tensor([129, 235]),
        query_start_loc_cpu=torch.tensor(offsets),
    )
    if global_prefill is not None:
        common.pcp_context = SimpleNamespace(
            global_batch=SimpleNamespace(is_prefilling_np=np.array([False, global_prefill]))
        )
    meta = SimpleNamespace(block_table=torch.empty(2, 8192), catlass_csa_batch=None)
    builder = SimpleNamespace(
        _use_catlass_csa=True,
        _use_catlass_dcp=False,
        use_pcp=global_prefill is not None,
        build=Mock(return_value=meta),
    )
    result = AscendSFAMetadataBuilder.build_for_cudagraph_capture(builder, common)
    uniform = offsets[1] * 2 == offsets[-1]
    expected = csa.CatlassCsaBatch(offsets, None) if uniform and not global_prefill else None
    assert result.catlass_csa_batch == expected
    assert is_unpadded_pcp_decode(common) is (not global_prefill)
    common.seq_lens_cpu = torch.tensor([129, 235])
    common.seq_lens_cpu_is_exact = True
    result = csa.get_catlass_csa_batch(common, 2, speculative=True, pcp=True)
    assert result == (None if global_prefill else csa.CatlassCsaBatch(offsets, (129, 235)))


def test_catlass_csa_pcp_prefill_does_not_assume_suffix_queries():
    common = SimpleNamespace(
        causal=True,
        attn_state=AscendAttentionState.PrefillNoCache,
        is_prefilling=np.array([True]),
        num_reqs=1,
        num_actual_tokens=2,
        num_input_tokens=2,
        seq_lens_cpu=torch.tensor([8]),
        query_start_loc_cpu=torch.tensor([0, 2]),
    )
    assert csa.get_catlass_csa_batch(common, 1, speculative=False, pcp=True) is None
    assert csa.get_catlass_csa_batch(common, 1, speculative=False) == csa.CatlassCsaBatch((0, 2), (8,))


@pytest.mark.parametrize("is_dummy", [False, True])
def test_catlass_csa_pcp_prefill_keeps_separate_causal_ends_and_excludes_padding(is_dummy):
    common = SimpleNamespace(
        causal=True,
        attn_state=AscendAttentionState.ChunkedPrefill,
        pcp_context=SimpleNamespace(global_batch=SimpleNamespace(is_dummy=is_dummy, is_prefilling_np=np.array([True]))),
        num_reqs=2,
        num_actual_tokens=792,
        num_input_tokens=800,
        seq_lens=torch.tensor([400, 6392]),
        seq_lens_cpu=torch.tensor([400, 6392]),
        seq_lens_cpu_upper_bound=torch.tensor([400, 6392]),
        seq_lens_cpu_is_exact=False,
        query_start_loc_cpu=torch.tensor([0, 400, 792]),
    )
    plan = csa.get_catlass_csa_batch(common, 50, speculative=True, pcp=True, allow_pcp_prefill=True)
    assert plan == csa.CatlassCsaBatch((0, 400, 792), (400, 6392))
    assert plan.device_kv_lengths is None
    assert csa.get_catlass_csa_batch(common, 49, speculative=True, pcp=True, allow_pcp_prefill=True) is None
    assert csa.get_catlass_csa_batch(common, 50, speculative=True, pcp=True) is None


@pytest.mark.parametrize("offsets", [(0, 400, 792), (0, 399, 792), (0, 400, 800)])
@pytest.mark.parametrize("exact", [False, True])
@pytest.mark.parametrize(("is_dummy", "enforce_eager"), [(False, True), (False, False), (True, False)])
def test_catlass_qli_pcp_prefill_routes_only_live_rows(monkeypatch, offsets, exact, is_dummy, enforce_eager):
    starts = torch.tensor(offsets, dtype=torch.int32)
    lengths = torch.tensor([480, 6392], dtype=torch.int32)
    table = torch.zeros((2, 51), dtype=torch.int32)
    common = SimpleNamespace(
        causal=True,
        pcp_context=SimpleNamespace(
            global_batch=SimpleNamespace(
                is_dummy=is_dummy,
                is_prefilling_np=np.array([True]),
                num_reqs=1,
                seq_lens_cpu_upper_bound=torch.tensor([6500]),
            ),
        ),
        pcp_cache_group_idx=0,
        num_reqs=2,
        num_actual_tokens=792,
        num_input_tokens=800,
        query_start_loc_cpu=torch.tensor(offsets),
        seq_lens_cpu=torch.tensor([480, 6392]),
        seq_lens_cpu_is_exact=exact,
    )
    metadata = SimpleNamespace(
        uses_pcp_sharded_layout=True,
        num_actual_tokens=792,
        num_decode_tokens=0,
        use_catlass_qli=False,
        catlass_qli_pcp_prefill=False,
        catlass_qli_pa128_graph=False,
        catlass_qli_prefill_layout=None,
        query_start_loc=starts,
        actual_seq_lengths_key=lengths,
        block_table=table,
        block_size=128,
    )
    builder = SimpleNamespace(
        _use_catlass_dcp=False,
        _use_catlass_qli_pcp_prefill=True,
        vllm_config=SimpleNamespace(
            model_config=SimpleNamespace(enforce_eager=enforce_eager, hf_text_config=SimpleNamespace(index_topk=2048))
        ),
        _metadata_buffer_key=Mock(return_value=0),
        _build=Mock(return_value=metadata),
        speculative_config=None,
    )
    result = AscendSFAIndexerMetadataBuilder.build(builder, 0, common)
    assert result.use_catlass_qli == result.catlass_qli_pcp_prefill == (offsets[-1] == 792)
    assert result.catlass_qli_fp32_qk
    has_live_rows = offsets[-1] == 792
    bound = 6392 if exact else 6500
    assert result.catlass_qli_prefill_layout == ((offsets, bound) if enforce_eager and has_live_rows else None)
    assert not result.catlass_qli_pa128_graph


def _mock_flashinfer_qsmla(monkeypatch, run):
    flashinfer = ModuleType("flashinfer")
    flashinfer.glm_v5 = SimpleNamespace(mixed_quant_sparse_flash_mla=run)
    monkeypatch.setitem(sys.modules, "flashinfer", flashinfer)


@pytest.mark.parametrize("prefill", [False, True])
def test_catlass_csa_uses_separate_banks_and_logical_indices(monkeypatch, prefill):
    q = torch.ones((2, 64, 512), dtype=torch.bfloat16)
    rope = torch.full((2, 64, 64), 2, dtype=torch.bfloat16)
    main_cache = (torch.empty((3, 128, 1, 656), dtype=torch.float8_e4m3fn),)
    window_cache = (torch.empty_like(main_cache[0]),)
    main_table = torch.tensor([[2, 0]], dtype=torch.int32)
    window_table = torch.tensor([[0, 1]], dtype=torch.int32)
    indices = torch.arange(4096, dtype=torch.int32).view(2, 1, 2048)
    main = SimpleNamespace(
        block_size=128,
        num_prefills=int(prefill),
        pcp_has_global_prefill=False,
        block_table=main_table,
        seq_lens=torch.tensor([138], dtype=torch.int32),
        catlass_csa_batch=csa.CatlassCsaBatch((0, 2), (138,)),
    )
    window = SimpleNamespace(
        block_size=128,
        block_table=window_table,
        seq_lens=main.seq_lens,
        catlass_csa_batch=main.catlass_csa_batch,
    )
    run = Mock(return_value=(q, None))
    monkeypatch.setattr(csa, "_is_eager_npu", lambda _: True)
    monkeypatch.setattr(csa, "_has_catlass_csa", lambda: True)
    _mock_flashinfer_qsmla(monkeypatch, run)
    assert csa.try_catlass_csa(q, rope, main_cache, window_cache, indices, main, window, 128, 0.0625, 128) is q
    combined, ori, cmp, ori_table, cmp_table, topk, ori_lengths, cmp_lengths = run.call_args.args
    torch.testing.assert_close(combined, torch.cat((q, rope), dim=-1))
    assert ori is window_cache[0] and ori_table is window_table
    assert cmp is main_cache[0] and cmp_table is main_table
    torch.testing.assert_close(ori_lengths, torch.tensor([138], dtype=torch.int32))
    assert cmp_lengths is ori_lengths
    torch.testing.assert_close(topk, indices.view(2, 2048))
    assert run.call_args.kwargs == {"cu_seqlens_q": None, "softmax_scale": 0.0625, "backend": "catlass_dsl"}

    window.catlass_csa_batch = csa.CatlassCsaBatch((0, 2), (129,))
    assert csa.try_catlass_csa(q, rope, main_cache, window_cache, indices, main, window, 128, 0.0625, 128) is None

    window.catlass_csa_batch = main.catlass_csa_batch
    monkeypatch.setattr(csa, "_is_eager_npu", lambda _: False)
    assert csa.try_catlass_csa(q, rope, main_cache, window_cache, indices, main, window, 128, 0.0625, 128) is None
    run.assert_called_once()


@pytest.mark.parametrize(("batch_size", "span"), [(1, 16384), (1, 65536), (51, 6), (1, 65537)])
def test_catlass_csa_long_query_dispatch(monkeypatch, batch_size, span):
    rows = batch_size * span
    q = torch.empty((rows, 64, 576), device="meta", dtype=torch.bfloat16)
    cache = (torch.empty((1, 128, 1, 656), device="meta", dtype=torch.float8_e4m3fn),)
    lengths = torch.empty(batch_size, device="meta", dtype=torch.int32)
    meta = SimpleNamespace(
        block_size=128,
        block_table=torch.empty((batch_size, 8192), device="meta", dtype=torch.int32),
        seq_lens=lengths,
        catlass_csa_batch=csa.CatlassCsaBatch(tuple(range(0, rows + 1, span)), (span,) * batch_size, lengths),
    )
    indices = torch.empty((rows, 2048), device="meta", dtype=torch.int32)
    monkeypatch.setattr(csa, "_is_eager_npu", lambda _: True)
    monkeypatch.setattr(csa, "_has_catlass_csa", lambda: True)
    run = Mock(return_value=(q[..., :512], None))
    _mock_flashinfer_qsmla(monkeypatch, run)
    out = csa.try_catlass_csa(q[..., :512], q[..., 512:], cache, cache, indices, meta, meta, 128, 0.0625, 128)
    if span > 65536:
        assert out is None
        run.assert_not_called()
    else:
        run.assert_called_once()
        assert out.shape == (rows, 64, 512)
        assert run.call_args.kwargs["cu_seqlens_q"] is None


def test_catlass_csa_pcp_prefill_reuses_validated_lengths_only_within_a_batch(monkeypatch):
    # Emulate the NPU copy on CPU. The runner buffer deliberately differs
    # from the two validated causal ends and includes a padding entry.
    common = SimpleNamespace(
        causal=True,
        attn_state=AscendAttentionState.ChunkedPrefill,
        pcp_context=SimpleNamespace(global_batch=SimpleNamespace(is_prefilling_np=np.array([True]))),
        num_reqs=2,
        num_actual_tokens=3,
        num_input_tokens=4,
        seq_lens=torch.tensor([19, 234, 0], dtype=torch.int32),
        seq_lens_cpu=torch.tensor([18, 233, 0], dtype=torch.int32),
        seq_lens_cpu_upper_bound=torch.tensor([19, 234, 0]),
        query_start_loc_cpu=torch.tensor([0, 2, 3]),
    )
    upload = Mock(side_effect=lambda values, device, dtype: torch.tensor(values, device=device, dtype=dtype))
    monkeypatch.setattr(csa, "async_tensor_h2d", upload)
    monkeypatch.setattr(csa, "_is_npu", lambda _: True)
    monkeypatch.setattr(csa, "_is_eager_npu", lambda _: True)
    monkeypatch.setattr(csa, "_has_catlass_csa", lambda: True)

    def build(width):
        return csa.get_catlass_csa_batch(common, width, speculative=True, pcp=True, allow_pcp_prefill=True)

    assert build(1) is None
    upload.assert_not_called()
    plan = build(2)
    upload.assert_called_once_with([18, 233], common.seq_lens.device, torch.int32)
    q = torch.zeros((3, 64, 512), dtype=torch.bfloat16)
    rope = torch.zeros((3, 64, 64), dtype=torch.bfloat16)
    cache = (torch.empty((2, 128, 1, 656), dtype=torch.float8_e4m3fn),)
    indices = torch.zeros((3, 2048), dtype=torch.int32)
    table = torch.tensor([[0, 1], [0, 1]], dtype=torch.int32)
    main = SimpleNamespace(block_size=128, block_table=table, seq_lens=common.seq_lens, catlass_csa_batch=plan)
    main.num_prefills = 0
    main.pcp_has_global_prefill = True
    window = SimpleNamespace(**vars(main))
    window.catlass_csa_batch = csa.CatlassCsaBatch((0, 2, 3), (18, 233), plan.device_kv_lengths.clone())
    run = Mock(return_value=(q, None))
    _mock_flashinfer_qsmla(monkeypatch, run)
    for _ in range(2):
        assert csa.try_catlass_csa(q, rope, cache, cache, indices, main, window, 128, 0.0625, 128) is q
        ori_lengths, cmp_lengths = run.call_args.args[6:]
        assert ori_lengths is cmp_lengths is plan.device_kv_lengths
        kwargs = run.call_args.kwargs
        torch.testing.assert_close(kwargs["cu_seqlens_q"], torch.tensor([0, 2, 3], dtype=torch.int32))
        assert kwargs["softmax_scale"] == 0.0625
        assert kwargs["backend"] == "catlass_dsl"
    upload.assert_called_once()

    common.seq_lens_cpu[1] = 234
    next_plan = build(2)
    assert next_plan != plan
    assert upload.call_count == 2
    torch.testing.assert_close(plan.device_kv_lengths, torch.tensor([18, 233], dtype=torch.int32))
    torch.testing.assert_close(next_plan.device_kv_lengths, torch.tensor([18, 234], dtype=torch.int32))


def test_catlass_csa_decode_passes_live_lengths_from_each_bank(monkeypatch):
    q = torch.ones((2, 8, 512), dtype=torch.bfloat16)
    rope = torch.ones((2, 8, 64), dtype=torch.bfloat16)
    main_cache = (torch.empty((2, 128, 1, 656), dtype=torch.float8_e4m3fn),)
    window_cache = (torch.empty_like(main_cache[0]),)
    batch = csa.CatlassCsaBatch((0, 1, 2), None)
    main = SimpleNamespace(
        block_size=128,
        block_table=torch.tensor([[0, 1], [1, 0]], dtype=torch.int32),
        seq_lens=torch.tensor([128, 129], dtype=torch.int32),
        catlass_csa_batch=batch,
    )
    window = SimpleNamespace(
        block_size=128,
        block_table=torch.tensor([[0], [1]], dtype=torch.int32),
        seq_lens=torch.tensor([2, 0], dtype=torch.int32),
        catlass_csa_batch=batch,
    )
    indices = torch.zeros((2, 1, 2048), dtype=torch.int32)
    output = torch.randn((2, 64, 512), dtype=torch.bfloat16)
    run = Mock(return_value=(output, None))
    monkeypatch.setattr(csa, "_is_npu", lambda _: True)
    monkeypatch.setattr(csa, "_has_catlass_csa", lambda: True)
    _mock_flashinfer_qsmla(monkeypatch, run)

    result = csa.try_catlass_csa(q, rope, main_cache, window_cache, indices, main, window, 128, 0.0625, 128)
    torch.testing.assert_close(result, output[:, :8])
    packed, ori, cmp, ori_table, cmp_table, topk, ori_lengths, cmp_lengths = run.call_args.args
    assert packed.shape == (2, 64, 576)
    assert (ori is window_cache[0]) and (cmp is main_cache[0])
    assert (ori_table is window.block_table) and (cmp_table is main.block_table)
    assert (ori_lengths is window.seq_lens) and (cmp_lengths is main.seq_lens)
    torch.testing.assert_close(topk, indices.view(2, 2048))
    assert run.call_args.kwargs == {"cu_seqlens_q": None, "softmax_scale": 0.0625, "backend": "catlass_dsl"}

    window.seq_lens = window.seq_lens[:1]
    assert csa.try_catlass_csa(q, rope, main_cache, window_cache, indices, main, window, 128, 0.0625, 128) is None
    run.assert_called_once()


@pytest.mark.parametrize("lse", [False, True])
def test_catlass_csa_model_attention_fake_dispatch(lse):
    from torch.fx.experimental.proxy_tensor import make_fx

    from vllm_ascend.ops.cutlass.qsmla_csa_model_graph import attention

    q = torch.empty((4, 64, 576), dtype=torch.bfloat16)
    ori = torch.empty((1, 128, 1, 656), dtype=torch.uint8)
    cmp = torch.empty((2, 128, 1, 656), dtype=torch.float8_e4m3fn)
    ori_table = torch.empty((2, 1), dtype=torch.int32)
    cmp_table = torch.empty((2, 3), dtype=torch.int32)
    idx = torch.empty((4, 1, 2048), dtype=torch.int32)
    ori_lengths = torch.empty(2, dtype=torch.int32)
    cmp_lengths = torch.empty_like(ori_lengths)
    graph = make_fx(lambda *args: attention(*args, lse), tracing_mode="fake")(
        q, ori, cmp, ori_table, cmp_table, idx, ori_lengths, cmp_lengths
    )
    node = next(node for node in graph.graph.nodes if node.target == torch.ops.qsmla_csa_model.attention.default)
    output, logsum = node.meta["val"]
    assert output.shape == (4, 64, 512) and output.dtype == torch.bfloat16
    assert logsum.shape == ((1, 4, 64) if lse else (0,)) and logsum.dtype == torch.float32
