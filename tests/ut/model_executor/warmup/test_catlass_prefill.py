# SPDX-License-Identifier: Apache-2.0
import sys
from contextlib import nullcontext
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest

from vllm_ascend.model_executor.warmup import catlass_prefill as warmup


def _module(monkeypatch, name, **attrs):
    module = ModuleType(name)
    module.__dict__.update(attrs)
    monkeypatch.setitem(sys.modules, name, module)


def _fusion(**overrides):
    return SimpleNamespace(**dict.fromkeys(warmup._FUSION_PATHS, False) | overrides)


def test_unselected_paths_do_not_require_model_or_attention_configuration():
    worker = SimpleNamespace(model_runner=SimpleNamespace(ascend_config=SimpleNamespace()))
    warmup.warmup_catlass_prefill(worker)


@pytest.mark.parametrize("max_rows", [1, 17, 32, 63, 257, 1023, 16384])
def test_qsfa_preparation_uses_bounded_dispatch_representatives(max_rows):
    rows = warmup._qsfa_prefill_rows(32, max_rows)
    assert tuple(sorted(set(rows))) == rows
    assert all(0 < row <= min(max_rows, 1025) for row in rows)
    assert 1 in rows
    assert {row for row in (32, 33, 42, 43, 48, 49, 64, 65, 256, 1023, 1024) if row <= max_rows} <= set(rows)


@pytest.fixture
def fake_torch(monkeypatch):
    torch = SimpleNamespace(
        empty=Mock(return_value=object()),
        npu=SimpleNamespace(synchronize=Mock()),
        float8_e4m3fn="fp8",
        float8_e8m0fnu="mxfp8_scale",
        float32="float32",
        int32="int32",
        int64="int64",
        bfloat16="bfloat16",
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    return torch


@pytest.mark.parametrize(
    "width, max_model_len, expected",
    [
        (1024, 8192, [8192]),
        (128, 1048576, [16384]),
        (129, 16385, [16384, 16385]),
        (1024, 131072, [16384, 16385]),
        (8192, 1048576, [16384, 16385]),
    ],
)
def test_qli_prepares_dynamic_runtime_entry_without_launch(monkeypatch, fake_torch, width, max_model_len, expected):
    planner = Mock(return_value=Mock())
    prefix = "vllm_ascend.ops.cutlass.quant_lightning_indexer_v2"
    _module(
        monkeypatch,
        prefix + ".kernels.pa128",
        CONTEXT_BUCKETS=(16384, 131072, 262144, 1048576),
        FP32_PREFILL_TILE_ROWS=4,
        MIN_PREFILL_QUERY_LEN=256,
        SPLIT_M_MIN_KEYS=8192,
    )
    _module(monkeypatch, prefix + ".quant_lightning_indexer_v2_single", prepare_qli_v2_pcp_prefill=planner)
    key = SimpleNamespace(shape=(16, 128, 1, 128), device="npu:0")
    assert warmup._warmup_qli((key, object()), width, max_model_len) is True
    expected_layouts = [((0, rows), bound) for bound in expected for rows in ((4, 512) if bound >= 8192 else (4,))]
    assert [call.args[-1] for call in planner.call_args_list] == expected_layouts
    planner.return_value.assert_not_called()


@pytest.mark.parametrize(
    "role, pcp, eager, supported",
    [
        ("kv_consumer", 8, True, True),
        ("kv_producer", 1, True, True),
        ("kv_producer", 8, False, True),
        ("kv_producer", 8, True, False),
    ],
)
def test_unsupported_deployments_skip_without_importing_catlass(monkeypatch, role, pcp, eager, supported):
    _module(
        monkeypatch, "vllm_ascend.attention.glm54_sparse_decode", supports_glm54_sparse_decode=lambda *a, **k: supported
    )
    worker = SimpleNamespace(
        model_runner=SimpleNamespace(
            ascend_config=SimpleNamespace(ascend_fusion_config=_fusion(fusion_ops_catlass_qli=True))
        ),
        vllm_config=SimpleNamespace(
            parallel_config=SimpleNamespace(prefill_context_parallel_size=pcp),
            kv_transfer_config=SimpleNamespace(kv_role=role),
        ),
        model_config=SimpleNamespace(enforce_eager=eager),
    )
    warmup.warmup_catlass_prefill(worker)


@pytest.mark.parametrize("kernel_width", [None, 128])
def test_eager_paths_prepare_bound_cache_once_before_idle_dummy(monkeypatch, fake_torch, kernel_width):
    events = []
    _module(monkeypatch, "vllm_ascend.attention.glm54_sparse_decode", supports_glm54_sparse_decode=lambda *a, **k: True)
    impl = SimpleNamespace(uses_packed_sfa_main_cache=True, runtime_has_indexer=True, scale=0.5)
    _module(monkeypatch, "vllm_ascend.attention.sfa_v1", AscendSFAImpl=SimpleNamespace)
    _module(monkeypatch, "vllm.config", set_current_vllm_config=lambda config: nullcontext())
    cache = SimpleNamespace(shape=(128, 128, 1, 656), dtype="fp8", device="npu:0")
    indexer_cache = (SimpleNamespace(shape=(64, 128, 1, 128)), object())
    impl.indexer = SimpleNamespace(k_cache=SimpleNamespace(kv_cache=indexer_cache))
    fusion = _fusion(**dict.fromkeys(warmup._FUSION_PATHS, True))
    kernel_table = None if kernel_width is None else SimpleNamespace(shape=(32, kernel_width))
    runner = SimpleNamespace(
        ascend_config=SimpleNamespace(ascend_fusion_config=fusion),
        attn_groups=[[SimpleNamespace(kv_cache_group_id=0, kernel_block_table=kernel_table, layer_names=["a", "b"])]],
        block_tables=SimpleNamespace(input_block_tables=[SimpleNamespace(shape=(32, 1024))]),
        max_num_tokens=16384,
        decode_query_len=2,
        _dummy_run=Mock(side_effect=lambda *a, **k: events.append("idle")),
    )
    worker = SimpleNamespace(
        model_runner=runner,
        model_config=SimpleNamespace(enforce_eager=True, max_model_len=131072),
        vllm_config=SimpleNamespace(
            # vLLM disables registry warmup for eager serving by default.
            kernel_config=SimpleNamespace(enable_jit_warmup=False),
            parallel_config=SimpleNamespace(prefill_context_parallel_size=8),
            kv_transfer_config=SimpleNamespace(kv_role="kv_producer"),
            compilation_config=SimpleNamespace(
                static_forward_context={name: SimpleNamespace(impl=impl, kv_cache=[cache]) for name in ("a", "b")}
            ),
        ),
    )
    qli = Mock(side_effect=lambda *a: events.append("qli") or True)
    attention = Mock(side_effect=lambda *a: events.append("attention") or True)
    monkeypatch.setattr(warmup, "_warmup_qli", qli)
    monkeypatch.setattr(warmup, "_warmup_attention", attention)
    warmup.warmup_catlass_prefill(worker)
    assert events == ["qli", "attention", "idle"]
    width = kernel_width or 1024
    qli.assert_called_once_with(indexer_cache, width, 131072)
    attention.assert_called_once_with(cache, width, 0.5, 16384, fusion)
    runner._dummy_run.assert_called_once_with(2, uniform_decode=True, skip_gdn_state_update=True)
    fake_torch.npu.synchronize.assert_called_once_with()


@pytest.mark.parametrize("qsfa, csa", [(True, False), (False, True), (True, True)])
def test_attention_preparation_selects_enabled_paths_without_launch(monkeypatch, fake_torch, qsfa, csa):
    qsfa_prepare, csa_prepare = Mock(), Mock()
    _module(monkeypatch, "vllm_ascend.attention.glm54_qsmla_csa", _has_catlass_csa=lambda: True)
    _module(monkeypatch, "vllm_ascend.ops.cutlass.qsfa.updated.qsfa_group_wide", _run_quant_mode2=qsfa_prepare)
    _module(monkeypatch, "vllm_ascend.ops.cutlass.qsfa.updated.qsfa_phys64", _cube_cores=lambda device: 32)
    _module(monkeypatch, "vllm_ascend.ops.cutlass.qsmla_csa_updated.glm_attention", attention=csa_prepare)
    cache = SimpleNamespace(device="npu:0")
    warmup._warmup_attention(
        cache,
        128,
        0.5,
        16384,
        _fusion(
            fusion_ops_catlass_qsfa=qsfa,
            fusion_ops_catlass_qsmla_csa=csa,
        ),
    )
    warmed_rows = warmup._qsfa_prefill_rows(32, 16384) if qsfa else ()
    default_rows = [
        call.kwargs["query_offsets_cpu"][-1]
        for call in qsfa_prepare.call_args_list
        if not call.kwargs["cache_prefill_kv"]
    ]
    cached_rows = [
        call.kwargs["query_offsets_cpu"][-1] for call in qsfa_prepare.call_args_list if call.kwargs["cache_prefill_kv"]
    ]
    assert default_rows == list(warmed_rows)
    assert cached_rows == [rows for rows in warmed_rows if rows > 64]
    for call in qsfa_prepare.call_args_list:
        assert call.kwargs["compile_only"] is True
        assert call.args[11:13] == (False, False)  # no LSE or packed-causal path
    assert csa_prepare.call_count == int(csa)
    if csa:
        assert csa_prepare.call_args.kwargs == dict(scale=0.5, prefill=True, compile_only=True)


def test_compiler_failure_is_not_silently_swallowed(monkeypatch, fake_torch):
    prefix = "vllm_ascend.ops.cutlass.quant_lightning_indexer_v2"
    _module(
        monkeypatch,
        prefix + ".kernels.pa128",
        CONTEXT_BUCKETS=(16384, 131072, 262144, 1048576),
        FP32_PREFILL_TILE_ROWS=4,
        MIN_PREFILL_QUERY_LEN=256,
        SPLIT_M_MIN_KEYS=8192,
    )
    _module(
        monkeypatch,
        prefix + ".quant_lightning_indexer_v2_single",
        prepare_qli_v2_pcp_prefill=Mock(
            side_effect=RuntimeError("compile failed"),
        ),
    )
    key = SimpleNamespace(shape=(16, 128, 1, 128), device="npu:0")
    with pytest.raises(RuntimeError, match="compile failed"):
        warmup._warmup_qli((key, object()), 128, 16384)


def test_unsupported_qli_layout_keeps_lazy_fallback(monkeypatch, fake_torch):
    prefix = "vllm_ascend.ops.cutlass.quant_lightning_indexer_v2"
    _module(
        monkeypatch,
        prefix + ".kernels.pa128",
        CONTEXT_BUCKETS=(16384, 131072, 262144, 1048576),
        FP32_PREFILL_TILE_ROWS=4,
        MIN_PREFILL_QUERY_LEN=256,
        SPLIT_M_MIN_KEYS=8192,
    )
    planner = Mock(return_value=None)
    _module(monkeypatch, prefix + ".quant_lightning_indexer_v2_single", prepare_qli_v2_pcp_prefill=planner)
    key = SimpleNamespace(shape=(16, 128, 1, 128), device="npu:0")
    assert warmup._warmup_qli((key, object()), 128, 131072) is False
    planner.assert_called_once()


@pytest.mark.parametrize(
    "cores, limit, int64_rows",
    [(28, 16, [1]), (32, 1, [1]), (32, 8, [1]), (32, 9, [1, 9]), (32, 129, [1, 9]), (24, 16, [])],
)
def test_mla_warmup_covers_physical_slot_dtypes(monkeypatch, fake_torch, cores, limit, int64_rows):
    run = Mock()
    _module(monkeypatch, "vllm_ascend.attention.glm54_mla_prolog", _load_kernel=lambda: run)
    fake_torch.npu.get_device_properties = lambda device: SimpleNamespace(cube_core_num=cores)
    fake_torch.empty.side_effect = lambda shape, *, dtype, device: (shape, dtype)
    impl = Mock(use_rope=True, sfa_qsfa_tile_size=128, sfa_qsfa_k_nope_clip_alpha=None)
    impl.W_UK_T.shape = (64, 192, 512)
    impl.weight_dq.shape = (6144, 2048)
    impl.weight_dq.dtype = fake_torch.float8_e4m3fn
    impl.vllm_config.model_config.hf_text_config.model_type = "glm_loop_text"
    cache = Mock(device="npu:0", shape=(8, 128, 1, 656))
    cache.is_contiguous.return_value = True

    assert warmup._warmup_mla_prolog(impl, cache, limit, prepare_owner=False)
    expected = [(rows, fake_torch.int32) for rows in warmup._mla_prefill_rows(limit)]
    expected.extend((rows, fake_torch.int64) for rows in int64_rows)
    assert [call.args[10] for call in run.call_args_list] == expected
    assert all(call.kwargs["compile_only"] and call.kwargs["owner"] is None for call in run.call_args_list)


@pytest.mark.parametrize("limit", [1, 8, 9, 16, 17, 32, 64, 128, 511, 512, 768, 769, 2048, 8192])
def test_mla_prefill_prepares_one_representative_per_schedule(limit):
    def schedule(t):
        return t <= 8, 16 < t <= 128, t <= 32, t <= 64, t >= 512, t > 768

    rows = warmup._mla_prefill_rows(limit)
    assert all(0 < t <= limit for t in rows)
    assert len(rows) == len(set(map(schedule, rows)))
    assert set(map(schedule, rows)) == {schedule(t) for t in range(1, limit + 1)}
