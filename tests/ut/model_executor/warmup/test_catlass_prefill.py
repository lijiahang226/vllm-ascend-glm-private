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


@pytest.mark.parametrize("width,max_len", [(128, 1048576), (8192, 131072), (8192, 1048576)])
def test_qli_prepares_upstream_runner(monkeypatch, width, max_len):
    from vllm_ascend.attention import glm54_public_qli as qli

    planner = Mock(return_value=1)
    monkeypatch.setattr(qli, "warmup", planner)
    key = SimpleNamespace(shape=(16, 128, 1, 128))
    scale = object()
    assert warmup._warmup_qli((key, scale), width, max_len)
    planner.assert_called_once_with(key, scale, min(width * 128, max_len), ((1, 1), (1, 256), (1, 4096)))
    planner.side_effect = RuntimeError("compile failed")
    with pytest.raises(RuntimeError, match="compile failed"):
        warmup._warmup_qli((key, scale), width, max_len)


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
def test_attention_preparation_uses_empty_spans_for_public_kernels(monkeypatch, fake_torch, qsfa, csa):
    fake_torch.zeros = lambda shape, **kw: shape
    fake_torch.full = lambda shape, value, **kw: (shape, value)
    qsfa_prepare, csa_prepare = Mock(), Mock()
    glm_v5 = SimpleNamespace(quant_sparse_flash_attention=qsfa_prepare, mixed_quant_sparse_flash_mla=csa_prepare)
    _module(monkeypatch, "flashinfer", glm_v5=glm_v5)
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
    assert qsfa_prepare.call_count == int(qsfa)
    if qsfa:
        assert qsfa_prepare.call_args.args == ((1, 64, 576), cache, ((1, 2048), -1), (1, 128), (1,))
        assert qsfa_prepare.call_args.kwargs == dict(softmax_scale=0.5, backend="catlass_dsl")
    assert csa_prepare.call_count == int(csa)
    if csa:
        assert csa_prepare.call_args.args[1:] == (cache, cache, (1, 128), (1, 128), ((1, 2048), -1), (1,), (1,))
        assert csa_prepare.call_args.kwargs == dict(softmax_scale=0.5, backend="catlass_dsl")


def test_empty_warmup_never_marks_an_owner_ready():
    assert not warmup._warmup_mla_prolog(Mock(), Mock(), 0)


@pytest.mark.parametrize("limit", [1, 9, 1024, 8192])
def test_mla_warmup_prepares_dynamic_rows(monkeypatch, fake_torch, limit):
    run = Mock()
    layout = Mock(return_value=1)
    _module(monkeypatch, "vllm_ascend.attention.glm54_mla_prolog", _load_kernel=lambda: run, glm54_query_layout=layout)
    fake_torch.empty.side_effect = lambda shape, *, dtype, device: (shape, dtype)
    impl = Mock(use_rope=True, sfa_qsfa_tile_size=128, sfa_qsfa_k_nope_clip_alpha=None)
    impl.W_UK_T.shape = (64, 192, 512)
    impl.weight_dq.shape = (6144, 2048)
    impl.weight_dq.dtype = fake_torch.float8_e4m3fn
    impl.vllm_config.model_config.hf_text_config.model_type = "glm_loop_text"
    cache = Mock(device="npu:0", shape=(8, 128, 1, 656))
    cache.is_contiguous.return_value = True

    assert warmup._warmup_mla_prolog(impl, cache, limit, prepare_owner=False)
    run.assert_called_once()
    assert run.call_args.args[10] == ((0,), fake_torch.bfloat16)
    assert run.call_args.args[11] == (1, fake_torch.int32)
    assert run.call_args.kwargs == dict(weight_layout=1, backend="catlass_dsl", compile_only=True, query_layout=1)
    layout.assert_called_once_with(impl, 64)
