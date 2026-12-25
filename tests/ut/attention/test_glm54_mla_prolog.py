# SPDX-License-Identifier: Apache-2.0

from collections import Counter
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.config.compilation import CUDAGraphMode as Mode

from vllm_ascend.attention import glm54_mla_graph as graph
from vllm_ascend.attention import glm54_mla_prolog as prolog
from vllm_ascend.attention.glm54_sparse_decode import pack_catlass_query
from vllm_ascend.model_executor.warmup import mla_graph as warm


@pytest.fixture
def route(monkeypatch):
    eager = Mock(return_value=True)
    outputs = tuple(object() for _ in range(4))
    merged = Mock()
    merged.split.return_value = outputs[:2]

    def run(*args, query_layout, backend, weight_layout):
        assert len(args) == 18 and backend == "catlass_dsl" and weight_layout == 1
        assert args[10].numel() == 0 and args[10].dtype == torch.bfloat16
        query, rope = (merged, None) if query_layout else outputs[:2]
        return query, rope, args[9], args[10], None, *outputs[2:]

    kernel = Mock(side_effect=run)
    loader = Mock(return_value=kernel)
    monkeypatch.setattr(prolog, "_is_eager_npu", eager)
    monkeypatch.setattr(prolog, "_load_kernel", loader)
    monkeypatch.setattr(prolog, "is_950", lambda: True)
    monkeypatch.setattr(prolog.torch_npu, "get_npu_format", lambda _: prolog.ACL_FORMAT_FRACTAL_NZ, raising=False)
    return SimpleNamespace(eager=eager, loader=loader, kernel=kernel, outputs=outputs)


def _inputs(rows, heads, *, device="meta"):
    hidden, rank, head_dim = 6144, 2048, 192
    fp8, bf16, e8m0 = torch.float8_e4m3fn, torch.bfloat16, torch.float8_e8m0fnu

    def tensor(shape, dtype):
        return torch.empty(shape, dtype=dtype, device=device)

    width = heads * (head_dim + 64)
    common = dict(
        weight_dq=tensor((hidden, rank), fp8),
        weight_dkv_kr=tensor((hidden, 576), fp8),
        weight_uq_qr=tensor((rank, width), fp8),
        weight_uk=tensor((heads, head_dim, 512), bf16),
        rmsnorm_gamma_cq=tensor((rank,), bf16),
        rmsnorm_gamma_ckv=tensor((512,), bf16),
        rmsnorm_epsilon_cq=1e-6,
        rmsnorm_epsilon_ckv=1e-6,
    )
    scales = dict(
        dequant_scale_x=tensor((rows, hidden // 32), e8m0),
        dequant_scale_w_dq=tensor((rank, hidden // 32), e8m0),
        dequant_scale_w_dkv_kr=tensor((576, hidden // 32), e8m0),
        dequant_scale_w_uq_qr=tensor((width, rank // 32), e8m0),
    )
    return dict(
        config=SimpleNamespace(
            model_config=SimpleNamespace(hf_text_config=SimpleNamespace(model_type="glm_loop_text"))
        ),
        token_x=tensor((rows, hidden), fp8),
        sin=tensor((rows, 64), bf16),
        cos=tensor((rows, 64), bf16),
        cache_index=tensor((rows,), torch.int64),
        cache=tensor((8, 128, 1, 656), fp8),
        common=common,
        scales=scales,
    )


@pytest.mark.parametrize(
    ("rows", "heads"), [(1, 8), (1, 64), (512, 8), (512, 64), (513, 64), (2048, 64), (8192, 64), (8448, 64)]
)
def test_mxfp8_route_for_supported_batch_limits(route, rows, heads):
    inputs = _inputs(rows, heads)
    assert prolog.try_glm54_mla_prolog(**inputs) == route.outputs
    route.kernel.assert_called_once()
    args = route.kernel.call_args.args
    assert args[9] is inputs["cache"]
    assert args[11] is inputs["cache_index"]
    assert route.kernel.call_args.kwargs["query_layout"] == int(heads == 64)


@pytest.mark.parametrize("rows", [1, 4, 6, 80, 129, 904])
def test_hisparse_gather_keeps_contiguous_query_parts(route, rows):
    owner = SimpleNamespace(hisparse_cache=object())
    assert prolog.try_glm54_mla_prolog(**_inputs(rows, 64), owner=owner) == route.outputs
    assert route.kernel.call_args.kwargs["query_layout"] == 0


@torch.inference_mode()
def test_merged_query_reuses_storage_after_sfa_views_and_row_slices(route, monkeypatch):
    packed = torch.randn(6, 64, 576, dtype=torch.bfloat16)
    route.kernel.side_effect = None
    route.kernel.return_value = (packed, packed.new_empty((0,)), None, None, None, *route.outputs[2:])
    q, r, *norm = prolog.try_glm54_mla_prolog(**_inputs(6, 64, device="cpu"))
    assert tuple(norm) == route.outputs[2:]
    assert q.shape == (6, 64, 512) and r.shape == (6, 64, 64)
    monkeypatch.setattr(torch, "cat", Mock(side_effect=AssertionError("unexpected Query copy")))
    q, r = q.view(-1, 64, 512), r.view(6, 64, 64)
    for rows in (slice(None), slice(0, 4), slice(2, 5), slice(3, 4)):
        result = pack_catlass_query(q[rows], r[rows])
        assert result.data_ptr() == packed[rows].data_ptr()
        assert result.is_contiguous()
        assert torch.equal(result, packed[rows])


@pytest.mark.parametrize("case", ["other_storage", "wrong_offset", "row_gap", "split"])
def test_query_packing_rejects_unrelated_or_strided_views(case):
    packed = torch.randn(6, 64, 576, dtype=torch.bfloat16)
    q, r = packed.split((512, 64), dim=-1)
    if case == "other_storage":
        r = packed.clone()[..., 512:]
    elif case == "wrong_offset":
        r = packed[..., 511:575]
    elif case == "row_gap":
        q, r = q[::2], r[::2]
    else:
        q, r = q.contiguous(), r.contiguous()
    result = pack_catlass_query(q, r)
    assert result.is_contiguous() and result.data_ptr() != q.data_ptr()
    assert torch.equal(result, torch.cat((q, r), dim=-1))


@pytest.mark.parametrize(("rows", "heads"), [(0, 8), (513, 8), (6, 16)])
def test_unsupported_geometry_falls_back(route, rows, heads):
    assert prolog.try_glm54_mla_prolog(**_inputs(rows, heads)) is None
    route.loader.assert_not_called()


@pytest.mark.parametrize("reason", ["graph", "strided_cache", "scale_shape", "missing_dsl"])
def test_unsupported_inputs_fall_back(route, reason):
    inputs = _inputs(6, 8)
    if reason == "graph":
        route.eager.return_value = False
    elif reason == "strided_cache":
        inputs["cache"] = inputs["cache"].transpose(0, 1)
    elif reason == "scale_shape":
        inputs["scales"]["dequant_scale_x"] = inputs["scales"]["dequant_scale_x"][:, :-1]
    else:
        route.loader.return_value = None

    assert prolog.try_glm54_mla_prolog(**inputs) is None
    route.kernel.assert_not_called()


def _mtp_inputs(rows, heads=64, *, role="kv_producer", pcp=8, tp=1, dcp=1, device="meta"):
    inputs = _inputs(rows, heads, device=device)
    config = inputs["config"]
    config.model_config.hf_text_config.model_type = "glm_loop_mtp"
    config.kv_transfer_config = SimpleNamespace(kv_role=role) if role else None
    config.parallel_config = SimpleNamespace(
        prefill_context_parallel_size=pcp, tensor_parallel_size=tp, decode_context_parallel_size=dcp
    )
    return inputs


@pytest.mark.parametrize("rows", [2, 512, 2048])
def test_pcp_mtp_uses_own_weights_and_cache(route, rows):
    inputs = _mtp_inputs(rows)
    owner = SimpleNamespace()
    assert prolog.try_glm54_mla_prolog(**inputs, owner=owner) == route.outputs
    call = route.kernel.call_args
    assert call.args[1] is inputs["common"]["weight_dq"]
    assert call.args[9] is inputs["cache"]
    assert call.args[11] is inputs["cache_index"]
    assert call.kwargs["query_layout"] == 1


@pytest.mark.parametrize("rows", [60, 10])
def test_decode_mtp_dense_cache_keeps_original_slots(route, rows):
    inputs = _mtp_inputs(rows, role="kv_consumer", pcp=1)
    assert prolog.try_glm54_mla_prolog(**inputs) == route.outputs
    assert route.kernel.call_args.args[9] is inputs["cache"]
    assert route.kernel.call_args.args[11] is inputs["cache_index"]
    assert route.kernel.call_args.kwargs["query_layout"] == 1


@pytest.mark.parametrize("capture", [False, True])
def test_decode_mtp_interleaved_cache(route, capture):
    inputs = _mtp_inputs(8, role="kv_consumer", pcp=1, device="cpu")
    slab = torch.zeros((3, 33, 128, 1, 656), dtype=torch.uint8)
    cache = slab[:, 2].view(torch.float8_e4m3fn)
    slots = torch.tensor([-1, 0, 127, 128, 256, 383, 384, 2**32])
    inputs.update(cache=cache, cache_index=slots)
    route.eager.return_value = not capture
    owner = SimpleNamespace(_catlass_mla_prolog_prepared=object())
    if capture:
        assert prolog.try_glm54_mla_prolog(**inputs, owner=owner) is None
        route.kernel.assert_not_called()
        return
    assert prolog.try_glm54_mla_prolog(**inputs, owner=owner) == route.outputs
    view, _, physical = route.kernel.call_args.args[9:12]
    assert view.is_contiguous() and view.data_ptr() == cache.data_ptr()
    assert physical.tolist() == [-1, 0, 127, 4224, 8448, 8575, -1, -1]
    view.view(torch.uint8)[4224].fill_(1)
    assert slab[1, 2, 0].sum() == slab.sum() == 656
    assert slots.tolist() == [-1, 0, 127, 128, 256, 383, 384, 2**32]


@pytest.mark.parametrize("model", ["main", "producer", "bad_stride"])
def test_unsupported_strided_caches_still_fall_back(route, model):
    if model == "bad_stride":
        inputs = _mtp_inputs(10, role="kv_consumer", pcp=1)
        inputs["cache"] = inputs["cache"].transpose(0, 1)
    else:
        inputs = _inputs(10, 64) if model == "main" else _mtp_inputs(10)
        inputs["cache"] = inputs["cache"][::2]
    assert prolog.try_glm54_mla_prolog(**inputs) is None
    route.kernel.assert_not_called()


@pytest.mark.parametrize("mtp", [False, True])
@pytest.mark.parametrize("ready, updating", [(False, False), (True, False), (True, True)])
def test_legacy_cutlass_binding_does_not_enable_flashinfer_capture(route, mtp, ready, updating):
    route.eager.return_value = False
    owner = SimpleNamespace(rl_weight_update_enabled=updating, _catlass_mla_prolog_prepared=object() if ready else None)
    inputs = _mtp_inputs(2048) if mtp else _inputs(32, 64)
    result = prolog.try_glm54_mla_prolog(**inputs, owner=owner)
    assert result is None
    route.kernel.assert_not_called()


@pytest.mark.parametrize(
    "overrides",
    [{"role": None}, {"role": "kv_consumer"}, {"role": "kv_both"}, {"pcp": 1}, {"tp": 8}, {"dcp": 8}, {"heads": 8}],
)
def test_mtp_other_deployments_and_geometries_fall_back(route, overrides):
    assert prolog.try_glm54_mla_prolog(**_mtp_inputs(512, **overrides)) is None
    route.loader.assert_not_called()


def test_other_models_keep_their_existing_route(route):
    inputs = _inputs(2048, 64)
    inputs["config"].model_config.hf_text_config.model_type = "glm_moe_dsa"
    assert prolog.try_glm54_mla_prolog(**inputs) is None
    route.loader.assert_not_called()


@pytest.fixture
def graph_case(route, monkeypatch):
    inputs = _inputs(4, 64)
    session = graph.MlaSession(0, frozenset({4, 8}))
    ctx = SimpleNamespace(cudagraph_runtime_mode=Mode.FULL)
    key = graph.binding_key(inputs["cache"], inputs["common"], inputs["scales"], 1)
    binding = graph.MlaBinding(session, key, 1, route.kernel)
    inputs["owner"] = SimpleNamespace(_flashinfer_mla_graph=binding, rl_weight_update_enabled=False)
    session.layers.append(inputs["owner"])
    monkeypatch.setattr(graph, "get_forward_context", lambda: ctx)
    monkeypatch.setattr(prolog, "_is_npu", lambda _: True)
    monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: True, raising=False)
    route.eager.return_value = False
    return inputs, ctx, session


@pytest.mark.parametrize("mode", [Mode.FULL, Mode.NONE])
@pytest.mark.parametrize("recording", [False, True])
@pytest.mark.parametrize("layout", [0, 1])
def test_mla_prepared_target_graph(route, graph_case, mode, recording, layout, monkeypatch):
    inputs, ctx, session = graph_case
    ctx.cudagraph_runtime_mode = mode
    monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: recording)
    if not layout:
        owner = inputs["owner"]
        owner.hisparse_cache = object()
        binding = owner._flashinfer_mla_graph
        binding.layout = 0
        binding.key = graph.binding_key(inputs["cache"], inputs["common"], inputs["scales"], 0)
    with graph.mla_capture(session):
        assert prolog.try_glm54_mla_prolog(**inputs) == route.outputs
    assert graph.capture_session() is None
    assert route.kernel.call_args.kwargs["query_layout"] == layout
    assert session.routes[4, recording, layout, "flashinfer"] == 1
    route.eager.assert_not_called()


@pytest.mark.parametrize(
    "failure",
    [
        "cold",
        "stale",
        "cache",
        "weight",
        "layout",
        "piecewise",
        "draft",
        "mtp",
        "update",
        "outside",
        "kernel",
        "bucket",
        "epsilon",
        "slot_shape",
        "window",
        "mtp_layer",
    ],
)
def test_graph_rejects_unprepared_routes(route, graph_case, failure):
    inputs, ctx, session = graph_case
    owner = inputs["owner"]
    if failure == "cold":
        owner._flashinfer_mla_graph = None
    elif failure == "stale":
        session.valid = False
    elif failure == "cache":
        inputs["cache"] = inputs["cache"][:-1]
    elif failure == "weight":
        inputs["common"]["weight_uk"] = inputs["common"]["weight_uk"][:8]
    elif failure == "layout":
        owner.hisparse_cache = object()
    elif failure == "piecewise":
        ctx.cudagraph_runtime_mode = Mode.PIECEWISE
    elif failure == "draft":
        ctx.is_draft_model = True
    elif failure == "mtp":
        inputs["config"].model_config.hf_text_config.model_type = "glm_loop_mtp"
    elif failure == "update":
        owner.rl_weight_update_enabled = True
    elif failure == "outside":
        ctx.cudagraph_runtime_mode = Mode.NONE
    elif failure == "kernel":
        route.loader.return_value = None
    elif failure == "bucket":
        session.buckets = frozenset({8})
    elif failure == "epsilon":
        inputs["common"]["rmsnorm_epsilon_cq"] = 0.01
    elif failure == "slot_shape":
        inputs["cache_index"] = inputs["cache_index"][:-1]
    elif failure == "window":
        inputs["allow_graph"] = False
    elif failure == "mtp_layer":
        owner._is_mtp_layer = True
    assert prolog.try_glm54_mla_prolog(**inputs) is None
    route.kernel.assert_not_called()


def test_graph_capture_error_propagates_and_releases_scope(graph_case, route):
    inputs, _, session = graph_case
    route.kernel.side_effect = RuntimeError("record failed")
    with pytest.raises(RuntimeError, match="record failed"), graph.mla_capture(session):
        prolog.try_glm54_mla_prolog(**inputs)
    assert graph.capture_session() is None


def test_mla_graph_reload_invalidates_replay(graph_case):
    inputs, _, session = graph_case
    owner = inputs["owner"]
    graph.invalidate_mla_graph(owner)
    assert owner._flashinfer_mla_graph is None
    with pytest.raises(RuntimeError, match="recapture"):
        session.check()


@pytest.mark.parametrize("cap,updates", [("unsafe", ()), ("safe", ("update",))])
def test_graph_preflight_rejects_old_or_update_dependent_packages(monkeypatch, cap, updates):
    import sys

    npu = SimpleNamespace(
        GraphCapability=SimpleNamespace(CAPTURE_SAFE="safe"), graph_requirements=lambda _: (cap, updates)
    )
    monkeypatch.setitem(sys.modules, "flashinfer", SimpleNamespace(__file__="mock"))
    monkeypatch.setitem(sys.modules, "flashinfer.npu", npu)
    monkeypatch.setattr(warm, "_load_kernel", lambda: Mock())
    assert warm._probe(0) is None


@pytest.fixture
def decode_worker(route, monkeypatch):
    from vllm_ascend.attention.sfa_v1 import AscendSFAImpl, AscendW8A8MXFP8DynamicLinearMethod, PreprocessType

    inputs = _inputs(1, 64)
    cfg = inputs["config"]
    cfg.model_config.enforce_eager = False
    cfg.parallel_config = SimpleNamespace(
        tensor_parallel_size=1, prefill_context_parallel_size=1, decode_context_parallel_size=1
    )
    cfg.kv_transfer_config = SimpleNamespace(kv_role="kv_consumer")
    layers = {}
    cfg.compilation_config = SimpleNamespace(
        static_forward_context=layers, cudagraph_mode=Mode.FULL_DECODE_ONLY, cudagraph_capture_sizes=[4, 8]
    )
    for name in ("a", "b"):
        impl = AscendSFAImpl.__new__(AscendSFAImpl)
        impl.vllm_config = cfg
        impl._quant_type = AscendW8A8MXFP8DynamicLinearMethod
        impl.preprocess_type = PreprocessType.PROLOG_V3
        impl.sfa_qsfa_tile_size, impl.sfa_qsfa_k_nope_clip_alpha = 128, None
        impl.layerwise_kv_cache_hook, impl.rl_weight_update_enabled = None, False
        impl.use_rope = impl.enable_sparse_sfa_c8 = True
        for key in ("dq", "uq_qr", "dkv_kr"):
            setattr(impl, "weight_" + key, inputs["common"]["weight_" + key])
            setattr(impl, "weight_" + key + "_scale", inputs["scales"]["dequant_scale_w_" + key])
        impl.W_UK_T = inputs["common"]["weight_uk"]
        impl.q_a_layernorm = SimpleNamespace(weight=inputs["common"]["rmsnorm_gamma_cq"], variance_epsilon=1e-6)
        impl.kv_a_layernorm = SimpleNamespace(weight=inputs["common"]["rmsnorm_gamma_ckv"], variance_epsilon=1e-6)
        layers[name] = SimpleNamespace(impl=impl, kv_cache=(inputs["cache"],))
    runner = SimpleNamespace(
        max_num_tokens=16,
        cudagraph_manager=SimpleNamespace(capture_sizes=[6, 12]),
    )
    worker = SimpleNamespace(vllm_config=cfg, model_runner=runner, rank=0)
    monkeypatch.setattr(warm, "_is_npu", lambda _: True)
    monkeypatch.setattr(warm, "is_950", lambda: True)
    monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: False, raising=False)
    monkeypatch.setattr(torch.npu, "memory_allocated", lambda: 0, raising=False)
    monkeypatch.setattr(warm, "_probe", lambda rank: route.kernel)
    route.kernel.side_effect = None
    return worker


def test_worker_graph_compiles_once_for_two_layers_without_other_fusions(route, decode_worker):
    worker = decode_worker
    cfg = worker.vllm_config
    layers = cfg.compilation_config.static_forward_context
    compile_kernel = route.kernel
    session = warm.warmup_mla_graph(worker)
    assert session.buckets == frozenset({6, 12})
    assert session.layers == [layer.impl for layer in layers.values()]
    compile_kernel.assert_called_once()
    assert compile_kernel.call_args.kwargs["compile_only"] is True
    assert compile_kernel.call_args.args[0].shape == (1, 6144)
    assert all(layer.impl._flashinfer_mla_graph.session is session for layer in layers.values())
    cfg.model_config.enforce_eager = True
    assert warm.warmup_mla_graph(worker) is None
    assert not session.valid and not session.layers
    assert all(layer.impl._flashinfer_mla_graph is None for layer in layers.values())


def _setup_hisparse_worker(worker, monkeypatch, tuple_cache, hisparse_draft):
    from vllm_ascend.attention import sfa_hisparse
    from vllm_ascend.models.glm54.loop import LoopKVCache

    cfg = worker.vllm_config
    cfg.model_config.quantization = "mxfp8"
    cfg.cache_config = SimpleNamespace(cache_dtype="fp8")
    cfg.attention_config = SimpleNamespace(hisparse_config={})
    layers = cfg.compilation_config.static_forward_context
    main, draft = layers["a"], layers["b"]
    source = Mock(impl=main.impl)
    main.impl.kv_reuse_prolog_weight_uk = main.impl.W_UK_T
    main.impl.c8_cache_dtype = torch.float8_e4m3fn
    resident = main.kv_cache[0].squeeze(2)
    main.impl.hisparse_cache = SimpleNamespace(
        view=SimpleNamespace(cache=resident, attention_cache=resident), prolog_slots=object()
    )
    window = LoopKVCache(source, "window", 128, cfg)
    pages = torch.empty((5, 128, 656), device="meta", dtype=torch.float8_e4m3fn)
    window.kv_cache = (pages.unsqueeze(2),) if tuple_cache else pages.unsqueeze(1)
    draft.impl.vllm_config = _mtp_inputs(1, role="kv_consumer", pcp=1)["config"]
    draft.impl._is_mtp_layer = True
    draft.kv_cache = (draft.kv_cache[0][::2],)
    if hisparse_draft:
        sparse = sfa_hisparse.AscendHiSparseImpl.__new__(sfa_hisparse.AscendHiSparseImpl)
        vars(sparse).update(vars(draft.impl))
        sparse.hisparse_cache = SimpleNamespace(
            view=SimpleNamespace(cache=draft.kv_cache[0].squeeze(2)), draft_layer=True, prolog_slots=None
        )
        draft.impl = sparse
        draft.kv_cache = ()
        monkeypatch.setattr(sfa_hisparse, "get_forward_context", lambda: SimpleNamespace())
        monkeypatch.setattr(torch.npu, "current_stream", lambda: SimpleNamespace(npu_stream=1), raising=False)
    worker.model_runner.speculator = SimpleNamespace(
        prefill_cudagraph_manager=SimpleNamespace(capture_sizes=[6, 12]),
        decode_cudagraph_manager=SimpleNamespace(capture_sizes=[1, 2]),
    )
    # The Window owns only a weak reference to its source.
    return main, window, draft, source


@pytest.mark.parametrize("tuple_cache", [False, True])
@pytest.mark.parametrize("hisparse_draft", [False, True])
def test_full_decode_main_window_and_both_draft_graphs(route, decode_worker, monkeypatch, tuple_cache, hisparse_draft):
    from vllm_ascend.models.glm54.loop import packed_window_cache

    worker = decode_worker
    main, window, draft, source = _setup_hisparse_worker(worker, monkeypatch, tuple_cache, hisparse_draft)
    resident = main.kv_cache[0].squeeze(2)
    session = warm.warmup_mla_graph(worker)
    assert source.impl is main.impl
    assert session.require_catlass
    assert session.buckets == {6, 12}
    assert session.draft_buckets == {1, 2, 6, 12}
    # All HiSparse owners share the split-Q executable. Dense MTP needs packed Q.
    draft_layout = int(not hisparse_draft)
    assert route.kernel.call_count == 1 + draft_layout
    assert main.impl._flashinfer_mla_graph.role == "main"
    assert draft.impl._flashinfer_mla_graph.role == "mtp"
    assert graph.allow_mla_graph(draft.impl, True, None)
    assert not graph.allow_mla_graph(draft.impl, True, (resident, object()))
    assert window.impl._flashinfer_mla_graph.role == "window"
    assert not graph.allow_mla_graph(main.impl, False, None)
    assert not graph.allow_mla_graph(main.impl, True, None)
    assert not graph.allow_mla_graph(window.impl, True, None)
    assert not graph.allow_mla_graph(window.impl, False, (resident, object()))
    assert graph.allow_mla_graph(window.impl, False, None)

    mode = SimpleNamespace(cudagraph_runtime_mode=Mode.NONE, is_draft_model=False)
    monkeypatch.setattr(graph, "get_forward_context", lambda: mode)
    monkeypatch.setattr(prolog, "_is_npu", lambda _: True)
    monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: True)
    route.eager.return_value = False
    route.kernel.reset_mock()

    def launch(token, *args, query_layout, **kwargs):
        rows = len(token)
        q = token.new_empty((rows, 64, 576), dtype=torch.bfloat16)
        parts = (q, None) if query_layout else q.split((512, 64), dim=-1)
        return *parts, None, None, None, token.new_empty((rows, 2048)), token.new_empty((rows, 64))

    route.kernel.side_effect = launch
    monkeypatch.setattr(
        prolog.torch_npu,
        "npu_dynamic_mx_quant",
        lambda x, dst_type: (x.to(dst_type), x.new_empty((len(x), 192), dtype=torch.float8_e8m0fnu)),
        raising=False,
    )
    for impl in (main.impl, draft.impl):
        impl.pcp_enabled = False
        impl.local_num_heads, impl.qk_rope_head_dim, impl.kv_lora_rank, impl.q_lora_rank = 64, 64, 512, 2048
        impl.has_indexer = True
        impl.sfa_qsfa_kr_cache_dummy = torch.empty(0, device="meta")
        impl._prolog_v3_op = Mock(side_effect=AssertionError("unexpected native Prolog"))

    # Repeat the representative bindings in the order observed on one B=1
    # verifier step, followed by draft prefill and four single-row updates.
    target = [(main, 6)] * 54 + [(window, 6)] * 28 + [(main, 6)] * 24
    with graph.mla_capture(session):
        for layer, rows in target + [(draft, 6)] + [(draft, 1)] * 4:
            mode.is_draft_model = layer is draft
            mode.cudagraph_runtime_mode = Mode.FULL if layer is draft and rows == 6 else Mode.NONE
            hidden = torch.empty(rows, 6144, dtype=torch.bfloat16, device="meta")
            trig = hidden[:, :64]
            slots = torch.arange(rows, device="meta", dtype=torch.int32)
            if layer is window:
                cache = packed_window_cache(window.kv_cache).unsqueeze(2)
                layer.impl.preprocess_kv_reuse(
                    hidden, trig, trig, target_cache=(cache,), slot_mapping=slots, attn_metadata=SimpleNamespace()
                )
                assert route.kernel.call_args.args[9] is cache
                physical = route.kernel.call_args.args[11]
                assert physical.untyped_storage() is slots.untyped_storage()
                assert physical.shape == slots.shape and physical.dtype == slots.dtype
            elif layer is draft and hisparse_draft:
                handle = draft.impl.hisparse_cache
                handle.write_target = Mock(return_value=(handle.view.cache, slots, rows))
                draft.impl._sfa_preprocess_prolog_v3(
                    hidden, (), trig, trig, slots, attn_metadata=SimpleNamespace(hisparse_for_capture=True)
                )
                handle.write_target.assert_called_once_with(rows, rows)
                assert route.kernel.call_args.args[9].is_contiguous()
            else:
                target = (main.kv_cache[0], slots) if layer is main else None
                layer.impl._sfa_preprocess_prolog_v3(hidden, layer.kv_cache, trig, trig, slots, catlass_target=target)
    assert route.kernel.call_count == 111
    expected = Counter({(6, True, 0, "flashinfer"): 106})
    expected[6, True, draft_layout, "flashinfer"] += 1
    expected[1, True, draft_layout, "flashinfer"] += 4
    assert session.routes == expected
    graph.invalidate_mla_graph(draft.impl)
    with pytest.raises(RuntimeError, match="recapture"):
        session.check()
    graph.retire_mla_session(worker)
    assert window.impl._flashinfer_mla_graph is None


def test_hisparse_decode_requires_capture_safe_kernel(decode_worker, monkeypatch):
    _layers = _setup_hisparse_worker(decode_worker, monkeypatch, True, True)
    monkeypatch.setattr(warm, "_probe", lambda rank: None)
    with pytest.raises(RuntimeError, match="capture-safe"):
        warm.warmup_mla_graph(decode_worker)


def test_no_silent_native_capture_for_hisparse_decode(graph_case):
    inputs, _, session = graph_case
    session.require_catlass = True
    with graph.mla_capture(session), pytest.raises(RuntimeError, match="refused native"):
        graph.record_native(inputs["owner"], 4)


def test_decode_mtp_graph_translates_live_slots_and_rejects_stale_storage(graph_case, route):
    _, ctx, session = graph_case
    ctx.is_draft_model = True
    session.draft_buckets = frozenset({6})
    inputs = _mtp_inputs(6, role="kv_consumer", pcp=1, device="cpu")
    slab = torch.zeros(3, 4, 128, 1, 656, dtype=torch.uint8)
    cache = slab[:, 2].view(torch.float8_e4m3fn)
    key = graph.binding_key(cache, inputs["common"], inputs["scales"], 1)
    binding = graph.MlaBinding(session, key, 1, route.kernel, "mtp")
    inputs.update(owner=SimpleNamespace(_flashinfer_mla_graph=binding), cache=cache)
    inputs["cache_index"] = torch.tensor([-1, 127, 128, 256, 383, 384])
    with graph.mla_capture(session):
        assert prolog.try_glm54_mla_prolog(**inputs) == route.outputs
        assert route.kernel.call_args.args[11].tolist() == [-1, 127, 512, 1024, 1151, -1]
        assert route.kernel.call_args.args[9].data_ptr() == cache.data_ptr()
        inputs["cache"] = slab[:, 1].view(torch.float8_e4m3fn)
        assert prolog.try_glm54_mla_prolog(**inputs) is None
        inputs["cache"] = cache
        session.draft_buckets = frozenset({1})
        assert prolog.try_glm54_mla_prolog(**inputs) is None
    route.kernel.assert_called_once()


@pytest.mark.parametrize(
    "role,pcp,eager,mode",
    [
        ("kv_producer", 8, True, Mode.NONE),
        ("kv_producer", 8, False, Mode.FULL),
        ("kv_producer", 1, False, Mode.FULL_DECODE_ONLY),
        ("kv_consumer", 1, True, Mode.FULL_DECODE_ONLY),
        ("kv_consumer", 1, False, Mode.PIECEWISE),
        ("kv_consumer", 8, False, Mode.FULL),
        (None, 1, False, Mode.FULL),
    ],
)
def test_mla_does_not_prepare_outside_decode_model_graph(monkeypatch, role, pcp, eager, mode):
    config = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(kv_role=role) if role else None,
        model_config=SimpleNamespace(enforce_eager=eager, hf_text_config=SimpleNamespace(model_type="glm_loop_text")),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1, decode_context_parallel_size=1, prefill_context_parallel_size=pcp
        ),
        compilation_config=SimpleNamespace(cudagraph_mode=mode, cudagraph_capture_sizes=[2048]),
    )
    worker = SimpleNamespace(vllm_config=config, model_runner=SimpleNamespace(max_num_tokens=16384), rank=0)
    monkeypatch.setattr(warm, "is_950", lambda: True)
    probe = Mock()
    monkeypatch.setattr(warm, "_probe", probe)
    assert warm.warmup_mla_graph(worker) is None
    probe.assert_not_called()
    assert not hasattr(worker, "_flashinfer_mla_session")
