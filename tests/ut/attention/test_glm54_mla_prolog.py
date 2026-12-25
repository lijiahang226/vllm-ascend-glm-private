# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.attention import glm54_mla_prolog as prolog
from vllm_ascend.attention.glm54_sparse_decode import pack_catlass_query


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
def test_public_prolog_is_never_called_in_graph_capture(route, mtp, ready, updating):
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
