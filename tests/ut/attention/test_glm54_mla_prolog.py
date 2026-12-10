# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.attention import glm54_mla_prolog as prolog


@pytest.fixture
def route(monkeypatch):
    eager = Mock(return_value=True)
    npu = Mock(return_value=True)
    outputs = tuple(object() for _ in range(4))
    kernel = Mock(return_value=outputs)
    loader = Mock(return_value=kernel)
    prepared_instance = SimpleNamespace(matches=Mock(return_value=True))
    preparer = Mock(return_value=prepared_instance)
    preparer_loader = Mock(return_value=preparer)
    monkeypatch.setattr(prolog, "_is_eager_npu", eager)
    monkeypatch.setattr(prolog, "_is_npu", npu)
    monkeypatch.setattr(prolog, "_load_kernel", loader)
    monkeypatch.setattr(prolog, "_load_preparer", preparer_loader)
    monkeypatch.setattr(prolog, "is_950", lambda: True)
    monkeypatch.setattr(prolog.torch_npu, "get_npu_format", lambda _: prolog.ACL_FORMAT_FRACTAL_NZ, raising=False)
    return SimpleNamespace(
        eager=eager,
        npu=npu,
        loader=loader,
        kernel=kernel,
        preparer=preparer,
        prepared_instance=prepared_instance,
        outputs=outputs,
    )


def _inputs(rows, heads, *, model_type="glm_loop_text"):
    hidden, rank, head_dim = 6144, 2048, 192
    fp8, bf16, e8m0 = torch.float8_e4m3fn, torch.bfloat16, torch.float8_e8m0fnu

    def tensor(shape, dtype):
        return torch.empty(shape, dtype=dtype, device="meta")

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
        config=SimpleNamespace(model_config=SimpleNamespace(hf_text_config=SimpleNamespace(model_type=model_type))),
        token_x=tensor((rows, hidden), fp8),
        sin=tensor((rows, 64), bf16),
        cos=tensor((rows, 64), bf16),
        cache_index=tensor((rows,), torch.int64),
        cache=tensor((8, 128, 1, 656), fp8),
        common=common,
        scales=scales,
    )


@pytest.mark.parametrize(("rows", "heads"), [(1, 8), (1, 64), (512, 8), (512, 64)])
def test_mxfp8_route_for_supported_batch_limits(route, rows, heads):
    inputs = _inputs(rows, heads)
    assert prolog.try_glm54_mla_prolog(**inputs) == route.outputs
    route.kernel.assert_called_once()
    args = route.kernel.call_args.args
    assert args[9] is inputs["cache"]
    assert args[10] is inputs["cache_index"]


@pytest.mark.parametrize("rows", [1, 6, 32, 2048, 8448])
def test_glm_moe_dsa_long_prefill_and_graph_route_when_enabled(route, rows):
    owner = SimpleNamespace(rl_weight_update_enabled=False, _catlass_mla_prolog_prepared=None)
    inputs = _inputs(rows, 64, model_type="glm_moe_dsa")
    assert prolog.try_glm54_mla_prolog(**inputs, enabled=True, owner=owner) == route.outputs
    assert owner._catlass_mla_prolog_prepared is route.prepared_instance
    assert route.kernel.call_args.kwargs["prepared"] is route.prepared_instance

    # Graph capture/replay succeeds once prepared weights exist on owner
    route.eager.return_value = False
    route.kernel.reset_mock()
    assert prolog.try_glm54_mla_prolog(**inputs, enabled=True, owner=owner) == route.outputs
    route.kernel.assert_called_once()


@pytest.mark.parametrize(("rows", "heads"), [(0, 8), (513, 64), (6, 16)])
def test_unsupported_geometry_falls_back(route, rows, heads):
    assert prolog.try_glm54_mla_prolog(**_inputs(rows, heads)) is None
    route.loader.assert_not_called()


@pytest.mark.parametrize("reason", ["graph", "strided_cache", "scale_shape", "missing_dsl", "disabled", "rl_update"])
def test_unsupported_inputs_fall_back(route, reason):
    inputs = _inputs(6, 8)
    kwargs = {}
    if reason == "graph":
        route.eager.return_value = False
    elif reason == "strided_cache":
        inputs["cache"] = inputs["cache"].transpose(0, 1)
    elif reason == "scale_shape":
        inputs["scales"]["dequant_scale_x"] = inputs["scales"]["dequant_scale_x"][:, :-1]
    elif reason == "disabled":
        kwargs["enabled"] = False
    elif reason == "rl_update":
        kwargs["owner"] = SimpleNamespace(rl_weight_update_enabled=True, _catlass_mla_prolog_prepared=None)
    else:
        route.loader.return_value = None

    assert prolog.try_glm54_mla_prolog(**inputs, **kwargs) is None
    route.kernel.assert_not_called()
