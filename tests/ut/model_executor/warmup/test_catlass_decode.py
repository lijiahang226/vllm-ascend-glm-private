# SPDX-License-Identifier: Apache-2.0
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.model_executor.warmup import catlass_decode


@pytest.fixture
def worker(monkeypatch):
    class Impl:
        runtime_has_indexer = True

        def __init__(self, stride):
            cache = SimpleNamespace(
                cache_spec=SimpleNamespace(cache_sparse_li_mxfp8=True),
                kv_cache=(
                    torch.empty_strided((2, 128, 1, 128), (stride, 128, 128, 1)),
                    torch.empty_strided((2, 128, 1, 2, 2), (stride, 4, 4, 2, 1)),
                ),
            )
            self.indexer = SimpleNamespace(topk_tokens=2048, k_cache=cache)

    monkeypatch.setitem(sys.modules, "vllm_ascend.attention.sfa_v1", SimpleNamespace(AscendSFAImpl=Impl))
    monkeypatch.setitem(
        sys.modules,
        "vllm_ascend.attention.glm54_sparse_decode",
        SimpleNamespace(TOPK=2048, supports_glm54_sparse_decode=lambda config: True),
    )
    monkeypatch.setattr(torch, "npu", SimpleNamespace(synchronize=Mock()), raising=False)
    layers = {str(i): SimpleNamespace(impl=Impl(stride)) for i, stride in enumerate((16896, 16896, 33792))}
    return SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=1048576),
        vllm_config=SimpleNamespace(
            kv_transfer_config=SimpleNamespace(kv_role="kv_consumer"),
            speculative_config=SimpleNamespace(num_speculative_tokens=5),
            scheduler_config=SimpleNamespace(max_num_seqs=60),
            compilation_config=SimpleNamespace(static_forward_context=layers),
        ),
        model_runner=SimpleNamespace(
            ascend_config=SimpleNamespace(ascend_fusion_config=SimpleNamespace(fusion_ops_catlass_qli=True)),
            max_num_tokens=72,
            attn_groups=[[SimpleNamespace(layer_names=list(layers))]],
        ),
    )


def test_prepares_per_layout_and_respects_token_budget(worker, monkeypatch):
    prepare = Mock(return_value=3)
    monkeypatch.setattr(catlass_decode, "_prepare_decode", prepare)
    catlass_decode.warmup_catlass_decode(worker)
    assert [call.args[0].stride(0) for call in prepare.call_args_list] == [16896, 33792]
    assert all(call.args[2:] == (6, 12, 1048576) for call in prepare.call_args_list)
    torch.npu.synchronize.assert_called_once()


@pytest.mark.parametrize("skip", ["producer", "disabled", "no_spec", "graph_only", "native"])
def test_decode_preparation_is_scoped(worker, monkeypatch, skip):
    if skip == "producer":
        worker.vllm_config.kv_transfer_config.kv_role = "kv_producer"
    elif skip == "disabled":
        worker.model_runner.ascend_config.ascend_fusion_config.fusion_ops_catlass_qli = False
    elif skip == "no_spec":
        worker.vllm_config.speculative_config = None
    elif skip == "graph_only":
        worker.model_runner._finegrained_tp_requires_graph = True
    else:
        for layer in worker.vllm_config.compilation_config.static_forward_context.values():
            layer.impl.indexer.k_cache.cache_spec.cache_sparse_li_mxfp8 = False
    prepare = Mock()
    monkeypatch.setattr(catlass_decode, "_prepare_decode", prepare)
    catlass_decode.warmup_catlass_decode(worker)
    prepare.assert_not_called()
    torch.npu.synchronize.assert_not_called()


@pytest.mark.parametrize("limit,expected", [(1, (1,)), (32, (1, 2)), (64, (1, 2, 33)), (360, (1, 2, 33, 65))])
def test_gather_rows_at_wave_boundaries(limit, expected):
    assert catlass_decode._gather_rows(32, limit) == expected


def test_hisparse_decode_prepares_physical_layouts_without_spec(worker, monkeypatch):
    from vllm_ascend.model_executor.warmup import catlass_prefill

    prepare_mla = Mock(return_value=True)
    monkeypatch.setattr(catlass_prefill, "_warmup_mla_prolog", prepare_mla)
    gather = Mock()
    online = Mock()
    monkeypatch.setitem(
        sys.modules,
        "vllm_ascend.ops.cutlass.qsfa_gather_kernel",
        SimpleNamespace(_cube_cores=lambda device: 32, run_full_miss_fused=gather, try_gather_qsfa_decode=online),
    )
    csa = Mock()
    pipelined = Mock()
    monkeypatch.setitem(
        sys.modules,
        "vllm_ascend.models.glm54.qsmla_csa",
        SimpleNamespace(_launch_prebuilt=csa, _launch_pipelined=pipelined),
    )
    worker.vllm_config.speculative_config = None
    worker.vllm_config.cache_config = SimpleNamespace(cache_dtype="fp8")
    fusion = worker.model_runner.ascend_config.ascend_fusion_config
    fusion.fusion_ops_catlass_qli = False
    fusion.fusion_ops_catlass_qsfa = True
    fusion.fusion_ops_catlass_qsmla_csa = True
    hot = torch.empty((4, 128, 656), dtype=torch.float8_e4m3fn)
    host = torch.empty((512, 656), dtype=torch.uint8)
    ops = SimpleNamespace(
        attention_indices_are_physical=True,
        supports_fused_refill=True,
        host_mapping=SimpleNamespace(address_of=Mock(return_value=1234)),
    )
    runtime = SimpleNamespace(cache_ops=ops, hot=SimpleNamespace(attention_cache=hot), host_cache=host)
    for i, layer in enumerate(worker.vllm_config.compilation_config.static_forward_context.values()):
        impl = layer.impl
        impl.scale = 0.0625
        impl.enable_sparse_sfa_c8 = True
        impl.has_kv_reuse_cache = i == 1
        impl.hisparse_cache = SimpleNamespace(
            runtime=runtime,
            prolog_slots=torch.empty(1),
            view=SimpleNamespace(cache=hot[i // 2 :: 2], attention_cache=hot[i // 2 :]),
        )
    catlass_decode.warmup_catlass_decode(worker)
    prepare_mla.assert_called_once()
    assert prepare_mla.call_args.args[1].shape == (3, 128, 1, 656)
    assert prepare_mla.call_args.kwargs["prepare_owner"] is False
    ops.host_mapping.address_of.assert_called_once_with(host)
    assert [x.args[0].shape[0] for x in gather.call_args_list] == [1, 2, 33, 65]
    online.assert_called_once()
    args, kwargs = online.call_args
    assert kwargs["compile_only"]
    assert args[0].shape == (2, 64, 512) and args[1].shape == (2, 64, 64)
    assert args[2:4] == (1234, 512) and args[4].data_ptr() == hot.data_ptr()
    assert args[8].shape == (1,) and args[8].dtype == torch.int32
    for x in gather.call_args_list:
        assert x.args[1:3] == (1234, 512)
        assert x.args[3].data_ptr() == hot.data_ptr()
        assert x.kwargs["compile_only"] and x.kwargs["decode_batch"] and x.kwargs["sparse_mode"] == 0
        assert x.kwargs["miss_counts"].numel() == x.args[0].shape[0]
    csa.assert_called_once()
    pipelined.assert_called_once()
    assert pipelined.call_args.kwargs["compile_only"]
    assert pipelined.call_args.args[3].data_ptr() == hot.data_ptr()
    assert pipelined.call_args.args[5].shape == (1, 2048)
    assert pipelined.call_args.args[6].dtype == torch.bool
    assert csa.call_args.kwargs["compile_only"]
    assert csa.call_args.args[2].data_ptr() == hot.data_ptr()
    torch.npu.synchronize.assert_called_once()
    ops.supports_fused_refill = False
    fusion.fusion_ops_catlass_qsmla_csa = False
    catlass_decode.warmup_catlass_decode(worker)
    online.assert_called_once()
    assert gather.call_count == 4
    pipelined.assert_called_once()
    csa.assert_called_once()
