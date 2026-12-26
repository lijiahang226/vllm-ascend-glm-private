# SPDX-License-Identifier: Apache-2.0

import collections
import os
import queue
import random
import threading
import time
import traceback
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import vllm.envs as vllm_envs
from torch import nn
from vllm.compilation.wrapper import TorchCompileWithNoGuardsWrapper
from vllm.config import CUDAGraphMode, KVTransferConfig
from vllm.config.compilation import CompilationMode
from vllm.distributed import parallel_state
from vllm.model_executor import offloader
from vllm.model_executor.models import deepseek_v2
from vllm.model_executor.models.utils import PPMissingLayer, extract_layer_index
from vllm.sequence import IntermediateTensors

from vllm_ascend.ascend_forward_context import override_mrv2_in_dummy_run
from vllm_ascend.attention.sfa_v1 import AscendSFAImpl
from vllm_ascend.core.kv_cache_interface import AscendMLAAttentionSpec
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.models.glm54 import config as glm54_config
from vllm_ascend.models.glm54 import model as glm54_model
from vllm_ascend.models.glm54.cache_config import Glm54WindowCacheSpec
from vllm_ascend.models.glm54.config import LoopConfig, validate_glm54_config
from vllm_ascend.models.glm54.handoff import PartialHandOff
from vllm_ascend.models.glm54.layout import (
    Glm54Layout,
    Glm54StagePlan,
    expanded_index_pattern,
    glm54_handoff_keys,
    glm54_stage_plans,
)
from vllm_ascend.models.glm54.loop import DampGate, LoopKVCache
from vllm_ascend.models.glm54.loop_stage import LoopStage as LoopStageDriver
from vllm_ascend.models.glm54.loop_stage import loop_model
from vllm_ascend.models.glm54.model import Glm54DummyModel, LoopPipeline, expand_loop_moe_calls


@pytest.fixture(autouse=True)
def standard_device_profile(monkeypatch):
    monkeypatch.setattr(glm54_config, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A3))


def config():
    return SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(
                glm54_dummy=True,
                loop_start_layer=2,
                loop_end_layer=4,
                loop_window_size=128,
                num_hidden_layers=6,
                q_lora_rank=128,
                kv_lora_rank=512,
                qk_rope_head_dim=64,
                num_attention_heads=16,
            ),
            enforce_eager=True,
            dtype=torch.bfloat16,
        ),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            data_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            enable_expert_parallel=False,
            use_sequence_parallel_moe=False,
        ),
        cache_config=SimpleNamespace(cache_dtype="auto", enable_prefix_caching=False),
        compilation_config=SimpleNamespace(cudagraph_mode=CUDAGraphMode.NONE),
        quant_config=None,
        speculative_config=None,
        kv_transfer_config=None,
        additional_config={},
    )


@pytest.mark.parametrize("field", ["enforce_eager", "tp_heads", "quant", "mtp", "pd", "dtype", "cache", "dbo"])
def test_unsupported_execution_is_rejected(field):
    value = config()
    if field == "enforce_eager":
        value.model_config.enforce_eager = False
    elif field == "tp_heads":
        value.parallel_config.tensor_parallel_size = 3
    elif field == "quant":
        value.quant_config = object()
    elif field == "mtp":
        value.speculative_config = object()
    elif field == "pd":
        value.kv_transfer_config = SimpleNamespace(kv_connector="OtherConnector")
    elif field == "cache":
        value.cache_config.cache_dtype = "turboquant_4bit_nc"
    elif field == "dbo":
        value.parallel_config.enable_dbo = True
    else:
        value.model_config.dtype = torch.float16
    with pytest.raises(ValueError):
        validate_glm54_config(value)


@pytest.mark.parametrize(
    ("connector", "use_layerwise", "cache_dtype", "pcp_size"),
    [
        ("MooncakePullConnector", False, "auto", 1),
        ("MooncakeConnectorV2", False, "auto", 1),
        ("MooncakeConnectorV2", True, "auto", 1),
        ("MooncakePullConnector", False, "int8", 1),
        ("MooncakeConnectorV2", False, "int8", 1),
        ("MooncakeConnectorV2", False, "int8", 8),
    ],
)
def test_mooncake_pd_connectors_are_accepted(connector, use_layerwise, cache_dtype, pcp_size):
    value = config()
    value.kv_transfer_config = SimpleNamespace(
        kv_connector=connector,
        kv_connector_extra_config={"use_layerwise": use_layerwise},
        is_kv_producer=True,
        is_kv_consumer=False,
    )
    value.parallel_config.prefill_context_parallel_size = pcp_size
    value.cache_config.cache_dtype = cache_dtype
    assert validate_glm54_config(value) == LoopConfig(2, 4, 128)


def test_mooncake_v2_pd_rejects_layerwise_int8():
    value = config()
    value.kv_transfer_config = SimpleNamespace(
        kv_connector="MooncakeConnectorV2", kv_connector_extra_config={"use_layerwise": True}
    )
    value.cache_config.cache_dtype = "int8"
    with pytest.raises(ValueError, match="requires Mooncake pull mode"):
        validate_glm54_config(value)


@pytest.mark.parametrize("cache_dtype", ["fp8", "int8"])
@pytest.mark.parametrize("mode", ["prefill", "decode", "decode_layerwise", "colocated"])
def test_glm54_config_accepts_hisparse_c8_transfer(mode, cache_dtype):
    value = config()
    value.attention_config = SimpleNamespace(hisparse_config=object() if mode != "prefill" else None)
    value.cache_config.cache_dtype = cache_dtype
    mooncake = {
        "kv_connector": "MooncakeConnectorV2",
        "kv_role": "kv_producer" if mode == "prefill" else "kv_consumer",
        "kv_connector_extra_config": {"transfer_backend": "memfabric"},
    }
    host = {"kv_connector": "HiSparseConnector", "kv_role": "kv_both"}
    if mode == "prefill":
        value.kv_transfer_config = KVTransferConfig(**mooncake)
    elif mode in ("decode", "decode_layerwise"):
        mooncake["kv_connector_extra_config"]["use_layerwise"] = mode == "decode_layerwise"
        value.kv_transfer_config = KVTransferConfig(
            kv_connector="MultiConnector",
            kv_role="kv_consumer",
            kv_connector_extra_config={"connectors": [host, mooncake]},
        )
    else:
        value.kv_transfer_config = KVTransferConfig(**host)
    assert validate_glm54_config(value) == LoopConfig(2, 4, 128)


@pytest.mark.parametrize(("tp_size", "dp_size"), [(1, 1), (8, 1), (4, 2), (8, 2)])
@pytest.mark.parametrize("enable_eplb", [False, True])
def test_supported_config(tp_size, dp_size, enable_eplb):
    value = config()
    value.parallel_config.tensor_parallel_size = tp_size
    value.parallel_config.data_parallel_size = dp_size
    value.parallel_config.enable_expert_parallel = True
    value.parallel_config.enable_eplb = enable_eplb
    value.cache_config.enable_prefix_caching = True
    value.quant_config = SimpleNamespace(get_name=lambda: "fp8")
    assert validate_glm54_config(value) == LoopConfig(2, 4, 128)


def test_glm54_store_accepts_context_parallelism():
    value = config()
    value.parallel_config.prefill_context_parallel_size = 8
    value.parallel_config.decode_context_parallel_size = 8
    value.kv_transfer_config = SimpleNamespace(
        kv_connector="AscendStoreConnector",
        kv_role="kv_both",
        kv_connector_extra_config={"backend": "memcache", "use_layerwise": True},
    )
    assert validate_glm54_config(value) == LoopConfig(2, 4, 128)


@pytest.mark.parametrize(
    ("pd_name", "pd_role"),
    [
        ("MooncakePullConnector", "kv_producer"),
        ("MooncakeConnectorV2", "kv_consumer"),
        ("MooncakeConnectorV2", "kv_both"),
    ],
)
def test_glm54_multi_preserves_child_roles_and_pd_validation(pd_name, pd_role):
    value = config()
    children = [
        {
            "kv_connector": "AscendStoreConnector",
            "kv_role": "kv_both",
            "kv_connector_extra_config": {"backend": "memcache", "use_layerwise": True},
        },
        {"kv_connector": pd_name, "kv_role": pd_role},
    ]
    value.kv_transfer_config = SimpleNamespace(
        kv_connector="MultiConnector", kv_role="kv_both", kv_connector_extra_config={"connectors": children}
    )
    if pd_role == "kv_both":
        with pytest.raises(ValueError, match="exactly one KV transfer role"):
            validate_glm54_config(value)
    else:
        assert validate_glm54_config(value) == LoopConfig(2, 4, 128)


@pytest.mark.parametrize("dp_size", [1, 2])
@pytest.mark.parametrize("cache_dtype", ["fp8", "int8"])
@pytest.mark.parametrize("enable_eplb", [False, True])
def test_decode_graph_with_mtp_and_c8_cache_is_accepted(dp_size, cache_dtype, enable_eplb):
    value = config()
    value.parallel_config.tensor_parallel_size = 4
    value.parallel_config.data_parallel_size = dp_size
    value.parallel_config.enable_expert_parallel = True
    value.parallel_config.enable_eplb = enable_eplb
    value.model_config.enforce_eager = False
    value.compilation_config.cudagraph_mode = CUDAGraphMode.FULL_DECODE_ONLY
    value.cache_config.cache_dtype = cache_dtype
    value.speculative_config = SimpleNamespace(method="mtp")
    assert validate_glm54_config(value) == LoopConfig(2, 4, 128)


@pytest.mark.parametrize("connector", ["MooncakePullConnector", "MooncakeConnectorV2"])
@pytest.mark.parametrize("cache_dtype", ["auto", "bfloat16", "fp8", "int8"])
@pytest.mark.parametrize(("producer", "consumer"), [(True, False), (False, True)])
def test_pd_accepts_mooncake_and_c8_cache_dtypes(connector, cache_dtype, producer, consumer):
    value = config()
    value.cache_config.cache_dtype = cache_dtype
    value.kv_transfer_config = SimpleNamespace(
        kv_connector=connector,
        kv_connector_extra_config={"use_layerwise": False},
        is_kv_producer=producer,
        is_kv_consumer=consumer,
    )

    assert validate_glm54_config(value) == LoopConfig(2, 4, 128)


def test_pd_accepts_a5_fp8_layerwise_v2():
    value = config()
    value.cache_config.cache_dtype = "fp8"
    value.kv_transfer_config = SimpleNamespace(
        kv_connector="MooncakeConnectorV2",
        kv_connector_extra_config={"use_layerwise": True},
        is_kv_producer=True,
        is_kv_consumer=False,
    )

    assert validate_glm54_config(value) == LoopConfig(2, 4, 128)


@pytest.mark.parametrize(("producer", "consumer"), [(True, True), (False, False)])
def test_pd_rejects_ambiguous_transfer_role(producer, consumer):
    value = config()
    value.cache_config.cache_dtype = "int8"
    value.kv_transfer_config = SimpleNamespace(
        kv_connector="MooncakeConnectorV2",
        kv_connector_extra_config={"use_layerwise": False},
        is_kv_producer=producer,
        is_kv_consumer=consumer,
    )

    with pytest.raises(ValueError, match="exactly one KV transfer role"):
        validate_glm54_config(value)


def test_moe_dispatcher_tracks_invocations_without_duplicating_physical_layers():
    names = [f"model.layers.{index}.mlp.experts" for index in range(1, 6)]
    compilation = SimpleNamespace(static_all_moe_layers=["other.model.layers.0.mlp.experts", *names])
    expand_loop_moe_calls(compilation, 1, LoopConfig(2, 4, 128))
    assert compilation.static_all_moe_layers == [
        "other.model.layers.0.mlp.experts",
        names[0],
        names[1],
        names[2],
        names[1],
        names[2],
        names[3],
        names[4],
    ]
    assert len(set(compilation.static_all_moe_layers[1:])) == 5


def test_loop_cache_owns_no_weights_and_has_a_separate_allocation_identity():
    class Source(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(4))
            self.impl = SimpleNamespace()
            self.qk_rope_head_dim = 64
            self.layer_name = "model.layers.2.attn"

        def get_kv_cache_spec(self, config):
            return AscendMLAAttentionSpec(block_size=128, num_kv_heads=1, head_size=576, dtype=torch.bfloat16)

        def get_attn_backend(self):
            return "physical-backend"

    source = Source()
    value = SimpleNamespace(compilation_config=SimpleNamespace(static_forward_context={}))
    cache = LoopKVCache(source, "model.layers.2.loop_kv", 128, value)
    cache.process_weights_after_loading()
    cache.process_weights_after_loading(torch.bfloat16)
    assert list(cache.parameters()) == []
    spec = cache.get_kv_cache_spec(value)
    assert isinstance(spec, Glm54WindowCacheSpec)
    assert spec.sliding_window == 128
    assert spec.page_size_bytes == 128 * 576 * 2
    assert cache.qk_rope_head_dim == 64
    assert value.compilation_config.static_forward_context[cache.layer_name] is cache
    work_buffer = torch.tensor([[1, 7]])
    source.impl.topk_indices_buffer = work_buffer
    assert cache.impl.topk_indices_buffer is work_buffer
    assert spec.source_layer_index == 2


def test_existing_sfa_routes_reuse_with_model_rope_without_overwriting_metadata():
    impl = AscendSFAImpl.__new__(AscendSFAImpl)
    impl._parallel_o_proj = None
    cos, sin = torch.arange(4), torch.arange(4) + 10
    impl.position_rope = (cos, sin)
    metadata = SimpleNamespace(num_input_tokens=2, cos=None, sin=None)
    hidden = torch.ones(2, 3)
    cache = (torch.empty(4),)
    output = torch.empty_like(hidden)

    def attend(layer_name, actual_hidden, actual_cache, actual_metadata, result):
        assert actual_hidden is hidden and actual_cache is cache
        torch.testing.assert_close(actual_metadata.cos, cos[:2])
        torch.testing.assert_close(actual_metadata.sin, sin[:2])
        return result.copy_(actual_hidden)

    impl._forward_impl = attend
    assert impl.forward("layer", hidden, cache, metadata, output) is output
    torch.testing.assert_close(output, hidden)
    assert metadata.cos is None and metadata.sin is None


def test_single_token_sequence_parallel_restores_live_row_between_layers(monkeypatch):
    live_hidden = torch.tensor([[2.0, 3.0]])
    live_residual = torch.tensor([[5.0, 7.0]])
    padding = torch.zeros_like(live_hidden)

    class ShardedLayer(nn.Module):
        use_sequence_parallel_moe = True

        def forward(self, positions, hidden, residual, scaling):
            return padding, padding

    class NextLayer(nn.Module):
        use_sequence_parallel_moe = False

        def forward(self, positions, hidden, residual, scaling):
            torch.testing.assert_close(hidden, live_hidden)
            torch.testing.assert_close(residual, live_residual)
            return hidden, residual

    model = Glm54DummyModel.__new__(Glm54DummyModel)
    nn.Module.__init__(model)
    model.layers = nn.ModuleList([ShardedLayer(), NextLayer()])
    gathered = torch.cat((torch.cat((live_hidden, live_residual), dim=-1), torch.zeros(1, 4)))
    all_gather = Mock(return_value=gathered)
    monkeypatch.setattr(glm54_model, "tensor_model_parallel_all_gather", all_gather)

    model._run_layers(torch.arange(1), live_hidden, None, 0, 2)

    states, dim = all_gather.call_args.args
    assert dim == 0
    torch.testing.assert_close(states, torch.zeros(1, 4))


class PhysicalLayer(nn.Module):
    """Stands in for a decoder layer, keeping the attention attributes GLM-5.4 reads."""

    def __init__(self, *, vllm_config, prefix, topk_indices_buffer, index_group_builder):
        super().__init__()
        self.hidden_size, self.use_mha, self.use_sequence_parallel_moe = 4, False, False
        self.routed_scaling_factor = 1.0
        self.mlp = nn.Linear(4, 4, bias=False)
        self.input_layernorm = nn.Identity()
        self.post_attention_layernorm = nn.Identity()
        self.self_attn = nn.Module()
        wrapper = nn.Module()
        wrapper.hidden_size, wrapper.output_token_shard_size = 4, 1
        attention = nn.Module()
        attention.layer_name = f"{prefix}.self_attn.attn"
        attention.impl = AscendSFAImpl.__new__(AscendSFAImpl)
        attention.impl.topk_indices_buffer = topk_indices_buffer
        attention.impl.index_group_builder = index_group_builder
        wrapper.mla_attn = attention
        self.self_attn.mla_attn = wrapper
        vllm_config.compilation_config.static_forward_context[attention.layer_name] = attention
        vllm_config.compilation_config.static_all_moe_layers.append(f"{prefix}.mlp.experts")


class ComputingLayer(PhysicalLayer):
    """A stand-in layer whose output depends on its slot, so a cycle run in the wrong place shows."""

    def __init__(self, *, prefix, **kwargs):
        super().__init__(prefix=prefix, **kwargs)
        self.layer_idx = extract_layer_index(prefix)

    def forward(self, positions, hidden, residual, scaling):
        inputs = hidden if residual is None else hidden + residual
        return self.mlp(inputs) * (self.layer_idx + 1), inputs


class Norm(nn.Module):
    """A stand-in for the final norm that folds the residual stream like upstream's."""

    def forward(self, hidden, residual=None):
        return hidden if residual is None else (hidden + residual, residual)


def loop_model_config(prelude, loop_layers, cycles, coda, indexer_types=None):
    """A model with ``prelude + cycles * loop_layers + coda`` execution slots."""
    value = config()
    text = value.model_config.hf_config
    text.loop_prelude_layers, text.loop_layers, text.loop_cycles, text.loop_coda_layers = (
        prelude,
        loop_layers,
        cycles,
        coda,
    )
    text.loop_swa_window, text.num_hidden_layers = 128, prelude + loop_layers + coda
    text.hidden_size, text.vocab_size, text.index_topk = 4, 8, 2
    text.rms_norm_eps = 1e-5
    text.indexer_types = ["full"] * text.num_hidden_layers if indexer_types is None else indexer_types
    value.attention_config = SimpleNamespace(hisparse_config=None)
    value.scheduler_config = SimpleNamespace(max_num_batched_tokens=8, max_num_seqs=2)
    value.parallel_config.enable_eplb = False
    value.parallel_config.eplb_config = SimpleNamespace(num_redundant_experts=0)
    value.compilation_config.static_forward_context = {}
    value.compilation_config.static_all_moe_layers = []
    return value


def expanded_slots_config(hisparse=False):
    """A dummy model with 8 execution slots and one shared indexer after each full one."""
    value = loop_model_config(2, 2, 2, 2, ["full", "shared"] * 3)
    value.attention_config = SimpleNamespace(hisparse_config=object() if hisparse else None)
    if hisparse:
        value.cache_config.cache_dtype = "fp8"
    return value


def build_model_on_cpu(monkeypatch, pp_rank=0, pp_size=1, layer=PhysicalLayer, norm=nn.Identity):
    monkeypatch.setattr(glm54_model, "DeepseekV2DecoderLayer", layer)
    monkeypatch.setattr(
        parallel_state, "get_pp_group", lambda: SimpleNamespace(rank_in_group=pp_rank, world_size=pp_size)
    )
    monkeypatch.setattr(offloader, "get_offloader", lambda: SimpleNamespace(wrap_modules=list))
    monkeypatch.setattr(deepseek_v2, "current_platform", SimpleNamespace(device_type="cpu"))
    monkeypatch.setattr(deepseek_v2, "VocabParallelEmbedding", lambda *args, **kwargs: nn.Identity())
    monkeypatch.setattr(deepseek_v2, "get_fused_shared_expert_layers", lambda *args, **kwargs: [])
    monkeypatch.setattr(deepseek_v2, "RMSNorm", lambda *args, **kwargs: norm())


@pytest.mark.parametrize("hisparse", [False, True])
def test_expanded_slots_share_weights_and_keep_one_topk_buffer_per_anchor(monkeypatch, hisparse):
    value = expanded_slots_config(hisparse)
    build_model_on_cpu(monkeypatch)
    model = Glm54DummyModel(vllm_config=value, prefix="model")
    assert len(model.layers) == 8
    assert model.layers[4].mlp is model.layers[2].mlp
    assert model.layers[5].mlp is model.layers[3].mlp
    assert model.layers[4].input_layernorm is model.layers[2].input_layernorm
    assert len(list(model.layers.parameters())) == 6
    implementations = model.attention_impls
    assert implementations[2] is not implementations[4]
    assert model.layers[4].self_attn.mla_attn.skip_topk
    assert implementations[4].skip_topk and not implementations[4].has_indexer
    assert implementations[2].topk_indices_buffer is implementations[3].topk_indices_buffer
    assert implementations[4].topk_indices_buffer is implementations[2].topk_indices_buffer
    assert implementations[5].topk_indices_buffer is implementations[2].topk_indices_buffer
    if hisparse:
        group_builder = implementations[2].index_group_builder
        assert group_builder.logical_topk_indices is implementations[2].topk_indices_buffer
        assert group_builder is implementations[3].index_group_builder
        assert group_builder is not implementations[6].index_group_builder
    implementations[2].topk_indices_buffer.fill_(2)
    implementations[6].topk_indices_buffer.fill_(9)
    assert torch.all(implementations[4].topk_indices_buffer == 2)
    assert value.compilation_config.static_all_moe_layers == [
        f"model.layers.{index}.mlp.experts" for index in (0, 1, 2, 3, 2, 3, 6, 7)
    ]


@pytest.mark.parametrize("fail_second_pass", [False, True])
def test_loop_reuses_layers_materializes_residuals_and_clears_step_state(fail_second_pass):
    model = Glm54DummyModel.__new__(Glm54DummyModel)
    nn.Module.__init__(model)
    model.loop_config = LoopConfig(2, 4, 128)
    model.loop_layout = Glm54Layout(2, 2, 2, 6)
    model.start_layer, model.end_layer = 0, 8
    model.attention_impls = [SimpleNamespace(position_rope=None) for _ in range(8)]
    model.rope_axes = torch.tensor([0, 1])
    model.rope_frequency = torch.tensor([1.0, 0.01])
    calls = []

    class Layer(nn.Module):
        def __init__(self, index, slot):
            super().__init__()
            self.index = index
            self.slot = slot
            self.use_sequence_parallel_moe = False

        def forward(self, positions, hidden, residual, scaling):
            assert model.attention_impls[self.slot].position_rope is not None
            calls.append((self.index, id(self)))
            if fail_second_pass and self.slot == 5:
                raise RuntimeError("interrupted loop")
            inputs = hidden if residual is None else hidden + residual
            return torch.full_like(inputs, self.index + 1), inputs

    class Norm(nn.Module):
        def forward(self, hidden, residual=None):
            return hidden if residual is None else (hidden + residual, residual)

    model.layers = nn.ModuleList(Layer(index, slot) for slot, index in enumerate([0, 1, 2, 3, 2, 3, 4, 5]))
    model.damp_gates = nn.ModuleList(DampGate(4) for _ in range(2))
    for gate in model.damp_gates:
        with torch.no_grad():
            gate.proj.weight.zero_()
            gate.proj.bias.zero_()
    model.norm = Norm()
    inputs = torch.randn(3, 4)
    if fail_second_pass:
        with pytest.raises(RuntimeError, match="interrupted loop"):
            model.forward(None, torch.arange(3), inputs_embeds=inputs)
    else:
        output = model.forward(None, torch.arange(3), inputs_embeds=inputs)
        assert [index for index, _ in calls] == [0, 1, 2, 3, 2, 3, 4, 5]
        assert calls[2] != calls[4] and calls[3] != calls[5]
        torch.testing.assert_close(output, inputs + 21)
    assert all(impl.position_rope is None for impl in model.attention_impls)


def test_cycle_input_is_preserved_when_decoder_updates_its_input_in_place():
    model = Glm54DummyModel.__new__(Glm54DummyModel)
    nn.Module.__init__(model)
    model.loop_config = LoopConfig(0, 1, 128)
    model.loop_layout = Glm54Layout(0, 1, 2, 1)
    model.start_layer, model.end_layer = 0, 2

    class Layer(nn.Module):
        use_sequence_parallel_moe = False

        def forward(self, positions, hidden, residual, scaling):
            return hidden.add_(2), None

    model.layers = nn.ModuleList([Layer(), Layer()])
    model.damp_gates = nn.ModuleList(DampGate(4) for _ in range(2))
    for gate in model.damp_gates:
        nn.init.zeros_(gate.proj.weight)
        nn.init.zeros_(gate.proj.bias)
    model.norm = nn.Identity()
    inputs = torch.randn(3, 4)
    saved = inputs.clone()
    output = model.forward(None, torch.arange(3), inputs_embeds=inputs)
    torch.testing.assert_close(output, saved + 2)
    torch.testing.assert_close(inputs, saved)


def test_decode_graph_preserves_python_loop_execution(monkeypatch):
    value = config()
    text = value.model_config.hf_config
    text.hidden_size = 4
    text.vocab_size = 8
    text.model_type = "glm_loop"
    text.rms_norm_eps = 1e-5
    text.index_topk = 2
    text.indexer_types = ["full"] * text.num_hidden_layers
    value.scheduler_config = SimpleNamespace(max_num_batched_tokens=16)
    value.model_config.enforce_eager = False
    value.parallel_config.enable_eplb = False
    value.parallel_config.eplb_config = SimpleNamespace(num_redundant_experts=0)
    value.compilation_config.mode = CompilationMode.VLLM_COMPILE
    value.compilation_config.cudagraph_mode = CUDAGraphMode.FULL_DECODE_ONLY
    value.compilation_config.static_all_moe_layers = []
    value.speculative_config = SimpleNamespace(method="mtp")

    # Keep construction on CPU while exercising the inherited compile wrapper.
    monkeypatch.setattr(deepseek_v2, "current_platform", SimpleNamespace(device_type="cpu"))
    monkeypatch.setattr(deepseek_v2, "get_pp_group", lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True))
    monkeypatch.setattr(deepseek_v2, "VocabParallelEmbedding", lambda *args, **kwargs: nn.Identity())
    monkeypatch.setattr(deepseek_v2, "make_layers", lambda *args, **kwargs: (0, 0, nn.ModuleList()))
    monkeypatch.setattr(deepseek_v2, "get_fused_shared_expert_layers", lambda *args, **kwargs: [])
    monkeypatch.setattr(deepseek_v2, "RMSNorm", lambda *args, **kwargs: nn.Identity())
    monkeypatch.setattr(glm54_model, "validate_glm54_config", lambda _: LoopConfig(0, 0, 128))
    compile_init = Mock(side_effect=AssertionError("Python attention state must not be traced by Dynamo"))
    monkeypatch.setattr(TorchCompileWithNoGuardsWrapper, "__init__", compile_init)

    model = Glm54DummyModel(vllm_config=value)
    model.loop_layout = Glm54Layout(0, 0, 2, 0)
    compile_init.assert_not_called()
    inputs = torch.randn(6, 4)
    positions = torch.arange(6).repeat(3, 1)
    torch.testing.assert_close(model(None, positions, inputs_embeds=inputs), inputs)
    assert value.compilation_config.cudagraph_mode == CUDAGraphMode.FULL_DECODE_ONLY


@pytest.mark.parametrize("partition", ["2,6", "6,2", "2,4,2", "1,1,4,2", "1,6,1", "1,1,6", "7,1", "1,7"])
def test_pipeline_stages_hand_off_the_state_the_next_stage_consumes(partition):
    class Layer(nn.Module):
        use_sequence_parallel_moe = False

        def __init__(self, index):
            super().__init__()
            self.index = index

        def forward(self, positions, hidden, residual, scaling):
            inputs = hidden if residual is None else hidden + residual
            return torch.full_like(inputs, self.index + 1), inputs

    class Norm(nn.Module):
        def forward(self, hidden, residual=None):
            return hidden if residual is None else (hidden + residual, residual)

    def build(start, end):
        model = Glm54DummyModel.__new__(Glm54DummyModel)
        nn.Module.__init__(model)
        model.loop_layout = Glm54Layout(2, 2, 2, 6)
        model.start_layer, model.end_layer = start, end
        model.layers = nn.ModuleList(Layer(index) for index in [0, 1, 2, 3, 2, 3, 4, 5])
        model.damp_gates = nn.ModuleList(DampGate(4) for _ in range(2))
        for gate in model.damp_gates:
            nn.init.zeros_(gate.proj.weight)
            nn.init.zeros_(gate.proj.bias)
        model.norm = Norm()
        return model

    inputs, positions = torch.randn(3, 4), torch.arange(3)
    reference = build(0, 8)
    expected = reference.forward(None, positions, inputs_embeds=inputs)
    torch.testing.assert_close(expected, inputs + 21)
    sizes = [int(size) for size in partition.split(",")]
    starts = [sum(sizes[:index]) for index in range(len(sizes))]
    state = None
    for start, size in zip(starts, sizes):
        stage = build(start, start + size)
        output = stage.forward(
            None, positions, intermediate_tensors=state, inputs_embeds=inputs if start == 0 else None
        )
        if start + size < 8:
            assert isinstance(output, IntermediateTensors)
            assert sorted(output.tensors) == sorted(glm54_handoff_keys(reference.loop_layout, start + size))
            state = output
    assert isinstance(output, torch.Tensor)
    torch.testing.assert_close(output, expected)


@pytest.mark.parametrize(
    ("rank", "owned", "first", "last", "keys", "moe_calls"),
    [
        (0, (0, 2), True, False, ["hidden_states", "residual"], (0, 1)),
        (1, (2, 6), False, False, ["hidden_states"], (2, 3, 2, 3)),
        (2, (6, 8), False, True, ["hidden_states"], (6, 7)),
    ],
)
def test_pipeline_stage_builds_only_its_own_layers(monkeypatch, rank, owned, first, last, keys, moe_calls):
    value = expanded_slots_config()
    value.parallel_config.pipeline_parallel_size = 3
    monkeypatch.setattr(vllm_envs, "VLLM_PP_LAYER_PARTITION", "2,4,2")
    build_model_on_cpu(monkeypatch, pp_rank=rank, pp_size=3)
    model = Glm54DummyModel(vllm_config=value, prefix="model")
    assert (model.start_layer, model.end_layer) == owned
    assert [isinstance(layer, PPMissingLayer) for layer in model.layers] == [
        not owned[0] <= slot < owned[1] for slot in range(8)
    ]
    assert isinstance(model.embed_tokens, PPMissingLayer) is not first
    assert isinstance(model.norm, PPMissingLayer) is not last
    # Every stage starts on its full-indexer layer, whose top-k buffer the shared layers reuse.
    implementations = model.attention_impls
    assert len(implementations) == owned[1] - owned[0]
    assert len({id(impl.topk_indices_buffer) for impl in implementations}) == 1
    context = value.compilation_config.static_forward_context
    assert {int(name.split(".")[2]) for name in context} == set(range(*owned))
    tensors = model.make_empty_intermediate_tensors(3, torch.float32, "cpu").tensors
    assert list(tensors) == keys and all(tensor.shape == (3, 4) for tensor in tensors.values())
    assert value.compilation_config.static_all_moe_layers == [f"model.layers.{slot}.mlp.experts" for slot in moe_calls]


def test_stage_plans_give_each_stage_whole_cycles_of_the_loop():
    layout = Glm54Layout(26, 28, 2, 78)
    first = Glm54StagePlan((0, 0), (0, 16), (0, 0), 2, 0, 1)
    second = Glm54StagePlan((0, 0), (16, 28), (0, 0), 2, 1, 1)
    prelude, coda = Glm54StagePlan((0, 26), None, (0, 0), 2, 0, 1), Glm54StagePlan((0, 0), None, (82, 106), 2, 0, 1)
    assert glm54_stage_plans(layout, [26, 32, 24, 24]) == [prelude, first, second, coda]
    # Slots are counted in execution order, so the prelude may share the loop's first layers ...
    assert glm54_stage_plans(layout, [34, 24, 24, 24]) == [
        Glm54StagePlan((0, 26), (0, 4), (0, 0), 3, 0, 0),
        Glm54StagePlan((0, 0), (4, 16), (0, 0), 3, 1, 0),
        Glm54StagePlan((0, 0), (16, 28), (0, 0), 3, 2, 0),
        Glm54StagePlan((0, 0), None, (82, 106), 3, 0, 0),
    ]
    # ... and the last stage sharing the loop may run the coda.
    assert glm54_stage_plans(layout, [26, 32, 48]) == [
        prelude,
        first,
        Glm54StagePlan((0, 0), (16, 28), (82, 106), 2, 1, 1),
    ]
    assert first.slots(layout) == (*range(26, 42), *range(54, 70))
    assert second.slots(layout) == (*range(42, 54), *range(70, 82))
    assert [glm54_handoff_keys(layout, cut) for cut in (26, 42, 82)] == [
        ["hidden_states"],
        ["hidden_states", "residual", "cycle_input"],
        ["hidden_states"],
    ]
    with pytest.raises(ValueError, match="stage 0 runs 1 of the 56 loop executions"):
        glm54_stage_plans(layout, [27, 79])
    with pytest.raises(ValueError, match=r"Pipeline partition \[26, 32, 24\] does not cover the 106 execution slots"):
        glm54_stage_plans(layout, [26, 32, 24])


@pytest.mark.parametrize(
    ("rank", "owned", "first", "last", "keys", "moe_calls", "regions"),
    [
        (0, (0, 2), True, False, ["hidden_states", "residual"], (0, 1), ((0, 2), None, (0, 0), 0)),
        (1, (2, 8), False, False, ["hidden_states"], (2, 3, 2, 3), ((0, 0), (0, 2), (0, 0), 0)),
        (
            2,
            (4, 10),
            False,
            False,
            ["hidden_states", "residual", "cycle_input"],
            (4, 5, 4, 5),
            ((0, 0), (2, 4), (0, 0), 1),
        ),
        (3, (10, 12), False, True, ["hidden_states"], (10, 11), ((0, 0), None, (10, 12), 0)),
    ],
)
def test_stages_that_share_the_loop_build_both_cycles_of_their_loop_layers(
    monkeypatch, rank, owned, first, last, keys, moe_calls, regions
):
    value = loop_model_config(2, 4, 2, 2)
    value.parallel_config.pipeline_parallel_size = 4
    monkeypatch.setattr(vllm_envs, "VLLM_PP_LAYER_PARTITION", "2,4,4,2")
    build_model_on_cpu(monkeypatch, pp_rank=rank, pp_size=4)
    model = Glm54DummyModel(vllm_config=value, prefix="model")
    prelude, loop, coda, loop_index = regions
    plan = Glm54StagePlan(prelude, loop, coda, 2, loop_index, 1)
    # Only the stages that enter the loop leave the ordinary forward.
    assert model.stage_plan == (plan if loop is not None else None)
    assert (model.start_layer, model.end_layer) == owned
    built = [slot for slot, layer in enumerate(model.layers) if not isinstance(layer, PPMissingLayer)]
    assert built == list(plan.slots(model.loop_layout))
    if loop is not None:
        for layer in range(*loop):
            # The second cycle reuses this stage's own first-cycle layers.
            assert model.layers[6 + layer].mlp is model.layers[2 + layer].mlp
    assert isinstance(model.embed_tokens, PPMissingLayer) is not first
    assert isinstance(model.norm, PPMissingLayer) is not last
    assert len(model.attention_impls) == len(built)
    context = value.compilation_config.static_forward_context
    assert {int(name.split(".")[2]) for name in context} == set(built)
    tensors = model.make_empty_intermediate_tensors(3, torch.float32, "cpu").tensors
    assert list(tensors) == keys and all(tensor.shape == (3, 4) for tensor in tensors.values())
    assert value.compilation_config.static_all_moe_layers == [f"model.layers.{slot}.mlp.experts" for slot in moe_calls]


def indexer_group_config():
    """Eight slots: two prelude layers, four loop layers of which the first selects for the other three."""
    value = loop_model_config(2, 4, 2, 2, ["full", "full", "full", "shared", "shared", "shared", "full", "full"])
    value.parallel_config.pipeline_parallel_size = 4
    return value


def test_a_stage_starting_inside_an_indexer_group_receives_the_groups_table(monkeypatch):
    value = indexer_group_config()
    monkeypatch.setattr(vllm_envs, "VLLM_PP_LAYER_PARTITION", "2,4,4,2")
    tables = []
    for rank in range(4):
        build_model_on_cpu(monkeypatch, pp_rank=rank, pp_size=4)
        model = Glm54DummyModel(vllm_config=value, prefix="model")
        # Loop layers 2 and 3 of the first cycle, which the cut separates from their indexer.
        readers = [model.layers[slot] for slot in (4, 5) if not isinstance(model.layers[slot], PPMissingLayer)]
        buffer = readers[0].self_attn.mla_attn.mla_attn.impl.topk_indices_buffer if readers else None
        assert all(layer.self_attn.mla_attn.mla_attn.impl.topk_indices_buffer is buffer for layer in readers)
        tables.append((model, buffer))
    first, second = tables[1][0], tables[2][0]
    # The stage before the cut sends the table its full indexer selected; the stage after it
    # owns a buffer for that table, shared by the layers of both cycles that read it.
    assert first.inbound_topk is None
    assert first.outbound_topk is first.layers[2].self_attn.mla_attn.mla_attn.impl.topk_indices_buffer
    assert second.inbound_topk is tables[2][1]
    assert second.outbound_topk is None
    assert second.inbound_topk is not first.outbound_topk
    assert second.inbound_topk.shape == (8, 2) and not second.inbound_topk.any()
    assert tables[0][0].inbound_topk is tables[3][0].inbound_topk is None
    assert tables[0][0].outbound_topk is tables[3][0].outbound_topk is None


class TableLayer(ComputingLayer):
    """A stand-in whose output depends on the top-k table its slot reads; full indexers select one."""

    selects: dict[int, bool] = {}
    # Every slot with its own full indexer selects; a stage before the cut is then the only writer.

    def forward(self, positions, hidden, residual, scaling):
        inputs = hidden if residual is None else hidden + residual
        output = self.mlp(inputs) * (self.layer_idx + 1)
        table = self.self_attn.mla_attn.mla_attn.impl.topk_indices_buffer
        if TableLayer.selects.get(self.layer_idx, False):
            table[: hidden.shape[0]].fill_(self.layer_idx)
        return output + table[: hidden.shape[0], :1].to(output.dtype), inputs


def test_a_cut_inside_an_indexer_group_sends_the_groups_table_with_the_hand_off(monkeypatch):
    inputs, positions = torch.randn(3, 4), torch.arange(3)
    value = indexer_group_config()
    TableLayer.selects = {slot: slot in (0, 1, 2, 10, 11) for slot in range(12)}
    monkeypatch.setattr(glm54_model.Glm54LaterCycleLayer, "forward", TableLayer.forward)
    monkeypatch.setattr(vllm_envs, "VLLM_PP_LAYER_PARTITION", None)
    whole = indexer_group_config()
    whole.parallel_config.pipeline_parallel_size = 1
    build_model_on_cpu(monkeypatch, layer=TableLayer, norm=Norm)
    reference = Glm54DummyModel(vllm_config=whole, prefix="model")
    expected = reference.forward(None, positions, inputs_embeds=inputs)

    monkeypatch.setattr(vllm_envs, "VLLM_PP_LAYER_PARTITION", "2,4,4,2")
    stages = []
    for rank in range(4):
        build_model_on_cpu(monkeypatch, layer=TableLayer, norm=Norm, pp_rank=rank, pp_size=4)
        stage = Glm54DummyModel(vllm_config=value, prefix="model")
        stage.load_state_dict(reference.state_dict(), strict=False)
        stages.append(stage)

    pipeline = ThreadPipeline(4)
    monkeypatch.setattr(parallel_state, "get_pp_group", pipeline.group)
    monkeypatch.setattr(parallel_state, "get_tp_group", lambda: None)
    monkeypatch.setattr(glm54_model, "enable_sp", lambda config: False)
    outputs: list = []
    errors: list = []

    def run(rank):
        try:
            pipeline.rank.value = rank
            state = HandOff(pipeline.wires[(rank - 1, rank)]) if rank else None
            output = stages[rank].forward(
                None, positions, intermediate_tensors=state, inputs_embeds=inputs if rank == 0 else None
            )
            if rank < 3:
                pipeline.pass_on(output.tensors, rank + 1)
            else:
                outputs.append(output)
        except BaseException as err:
            errors.append(err)
            pipeline.abort()

    threads = [threading.Thread(target=run, args=(rank,)) for rank in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)
    assert not errors, errors[0]
    torch.testing.assert_close(outputs[0], expected)
    # The table travels once per microbatch, as a message right after the first cycle's hand-off.
    assert sorted(pipeline.sent) == [
        (0, 1, ["hidden_states"]),
        (1, 2, ["cycle_input", "hidden_states", "residual"]),
        (1, 2, ["hidden_states", "residual"]),
        (1, 2, ["topk_indices"]),
        (2, 1, ["cycle_input"]),
        (2, 3, ["hidden_states"]),
    ]
    sent = stages[1].outbound_topk
    torch.testing.assert_close(sent[:3], torch.full((3, 2), 2, dtype=sent.dtype))


class Wire:
    """A rendezvous between two directions' calls, kept in order like a point-to-point channel.

    As with HCCL, a message is taken when the peer asks for it: a send returns once its own
    message has been taken, a posted send returns at once, and a posted receive returns at once
    and is waited for later. What is asked for first is answered first, and what is sent first
    is taken first, whichever threads make the calls.
    """

    def __init__(self):
        self.lock = threading.Lock()
        self.messages: collections.deque = collections.deque()  # sent and not yet asked for: (tensors, taken, notice)
        self.places: collections.deque = collections.deque()  # asked for and not yet sent
        self.history = []  # what went each way, in order, for the error message
        self.label = None  # "0>1": set by the pipeline, for the error message

    def send(self, tensors, wait=True, notice=False):
        taken = threading.Event()
        kind = "notice" if notice else "microbatch"
        with self.lock:
            self.history.append(("sent", kind))
            if self.places:
                place = self.places.popleft()
                place["tensors"], place["notice"] = tensors, notice
                place["filled"].set()
                taken.set()
            else:
                self.messages.append((tensors, taken, notice))
        if wait:
            assert taken.wait(timeout=30), "the next stage never asked for this message"
        return taken

    def ask(self):
        """Takes what was sent first, or leaves a place for it: ``(tensors, notice, None)`` or a ``place``."""
        with self.lock:
            if self.messages:
                tensors, taken, notice = self.messages.popleft()
                taken.set()
                return tensors, notice, None
            self.places.append(place := {"filled": threading.Event()})
            return None, None, place

    @staticmethod
    def filled(place):
        assert place["filled"].wait(timeout=30), "the previous stage never sent this message"
        return place["tensors"], place["notice"]

    def receive(self, notice=False):
        # As on the hardware, a notice and a microbatch are read from one stream in order, but
        # only by the reader meant for them: taking the other kind is a protocol error.
        tensors, is_notice, place = self.ask()
        if place is not None:
            tensors, is_notice = self.filled(place)
        self.history.append(("took", "notice" if is_notice else "microbatch"))
        if is_notice != notice and os.environ.get("GLM54_TEST_WIRE_LOG"):
            with open(os.environ["GLM54_TEST_WIRE_LOG"], "a") as handle:
                handle.write(
                    f"wire {self.label}: {self.history[-12:]}; taken as {'notice' if notice else 'microbatch'}\n"
                )
        assert is_notice == notice, "the previous stage sent a {} where a {} was expected".format(
            "notice" if is_notice else "microbatch", "notice" if notice else "microbatch"
        )
        return tensors


class ThreadPipeline:
    """Carries the send and receive calls of stages that run in parallel threads."""

    def __init__(self, size):
        self.wires = {(src, dst): Wire() for src in range(size) for dst in range(size) if src != dst}
        for (src, dst), wire in self.wires.items():
            wire.label = f"{src}>{dst}"
        self.sent = []
        self.rank = threading.local()

    def group(self):
        rank, wires = self.rank.value, self.wires

        def send(tensors, dst, wait=True, notice=False, **kwargs):
            self.sent.append((rank, dst, sorted(tensors)))
            return wires[(rank, dst)].send(tensors, wait=wait, notice=notice)

        return SimpleNamespace(
            send_tensor_dict=lambda tensors, dst, **kwargs: send(tensors, dst, **kwargs),
            isend_tensor_dict=lambda tensors, dst, **kwargs: send(tensors, dst, wait=False, **kwargs),
            recv_tensor_dict=lambda src, **kwargs: wires[(src, rank)].receive(notice=False),
            isend_object=lambda obj, dst: send(obj, dst, wait=False, notice=True),
            recv_object=lambda src: wires[(src, rank)].receive(notice=True),
        )

    def bare(self):
        """A stage's side of moving one tensor without metadata, as the loop's gate goes."""
        pipeline = self

        class Posted:
            """A posted call: ``wait`` returns once the other stage has matched it."""

            def __init__(self, done):
                self.done = done

            def wait(self):
                assert self.done(), "the other stage never matched this tensor"

        def receive(group, buffer, src):
            # A posted receive: the asking stage's own thread takes its place in the wire's order at once
            # and the buffer is filled when the tensor has come, which ``wait`` waits for.
            tensors, _, place = pipeline.wires[(src, pipeline.rank.value)].ask()
            if tensors is not None:
                buffer.copy_(tensors["cycle_input"])
                return Posted(lambda: True)

            def done():
                if not place["filled"].wait(timeout=30):
                    return False
                buffer.copy_(place["tensors"]["cycle_input"])
                return True

            return Posted(done)

        def send(group, tensor, dst):
            rank = pipeline.rank.value
            pipeline.sent.append((rank, dst, ["cycle_input"]))
            taken = pipeline.wires[(rank, dst)].send({"cycle_input": tensor}, wait=False)
            return Posted(taken.wait)

        return receive, send

    def pass_on(self, tensors, dst):
        """What the worker does with a stage's return value."""
        rank = self.rank.value
        self.sent.append((rank, dst, sorted(tensors)))
        self.wires[(rank, dst)].send(tensors)

    def abort(self):
        if os.environ.get("GLM54_TEST_WIRE_LOG"):
            with open(os.environ["GLM54_TEST_WIRE_LOG"], "a") as handle:
                for pair, wire in sorted(self.wires.items()):
                    handle.write(f"wire {pair}: {wire.history[-60:]}\n")
        for _ in range(3):
            for wire in self.wires.values():
                with wire.lock:
                    wire.messages.append(({}, threading.Event(), False))
                    for place in list(wire.places):
                        place["tensors"], place["notice"] = {}, False
                        place["filled"].set()


class HandOff:
    """The previous stage's output, received when the forward first reads it, as in the worker."""

    def __init__(self, wire):
        self.wire, self.state = wire, None

    @property
    def tensors(self):
        if self.state is None:
            self.state = self.wire.receive()
        return self.state

    def __getitem__(self, key):
        return self.tensors[key]


@pytest.mark.parametrize(
    ("shape", "partition", "messages"),
    [
        # Prelude | loop layers 0-1 | loop layers 2-3 | coda.
        (
            (2, 4, 2, 2),
            "2,4,4,2",
            [
                (0, 1, ["hidden_states"]),
                (1, 2, ["cycle_input", "hidden_states", "residual"]),
                (1, 2, ["hidden_states", "residual"]),
                (2, 1, ["cycle_input"]),
                (2, 3, ["hidden_states"]),
            ],
        ),
        # Prelude | one loop layer each; the last stage sharing the loop also runs the coda.
        (
            (1, 3, 2, 2),
            "1,2,2,4",
            [
                (0, 1, ["hidden_states"]),
                (1, 2, ["cycle_input", "hidden_states", "residual"]),
                (1, 2, ["hidden_states", "residual"]),
                (2, 3, ["cycle_input", "hidden_states", "residual"]),
                (2, 3, ["hidden_states", "residual"]),
                (3, 1, ["cycle_input"]),
                (3, 2, ["cycle_input"]),
            ],
        ),
        # Three cycles, crossed twice in each.
        (
            (1, 3, 3, 1),
            "1,3,7",
            [
                (0, 1, ["hidden_states"]),
                (1, 2, ["cycle_input", "hidden_states", "residual"]),
                (1, 2, ["hidden_states", "residual"]),
                (1, 2, ["hidden_states", "residual"]),
                (2, 1, ["cycle_input"]),
                (2, 1, ["cycle_input"]),
            ],
        ),
    ],
)
def test_stages_that_share_the_loop_reproduce_the_unsplit_model(monkeypatch, shape, partition, messages):
    inputs, positions = torch.randn(3, 4), torch.arange(3)
    # Later-cycle layers are the first cycle's layers under another name.
    monkeypatch.setattr(glm54_model.Glm54LaterCycleLayer, "forward", ComputingLayer.forward)
    monkeypatch.setattr(vllm_envs, "VLLM_PP_LAYER_PARTITION", None)
    build_model_on_cpu(monkeypatch, layer=ComputingLayer, norm=Norm)
    reference = Glm54DummyModel(vllm_config=loop_model_config(*shape), prefix="model")
    expected = reference.forward(None, positions, inputs_embeds=inputs)

    sizes = [int(size) for size in partition.split(",")]
    value = loop_model_config(*shape)
    value.parallel_config.pipeline_parallel_size = len(sizes)
    monkeypatch.setattr(vllm_envs, "VLLM_PP_LAYER_PARTITION", partition)
    stages = []
    for rank in range(len(sizes)):
        build_model_on_cpu(monkeypatch, layer=ComputingLayer, norm=Norm, pp_rank=rank, pp_size=len(sizes))
        stage = Glm54DummyModel(vllm_config=value, prefix="model")
        stage.load_state_dict(reference.state_dict(), strict=False)
        stages.append(stage)

    pipeline = ThreadPipeline(len(sizes))
    monkeypatch.setattr(parallel_state, "get_pp_group", pipeline.group)
    monkeypatch.setattr(parallel_state, "get_tp_group", lambda: None)
    monkeypatch.setattr(glm54_model, "enable_sp", lambda config: False)
    outputs, errors = [], []

    def run(rank):
        try:
            pipeline.rank.value = rank
            state = HandOff(pipeline.wires[(rank - 1, rank)]) if rank else None
            output = stages[rank].forward(
                None, positions, intermediate_tensors=state, inputs_embeds=inputs if rank == 0 else None
            )
            if rank < len(sizes) - 1:
                pipeline.pass_on(output.tensors, rank + 1)
            else:
                outputs.append(output)
        except BaseException as err:
            errors.append(err)
            pipeline.abort()

    threads = [threading.Thread(target=run, args=(rank,)) for rank in range(len(sizes))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)
    assert not errors, errors[0]
    assert all(not thread.is_alive() for thread in threads)
    assert len(outputs) == 1
    torch.testing.assert_close(outputs[0], expected)
    assert sorted(pipeline.sent) == sorted(messages)


class State(dict):
    """A hand-off the runner built itself, for a forward that takes its input another way."""

    @property
    def tensors(self):
        return self


class Calls(queue.Queue):
    """The engine's queue of calls for one worker."""

    def readable(self):
        return not self.empty()

    def dequeue(self):
        return self.get()


class StageWorker:
    """Stands in for the worker of a loop stage, the way ``NPUWorker`` runs it."""

    def __init__(self, stage, chunks, positions, wire):
        self.stage, self.chunks, self.positions, self.wire = stage, chunks, positions, wire
        # As the real worker sees it: the runner's model is the registered model, the loop pipeline
        # is kept by the model inside it.
        self.registered = SimpleNamespace(model=stage)
        self.loop: LoopStageDriver | None = None
        self.stopped = False
        self.handed, self.sampled, self.events, self.seconds = [], [], [], []

    def stop(self):
        self.stopped = True

    @property
    def pipeline(self):
        return loop_model(self.registered).loop_pipeline

    def execute_model(self, scheduler_output):
        assert self.loop is not None
        return self.loop.execute(scheduler_output)

    def sample_tokens(self, grammar_output):
        assert self.loop is not None
        self.loop.finish_ahead()
        # As the model runner: sampled from the batch its last forward prepared, so that forward
        # must be the second trip of this very step.
        assert self.events[-1] == ("hand", grammar_output.step), (self.events[-4:], grammar_output.step)
        self.sampled.append(grammar_output.step)

    def take_handoff(self):
        return HandOff(self.wire.wires[(self.wire.rank.value - 1, self.wire.rank.value)])

    def blank_handoff(self):
        return State(hidden_states=torch.zeros(3, 4))

    def forward_step(self, scheduler_output, intermediate_tensors, hand_off=True, early=False, second=False):
        chunk = self.chunks[scheduler_output.index]
        if chunk is None:
            return  # as the model runner: a step without tokens does not reach the model
        if second:
            self.seconds.append(scheduler_output.index)
        rank = self.wire.rank.value
        self.events.append(("start" if early else "hand", scheduler_output.index))
        output = self.stage.forward(None, self.positions, intermediate_tensors=intermediate_tensors, inputs_embeds=None)
        if hand_off:
            self.handed.append(scheduler_output.index)
            self.wire.pass_on(output.tensors, rank + 1)


@pytest.mark.parametrize("cut_inside_group", [False, True])
@pytest.mark.parametrize("policy", ["eager", "none", "random", "gaps"])
def test_loop_stages_start_the_next_microbatch_before_finishing_the_current_one(monkeypatch, cut_inside_group, policy):
    """With the engine issuing steps ahead, a loop stage starts the next microbatch's first trip
    before the current microbatch's second trip, and still hands on the step's own microbatch."""
    random.seed(7)
    positions = torch.arange(3)
    # "gaps": steps that bring no tokens between ones that do.
    chunks = [None if policy == "gaps" and step % 3 == 1 else torch.randn(3, 4) for step in range(6)]
    value = indexer_group_config() if cut_inside_group else loop_model_config(2, 4, 2, 2)
    whole = indexer_group_config() if cut_inside_group else loop_model_config(2, 4, 2, 2)
    whole.parallel_config.pipeline_parallel_size = 1
    value.parallel_config.pipeline_parallel_size = 4
    monkeypatch.setenv(glm54_config.LOOP_PIPELINE_ENV, "1")
    layer = ComputingLayer if not cut_inside_group else TableLayer
    if cut_inside_group:
        TableLayer.selects = {slot: slot in (0, 1, 2, 10, 11) for slot in range(12)}
    monkeypatch.setattr(glm54_model.Glm54LaterCycleLayer, "forward", layer.forward)
    monkeypatch.setattr(vllm_envs, "VLLM_PP_LAYER_PARTITION", None)
    build_model_on_cpu(monkeypatch, layer=layer, norm=Norm)
    reference = Glm54DummyModel(vllm_config=whole, prefix="model")
    expected = [reference.forward(None, positions, inputs_embeds=chunk) for chunk in chunks if chunk is not None]

    monkeypatch.setattr(vllm_envs, "VLLM_PP_LAYER_PARTITION", "2,4,4,2")
    stages = []
    for rank in range(4):
        build_model_on_cpu(monkeypatch, layer=layer, norm=Norm, pp_rank=rank, pp_size=4)
        stage = Glm54DummyModel(vllm_config=value, prefix="model")
        stage.load_state_dict(reference.state_dict(), strict=False)
        stages.append(stage)
    # Only the two stages sharing the loop keep a microbatch between steps.
    assert [stage.loop_pipeline is not None for stage in stages] == [False, True, True, False]

    pipeline = ThreadPipeline(4)
    monkeypatch.setattr(parallel_state, "get_pp_group", pipeline.group)
    monkeypatch.setattr(parallel_state, "get_tp_group", lambda: None)
    monkeypatch.setattr(glm54_model, "enable_sp", lambda config: False)

    steps = [
        SimpleNamespace(index=step, total_num_scheduled_tokens=0 if chunk is None else 3)
        for step, chunk in enumerate(chunks)
    ]
    grammars = [SimpleNamespace(step=step) for step in range(len(chunks))]
    queues = [Calls() for _ in stages]
    workers = [StageWorker(stages[rank], chunks, positions, pipeline) for rank in (1, 2)]
    for rank, worker in zip((1, 2), workers):
        worker.loop = LoopStageDriver(
            worker,
            queues[rank],
            lambda tensors, dst: pipeline.group().send_tensor_dict(tensors, dst=dst),
            lambda src: pipeline.group().recv_tensor_dict(src=src),
            first_rank=1,
            rank=rank,
            loop_stages=2,
            post=lambda obj, dst: pipeline.group().isend_object(obj, dst=dst),
            take=lambda src: pipeline.group().recv_object(src=src),
        )
    receive_gate, send_gate = pipeline.bare()
    # The loop's gate goes as a bare tensor: it is posted when the microbatch's first trip runs, on both sides.
    monkeypatch.setattr(glm54_model, "receive_tensor", receive_gate)
    monkeypatch.setattr(glm54_model, "send_tensor", send_gate)
    outputs, errors = [], []

    def plain(rank):
        # The stages before and after the loop run every step in turn, as upstream's worker does.
        try:
            pipeline.rank.value = rank
            for step in steps:
                if step.total_num_scheduled_tokens == 0:
                    continue
                state = None if rank == 0 else HandOff(pipeline.wires[(rank - 1, rank)])
                output = stages[rank].forward(
                    None, positions, intermediate_tensors=state, inputs_embeds=chunks[step.index] if rank == 0 else None
                )
                if rank < 3:
                    pipeline.pass_on(output.tensors, rank + 1)
                else:
                    outputs.append(output)
        except BaseException as err:
            errors.append(err)
            pipeline.abort()

    def serve(rank):
        # The engine's calls for a loop stage, one at a time, as its worker's loop takes them.
        try:
            pipeline.rank.value = rank
            worker = workers[rank - 1]
            while not worker.stopped and (request := queues[rank].dequeue())[0] != "stop":
                method, args, kwargs = request[:3]
                getattr(worker, method)(*args, **kwargs)
        except BaseException as err:
            errors.append(err)
            pipeline.abort()

    def engine():
        try:
            due = 0
            for step in steps:
                for calls in queues:
                    calls.put(("execute_model", (step,), {}, None))
                if step.total_num_scheduled_tokens:
                    for calls in queues:
                        calls.put(("sample_tokens", (grammars[step.index],), {}, None))
                due += step.total_num_scheduled_tokens > 0
                if (
                    step.total_num_scheduled_tokens
                    and policy in ("none", "random")
                    and (policy == "none" or random.random() < 0.5)
                ):
                    # This step is not issued ahead: the next one only once this one is out of the last stage.
                    while len(outputs) < due and not errors:
                        time.sleep(0.001)
        finally:
            for calls in queues:
                calls.put(("stop", (), {}, None))

    threads = [threading.Thread(target=plain, args=(rank,)) for rank in (0, 3)]
    threads += [threading.Thread(target=serve, args=(rank,)) for rank in (1, 2)]
    threads.append(threading.Thread(target=engine))
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)
    if errors and os.environ.get("GLM54_TEST_WIRE_LOG"):
        with open(os.environ["GLM54_TEST_WIRE_LOG"], "a") as handle:
            handle.write("".join("".join(traceback.format_exception(error))[-900:] for error in errors))
    assert not errors, errors[0]
    assert all(not thread.is_alive() for thread in threads)
    run = [step.index for step in steps if step.total_num_scheduled_tokens]
    if os.environ.get("GLM54_TEST_WIRE_LOG"):
        with open(os.environ["GLM54_TEST_WIRE_LOG"], "a") as handle:
            close = [torch.allclose(output, want, rtol=1.3e-6, atol=1e-5) for output, want in zip(outputs, expected)]
            handle.write(f"policy {policy} cut {cut_inside_group}: outputs close to expected {close} of {len(run)}\n")
            for worker in workers:
                assert worker.loop is not None
                started = [event for event in worker.events if event[0] == "start"][:30]
                handed = [event for event in worker.events if event[0] == "hand"][:30]
                handle.write(f"  rank {worker.loop.rank}: {started} then hands {handed}\n")
    for output, want in zip(outputs, expected):
        torch.testing.assert_close(output, want)
    assert len(outputs) == len(expected)
    # Each loop stage hands on the step's own microbatch, once per step and in step order, and samples each step once.
    for worker in workers:
        assert worker.handed == run
        # Every step goes through the runner's second trip exactly once: that trip leaves out what the first did.
        assert worker.seconds == run
        assert sorted(worker.sampled) == run
    messages = [
        (0, 1, ["hidden_states"]),
        (1, 2, ["cycle_input", "hidden_states", "residual"]),
        (2, 1, ["cycle_input"]),
        (1, 2, ["hidden_states", "residual"]),
        (2, 3, ["hidden_states"]),
    ]
    if cut_inside_group:
        messages.append((1, 2, ["topk_indices"]))
    look_aheads = [message for message in pipeline.sent if message[2] == ["look_ahead"]]
    # A microbatch costs the same hand-offs as a relayed one; the stages only add the first stage's look-ahead notices.
    assert sorted(message for message in pipeline.sent if message[2] != ["look_ahead"]) == sorted(messages * len(run))
    first, last = workers
    if policy in ("eager", "gaps"):
        assert look_aheads
        # The first stage started the next microbatch before handing on the current one.
        events = first.events
        assert any(
            events.index(("start", ahead)) < events.index(("hand", step))
            for step, ahead in zip(run, run[1:])
            if ("start", ahead) in events and ("hand", step) in events
        )
    # Nothing is left of the microbatches the loop stages kept between their trips.
    assert all(stage.loop_pipeline is None or not stage.loop_pipeline.states for stage in stages)


@pytest.mark.parametrize(
    ("overlapped", "policy"),
    [(True, "eager"), (True, "none"), (True, "gaps"), (False, "eager")],
)
@pytest.mark.parametrize(
    ("prelude", "loop_stages", "coda", "shares_tables"),
    [
        (2, 3, 2, False),
        (2, 3, 2, True),
        (2, 4, 2, False),
        (2, 4, 2, True),
        # Eight stages, as on eight cards: the prelude and the coda are cut too.
        (4, 4, 4, False),
        (4, 4, 4, True),
    ],
)
def test_loop_stages_share_the_loop_three_and_four_ways(
    monkeypatch, prelude, loop_stages, coda, shares_tables, overlapped, policy
):
    """With the loop on three or four stages, relayed or overlapped, the outputs match the whole model's.
    Overlapped, every loop stage starts the next microbatch's first trip before the current one's second
    trip, and only the first stage is sent the gate it starts the second cycle from. As in the checkpoint,
    the stages after the first start inside a group of layers sharing one indexer, so each of them is sent
    the table the stage before selected."""
    random.seed(7)
    positions = torch.arange(3)
    chunks = [None if policy == "gaps" and step % 3 == 1 else torch.randn(3, 4) for step in range(6)]
    # Two loop layers per stage, so the cuts fall after loop layers 2, 4, ...: with a full indexer at loop
    # layers 0, 3, 7, ..., every cut lies inside a group of layers that read one indexer.
    kinds = ["full"] * (prelude + 2 * loop_stages + coda)
    if shares_tables:
        kinds[prelude : prelude + 2 * loop_stages] = [
            "full" if layer == 0 or layer % 4 == 3 else "shared" for layer in range(2 * loop_stages)
        ]
    before, after = prelude // 2, coda // 2  # stages before the loop and after it
    size = before + loop_stages + after
    first, last = before, before + loop_stages - 1  # the pipeline ranks sharing the loop
    value = loop_model_config(prelude, 2 * loop_stages, 2, coda, kinds)
    value.parallel_config.pipeline_parallel_size = size
    whole = loop_model_config(prelude, 2 * loop_stages, 2, coda, kinds)
    whole.parallel_config.pipeline_parallel_size = 1
    monkeypatch.setenv(glm54_config.LOOP_PIPELINE_ENV, "1" if overlapped else "0")
    layer = TableLayer if shares_tables else ComputingLayer
    if shares_tables:
        layout = Glm54Layout(prelude, 2 * loop_stages, 2, prelude + 2 * loop_stages + coda)
        pattern = expanded_index_pattern(kinds, layout)
        TableLayer.selects = {slot: role == "F" for slot, role in enumerate(pattern)}
    monkeypatch.setattr(glm54_model.Glm54LaterCycleLayer, "forward", layer.forward)
    monkeypatch.setattr(vllm_envs, "VLLM_PP_LAYER_PARTITION", None)
    build_model_on_cpu(monkeypatch, layer=layer, norm=Norm)
    reference = Glm54DummyModel(vllm_config=whole, prefix="model")
    expected = [reference.forward(None, positions, inputs_embeds=chunk) for chunk in chunks if chunk is not None]

    partition = ",".join(["2"] * before + ["4"] * loop_stages + ["2"] * after)
    monkeypatch.setattr(vllm_envs, "VLLM_PP_LAYER_PARTITION", partition)
    stages = []
    for rank in range(size):
        build_model_on_cpu(monkeypatch, layer=layer, norm=Norm, pp_rank=rank, pp_size=size)
        stage = Glm54DummyModel(vllm_config=value, prefix="model")
        stage.load_state_dict(reference.state_dict(), strict=False)
        stages.append(stage)
    keeps = [first <= rank <= last for rank in range(size)]
    assert [stage.loop_pipeline is not None for stage in stages] == [kept and overlapped for kept in keeps]

    pipeline = ThreadPipeline(size)
    monkeypatch.setattr(parallel_state, "get_pp_group", pipeline.group)
    monkeypatch.setattr(parallel_state, "get_tp_group", lambda: None)
    monkeypatch.setattr(glm54_model, "enable_sp", lambda config: False)

    steps = [
        SimpleNamespace(index=step, total_num_scheduled_tokens=0 if chunk is None else 3)
        for step, chunk in enumerate(chunks)
    ]
    grammars = [SimpleNamespace(step=step) for step in range(len(chunks))]
    queues = [Calls() for _ in stages]
    driven = list(range(first, last + 1)) if overlapped else []  # loop stages run a step ahead
    workers = [StageWorker(stages[rank], chunks, positions, pipeline) for rank in driven]
    for worker, rank in zip(workers, driven):
        worker.loop = LoopStageDriver(
            worker,
            queues[rank],
            lambda tensors, dst: pipeline.group().send_tensor_dict(tensors, dst=dst),
            lambda src: pipeline.group().recv_tensor_dict(src=src),
            first_rank=first,
            rank=rank,
            loop_stages=loop_stages,
            post=lambda obj, dst: pipeline.group().isend_object(obj, dst=dst),
            take=lambda src: pipeline.group().recv_object(src=src),
        )
    receive_gate, send_gate = pipeline.bare()
    # The loop's gate goes as a bare tensor from the last stage to the first.
    monkeypatch.setattr(glm54_model, "receive_tensor", receive_gate)
    monkeypatch.setattr(glm54_model, "send_tensor", send_gate)
    outputs, errors = [], []

    def plain(rank):
        # A stage that runs every step in turn, as upstream's worker does.
        try:
            pipeline.rank.value = rank
            for step in steps:
                if step.total_num_scheduled_tokens == 0:
                    continue
                state = None if rank == 0 else HandOff(pipeline.wires[(rank - 1, rank)])
                output = stages[rank].forward(
                    None,
                    positions,
                    intermediate_tensors=state,
                    inputs_embeds=chunks[step.index] if rank == 0 else None,
                )
                if rank < size - 1:
                    pipeline.pass_on(output.tensors, rank + 1)
                else:
                    outputs.append(output)
        except BaseException as err:
            errors.append(err)
            pipeline.abort()

    def serve(rank):
        # The engine's calls for a loop stage, one at a time, as its worker's loop takes them.
        try:
            pipeline.rank.value = rank
            worker = workers[rank - first]
            while not worker.stopped and (request := queues[rank].dequeue())[0] != "stop":
                method, args, kwargs = request[:3]
                getattr(worker, method)(*args, **kwargs)
        except BaseException as err:
            errors.append(err)
            pipeline.abort()

    def engine():
        try:
            due = 0
            for step in steps:
                for rank in driven:
                    queues[rank].put(("execute_model", (step,), {}, None))
                if step.total_num_scheduled_tokens:
                    for rank in driven:
                        queues[rank].put(("sample_tokens", (grammars[step.index],), {}, None))
                due += step.total_num_scheduled_tokens > 0
                if step.total_num_scheduled_tokens and policy == "none":
                    # This step is not issued ahead: the next one only once this one is out of the last stage.
                    while len(outputs) < due and not errors:
                        time.sleep(0.001)
        finally:
            for rank in driven:
                queues[rank].put(("stop", (), {}, None))

    threads = [threading.Thread(target=plain, args=(rank,)) for rank in range(size) if rank not in driven]
    threads += [threading.Thread(target=serve, args=(rank,)) for rank in driven]
    threads.append(threading.Thread(target=engine))
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)
    if errors and os.environ.get("GLM54_TEST_WIRE_LOG"):
        with open(os.environ["GLM54_TEST_WIRE_LOG"], "a") as handle:
            handle.write("".join("".join(traceback.format_exception(error))[-900:] for error in errors))
    assert not errors, errors[0]
    assert all(not thread.is_alive() for thread in threads)
    run = [step.index for step in steps if step.total_num_scheduled_tokens]
    for output, want in zip(outputs, expected):
        torch.testing.assert_close(output, want)
    assert len(outputs) == len(expected)
    # Outside the loop a stage hands on what the one after it continues; the stage that ends the prelude and
    # the one that ends the loop hand on one folded tensor, like the model output.
    messages = []
    for rank in (*range(first), *range(last, size - 1)):
        unfused = rank < first - 1 or last < rank <= size - 2
        messages.append((rank, rank + 1, ["hidden_states", "residual"] if unfused else ["hidden_states"]))
    # The first cycle goes stage by stage with the loop's input and the last stage folds it: overlapped, it
    # sends the gate to the first stage alone; relayed, to every stage before it. The second cycle goes
    # stage by stage by the engine's hand-offs.
    messages += [(rank, rank + 1, ["cycle_input", "hidden_states", "residual"]) for rank in range(first, last)]
    messages += [(last, rank, ["cycle_input"]) for rank in ((first,) if overlapped else range(first, last))]
    messages += [(rank, rank + 1, ["hidden_states", "residual"]) for rank in range(first, last)]
    if shares_tables:
        messages += [(rank, rank + 1, ["topk_indices"]) for rank in range(first, last)]
    look_aheads = [message for message in pipeline.sent if message[2] == ["look_ahead"]]
    assert sorted(message for message in pipeline.sent if message[2] != ["look_ahead"]) == sorted(messages * len(run))
    # Nothing is left of the microbatches a loop stage kept between its trips, nor of the gates it asked for.
    assert all(
        stage.loop_pipeline is None or not (stage.loop_pipeline.states or stage.loop_pipeline.gates) for stage in stages
    )
    if not overlapped or policy == "none":
        return
    # The first stage tells every other loop stage what it found ahead: each of them gets as many notices.
    told = collections.Counter(dst for _src, dst, _keys in look_aheads)
    assert all(told[rank] == told[first + 1] > 0 for rank in range(first + 1, last + 1))
    # Each loop stage hands on the step's own microbatch, once per step and in step order, and samples each
    # step once; every step goes through the runner's second trip exactly once.
    for worker in workers:
        assert worker.handed == run
        assert worker.seconds == run
        assert sorted(worker.sampled) == run
    # Every loop stage started the next microbatch before handing on the current one.
    for worker in workers:
        assert worker.loop is not None
        events = worker.events
        assert any(
            events.index(("start", ahead)) < events.index(("hand", step))
            for step, ahead in zip(run, run[1:])
            if ("start", ahead) in events and ("hand", step) in events
        ), worker.loop.rank


def test_a_hand_off_without_the_loop_input_reads_the_stages_own_buffer_for_it():
    """The runner copies every key a stage declares out of a hand-off. The last stage sharing the loop is handed the
    finished loop, which carries no loop input, so that key has to read as the stage's empty buffer."""

    received = {"hidden_states": torch.ones(3, 4)}
    own = {"hidden_states": torch.zeros(3, 4), "residual": torch.zeros(3, 4), "cycle_input": torch.zeros(3, 4)}
    hand_off = PartialHandOff(received, own)
    assert hand_off.tensors["hidden_states"] is received["hidden_states"]
    assert hand_off.tensors.get("residual") is own["residual"]
    assert sorted(hand_off.tensors) == sorted(own)
    own["cycle_input"].fill_(2)  # a view of the stage's buffer, not a copy
    assert hand_off.tensors["cycle_input"] is own["cycle_input"]
    assert hand_off.tensors["cycle_input"][0, 0] == 2


def test_the_loop_pipeline_is_found_inside_the_registered_model():
    """The worker must not take a stage for a plain one: the pipeline is not on the runner's model itself."""
    pipeline = LoopPipeline.__new__(LoopPipeline)  # the worker only asks what it is; nothing of it is read here
    stage = SimpleNamespace(loop_pipeline=pipeline)
    assert loop_model(SimpleNamespace(model=stage)) is stage
    assert loop_model(stage) is stage
    assert loop_model(SimpleNamespace(model=SimpleNamespace())) is None
    assert loop_model(SimpleNamespace()) is None
    assert loop_model(SimpleNamespace(loop_pipeline="pipeline")) is None  # named like one, but not the pipeline


def test_a_worker_whose_runner_is_a_stand_in_is_not_a_loop_stage():
    """Other tests of this suite hand ``NPUWorker`` a mock for its runner, and a mock answers to any name.

    Such a worker has no queue of calls to read ahead of; it must take the plain path.
    """
    from vllm_ascend.worker.worker import NPUWorker

    worker = NPUWorker.__new__(NPUWorker)
    worker.model_runner = Mock()
    assert worker._loop_stage() is None
    assert worker._loop_stage() is None  # asked again on every call: the answer is kept, not asked of the mock


def test_a_loop_stage_refuses_to_run_ahead_when_sampling_is_deferred():
    """The engine sends a step's sampling call right after its forward call unless structured output
    defers it; a step started ahead then could not be paired with its own sampling."""
    step = SimpleNamespace(index=0, total_num_scheduled_tokens=3, finished_req_ids=set(), preempted_req_ids=None)
    calls = Calls()
    calls.put(("execute_model", (step,), {}, None))
    calls.put(("execute_model", (SimpleNamespace(index=1, total_num_scheduled_tokens=3),), {}, None))
    worker = SimpleNamespace(pipeline=None)
    stage = LoopStageDriver(
        worker,
        calls,
        lambda tensors, dst: None,
        lambda src: {},
        post=lambda obj, dst: None,
        take=lambda src: {},
        first_rank=1,
        rank=1,
        loop_stages=2,
    )
    monkey = pytest.MonkeyPatch()
    monkey.setattr(LoopStageDriver, "_start", lambda self, scheduler_output: None)
    with pytest.raises(RuntimeError, match="deferred sampling"):
        stage.execute(step)
    monkey.undo()


def test_dummy_runs_of_stages_that_share_the_loop_do_not_talk_to_their_peers(monkeypatch):
    inputs, positions = torch.randn(3, 4), torch.arange(3)
    value = loop_model_config(2, 4, 2, 2)
    value.parallel_config.pipeline_parallel_size = 4
    monkeypatch.setattr(vllm_envs, "VLLM_PP_LAYER_PARTITION", "2,4,4,2")
    monkeypatch.setattr(glm54_model.Glm54LaterCycleLayer, "forward", ComputingLayer.forward)
    monkeypatch.setattr(glm54_model, "enable_sp", lambda config: False)
    monkeypatch.setattr(parallel_state, "get_tp_group", lambda: None)
    for rank in range(4):
        build_model_on_cpu(monkeypatch, layer=ComputingLayer, norm=Norm, pp_rank=rank, pp_size=4)
        model = Glm54DummyModel(vllm_config=value, prefix="model")
        group = SimpleNamespace(
            send_tensor_dict=Mock(side_effect=AssertionError("a dummy run must not send")),
            recv_tensor_dict=Mock(side_effect=AssertionError("a dummy run must not receive")),
        )
        monkeypatch.setattr(parallel_state, "get_pp_group", Mock(return_value=group))
        state = None if rank == 0 else model.make_empty_intermediate_tensors(3, torch.float32, "cpu")
        with override_mrv2_in_dummy_run(True):
            output = model.forward(
                None, positions, intermediate_tensors=state, inputs_embeds=inputs if rank == 0 else None
            )
        group.send_tensor_dict.assert_not_called()
        group.recv_tensor_dict.assert_not_called()
        if rank < 3:
            assert isinstance(output, IntermediateTensors)
        else:
            torch.testing.assert_close(output, torch.zeros(3, 4))
