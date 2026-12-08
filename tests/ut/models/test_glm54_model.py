# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch import nn
from vllm.compilation.wrapper import TorchCompileWithNoGuardsWrapper
from vllm.config import CUDAGraphMode, KVTransferConfig
from vllm.config.compilation import CompilationMode
from vllm.distributed import parallel_state
from vllm.model_executor import offloader
from vllm.model_executor.models import deepseek_v2

from vllm_ascend.attention.sfa_v1 import AscendSFAImpl
from vllm_ascend.core.kv_cache_interface import AscendMLAAttentionSpec
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.models.glm54 import config as glm54_config
from vllm_ascend.models.glm54 import model as glm54_model
from vllm_ascend.models.glm54.cache_config import Glm54WindowCacheSpec
from vllm_ascend.models.glm54.config import LoopConfig, validate_glm54_config
from vllm_ascend.models.glm54.layout import Glm54Layout
from vllm_ascend.models.glm54.loop import DampGate, LoopKVCache
from vllm_ascend.models.glm54.model import Glm54DummyModel, expand_loop_moe_calls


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


@pytest.mark.parametrize("field", ["enforce_eager", "pp", "tp_heads", "quant", "mtp", "pd", "dtype", "cache", "dbo"])
def test_unsupported_execution_is_rejected(field):
    value = config()
    if field == "enforce_eager":
        value.model_config.enforce_eager = False
    elif field == "pp":
        value.parallel_config.pipeline_parallel_size = 2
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
        ("MooncakeConnectorV2", True, "int8", 1),
        ("MooncakeConnectorV2", True, "int8", 16),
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


@pytest.mark.parametrize("producer", [True, False])
def test_glm54_int8_layerwise_pd_with_store(producer):
    value = config()
    role = "kv_producer" if producer else "kv_consumer"
    value.kv_transfer_config = KVTransferConfig(
        kv_connector="MultiConnector",
        kv_role=role,
        kv_connector_extra_config={
            "connectors": [
                {
                    "kv_connector": "MooncakeConnectorV2",
                    "kv_role": role,
                    "kv_connector_extra_config": {"use_layerwise": True},
                },
                {
                    "kv_connector": "AscendStoreConnector",
                    "kv_role": role,
                    "kv_connector_extra_config": {"backend": "memcache", "use_layerwise": producer},
                },
            ]
        },
    )
    value.parallel_config.tensor_parallel_size = 1 if producer else 8
    value.parallel_config.prefill_context_parallel_size = 16 if producer else 1
    value.parallel_config.decode_context_parallel_size = 1 if producer else 8
    value.cache_config.cache_dtype = "int8"
    assert validate_glm54_config(value) == LoopConfig(2, 4, 128)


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


@pytest.mark.parametrize(("producer", "pcp"), [(True, 8), (False, 1)])
@pytest.mark.parametrize("invalid_field", [None, "role", "layerwise", "block", "indexer", "pcp"])
def test_mooncake_v2_pd_fp8_kv_requires_matching_mxfp8_layout(producer, pcp, invalid_field):
    value = config()
    value.parallel_config.prefill_context_parallel_size = 4 if invalid_field == "pcp" else pcp
    value.cache_config.cache_dtype = "fp8"
    value.cache_config.block_size = 64 if invalid_field == "block" else 128
    value.attention_config = SimpleNamespace(indexer_kv_dtype="fp8" if invalid_field == "indexer" else "mxfp8")
    value.kv_transfer_config = SimpleNamespace(
        kv_connector="MooncakeConnectorV2",
        kv_connector_extra_config={"use_layerwise": invalid_field != "layerwise"},
        is_kv_producer=producer,
        is_kv_consumer=producer if invalid_field == "role" else not producer,
    )
    if invalid_field == "indexer":
        # Native FP8 indexing already supports this PD configuration without MXFP8.
        assert not glm54_config.supports_glm54_fp8_pd(value)
        assert validate_glm54_config(value) == LoopConfig(2, 4, 128)
    elif invalid_field in (None, "layerwise"):
        assert validate_glm54_config(value) == LoopConfig(2, 4, 128)
    elif invalid_field == "role":
        with pytest.raises(ValueError, match="exactly one KV transfer role"):
            validate_glm54_config(value)
    else:
        with pytest.raises(ValueError, match="FP8 KV with an MXFP8 indexer requires"):
            validate_glm54_config(value)


@pytest.mark.parametrize("producer", [True, False])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("child_role", ["kv_producer", "kv_consumer", "kv_both"])
def test_mxfp8_pd_multi_uses_child_role_and_order(producer, reverse, child_role):
    value = config()
    value.parallel_config.prefill_context_parallel_size = 8 if producer else 1
    value.cache_config.cache_dtype = "fp8"
    value.cache_config.block_size = 128
    value.attention_config = SimpleNamespace(indexer_kv_dtype="mxfp8")
    children = [
        {
            "kv_connector": "MooncakeConnectorV2",
            "kv_role": child_role,
            "kv_connector_extra_config": {"use_layerwise": True},
        },
        {"kv_connector": "AscendStoreConnector", "kv_role": "kv_both"},
    ]
    value.kv_transfer_config = KVTransferConfig(
        kv_connector="MultiConnector",
        kv_role="kv_both",
        kv_connector_extra_config={"connectors": children[::-1] if reverse else children},
    )
    assert glm54_config.supports_glm54_fp8_pd(value) == (child_role == ("kv_producer" if producer else "kv_consumer"))


@pytest.mark.parametrize("producer", [True, False])
@pytest.mark.parametrize("invalid_field", [None, "decode_dcp", "decode_tp", "interleave"])
def test_mooncake_v2_pd_fp8_kv_supports_shared_dcp8(producer, invalid_field):
    value = config()
    parallel = value.parallel_config
    parallel.prefill_context_parallel_size = 8 if producer else 1
    parallel.tensor_parallel_size = 1 if producer else 8
    parallel.decode_context_parallel_size = 8
    parallel.cp_kv_cache_interleave_size = 64 if invalid_field == "interleave" else 128
    value.cache_config.cache_dtype = "fp8"
    value.cache_config.block_size = 128
    value.attention_config = SimpleNamespace(indexer_kv_dtype="mxfp8")
    value.kv_transfer_config = SimpleNamespace(
        kv_connector="MooncakeConnectorV2",
        kv_connector_extra_config={
            "use_layerwise": True,
            "prefill": {"tp_size": 1, "pcp_size": 8, "dcp_size": 8},
            "decode": {
                "tp_size": 4 if invalid_field == "decode_tp" else 8,
                "pcp_size": 1,
                "dcp_size": 4 if invalid_field == "decode_dcp" else 8,
            },
        },
        is_kv_producer=producer,
        is_kv_consumer=not producer,
    )

    assert glm54_config.supports_glm54_fp8_pd(value) == (invalid_field is None)


@pytest.mark.parametrize("producer", [True, False])
@pytest.mark.parametrize(
    ("connector", "layerwise"),
    [("MooncakeConnectorV2", True), ("MooncakeConnectorV2", False), ("MooncakePullConnector", False)],
)
def test_mxfp8_indexer_accepts_mooncake_in_multi_connector(producer, connector, layerwise):
    value = config()
    value.parallel_config.prefill_context_parallel_size = 8 if producer else 1
    value.cache_config.cache_dtype = "fp8"
    value.cache_config.block_size = 128
    value.attention_config = SimpleNamespace(indexer_kv_dtype="mxfp8", hisparse_config=None if producer else object())
    role = "kv_producer" if producer else "kv_consumer"
    other = "AscendStoreConnector" if producer else "HiSparseConnector"
    value.kv_transfer_config = KVTransferConfig(
        kv_connector="MultiConnector",
        kv_role=role,
        kv_connector_extra_config={
            "connectors": [
                {"kv_connector": other, "kv_role": role},
                {
                    "kv_connector": connector,
                    "kv_role": role,
                    "kv_connector_extra_config": {"use_layerwise": layerwise},
                },
            ]
        },
    )
    assert glm54_config.supports_glm54_fp8_pd(value)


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


@pytest.mark.parametrize("hisparse", [False, True])
def test_expanded_slots_share_weights_and_keep_one_topk_buffer_per_anchor(monkeypatch, hisparse):
    value = config()
    text = value.model_config.hf_config
    text.hidden_size, text.vocab_size, text.index_topk = 4, 8, 2
    text.rms_norm_eps = 1e-5
    text.indexer_types = ["full", "shared"] * 3
    value.attention_config = SimpleNamespace(hisparse_config=object() if hisparse else None)
    if hisparse:
        value.cache_config.cache_dtype = "fp8"
    value.scheduler_config = SimpleNamespace(max_num_batched_tokens=8, max_num_seqs=2)
    value.parallel_config.enable_eplb = False
    value.parallel_config.eplb_config = SimpleNamespace(num_redundant_experts=0)
    value.compilation_config.static_forward_context = {}
    value.compilation_config.static_all_moe_layers = []

    class PhysicalLayer(nn.Module):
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

    monkeypatch.setattr(glm54_model, "DeepseekV2DecoderLayer", PhysicalLayer)
    monkeypatch.setattr(parallel_state, "get_pp_group", lambda: SimpleNamespace(rank_in_group=0, world_size=1))
    monkeypatch.setattr(offloader, "get_offloader", lambda: SimpleNamespace(wrap_modules=list))
    monkeypatch.setattr(deepseek_v2, "current_platform", SimpleNamespace(device_type="cpu"))
    monkeypatch.setattr(deepseek_v2, "VocabParallelEmbedding", lambda *args, **kwargs: nn.Identity())
    monkeypatch.setattr(deepseek_v2, "get_fused_shared_expert_layers", lambda *args, **kwargs: [])
    monkeypatch.setattr(deepseek_v2, "RMSNorm", lambda *args, **kwargs: nn.Identity())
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
    model.end_layer = 8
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
    model.end_layer = 2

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
