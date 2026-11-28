# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch
from vllm.config import AttentionConfig, CacheConfig
from vllm.v1 import kv_cache_interface

from vllm_ascend.core.kv_cache_interface import (
    AscendMLAAttentionSpec,
    AscendSFAIndexerCacheSpec,
    get_group_layer_specs,
    get_group_specs,
)
from vllm_ascend.platform import NPUPlatform


def test_worker_and_attention_entrypoints_import():
    from vllm_ascend.attention.sfa_v1 import AscendSFABackend
    from vllm_ascend.worker.v2.model_runner import NPUModelRunner
    from vllm_ascend.worker.worker import NPUWorker

    assert callable(NPUWorker.initialize_from_config)
    assert callable(NPUModelRunner.initialize_kv_cache)
    assert AscendSFABackend.get_name() == "ASCEND_SFA"


def test_group_owner_mapping_preserves_old_pipeline_projection():
    first, second = object(), object()
    wrapper = SimpleNamespace(kv_cache_specs={"first": first, "second": second})
    group = SimpleNamespace(layer_names=["second"], kv_cache_spec=wrapper)
    assert get_group_layer_specs(group) == {"second": second}
    group.layer_names = []
    assert get_group_layer_specs(group) == {}
    assert tuple(get_group_specs(group)) == (first, second)
    group.layer_names = ["second"]
    group.kv_cache_spec = first
    assert get_group_layer_specs(group) == {"second": first}
    assert tuple(get_group_specs(group)) == (first,)


@pytest.mark.skipif(
    not hasattr(kv_cache_interface, "KVCacheLayerConfig"), reason="requires manager-bound layer configs"
)
@pytest.mark.parametrize("main_layers,indexers,group_bytes", [(26, 8, 4096000), (80, 13, 12222464)])
def test_glm_loop_physical_owner_placement(main_layers, indexers, group_bytes):
    from vllm.v1.core.kv_cache_config_builder import get_kv_cache_config_builder
    from vllm.v1.core.kv_cache_planning import DefaultKVCacheConfigBuilder
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
    from vllm.v1.kv_cache_layout import KVCacheLayout

    from vllm_ascend.worker.worker import NPUWorker

    options = SimpleNamespace(
        cache_config=CacheConfig(block_size=128, cache_dtype="auto"),
        attention_config=AttentionConfig(),
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(model_type="glm_loop_text"), supports_kv_cache_grouping=False
        ),
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
        additional_config={},
    )
    options.cache_config.kv_cache_layout = KVCacheLayout.LBNHC.name
    worker = SimpleNamespace(vllm_config=options, model_config=options.model_config)
    assert NPUWorker._scale_kv_cache_memory_for_multi_group(worker, 3 * group_bytes) == 3 * group_bytes
    assert NPUPlatform.get_kv_cache_config_builder_cls(options).endswith(".DefaultKVCacheConfigBuilder")
    builder = get_kv_cache_config_builder(options)
    assert isinstance(builder, DefaultKVCacheConfigBuilder)
    common = {"block_size": 128, "num_kv_heads": 1, "dtype": torch.bfloat16}
    main = AscendMLAAttentionSpec(**common, head_size=576, query_num_heads=16)
    index = AscendSFAIndexerCacheSpec(**common, head_size=128)
    assert main.num_heads == index.num_heads == 1
    assert (main.page_size_bytes, index.page_size_bytes) == (147456, 32768)

    layer_configs = {f"layer.{i}.mla": FullAttentionManager.layer_config(main) for i in range(main_layers)}
    layer_configs.update({f"layer.{i}.indexer": FullAttentionManager.layer_config(index) for i in range(indexers)})
    group = kv_cache_interface.KVCacheGroup.from_layers(layer_configs)
    specs = get_group_layer_specs(group)
    assert specs == {name: config.spec for name, config in layer_configs.items()}
    assert group.page_size_bytes == group_bytes
    placement = builder.get_kv_cache_config_from_groups(options, [group], 3)
    assert placement.num_blocks == 3
    assert {name for tensor in placement.kv_cache_tensors for name in tensor.layers} == set(specs)
    for tensor in placement.kv_cache_tensors:
        page_bytes = specs[tensor.layers[0]].page_size_bytes
        assert (tensor.block_stride, tensor.layer_stride, tensor.size) == (page_bytes, 3 * page_bytes, 3 * group_bytes)


def test_non_qwen_models_resolve_sequence_parallel_without_loading_worker_patches(monkeypatch):
    import builtins

    from vllm_ascend.utils import enable_sp

    original_import = builtins.__import__

    def check_import(name, *args, **kwargs):
        assert name != "vllm_ascend.patch.worker.patch_qwen3_5"
        return original_import(name, *args, **kwargs)

    options = SimpleNamespace(
        model_config=SimpleNamespace(hf_text_config=SimpleNamespace(model_type="glm_loop_text")),
        parallel_config=SimpleNamespace(use_sequence_parallel_moe=False),
    )
    monkeypatch.setattr(builtins, "__import__", check_import)
    assert not enable_sp(options)
    options.parallel_config.use_sequence_parallel_moe = True
    assert enable_sp(options)
