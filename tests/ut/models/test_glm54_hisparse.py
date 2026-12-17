# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch
from vllm.config import KVTransferConfig
from vllm.v1.core.kv_cache_planning import _pool_bytes_per_block
from vllm.v1.kv_cache_interface import MLAAttentionSpec, SparseCacheRole

from tests.ut.core.test_hisparse_admission import _cache_configs
from tests.ut.core.test_kv_cache_config_builder import builder_inputs
from tests.ut.models.test_glm54_model import config
from vllm_ascend.attention.sfa_hisparse import AscendHiSparseImpl
from vllm_ascend.attention.sfa_v1 import AscendSFAImpl
from vllm_ascend.core.kv_cache_compat import get_group_layer_layouts, get_group_layout
from vllm_ascend.core.kv_cache_config_builder import AscendKVCacheConfigBuilder
from vllm_ascend.device.device_op import DeviceOperator
from vllm_ascend.hisparse.binding import _bind_glm54_window_views, bind_hisparse_prolog_slots
from vllm_ascend.models.glm54.cache_config import Glm54WindowCacheSpec
from vllm_ascend.models.glm54.config import Glm54Config, validate_glm54_config
from vllm_ascend.models.glm54.hisparse import two_bank_mla_hisparse
from vllm_ascend.models.glm54.loop import LoopAttentionImpl


def test_nested_config_exposes_text_topk_for_core_hisparse():
    value = Glm54Config(text_config={"index_topk": 2048}, index_topk=128)
    assert value.index_topk == value.text_config.index_topk == 2048
    restored = Glm54Config(**value.to_dict())
    assert restored.index_topk == restored.text_config.index_topk == 2048
    assert not hasattr(Glm54Config(), "index_topk")


@pytest.mark.parametrize("dtype", [torch.int8, torch.float8_e4m3fn])
@pytest.mark.parametrize("stride", [1, 3])
def test_window_alias_preserves_offset_and_neighbor_bytes(dtype, stride):
    block, width, pages, offset = 128, 656, 3, 256
    page = block * width
    raw = torch.full((offset + pages * stride * page,), 37, dtype=torch.uint8)
    original = raw.clone()
    cache = raw.view(dtype).as_strided((pages, 1, block, width), (stride * page, page, width, 1), offset)
    spec = Glm54WindowCacheSpec(
        block_size=block,
        num_kv_heads=1,
        head_size=width,
        dtype=dtype,
        sliding_window=128,
        uses_packed_sfa_main_cache=True,
    )
    layer = NS()
    caches = {"window": cache}
    group = NS(layer_names=["window"], kv_cache_spec=spec, uses_slot_mapping=True)
    _bind_glm54_window_views(NS(kv_cache_groups=[group]), caches, {"window": layer})
    assert (layer.window_prolog_slots is not None) == (dtype == torch.float8_e4m3fn and stride > 1)
    (alias,) = caches["window"]
    assert alias.data_ptr() == cache.data_ptr()
    assert layer.hisparse_block_stride == stride
    alias.view(torch.uint8)[stride, 7, 0].fill_(9)
    original[offset + stride * page + 7 * width : offset + stride * page + 8 * width] = 9
    torch.testing.assert_close(raw, original, atol=0, rtol=0)


def test_window_prolog_group_shares_only_slots_and_clears_them_on_rebind():
    spec = Glm54WindowCacheSpec(
        block_size=128,
        num_kv_heads=1,
        head_size=656,
        dtype=torch.float8_e4m3fn,
        sliding_window=128,
        uses_packed_sfa_main_cache=True,
    )
    slab = torch.empty(3, 3, 1, 128, 656, dtype=spec.dtype)
    layers = {"a": NS(), "b": NS()}
    group = NS(layer_names=list(layers), kv_cache_spec=spec, uses_slot_mapping=True)
    other = NS(layer_names=["other"], kv_cache_spec=object())
    config = NS(kv_cache_groups=[other, group])
    caches = {"a": slab[:, 0], "b": slab[:, 2]}
    _bind_glm54_window_views(config, caches, layers)
    assert caches["a"][0].data_ptr() != caches["b"][0].data_ptr()
    mapping = layers["a"].window_prolog_slots
    assert mapping is not None and mapping is layers["b"].window_prolog_slots
    slots = torch.full((2, 12), -1, dtype=torch.int32)
    tables = NS(slot_mappings=slots, block_sizes=[128, 128], cp_size=1)
    starts = torch.tensor([0, 6, 12], dtype=torch.int32)
    bind_hisparse_prolog_slots(tables, layers.values(), query_start_loc=starts)
    assert tables.prolog_strides.tolist() == [0, 384]
    assert mapping.logical.data_ptr() == slots[1].data_ptr()
    assert mapping.physical.data_ptr() == tables.prolog_slots[1].data_ptr()
    assert mapping.physical.data_ptr() != mapping.logical.data_ptr()
    assert mapping.physical.eq(-1).all()

    for cp, block, boundary in [(2, 128, starts), (1, 256, starts), (1, 128, None)]:
        tables.cp_size, tables.block_sizes[1] = cp, block
        bind_hisparse_prolog_slots(tables, layers.values(), query_start_loc=boundary)
        assert tables.prolog_slots is tables.prolog_strides is None
        assert mapping.physical is mapping.logical is mapping.query_start_loc is None

    for enabled, second in [(False, slab[:, 2]), (True, slab[::2, 2])]:
        group.uses_slot_mapping = enabled
        _bind_glm54_window_views(config, {"a": slab[:, 0], "b": second}, layers)
        assert layers["a"].window_prolog_slots is layers["b"].window_prolog_slots is None


def test_second_pass_uses_slot_local_forward_and_window_writes():
    assert LoopAttentionImpl.forward is AscendSFAImpl.forward
    assert LoopAttentionImpl._exec_kv_local is AscendSFAImpl._exec_kv_local
    assert LoopAttentionImpl._store_packed_kv_cache is AscendSFAImpl._store_packed_kv_cache


@pytest.mark.parametrize("pcp_sharded", [False, True])
def test_mixed_second_pass_reuses_decode_selection_and_restages_only_prefill(monkeypatch, pcp_sharded):
    q = torch.zeros(3, 2, 512, dtype=torch.bfloat16)
    qr = torch.zeros(3, 2, 64, dtype=torch.bfloat16)

    def stats(query, value):
        return torch.full_like(query, value), torch.zeros(1, query.shape[0], 2), torch.ones(1, query.shape[0], 2)

    monkeypatch.setattr(DeviceOperator, "execute_sparse_flash_attention_process", Mock(return_value=stats(q, 4)))
    host = torch.zeros(2, 128, 656, dtype=torch.int8)
    hot = host.clone()
    staged = host.clone()
    group = NS(
        physical_kv_cache=Mock(return_value=hot),
        stage_prefill_rows=Mock(return_value=(staged, torch.tensor([[1, 0]]), torch.tensor([0, 0]))),
    )
    cache = NS(runtime=NS(host_cache=host), swap_in=Mock(side_effect=AssertionError("second swap")))
    physical_calls = []

    def physical(query, rope, bank, indices, **kwargs):
        physical_calls.append((bank, indices.clone(), kwargs))
        return stats(query, 2 if bank is hot else 6)

    impl = NS(hisparse_cache=cache, index_group=group, index_group_index=1, _c8_physical_attention=physical)
    impl._stage_prefill_topk = AscendHiSparseImpl._stage_prefill_topk.__get__(impl)
    metadata = NS(
        num_decode_tokens=1,
        num_prefills=1,
        req_id_per_token=torch.tensor([0, 1, 1], dtype=torch.int32),
        uses_pcp_sharded_layout=pcp_sharded,
        positions=torch.tensor([8, 120, 129]),
        block_size=128,
        prefill=NS(host_staging_plan=NS(block_size=128)),
        prefill_valid_token_mask=None,
    )
    saved = torch.tensor([[4, 8, -1]], dtype=torch.int32)
    selected = torch.tensor([[1, 2, -1], [0, 128, -1], [0, 129, -1]], dtype=torch.int32)
    result = two_bank_mla_hisparse(
        q,
        qr,
        (),
        (host,),
        selected,
        None,
        torch.tensor([0, 1, 3]),
        torch.tensor([9, 130]),
        3,
        1,
        torch.tensor([[0, 1], [1, 0]]),
        quant_block_size=128,
        sfa_impl=impl,
        metadata=metadata,
        physical_selection=(saved, True),
    )
    torch.testing.assert_close(result[0], torch.full_like(result[0], 3))
    torch.testing.assert_close(result[1:], torch.full_like(result[1:], 5))
    torch.testing.assert_close(physical_calls[0][1], saved)
    assert physical_calls[0][2]["indices_are_mapped"] is True
    assert all(call[2]["return_lse"] for call in physical_calls)
    first_prefill = [128, -1, -1] if pcp_sharded else [128, 0, -1]
    torch.testing.assert_close(physical_calls[1][1], torch.tensor([first_prefill, [128, 1, -1]], dtype=torch.int32))
    if pcp_sharded:
        local_indices = DeviceOperator.execute_sparse_flash_attention_process.call_args.args[4]
        assert local_indices[1, 0, :3].tolist() == [118, 119, 120]
    cache.swap_in.assert_not_called()
    group.stage_prefill_rows.assert_called_once()
    args = group.stage_prefill_rows.call_args.args
    assert args[0] == 1 and args[2] is metadata
    assert args[1].data_ptr() == host.data_ptr()


def test_fp8_decode_reuses_resolved_history_and_merges_banks(monkeypatch):
    q = torch.zeros(2, 1, 512, dtype=torch.bfloat16)
    rope = q[..., :64]
    history = torch.zeros(2, 128, 656, dtype=torch.float8_e4m3fn)
    window = (history.unsqueeze(2).clone(),)
    slots = torch.tensor([[257, -1], [-1, -1]], dtype=torch.int32)
    table = torch.tensor([[0, 1]], dtype=torch.int32)
    starts = torch.tensor([0, 1], dtype=torch.int32)
    lengths = torch.tensor([129], dtype=torch.int32)
    metadata = NS(
        num_decode_tokens=2,
        num_prefills=0,
        req_id_per_token=torch.zeros(2, dtype=torch.int32),
        uses_pcp_sharded_layout=False,
    )
    maxima = torch.zeros(1, 2, 1)
    sums = torch.tensor([[[1.0], [0.0]]])
    native = Mock(return_value=(torch.full_like(q, 2), maxima, sums))
    swa = Mock(return_value=(torch.full_like(q, 4), maxima, sums))
    monkeypatch.setattr(DeviceOperator, "execute_sparse_flash_attention_process", swa)
    output = two_bank_mla_hisparse(
        q,
        rope,
        (),
        window,
        None,
        None,
        starts,
        lengths,
        128,
        1.0,
        local_block_table=table,
        quant_block_size=128,
        sfa_impl=NS(_c8_physical_attention=native),
        metadata=metadata,
        physical_selection=(slots, True),
        physical_cache=history,
        prefer_resident_prefill=True,
    )
    assert native.call_args.args[2] is history
    assert native.call_args.args[3] is slots
    assert native.call_args.kwargs == {"indices_are_mapped": True, "logical_indices_cache": None, "return_lse": True}
    assert swa.call_args.kwargs["block_table"] is table
    assert swa.call_args.args[4][0, 0].tolist() == list(range(1, 129))
    assert swa.call_args.args[4][1, 0].tolist() == [-1] * 128
    torch.testing.assert_close(output[0], torch.full_like(output[0], 3))
    torch.testing.assert_close(output[1], torch.zeros_like(output[1]))


@pytest.mark.parametrize("decode", [0, 1])
@pytest.mark.parametrize("resident", [False, True])
def test_fp8_prefill_preserves_resident_and_staging(monkeypatch, decode, resident):
    q = torch.zeros(decode + 2, 1, 512, dtype=torch.bfloat16)
    history = torch.zeros(2, 128, 656, dtype=torch.float8_e4m3fn)
    logical = torch.tensor([[0, 128]] * len(q), dtype=torch.int32)
    table = torch.tensor([[0, 1]], dtype=torch.int32)
    starts = torch.tensor([0, 1, 3] if decode else [0, 2], dtype=torch.int32)
    lengths = torch.tensor([1, 129] if decode else [129], dtype=torch.int32)
    metadata = NS(
        num_decode_tokens=decode,
        num_decodes=decode,
        num_prefills=1,
        req_id_per_token=torch.tensor([0, 1, 1] if decode else [0, 0], dtype=torch.int32),
        uses_pcp_sharded_layout=False,
        prefill_valid_token_mask=None,
    )

    def bank(query, value):
        maxima = torch.zeros(1, len(query), 1)
        return torch.full_like(query, value), maxima, torch.ones_like(maxima)

    def paged(*args, **kwargs):
        return bank(args[1], 4 if kwargs["block_table"] is table else 2)

    op = Mock(side_effect=paged)
    monkeypatch.setattr(DeviceOperator, "execute_sparse_flash_attention_process", op)
    native = Mock(side_effect=lambda query, *args, **kwargs: bank(query, 4))
    stage = Mock(return_value=(history, logical[decode:]))
    impl = NS(
        _c8_physical_attention=native,
        _c8_resident_prefill_view=Mock(return_value=(history, table) if resident else None),
        _stage_prefill_topk=stage,
    )
    output = two_bank_mla_hisparse(
        q,
        q[..., :64],
        (),
        (history.unsqueeze(2),),
        logical,
        None,
        starts,
        lengths,
        128,
        1.0,
        local_block_table=table.clone(),
        quant_block_size=128,
        sfa_impl=impl,
        metadata=metadata,
        physical_selection=(logical[:decode], True) if decode else None,
        physical_cache=history,
        prefer_resident_prefill=True,
    )
    torch.testing.assert_close(output, torch.full_like(output, 3))
    assert native.call_count == decode + int(not resident)
    if resident:
        stage.assert_not_called()
        args, kwargs = op.call_args
        assert kwargs["block_table"] is table and kwargs["return_lse"]
        assert args[3][0].data_ptr() == history.data_ptr()
        assert args[6].tolist() == [2] and args[7].tolist() == [129]
        assert args[4][:, 0].tolist() == [[0, -1], [0, 128]]
    else:
        stage.assert_called_once()


@pytest.mark.parametrize("dtype", ["fp8", "int8"])
def test_hisparse_accepts_pcp(dtype, monkeypatch):
    from vllm_ascend.models.glm54 import config as config_module

    monkeypatch.setattr(
        config_module,
        "get_current_hardware_profile",
        lambda: NS(device_adaptor_family=config_module.DeviceAdaptorFamily.STANDARD),
    )
    value = config()
    value.cache_config.cache_dtype = dtype
    value.attention_config = NS(hisparse_config=NS())
    value.parallel_config.prefill_context_parallel_size = 8
    value.kv_transfer_config = KVTransferConfig(kv_connector="HiSparseConnector", kv_role="kv_both")
    validate_glm54_config(value)

    value.kv_transfer_config.kv_connector = "MultiConnector"
    value.kv_transfer_config.kv_connector_extra_config = {
        "connectors": [
            {"kv_connector": "HiSparseConnector", "kv_role": "kv_consumer"},
            {"kv_connector": "MooncakeConnectorV2", "kv_role": "kv_consumer"},
        ]
    }
    validate_glm54_config(value)


def test_hisparse_configuration_retains_transfer_boundary():
    value = config()
    value.cache_config.cache_dtype = "fp8"
    value.attention_config = NS(hisparse_config=NS())
    value.kv_transfer_config = KVTransferConfig(kv_connector="HiSparseConnector", kv_role="kv_both")
    validate_glm54_config(value)
    value.kv_transfer_config.kv_connector = "MultiConnector"
    with pytest.raises(ValueError, match="local HiSparse"):
        validate_glm54_config(value)


def test_hisparse_planner_keeps_source_hot_and_window_owners():
    value, original = _cache_configs(pool_connector=None, block_size=128)
    value.model_config.hf_config.model_type = "glm_loop_text"
    specs = {}
    for group in original.kv_cache_groups:
        if group.host_resident or group.role == "hisparse_indexer":
            specs.update(get_group_layer_layouts(group))
    specs["window"] = Glm54WindowCacheSpec(
        block_size=128,
        num_kv_heads=1,
        head_size=656,
        dtype=torch.int8,
        sliding_window=128,
        uses_packed_sfa_main_cache=True,
        block_stride_alignment=128 * 656,
    )
    builder = AscendKVCacheConfigBuilder()
    groups = builder.get_kv_cache_groups(value, builder_inputs(specs))
    expected = {name for group in original.kv_cache_groups for name in group.layer_names} | {"window"}
    assert expected == {name for group in groups for name in group.layer_names}
    window = next(group for group in groups if "window" in group.layer_names)
    assert not window.host_resident
    assert get_group_layout(window).uses_packed_sfa_main_cache
    result = builder.get_kv_cache_config_from_groups(value, groups, num_blocks=14)
    assert any(t.host_resident for t in result.kv_cache_tensors)
    window_tensor = next(t for t in result.kv_cache_tensors if "window" in t.layers)
    assert not window_tensor.host_resident
    assert window_tensor.block_stride % (128 * 656) == 0


@pytest.mark.parametrize("dtype", [torch.int8, torch.float8_e4m3fn])
def test_window_layers_do_not_inflate_shared_hisparse_pages(dtype):
    value, _ = _cache_configs(pool_connector=None, block_size=128)
    value.model_config.hf_config.model_type = "glm_loop_text"
    leaders = {0, 1, *range(2, 78, 4)}
    specs = {
        f"layers.{layer}.main": MLAAttentionSpec(
            block_size=128,
            num_kv_heads=1,
            head_size=656,
            dtype=dtype,
            is_index_group_leader=layer in leaders,
            cache_role=SparseCacheRole.SPARSE,
        )
        for layer in range(78)
    }
    specs.update(
        {
            f"layers.{layer}.indexer": MLAAttentionSpec(
                block_size=128,
                num_kv_heads=1,
                head_size=130,
                dtype=torch.int8,
                cache_role=SparseCacheRole.INDEXER,
            )
            for layer in sorted(leaders)
        }
    )
    specs.update(
        {
            f"layers.{layer}.window": Glm54WindowCacheSpec(
                block_size=128,
                num_kv_heads=1,
                head_size=656,
                dtype=dtype,
                sliding_window=128,
                uses_packed_sfa_main_cache=True,
                block_stride_alignment=128 * 656,
            )
            for layer in range(26, 54)
        }
    )
    builder = AscendKVCacheConfigBuilder()
    groups = builder.get_kv_cache_groups(value, builder_inputs(specs))
    windows = [group for group in groups if isinstance(get_group_layout(group), Glm54WindowCacheSpec)]
    others = [group for group in groups if not isinstance(get_group_layout(group), Glm54WindowCacheSpec)]
    names = [name for group in windows for name in group.layer_names]
    assert len(names) == len(set(names)) == 28
    assert set(names) == {name for name in specs if name.endswith(".window")}
    assert all(not group.host_resident and get_group_layout(group).uses_packed_sfa_main_cache for group in windows)
    # Window pages may add alignment, but must not multiply the page width
    # of the full-length Indexer or the existing Resident/Hot groups.
    assert _pool_bytes_per_block(value, groups) <= 2 * _pool_bytes_per_block(value, others)
    cache = builder.get_kv_cache_config_from_groups(value, groups, num_blocks=14)
    tensors = [tensor for tensor in cache.kv_cache_tensors if set(tensor.layers) & set(names)]
    assert sum(len(tensor.layers) for tensor in tensors) == 28
    assert all(not tensor.host_resident and tensor.block_stride % (128 * 656) == 0 for tensor in tensors)
