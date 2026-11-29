# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.v1.kv_cache_interface import MLAAttentionSpec

from vllm_ascend.attention import utils as attention_utils
from vllm_ascend.attention.attention_v1 import AscendAttentionState
from vllm_ascend.attention.sfa_hisparse import AscendHiSparseImpl
from vllm_ascend.attention.sfa_v1 import AscendSFAImpl
from vllm_ascend.models.glm54 import loop as loop_module
from vllm_ascend.models.glm54.config import LoopConfig
from vllm_ascend.models.glm54.loop import DampGate, interleaved_rope, mrope_axis_map, two_bank_mla
from vllm_ascend.ops.tilelang import two_bank_mla as tilelang_module
from vllm_ascend.ops.tilelang.two_bank_mla import _use_pipelined_c8, two_bank_mla_tilelang
from vllm_ascend.ops.tilelang.two_bank_mla_config import select_head_tile, select_split_count


@pytest.fixture
def attention_update(monkeypatch):
    def update(lses, outputs, update_type):
        assert update_type == 0
        assert all(tensor.dtype == torch.float32 for tensor in (*lses, *outputs))
        scores = torch.stack(lses)
        weights = scores.masked_fill(scores.isinf(), -torch.inf).softmax(dim=0)
        return (torch.stack(outputs) * weights.unsqueeze(-1)).sum(dim=0), None

    mock = Mock(side_effect=update)
    monkeypatch.setattr(attention_utils.torch_npu, "npu_attention_update", mock)
    return mock


def test_window_spec_accepts_core_mla_spec():
    source = Mock(layer_name="model.layers.2.attn")
    source.get_kv_cache_spec.return_value = MLAAttentionSpec(
        block_size=128, num_kv_heads=1, head_size=576, dtype=torch.bfloat16
    )
    config = SimpleNamespace(compilation_config=SimpleNamespace(static_forward_context={}))
    cache = loop_module.LoopKVCache(source, "model.layers.4.attn", 128, config)
    spec = cache.get_kv_cache_spec(config)
    assert spec.block_size == spec.sliding_window == 128
    assert spec.source_layer_index == 2
    assert not spec.uses_packed_sfa_main_cache
    assert cache.hisparse_cache is None


def test_hisparse_fp8_loop_window_uses_packed_c8_spec():
    impl = AscendHiSparseImpl.__new__(AscendHiSparseImpl)
    impl.pcp_enabled = False
    impl.enable_sparse_sfa_c8 = True
    impl.c8_cache_dtype = torch.float8_e4m3fn
    impl.sfa_qsfa_packed_kv_head_dim = 656
    source = Mock(layer_name="model.layers.2.attn", impl=impl)
    source.get_kv_cache_spec.return_value = MLAAttentionSpec(
        block_size=128, num_kv_heads=1, head_size=576, dtype=torch.float8_e4m3fn, cache_dtype_str="fp8"
    )
    config = SimpleNamespace(
        compilation_config=SimpleNamespace(static_forward_context={}),
        model_config=SimpleNamespace(enforce_eager=True),
    )

    spec = loop_module.LoopKVCache(source, "model.layers.4.attn", 128, config).get_kv_cache_spec(config)

    assert spec.dtype == torch.float8_e4m3fn
    assert spec.head_size == 656
    assert spec.uses_packed_sfa_main_cache
    assert spec.get_block_stride_alignment() % 656 == 0


@pytest.mark.parametrize("resident_prefill", [False, True])
def test_hisparse_fp8_loop_uses_resolved_history_and_its_own_window(monkeypatch, attention_update, resident_prefill):
    impl = AscendHiSparseImpl.__new__(AscendHiSparseImpl)
    impl.pcp_enabled = False
    impl.enable_sparse_sfa_c8 = True
    impl.enable_sparse_sfa_turboquant = False
    impl.sfa_qsfa_tile_size = 128
    history = torch.zeros(2, 128, 656, dtype=torch.uint8).view(torch.float8_e4m3fn)
    indices = torch.tensor([[1], [0]], dtype=torch.int32)
    retained = torch.tensor([[129]], dtype=torch.int32)
    impl.topk_indices_buffer = indices
    impl._loop_decode_kv = (history, retained)
    impl.hisparse_cache = Mock()
    impl.hisparse_cache.runtime.cache_ops.attention_capacity = 256
    impl._stage_prefill_topk = Mock(return_value=(history, retained))
    q_latent = torch.ones(2, 1, 512, dtype=torch.bfloat16)
    q_rope = torch.zeros(2, 1, 64, dtype=torch.bfloat16)
    impl._try_c8_resident_prefill = Mock(
        return_value=(q_latent[1:] * 2, torch.zeros(1, 1)) if resident_prefill else None
    )
    impl._project_native_qkv = Mock(return_value=(None, None))
    impl._finish_native_qkv = Mock(return_value=(q_latent, q_rope))
    impl._start_o_proj_weight_gather = Mock()
    impl._v_up_proj = lambda value: value.squeeze(1)
    impl._finalize_o_proj = lambda value, out: out.copy_(value)
    latent = torch.ones(2, 512).to(torch.float8_e4m3fn)
    rope = torch.zeros(2, 64, dtype=torch.bfloat16)
    scales = torch.ones(2, 4, dtype=torch.float32)
    monkeypatch.setattr(AscendSFAImpl, "_exec_kv_local", Mock(return_value=(rope, latent, scales)))
    source = Mock(impl=impl)
    config = SimpleNamespace(
        compilation_config=SimpleNamespace(static_forward_context={}),
        model_config=SimpleNamespace(enforce_eager=True),
    )
    cache = loop_module.LoopKVCache(source, "loop", 128, config)
    window = torch.zeros_like(history.view(torch.uint8)).view(torch.float8_e4m3fn)
    cache.kv_cache = window.unsqueeze(1)
    table = torch.tensor([[0], [1]], dtype=torch.int32)
    local = SimpleNamespace(slot_mapping=torch.tensor([1, 130]), block_table=table)
    monkeypatch.setattr(loop_module, "get_forward_context", lambda: SimpleNamespace(attn_metadata={"loop": local}))
    scatter = Mock()
    monkeypatch.setattr(loop_module.cache_ops, "scatter_packed_kv", scatter)
    metadata = SimpleNamespace(
        num_actual_tokens=2,
        num_decode_tokens=1,
        query_start_loc=torch.tensor([0, 1, 2]),
        cum_query_lens=torch.tensor([1, 2]),
        seq_lens=torch.tensor([2, 3]),
        req_id_per_token=torch.tensor([0, 1]),
        cos=q_rope,
        sin=q_rope,
    )

    def run_bank(query, rotary, bank, topk, *, return_lse, indices_are_mapped=False):
        assert return_lse
        if bank is history:
            torch.testing.assert_close(topk, retained)
            return query * 2, torch.zeros_like(query[..., 0], dtype=torch.float32)
        assert bank.data_ptr() == window.data_ptr()
        torch.testing.assert_close(topk[:, :4], torch.tensor([[1, 0, -1, -1], [130, 129, 128, -1]], dtype=torch.int32))
        return query * 4, torch.zeros_like(query[..., 0], dtype=torch.float32)

    impl._c8_physical_attention = Mock(side_effect=run_bank)
    output = torch.empty_like(q_latent.squeeze(1))
    cache.attend(torch.ones(2, 4), None, metadata, output)

    assert impl._loop_decode_kv is None
    impl.hisparse_cache.swap_in.assert_not_called()
    assert impl._stage_prefill_topk.call_count == int(not resident_prefill)
    assert impl._c8_physical_attention.call_args_list[0].kwargs["indices_are_mapped"]
    assert scatter.call_args.args[2].data_ptr() == window.data_ptr()
    assert scatter.call_args.args[0].shape == (2, 656)
    torch.testing.assert_close(output, torch.full_like(output, 3))


def test_hisparse_loop1_retains_exact_decode_view_and_indices():
    impl = AscendHiSparseImpl.__new__(AscendHiSparseImpl)
    impl.has_kv_reuse_cache = True
    impl.enable_sparse_sfa_c8 = False
    impl.index_group_index = 0
    cache, physical = torch.empty(2, 2, 3), torch.tensor([[1, 0]], dtype=torch.int32)
    impl.index_group = Mock()
    impl.index_group.physical_kv_cache.return_value = cache
    impl.hisparse_cache = SimpleNamespace(
        source_block_table=torch.tensor([[0]]),
        swap_in=Mock(return_value=physical),
        runtime=SimpleNamespace(cache_ops=SimpleNamespace(attention_capacity=0)),
    )
    query = torch.ones(1, 1, 2)
    impl._attention_physical = Mock(return_value=query)
    metadata = SimpleNamespace(
        num_prefills=0,
        num_decode_tokens=1,
        req_id_per_token=torch.tensor([0]),
        query_start_loc=torch.tensor([0, 1]),
        block_size=2,
    )

    impl._execute_sparse_flash_attention_process(query, None, None, physical, metadata, None, None)

    impl.hisparse_cache.swap_in.assert_called_once()
    retained_cache, retained_indices = impl._loop_decode_kv
    assert retained_cache is cache and retained_indices is physical


@pytest.mark.parametrize("kernel_view", [False, True])
def test_hisparse_loop_reuses_first_decode_bank_and_writes_only_window(monkeypatch, attention_update, kernel_view):
    impl = AscendHiSparseImpl.__new__(AscendHiSparseImpl)
    impl.pcp_enabled = False
    impl.enable_sparse_sfa_c8 = False
    impl.enable_sparse_sfa_turboquant = False
    impl.kv_lora_rank = 2
    impl.scale = 0.5
    impl.topk_indices_buffer = torch.tensor([[1, 0], [0, 3]], dtype=torch.int32)
    q_latent = torch.tensor([[[1.0, 2.0]], [[2.0, -1.0]]])
    q_rope = torch.ones(2, 1, 1)
    source_rows = torch.arange(12, dtype=torch.float32).view(2, 2, 3) / 10
    hot = source_rows.flip(0)
    staged = source_rows[1:].flip(1).contiguous()
    impl._loop_decode_kv = (hot, torch.tensor([[3, 2]], dtype=torch.int32))
    impl.hisparse_cache = Mock()
    impl._stage_prefill_topk = Mock(return_value=(staged, torch.tensor([[1, -1]], dtype=torch.int32)))
    impl._workspace = Mock(return_value=(torch.empty(1, 2, 1, 2), torch.empty(1, 2, 1, 1)))
    impl._project_native_qkv = Mock(return_value=(None, None))
    latent, rope = torch.tensor([[1.4, 1.5], [1.8, 1.9]]), torch.tensor([[1.6], [2.0]])
    impl._prepare_bf16_kv = Mock(return_value=(latent, rope))
    impl._finish_native_qkv = Mock(return_value=(q_latent, q_rope))
    impl.preprocess_kv_reuse = Mock(side_effect=AssertionError("source cache write"))
    impl._start_o_proj_weight_gather = Mock()
    impl._v_up_proj = lambda value: value.squeeze(1)
    impl._finalize_o_proj = lambda value, out: out.copy_(value)
    source = Mock(impl=impl)
    config = SimpleNamespace(
        compilation_config=SimpleNamespace(static_forward_context={}),
        model_config=SimpleNamespace(enforce_eager=True),
    )
    cache = loop_module.LoopKVCache(source, "loop", 2, config)
    assert cache.get_attn_backend().get_builder_cls() is loop_module.AscendSFAMetadataBuilder
    window_rows = torch.zeros(2, 2, 3)
    cache.kv_cache = window_rows if kernel_view else window_rows.unsqueeze(1)
    metadata = SimpleNamespace(
        num_actual_tokens=2,
        num_decode_tokens=1,
        query_start_loc=torch.tensor([0, 1, 2]),
        seq_lens=torch.tensor([2, 2]),
        req_id_per_token=torch.tensor([0, 1]),
        block_table=torch.tensor([[0], [1]]),
        cos=torch.ones(2, 1, 1, 1),
        sin=torch.zeros(2, 1, 1, 1),
    )
    local_metadata = SimpleNamespace(slot_mapping=torch.tensor([1, 3]), block_table=metadata.block_table)
    monkeypatch.setattr(
        loop_module, "get_forward_context", lambda: SimpleNamespace(attn_metadata={"loop": local_metadata})
    )

    def scatter(kv, rotary, packed, slots):
        assert packed.data_ptr() == cache.kv_cache.data_ptr()
        packed.view(-1, 3)[slots] = torch.cat((kv, rotary), dim=-1)

    def pack(packed, indices, latent_out, rope_out, latent_dim):
        rows = packed.view(-1, 3)[indices.clamp_min(0)]
        latent_out[:, :, 0] = rows[..., :latent_dim]
        rope_out[:, :, 0] = rows[..., latent_dim:]

    monkeypatch.setattr(loop_module.cache_ops, "scatter_packed_kv", scatter)
    monkeypatch.setattr(loop_module.cache_ops, "pack_attention_rows", pack)
    output = torch.empty(2, 2)
    cache.attend(torch.ones(2, 4), None, metadata, output)
    impl.hisparse_cache.swap_in.assert_not_called()
    assert impl._loop_decode_kv is None
    torch.testing.assert_close(impl._stage_prefill_topk.call_args.args[0], torch.tensor([[0, -1]], dtype=torch.int32))
    impl.preprocess_kv_reuse.assert_not_called()
    expected = two_bank_mla(
        q_latent,
        q_rope,
        source_rows.unsqueeze(2).split((2, 1), dim=-1),
        window_rows.unsqueeze(2).split((2, 1), dim=-1),
        impl.topk_indices_buffer,
        metadata.block_table,
        metadata.query_start_loc,
        metadata.seq_lens,
        cache.window,
        impl.scale,
    )
    torch.testing.assert_close(output, expected.squeeze(1))
    torch.testing.assert_close(window_rows[:, 0], torch.zeros(2, 3))


def test_later_slot_dispatches_with_source_bank_and_its_own_metadata(monkeypatch):
    impl = AscendSFAImpl.__new__(AscendSFAImpl)
    impl._parallel_o_proj = None
    impl.pcp_enabled = False
    impl.enable_sparse_sfa_c8 = False
    impl.enable_sparse_sfa_turboquant = False
    impl.topk_indices_buffer = torch.tensor([[0], [1]])
    impl.scale = 0.5
    query = torch.ones(2, 1, 4)
    impl.preprocess_kv_reuse = Mock(return_value=(query, query))
    impl._start_o_proj_weight_gather = Mock()
    impl._v_up_proj = lambda value: value.flatten(1)
    impl._finalize_o_proj = lambda value, output: output.copy_(value)
    source = Mock(impl=impl, layer_name="model.layers.2.attn", kv_cache=(torch.empty(1),))
    config = SimpleNamespace(compilation_config=SimpleNamespace(static_forward_context={}))
    cache = loop_module.LoopKVCache(source, "model.layers.4.attn", 128, config)
    cache.kv_cache = (torch.empty(2),)
    main = SimpleNamespace(
        num_actual_tokens=2,
        num_input_tokens=2,
        cos=None,
        sin=None,
        block_table=torch.tensor([[1]]),
        query_start_loc=torch.tensor([0, 2]),
        seq_lens=torch.tensor([2]),
    )
    window = SimpleNamespace(
        num_input_tokens=2,
        cos=torch.ones(2, 1, 1, 4),
        sin=torch.zeros(2, 1, 1, 4),
        block_table=torch.tensor([[2]]),
        slot_mapping=torch.tensor([8, 9]),
    )
    context = SimpleNamespace(attn_metadata={source.layer_name: main, cache.layer_name: window})
    monkeypatch.setattr(loop_module, "get_forward_context", lambda: context)
    monkeypatch.setattr(
        loop_module,
        "get_ascend_config",
        lambda: SimpleNamespace(ascend_fusion_config=SimpleNamespace(fusion_ops_two_bank_mla=False)),
    )
    attention = Mock(return_value=query)
    monkeypatch.setattr(loop_module, "two_bank_mla", attention)
    output = torch.empty(2, 4)
    cache.impl.forward(cache.layer_name, torch.ones(2, 4), cache.kv_cache, window, output)
    torch.testing.assert_close(output, torch.ones_like(output))
    assert attention.call_args.args[2] is source.kv_cache
    assert attention.call_args.args[3] is cache.kv_cache
    assert attention.call_args.args[5] is main.block_table
    assert attention.call_args.kwargs["local_block_table"] is window.block_table
    assert impl.preprocess_kv_reuse.call_args.kwargs["attn_metadata"] is window
    assert main.cos is None and main.sin is None
    impl.kv_reuse_prolog_weight_uk = torch.empty(3)
    assert cache.impl.kv_reuse_prolog_weight_uk is impl.kv_reuse_prolog_weight_uk


@pytest.mark.parametrize("use_prolog", [True, False], ids=["prolog", "native"])
@pytest.mark.parametrize(
    "mode",
    ["prefill", "prefill-fusion-off", "mixed", "pcp-mixed", "decode", "decode-c16", "spec-decode", "pcp-prefill"],
)
def test_loop2_preprocessing_writes_only_window_slots(monkeypatch, attention_update, use_prolog, mode):
    fused = mode in ("prefill", "mixed", "decode", "spec-decode")
    state = {
        "prefill": AscendAttentionState.ChunkedPrefill,
        "prefill-fusion-off": AscendAttentionState.ChunkedPrefill,
        "mixed": AscendAttentionState.SpecDecoding,
        "pcp-mixed": AscendAttentionState.SpecDecoding,
        "decode": AscendAttentionState.DecodeOnly,
        "decode-c16": AscendAttentionState.DecodeOnly,
        "spec-decode": AscendAttentionState.SpecDecoding,
        "pcp-prefill": AscendAttentionState.DecodeOnly,
    }[mode]
    backing = torch.zeros((3, 4, 1, 32), dtype=torch.int8)
    backing[1].fill_(3)
    main_cache, window_cache = (backing.view_as(backing),), (backing.view_as(backing),)
    hidden_states = torch.zeros(3, 8)
    query = torch.zeros(2, 1, 512, dtype=torch.bfloat16)
    rotary = torch.zeros(2, 1, 64, dtype=torch.bfloat16)
    weight_uk = torch.empty(1, 8, 8)
    main = SimpleNamespace(
        num_actual_tokens=2,
        num_decode_tokens=1 if mode.endswith("mixed") else (0 if mode.startswith("prefill") else 2),
        uses_pcp_sharded_layout=False,
        attn_state=state,
        pcp_has_global_prefill=mode == "pcp-prefill",
        cos=torch.ones(3, 1, 1, 8),
        sin=torch.zeros(3, 1, 1, 8),
        slot_mapping=torch.tensor([4, 5, -1]),
        block_table=torch.tensor([[1]]),
        query_start_loc=torch.tensor([0, 2]),
        seq_lens=torch.tensor([2]),
    )
    window = SimpleNamespace(
        uses_pcp_sharded_layout=False, slot_mapping=torch.tensor([8, 9, -1]), block_table=torch.tensor([[2]])
    )
    context = SimpleNamespace(attn_metadata={"loop": window})
    monkeypatch.setattr(loop_module, "get_forward_context", lambda: context)
    tilelang = Mock(return_value=query + 4)
    torch_banks = Mock(return_value=query + 4)
    monkeypatch.setattr(tilelang_module, "two_bank_mla_tilelang", tilelang)
    monkeypatch.setattr(loop_module, "two_bank_mla", torch_banks)
    monkeypatch.setattr(
        loop_module,
        "get_ascend_config",
        lambda: SimpleNamespace(
            ascend_fusion_config=SimpleNamespace(fusion_ops_two_bank_mla=mode != "prefill-fusion-off")
        ),
    )
    impl = AscendSFAImpl.__new__(AscendSFAImpl)
    impl.pcp_enabled = mode in ("pcp-prefill", "pcp-mixed")
    impl.is_pcp_decode_sharded = False
    impl.kv_reuse_prolog_weight_uk = weight_uk if use_prolog else None
    impl.enable_sparse_sfa_c8 = mode != "decode-c16"
    impl.enable_sparse_sfa_turboquant = False
    impl.sfa_qsfa_tile_size = 4
    impl.qk_rope_head_dim = 8
    impl.scale = 0.5
    impl._project_native_qkv = Mock(return_value=(query, query))
    impl._q_proj_and_k_up_proj = Mock(return_value=(query, query))
    impl.rope_single = Mock(return_value=rotary)
    impl._on_query_ready = Mock()
    impl._on_kv_cache_written = Mock()
    impl._start_o_proj_weight_gather = Mock()
    impl._finalize_o_proj = Mock()
    impl._v_up_proj = Mock()
    source = Mock(impl=impl)
    config = SimpleNamespace(compilation_config=SimpleNamespace(static_forward_context={}))
    loop = loop_module.LoopKVCache(source, "loop", 128, config)
    loop.kv_cache = window_cache
    impl.topk_indices_buffer = torch.tensor([[0], [1], [-1]])
    before = backing.clone()

    def write_window(cache, slots, attn_metadata):
        assert cache is window_cache
        assert attn_metadata is window
        torch.testing.assert_close(slots, window.slot_mapping[:2])
        cache[0].view(-1, backing.shape[-1])[slots] = 7

    def write_prolog(hidden, cache, cos, sin, slots, *, attn_metadata, weight_uk, use_indexer):
        assert hidden.shape[0] == cos.shape[0] == sin.shape[0] == 2
        assert weight_uk is impl.kv_reuse_prolog_weight_uk
        assert use_indexer is False
        write_window(cache, slots, attn_metadata)
        return hidden, query, rotary, None

    def write_packed_kv(k_rope, k_latent, scale, cache, slots, attn_metadata):
        write_window(cache, slots, attn_metadata)

    def exec_kv(kv, cos, sin, cache, slots, attn_metadata):
        if mode == "decode-c16":
            write_window(cache, slots, attn_metadata)
        return query, query, query

    impl.exec_kv = Mock(side_effect=exec_kv)
    impl._sfa_preprocess_prolog_v3 = Mock(side_effect=write_prolog)
    impl._store_packed_kv_cache = Mock(side_effect=write_packed_kv)
    loop.attend(hidden_states, main_cache, main, torch.zeros(3, 8))
    assert impl._sfa_preprocess_prolog_v3.call_count == int(use_prolog)
    assert impl._project_native_qkv.call_count == int(not use_prolog)
    assert impl.exec_kv.call_count == int(not use_prolog)
    assert impl._store_packed_kv_cache.call_count == int(not use_prolog and mode != "decode-c16")
    impl._on_query_ready.assert_not_called()
    impl._on_kv_cache_written.assert_not_called()
    if fused:
        attention_update.assert_not_called()
        torch_banks.assert_not_called()
        tilelang.assert_called_once()
        args, kwargs = tilelang.call_args
        assert args[2] is main_cache and args[3] is window_cache
        torch.testing.assert_close(args[4], impl.topk_indices_buffer[:2])
        assert args[5] is main.block_table and kwargs["local_block_table"] is window.block_table
        assert kwargs["quant_block_size"] == impl.sfa_qsfa_tile_size
    else:
        tilelang.assert_not_called()
        torch_banks.assert_called_once()
        args, kwargs = torch_banks.call_args
        assert args[2] is main_cache and args[3] is window_cache
        torch.testing.assert_close(args[4], impl.topk_indices_buffer[:2])
        assert args[5] is main.block_table and kwargs["local_block_table"] is window.block_table
        assert kwargs["separate_banks"]
        assert kwargs["quant_block_size"] == (None if mode == "decode-c16" else impl.sfa_qsfa_tile_size)
    torch.testing.assert_close(impl._v_up_proj.call_args.args[0], query + 4)
    before[2, :2].fill_(7)
    torch.testing.assert_close(backing, before, rtol=0, atol=0)


@pytest.mark.parametrize("window", [1, 3, 128])
@pytest.mark.parametrize("separate_banks", [False, True])
def test_two_bank_matches_concatenated_attention_with_ragged_paged_history(window, separate_banks, attention_update):
    torch.manual_seed(17)
    page_size, latent_dim, rope_dim, heads = 4, 8, 4, 2
    first = tuple(torch.randn(7, page_size, 1, dim) for dim in (latent_dim, rope_dim))
    local = tuple(torch.randn_like(value) for value in first)
    first_before = tuple(value.clone() for value in first)
    block_table = torch.tensor([[4, 1, 6], [3, 5, 2]])
    local_table = torch.tensor([[1, 6, 4], [5, 2, 3]])
    starts = torch.tensor([0, 3, 4])
    lengths = torch.tensor([7, 10])
    q_latent = torch.randn(4, heads, latent_dim)
    q_rope = torch.randn(4, heads, rope_dim)
    indices = torch.tensor([[[0, 4, -1, 6]], [[1, 5, 6, -1]], [[0, 6, 2, -1]], [[9, 3, 1, -1]]])
    expected = []
    for token, (request, position) in enumerate([(0, 4), (0, 5), (0, 6), (1, 9)]):
        keys, values = [], []
        sparse_positions = [value for value in indices[token].flatten().tolist() if 0 <= value <= position]
        local_positions = list(range(max(0, position - window + 1), position + 1))
        for bank, positions, table in ((first, sparse_positions, block_table), (local, local_positions, local_table)):
            for logical_position in positions:
                page = table[request, logical_position // page_size]
                offset = logical_position % page_size
                latent, rope = (component[page, offset, 0] for component in bank)
                keys.append(torch.cat((latent, rope)))
                values.append(latent)
        query = torch.cat((q_latent[token], q_rope[token]), dim=-1)
        scores = query @ torch.stack(keys).T * 0.3
        expected.append(scores.softmax(-1) @ torch.stack(values))
    result = two_bank_mla(
        q_latent,
        q_rope,
        first,
        local,
        indices,
        block_table,
        starts,
        lengths,
        window,
        0.3,
        local_block_table=local_table,
        separate_banks=separate_banks,
    )
    torch.testing.assert_close(result, torch.stack(expected))
    for actual, original in zip(first, first_before):
        torch.testing.assert_close(actual, original, rtol=0, atol=0)


def test_overlap_preserves_both_representations_and_excludes_future():
    first = (torch.tensor([[[[2.0]], [[float("nan")]]]]), torch.zeros(1, 2, 1, 1))
    local = (torch.tensor([[[[6.0]], [[float("nan")]]]]), torch.zeros(1, 2, 1, 1))
    result = two_bank_mla(
        torch.zeros(1, 1, 1),
        torch.zeros(1, 1, 1),
        first,
        local,
        torch.tensor([[[0, 1, -1]]]),
        torch.tensor([[0]]),
        torch.tensor([0, 1]),
        torch.tensor([1]),
        128,
        1.0,
    )
    torch.testing.assert_close(result, torch.tensor([[[4.0]]]))


def test_packed_fp8_banks_match_dense_reference_across_query_tiles():
    torch.manual_seed(23)
    tokens = 67
    shape = (9, 8, 1)
    q_latent = torch.randn(tokens, 2, 8, dtype=torch.bfloat16)
    q_rope = torch.randn(tokens, 2, 4, dtype=torch.bfloat16)
    banks = []
    packed_banks = []
    for _ in range(2):
        latent = (torch.randn(*shape, 8) * 3).to(torch.float8_e4m3fn)
        rope = torch.randn(*shape, 4, dtype=torch.bfloat16)
        scales = torch.rand(*shape, 2) + 0.1
        packed = torch.cat((latent.view(torch.uint8), rope.view(torch.uint8), scales.view(torch.uint8)), dim=-1)
        packed_banks.append((packed.view(torch.float8_e4m3fn),))
        banks.append(((latent.float().unflatten(-1, (2, 4)) * scales.unsqueeze(-1)).flatten(-2), rope))
    indices = torch.stack((torch.zeros(tokens, dtype=torch.int32), torch.arange(tokens, dtype=torch.int32)), dim=1)
    tables = torch.arange(9, dtype=torch.int32)[None, :]
    starts = torch.tensor([0, tokens], dtype=torch.int32)
    lengths = torch.tensor([tokens], dtype=torch.int32)
    expected = two_bank_mla(q_latent, q_rope, *banks, indices, tables, starts, lengths, 5, 0.2, tables.flip(1))
    actual = two_bank_mla(
        q_latent, q_rope, *packed_banks, indices, tables, starts, lengths, 5, 0.2, tables.flip(1), quant_block_size=4
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_split_lse_merge_matches_union(attention_update):
    torch.manual_seed(29)
    scores = torch.randn(2, 9) * 30
    values = torch.randn(9, 5)
    left, right = scores[:, :4], scores[:, 4:]
    merged = loop_module._merge_bank_lse(
        left.softmax(-1) @ values[:4], left.logsumexp(-1), right.softmax(-1) @ values[4:], right.logsumexp(-1)
    )
    torch.testing.assert_close(merged, scores.softmax(-1) @ values)


def test_split_lse_treats_empty_banks_and_padded_rows_as_absent(attention_update):
    main = (torch.tensor([2.0, float("nan")], dtype=torch.bfloat16).view(1, 2, 1, 1),)
    local = (torch.tensor([6.0, float("nan")], dtype=torch.bfloat16).view(1, 2, 1, 1),)
    merged = two_bank_mla(
        torch.zeros(3, 1, 1, dtype=torch.bfloat16),
        torch.empty(3, 1, 0, dtype=torch.bfloat16),
        (*main, torch.empty(1, 2, 1, 0, dtype=torch.bfloat16)),
        (*local, torch.empty(1, 2, 1, 0, dtype=torch.bfloat16)),
        torch.tensor([[0, 1], [-1, -1], [-1, -1]]),
        torch.tensor([[0], [0], [0]]),
        torch.tensor([0, 1, 2, 3]),
        torch.tensor([1, 1, 0]),
        2,
        1.0,
        separate_banks=True,
    )
    torch.testing.assert_close(merged.flatten(), torch.tensor([4, 6, 0], dtype=torch.bfloat16))


def test_empty_queries():
    q = torch.empty(0, 2, 8)
    bank = (torch.empty(0, 4, 1, 8), torch.empty(0, 4, 1, 4))
    result = two_bank_mla(
        q,
        torch.empty(0, 2, 4),
        bank,
        bank,
        torch.empty(0, 1, 4, dtype=torch.int32),
        torch.empty(0, 0, dtype=torch.int32),
        torch.tensor([0]),
        torch.tensor([]),
        128,
        1.0,
    )
    assert result.shape == q.shape


def test_gate_uses_pass_input_and_independent_parameters():
    gate = DampGate(4)
    other = DampGate(4)
    with torch.no_grad():
        gate.proj.weight.zero_()
        gate.proj.bias.zero_()
    inputs = torch.randn(3, 4)
    candidate = torch.randn(3, 4)
    torch.testing.assert_close(gate(inputs, candidate), (inputs + candidate) / 2)
    assert gate.proj.weight.data_ptr() != other.proj.weight.data_ptr()


@pytest.mark.parametrize("start,end,window", [(-1, 4, 128), (2, 2, 128), (2, 7, 128), (2, 4, 0), (True, 4, 128)])
def test_invalid_loop_config(start, end, window):
    config = SimpleNamespace(
        glm54_dummy=True, loop_start_layer=start, loop_end_layer=end, loop_window_size=window, num_hidden_layers=6
    )
    with pytest.raises(ValueError):
        LoopConfig.from_hf_config(config)


def test_checkpoint_requires_loop_layout():
    with pytest.raises(ValueError, match="loop regions"):
        LoopConfig.from_hf_config(SimpleNamespace(glm54_dummy=False))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_gate_matches_checkpoint_formula_with_bias_and_dtype_epsilon(dtype):
    torch.manual_seed(41)
    gate = DampGate(8).to(dtype=dtype)
    inputs = torch.randn(3, 8, dtype=dtype) * 0.01
    candidate = torch.randn_like(inputs)
    normalized = torch.nn.functional.rms_norm(inputs, (8,))
    beta = torch.nn.functional.linear(normalized, gate.proj.weight, gate.proj.bias).sigmoid()
    expected = inputs + beta * (candidate - inputs)
    torch.testing.assert_close(gate(inputs, candidate), expected, rtol=0, atol=0)
    assert set(gate.state_dict()) == {"proj.weight", "proj.bias"}


def test_physical_loop_layout_from_full_checkpoint():
    config = SimpleNamespace(
        loop_prelude_layers=26,
        loop_layers=28,
        loop_coda_layers=24,
        loop_cycles=2,
        loop_swa_window=128,
        num_hidden_layers=78,
    )
    assert LoopConfig.from_hf_config(config) == LoopConfig(26, 54, 128)
    config.loop_cycles = 3
    with pytest.raises(ValueError, match="two loop cycles"):
        LoopConfig.from_hf_config(config)


def test_mrope_matches_ascend_rotary_layout_and_reduces_to_text_rope():
    expected_axes = [0, 1, 2] * 8 + [1, 1, 2, 1, 1, 2, 2, 2]
    assert mrope_axis_map([8, 12, 12]) == expected_axes
    axes = torch.tensor(expected_axes)
    frequency = 8000000 ** (-torch.arange(0, 64, 2).float() / 64)
    positions = torch.tensor([[3, 4], [7, 9], [11, 15]])
    cos, sin = interleaved_rope(positions, frequency, axes, torch.float32)
    expected_angles = torch.stack([positions[axis] * frequency[column] for column, axis in enumerate(axes)], dim=1)
    torch.testing.assert_close(cos[:, 0, 0, :32], expected_angles.cos())
    torch.testing.assert_close(sin[:, 0, 0, :32], expected_angles.sin())
    torch.testing.assert_close(cos[..., :32], cos[..., 32:])
    torch.testing.assert_close(sin[..., :32], sin[..., 32:])
    text_cos, text_sin = interleaved_rope(positions[0], frequency, axes, torch.float32)
    text_angles = positions[0, :, None] * frequency
    torch.testing.assert_close(text_cos[:, 0, 0, :32], text_angles.cos())
    torch.testing.assert_close(text_sin[:, 0, 0, :32], text_angles.sin())
    torch.testing.assert_close(text_cos[..., :32], text_cos[..., 32:])
    torch.testing.assert_close(text_sin[..., :32], text_sin[..., 32:])


def tilelang_inputs():
    q = torch.empty(1, 2, 8, dtype=torch.bfloat16)
    rope = torch.empty(1, 2, 4, dtype=torch.bfloat16)
    bank = tuple(torch.empty(1, 4, 1, dim, dtype=q.dtype) for dim in (8, 4))
    return [
        q,
        rope,
        bank,
        bank,
        torch.tensor([[[0, -1]]], dtype=torch.int32),
        torch.tensor([[0]], dtype=torch.int32),
        torch.tensor([0, 1], dtype=torch.int32),
        torch.tensor([1], dtype=torch.int32),
        3,
        0.3,
    ]


@pytest.mark.parametrize(
    "argument,replacement,match",
    [
        (0, torch.empty(1, 8), "queries"),
        (1, torch.empty(1, 3, 4), "queries"),
        (4, torch.empty(1, 2, 3, dtype=torch.int32), "singleton"),
        (4, torch.empty(2, 3, dtype=torch.int32), "one row"),
        (4, torch.zeros(1, 1, 2), "metadata"),
        (5, torch.empty(1, 0, dtype=torch.int32), "block tables"),
        (6, torch.tensor([0], dtype=torch.int32), "query_start_loc"),
        (8, 0, "window"),
        (8, True, "window"),
        (9, float("nan"), "scale"),
    ],
)
def test_tilelang_rejects_invalid_contract_before_importing_compiler(argument, replacement, match):
    inputs = tilelang_inputs()
    inputs[argument] = replacement
    with pytest.raises(ValueError, match=match):
        two_bank_mla_tilelang(*inputs)


def test_tilelang_requires_npu_for_nonempty_inputs():
    with pytest.raises(ValueError, match="Ascend 950"):
        two_bank_mla_tilelang(*tilelang_inputs())


def test_tilelang_empty_input_requires_no_compiler_or_device():
    inputs = tilelang_inputs()
    inputs[0] = inputs[0][:0]
    inputs[1] = inputs[1][:0]
    inputs[4] = inputs[4][:0]
    inputs[5] = inputs[5][:0, :0]
    inputs[6] = torch.tensor([0], dtype=torch.int32)
    inputs[7] = inputs[7][:0]
    output = two_bank_mla_tilelang(*inputs)
    assert output.shape == inputs[0].shape
    assert output.dtype == inputs[0].dtype


@pytest.mark.parametrize("storage_dtype", [torch.float8_e4m3fn, torch.int8])
@pytest.mark.parametrize("packed_banks", [(True, False), (False, True), (True, True)])
@pytest.mark.parametrize("rope_dim", [0, 4])
def test_independent_c8_banks_match_dequantized_reference(storage_dtype, packed_banks, rope_dim):
    torch.manual_seed(43)
    shape = (2, 3, 1)
    dense, caches = [], []
    for packed in packed_banks:
        payload = torch.randint(-7, 8, (*shape, 8)).to(storage_dtype)
        rope = torch.randn(*shape, rope_dim, dtype=torch.bfloat16)
        scales = torch.rand(*shape, 2) + 0.1
        latent = (payload.float().unflatten(-1, (2, 4)) * scales.unsqueeze(-1)).flatten(-2)
        dense.append((latent, rope))
        if packed:
            raw = torch.cat((payload.view(torch.uint8), rope.view(torch.uint8), scales.view(torch.uint8)), dim=-1)
            caches.append((raw.view(storage_dtype),))
        else:
            caches.append(dense[-1])
    q = torch.randn(2, 3, 8, dtype=torch.bfloat16)
    qr = torch.randn(2, 3, rope_dim, dtype=torch.bfloat16)
    metadata = (
        torch.tensor([[0, 3, -1], [1, 4, -1]], dtype=torch.int32),
        torch.tensor([[1, 0]], dtype=torch.int32),
        torch.tensor([0, 2], dtype=torch.int32),
        torch.tensor([5], dtype=torch.int32),
        3,
        0.2,
        torch.tensor([[0, 1]], dtype=torch.int32),
    )
    expected = two_bank_mla(q, qr, *dense, *metadata)
    actual = two_bank_mla(q, qr, *caches, *metadata, quant_block_size=4)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("block_size", [None, 0, -1, 3, True])
def test_tilelang_rejects_invalid_c8_blocks(block_size):
    inputs = tilelang_inputs()
    inputs[2] = (torch.empty(1, 4, 1, 24, dtype=torch.int8),)
    with pytest.raises(ValueError, match="quant_block_size"):
        two_bank_mla_tilelang(*inputs, quant_block_size=block_size)


@pytest.mark.parametrize("channels,dtype", [(23, torch.int8), (24, torch.uint8)])
def test_tilelang_rejects_incompatible_packed_cache(channels, dtype):
    inputs = tilelang_inputs()
    inputs[2] = (torch.empty(1, 4, 1, channels, dtype=dtype),)
    with pytest.raises(ValueError, match="native packed SFA"):
        two_bank_mla_tilelang(*inputs, quant_block_size=4)


def test_tilelang_empty_c8_nope_requires_no_compiler():
    inputs = tilelang_inputs()
    inputs[0] = torch.empty(0, 129, 512, dtype=torch.bfloat16)
    inputs[1] = torch.empty(0, 129, 0, dtype=torch.bfloat16)
    inputs[2] = inputs[3] = (torch.empty(0, 7, 1, 528, dtype=torch.int8),)
    inputs[4] = inputs[4][:0]
    inputs[5] = inputs[5][:0, :0]
    inputs[6] = torch.tensor([0], dtype=torch.int32)
    inputs[7] = inputs[7][:0]
    assert two_bank_mla_tilelang(*inputs, quant_block_size=128).shape == inputs[0].shape


@pytest.mark.parametrize("packed", [False, True])
def test_split_workspace_is_bounded_independently_of_prefill_size(packed):
    for tokens in (1, 2, 3, 17, 31, 32, 33, 129, 8193):
        for heads in (1, 8, 16, 17, 31, 33, 65, 129, 496, 512, 513):
            for topk, window in ((0, 1), (33, 127), (2048, 128), (2049, 129)):
                splits = select_split_count(tokens, heads, topk, window, packed)
                assert 1 <= splits <= 32
                if splits > 1:
                    assert tokens * splits * heads * (512 + 2) * 4 < 2 * 1024**2


@pytest.mark.parametrize(
    "tokens,packed,expected",
    [(1, True, 32), (3, True, 8), (15, True, 2), (16, True, 2), (33, True, 1), (1, False, 17)],
)
def test_split_variants_reuse_regular_batch_kernels(tokens, packed, expected):
    assert select_split_count(tokens, 8, 2048, 128, packed) == expected


@pytest.mark.parametrize(
    "tokens,heads,both_packed,expected",
    [(1, 64, True, 16), (16, 8, True, 16), (16, 64, True, 32), (256, 64, False, 16), (256, 64, True, 32)],
)
def test_wide_head_tiles_preserve_small_decode_and_split_workspace(tokens, heads, both_packed, expected):
    assert select_head_tile(tokens, heads, both_packed) == expected
    if expected == 32:
        assert select_split_count(tokens, heads, 2048, 128, True) == 1


@pytest.mark.parametrize(
    "heads,latent_dim,rope_dim,dtype,layout,expected",
    [
        (64, 512, 64, torch.bfloat16, "dense", True),
        (96, 128, 128, torch.bfloat16, "dense", True),
        (65, 512, 64, torch.bfloat16, "dense", False),
        (64, 511, 64, torch.bfloat16, "dense", False),
        (64, 512, 0, torch.bfloat16, "dense", False),
        (64, 512, 64, torch.float16, "dense", False),
        (64, 512, 64, torch.bfloat16, "channels", False),
        (64, 512, 64, torch.bfloat16, "heads", False),
        (64, 512, 64, torch.bfloat16, "tokens", False),
        (64, 512, 64, torch.bfloat16, "broadcast", False),
        (64, 512, 64, torch.bfloat16, "offset", False),
    ],
)
def test_pipelined_c8_requires_aligned_query_dma(heads, latent_dim, rope_dim, dtype, layout, expected):
    q = torch.empty(33, heads, latent_dim, dtype=dtype)
    qr = torch.empty(33, heads, rope_dim, dtype=dtype)
    if layout == "channels":
        q = torch.empty(33, heads, latent_dim * 2, dtype=dtype)[..., ::2]
    elif layout == "heads":
        q = torch.empty(33, heads, latent_dim + 1, dtype=dtype)[..., :latent_dim]
    elif layout == "tokens":
        q = torch.empty(33 * (heads * latent_dim + 1), dtype=dtype).as_strided(
            (33, heads, latent_dim), (heads * latent_dim + 1, latent_dim, 1)
        )
    elif layout == "broadcast":
        q = q[:, :1].expand(-1, heads, -1)
    elif layout == "offset":
        q = torch.empty(33, heads, latent_dim + 16, dtype=dtype)[..., 1 : latent_dim + 1]
    assert _use_pipelined_c8(q, qr, 32, 1, ("fp8", "int8"), (True, True), 128) == expected
    assert not _use_pipelined_c8(q, qr, 16, 2, ("fp8", "int8"), (True, True), 128)
    assert not _use_pipelined_c8(q, qr, 32, 1, ("fp8", "c16"), (True, True), 128)
    assert not _use_pipelined_c8(q, qr, 32, 1, ("fp8", "int8"), (True, False), 128)
