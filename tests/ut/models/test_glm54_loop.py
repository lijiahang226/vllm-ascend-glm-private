# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.attention.sfa_v1 import AscendSFAImpl
from vllm_ascend.models.glm54 import loop as loop_module
from vllm_ascend.models.glm54.config import LoopConfig
from vllm_ascend.models.glm54.loop import (
    DampGate,
    interleaved_rope,
    merge_bank_attention,
    mrope_axis_map,
    sliding_window_indices,
    two_bank_mla,
)
from vllm_ascend.ops.tilelang.two_bank_mla import two_bank_mla_tilelang


@pytest.mark.parametrize("use_prolog", [True, False], ids=["prolog", "native"])
def test_loop2_preprocessing_writes_only_window_slots(monkeypatch, use_prolog):
    backing = torch.zeros((3, 4, 1, 8), dtype=torch.uint8)
    backing[1].fill_(3)
    main_cache, window_cache = (backing.view_as(backing),), (backing.view_as(backing),)
    hidden_states = torch.zeros(3, 8)
    query = torch.zeros(2, 1, 8)
    weight_uk = torch.empty(1, 8, 8)
    main = SimpleNamespace(
        num_actual_tokens=2,
        cos=torch.ones(3, 1, 1, 8),
        sin=torch.zeros(3, 1, 1, 8),
        slot_mapping=torch.tensor([4, 5, -1]),
        block_table=torch.tensor([[1]]),
        query_start_loc=torch.tensor([0, 2]),
        seq_lens=torch.tensor([2]),
    )
    window = SimpleNamespace(slot_mapping=torch.tensor([8, 9, -1]), block_table=torch.tensor([[2]]))
    context = SimpleNamespace(attn_metadata={"loop": window})
    monkeypatch.setattr(loop_module, "get_forward_context", lambda: context)
    attention = Mock(return_value=query)
    monkeypatch.setattr(loop_module, "two_bank_mla", attention)
    impl = AscendSFAImpl.__new__(AscendSFAImpl)
    impl.kv_reuse_prolog_weight_uk = weight_uk if use_prolog else None
    impl.enable_sparse_sfa_c8 = True
    impl.enable_sparse_sfa_turboquant = False
    impl.sfa_qsfa_tile_size = 4
    impl.qk_rope_head_dim = 8
    impl.scale = 0.5
    impl._project_native_qkv = Mock(return_value=(query, query))
    impl.exec_kv = Mock(return_value=(query, query, query))
    impl._q_proj_and_k_up_proj = Mock(return_value=(query, query))
    impl.rope_single = Mock(return_value=query)
    impl._on_query_ready = Mock()
    impl._on_kv_cache_written = Mock()
    impl._start_o_proj_weight_gather = Mock()
    impl._finalize_o_proj = Mock()
    impl._v_up_proj = Mock()
    source = Mock(impl=impl)
    config = SimpleNamespace(compilation_config=SimpleNamespace(static_forward_context={}))
    loop = loop_module.LoopKVCache(source, "loop", 128, config)
    loop.kv_cache = window_cache
    loop.save_topk(torch.tensor([[[0]], [[1]], [[-1]]]))
    before = backing.clone()

    def write_window(cache, slots, attn_metadata):
        assert cache is window_cache
        assert attn_metadata is window
        torch.testing.assert_close(slots, window.slot_mapping[:2])
        cache[0].view(-1, 8)[slots] = 7

    def write_prolog(hidden, cache, cos, sin, slots, *, attn_metadata, weight_uk, use_indexer):
        assert hidden.shape[0] == cos.shape[0] == sin.shape[0] == 2
        assert weight_uk is impl.kv_reuse_prolog_weight_uk
        assert use_indexer is False
        write_window(cache, slots, attn_metadata)
        return hidden, query, query, None

    def write_packed_kv(k_rope, k_latent, scale, cache, slots, attn_metadata):
        write_window(cache, slots, attn_metadata)

    impl._sfa_preprocess_prolog_v3 = Mock(side_effect=write_prolog)
    impl._store_packed_kv_cache = Mock(side_effect=write_packed_kv)
    loop.attend(hidden_states, main_cache, main, torch.zeros(3, 8))
    assert impl._sfa_preprocess_prolog_v3.call_count == int(use_prolog)
    assert impl._project_native_qkv.call_count == int(not use_prolog)
    assert impl.exec_kv.call_count == int(not use_prolog)
    assert impl._store_packed_kv_cache.call_count == int(not use_prolog)
    impl._on_query_ready.assert_not_called()
    impl._on_kv_cache_written.assert_not_called()
    args, kwargs = attention.call_args
    assert args[2] is main_cache and args[3] is window_cache
    torch.testing.assert_close(args[4], loop.saved_indices[:2])
    assert args[5] is main.block_table and kwargs["local_block_table"] is window.block_table
    before[2, :2].fill_(7)
    torch.testing.assert_close(backing, before, rtol=0, atol=0)


@pytest.mark.parametrize("window", [1, 3, 128])
def test_two_bank_matches_concatenated_attention_with_ragged_paged_history(window):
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


def test_split_lse_merge_matches_union():
    torch.manual_seed(29)
    scores = torch.randn(2, 9) * 30
    values = torch.randn(9, 5)
    left, right = scores[:, :4], scores[:, 4:]
    merged = merge_bank_attention(
        left.softmax(-1) @ values[:4],
        left.logsumexp(-1, keepdim=True),
        right.softmax(-1) @ values[4:],
        right.logsumexp(-1, keepdim=True),
    )
    torch.testing.assert_close(merged, scores.softmax(-1) @ values)


def test_split_lse_merge_handles_empty_indexed_bank():
    window = torch.tensor([[[3.0, -1.0]]], dtype=torch.bfloat16)
    output = merge_bank_attention(
        torch.full_like(window, torch.nan), torch.full((1, 1, 1), -torch.inf), window, torch.zeros(1, 1, 1)
    )
    torch.testing.assert_close(output, window)


def test_sliding_window_indices_use_global_request_positions():
    indices = sliding_window_indices(torch.tensor([0, 1, 130, 131, 5]), window=3)
    expected = torch.tensor([[0, -1, -1], [1, 0, -1], [130, 129, 128], [131, 130, 129], [5, 4, 3]], dtype=torch.int32)
    torch.testing.assert_close(indices[:, 0], expected)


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


def test_mrope_interleaves_three_axes_and_reduces_to_text_rope():
    expected_axes = [0, 1, 2] * 8 + [1, 1, 2, 1, 1, 2, 2, 2]
    assert mrope_axis_map([8, 12, 12]) == expected_axes
    axes = torch.tensor(expected_axes)
    frequency = 8000000 ** (-torch.arange(0, 64, 2).float() / 64)
    positions = torch.tensor([[3, 4], [7, 9], [11, 15]])
    cos, sin = interleaved_rope(positions, frequency, axes, torch.float32)
    expected_angles = torch.stack([positions[axis] * frequency[column] for column, axis in enumerate(axes)], dim=1)
    torch.testing.assert_close(cos[:, 0, 0, ::2], expected_angles.cos())
    torch.testing.assert_close(sin[:, 0, 0, 1::2], expected_angles.sin())
    text_cos, text_sin = interleaved_rope(positions[0], frequency, axes, torch.float32)
    text_angles = positions[0, :, None] * frequency
    torch.testing.assert_close(text_cos[:, 0, 0], text_angles.cos().repeat_interleave(2, -1))
    torch.testing.assert_close(text_sin[:, 0, 0], text_angles.sin().repeat_interleave(2, -1))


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
