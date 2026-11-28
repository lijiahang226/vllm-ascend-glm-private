# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import math
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.distributed import parallel_state
from vllm.model_executor import custom_op
from vllm.model_executor.layers.attention import mla_attention
from vllm.model_executor.layers.linear import ColumnParallelLinear

from vllm_ascend import ascend_config
from vllm_ascend import utils as ascend_utils
from vllm_ascend.attention import indexer, sfa_v1
from vllm_ascend.attention.mla_v1 import AscendMLAAttention
from vllm_ascend.model_executor.glm_loop_config import GlmLoopTextConfig
from vllm_ascend.models.glm_loop import attention
from vllm_ascend.models.glm_loop.attention_ops import (
    causal_window_indices,
    glm_cache_planes,
    merge_attention_banks,
    mrope_axes,
    paged_glm_attention,
    rotary_tables,
)
from vllm_ascend.platform import NPUPlatform


@pytest.mark.parametrize("three_axes", [False, True])
def test_multimodal_rotations_match_scalar_complex_pairs(three_axes):
    dim, theta = 64, 8_000_000
    positions = torch.tensor([[0, 17, 5], [3, 11, 6], [7, 2, 13]])
    expected_axes = [0] * 8 + [1] * 12 + [2] * 12
    axes = mrope_axes([8, 12, 12], dim)
    assert axes == expected_axes
    inverse = theta ** (-torch.arange(0, dim, 2).float() / dim)
    tables = rotary_tables(positions if three_axes else positions[0], torch.tensor(axes), inverse, torch.float32)
    for token in range(positions.shape[1]):
        for frequency, axis in enumerate(expected_axes):
            angle = positions[axis if three_axes else 0, token].item() * theta ** (-(2 * frequency) / dim)
            # CANN packs the input pair 2+3i into matching lanes in each half.
            expected = (2 * math.cos(angle) - 3 * math.sin(angle), 2 * math.sin(angle) + 3 * math.cos(angle))
            cos, sin = tables.mla_cos[token, 0, 0], tables.mla_sin[token, 0, 0]
            imaginary_lane = dim // 2 + frequency
            actual = (2 * cos[frequency] - 3 * sin[frequency], 2 * sin[imaginary_lane] + 3 * cos[imaginary_lane])
            torch.testing.assert_close(torch.stack(actual), torch.tensor(expected))
            assert tables.indexer_cos[token, 0, 0, frequency].item() == pytest.approx(math.cos(angle), abs=2e-6)
            assert tables.indexer_sin[token, 0, 0, frequency].item() == pytest.approx(math.sin(angle), abs=2e-6)


def test_indexer_native_rotations_preserve_adjacent_pairs_and_tail(monkeypatch):
    monkeypatch.setattr(indexer, "HAS_TRITON", False)

    def native_interleave(value, cos, sin):
        real, imag = value[..., ::2], value[..., 1::2]
        return torch.cat((real, imag), -1) * cos + torch.cat((-imag, real), -1) * sin

    monkeypatch.setattr(indexer.torch_npu, "npu_interleave_rope", native_interleave)
    backend = SimpleNamespace(
        n_head=2,
        head_dim=8,
        qk_rope_head_dim=6,
        _interleaved_native_rope=True,
        wq_b=lambda value: (value, None),
        wk_weights_proj=True,
        k_norm=nn.Identity(),
    )
    backend._native_rotary_mul = indexer.AscendSFAIndexerBackend._native_rotary_mul.__get__(backend)
    angles = torch.tensor([[0.0, 0.3, 0.7], [0.5, 0.0, 0.2]])
    cos, sin = (torch.cat((coef, coef), -1)[:, None, None, :] for coef in (angles.cos(), angles.sin()))
    query = torch.arange(32, dtype=torch.float32).reshape(2, 2, 8)
    key = query[:, :1]
    weights = torch.tensor([[9.0, 3.0], [1.0, 5.0]])
    packed = torch.cat((key[:, 0], weights), -1)
    got_q = indexer.AscendSFAIndexerBackend._project_q(backend, query.flatten(1), query.flatten(1), cos, sin)
    got_k, got_weights = indexer.AscendSFAIndexerBackend._project_k(backend, packed, cos, sin, projected_kw=packed)
    for value, actual in [(query, got_q), (key, got_k)]:
        pairs = torch.view_as_complex(value[..., :6].contiguous().reshape(*value.shape[:-1], 3, 2))
        expected = torch.view_as_real(pairs * torch.polar(torch.ones_like(angles), angles)[:, None]).flatten(-2)
        torch.testing.assert_close(actual[..., :6], expected)
        torch.testing.assert_close(actual[..., 6:], value[..., 6:], rtol=0, atol=0)
    torch.testing.assert_close(got_weights, weights, rtol=0, atol=0)


def test_rotary_invalid_axes_and_position_geometry():
    # This is a different explicitly requested vLLM layout, not the
    # checkpoint's adjacent-pair complex multiplication convention.
    assert mrope_axes([4, 2, 2], 16, interleaved=True) == [0, 1, 2, 0, 1, 2, 0, 0]
    with pytest.raises(ValueError, match="sections"):
        mrope_axes([8, 12, 13], 64)
    with pytest.raises(ValueError, match="positions"):
        rotary_tables(torch.ones(2, 3), torch.tensor([0, 1]), torch.ones(2), torch.float32)


def test_window_keeps_absolute_positions_and_trailing_sentinels():
    actual = causal_window_indices(torch.tensor([0, 2, 127, 128, 1, 8192, 0]), 4, 6)
    assert actual[:, 0].tolist() == [
        [0, -1, -1, -1],
        [0, 1, 2, -1],
        [124, 125, 126, 127],
        [125, 126, 127, 128],
        [0, 1, -1, -1],
        [8189, 8190, 8191, 8192],
        [-1, -1, -1, -1],
    ]
    with pytest.raises(ValueError, match="live-token"):
        causal_window_indices(torch.tensor([0]), 4, 2)


def _page_values(cache, table, request, logical_ids):
    latent, rope = cache
    block_size = latent.shape[1]
    values, keys = [], []
    for token in logical_ids:
        block = table[request, token // block_size]
        values.append(latent[block, token % block_size, 0])
        keys.append(rope[block, token % block_size, 0])
    return torch.stack(values), torch.stack(keys)


@pytest.mark.parametrize("selected_pages", [False, True])
def test_real_dual_bank_entry_uses_two_tables_and_one_softmax(monkeypatch, selected_pages):
    rng = torch.Generator().manual_seed(887)
    query = torch.randn(6, 3, 4, generator=rng)
    qrope = torch.randn(6, 3, 2, generator=rng)
    cache_a, cache_b = [
        (torch.randn(9, 3, 1, 4, generator=rng), torch.randn(9, 3, 1, 2, generator=rng)) for _ in range(2)
    ]
    table_a = torch.tensor([[4, 0, 3], [7, 2, 8]])
    table_b = torch.tensor([[1, 8, 3], [0, 4, 6]])
    positions = [2, 3, 4, 5, 6, 0]
    source = SimpleNamespace(cum_query_lens=torch.tensor([2, 5]), seq_lens=torch.tensor([4, 6]), block_table=table_a)
    current = SimpleNamespace(
        cum_query_lens=torch.tensor([2, 5]),
        seq_lens=torch.tensor([4, 7]),
        block_table=table_b,
        num_actual_tokens=5,
        positions=torch.tensor(positions),
    )
    choices = [[0, 2], [3, 0, 1], [], [4, 0], [5, 2], [0]]
    topk = torch.tensor([x + [-1] * (3 - len(x)) for x in choices]).unsqueeze(1).to(torch.int32)
    monkeypatch.setattr(
        attention,
        "get_attention_context",
        lambda name: (source, None, cache_a, None) if name == "source.attn" else pytest.fail(name),
    )
    calls = []

    def kernel(impl, q, qr, cache, indices, metadata, q_lens, kv_lens, *, block_table, sparse_mode, return_lse):
        assert sparse_mode == 0 and return_lse
        assert q_lens is metadata.cum_query_lens and kv_lens is metadata.seq_lens
        calls.append((cache, block_table))
        out = torch.full_like(q, float("nan"))
        mx = torch.full((1, 6, 3), float("nan"))
        total = torch.zeros_like(mx)
        for row in range(5):
            request = int(row >= q_lens[0])
            selected = []
            for item in indices[row, 0].tolist():
                if item < 0:
                    break
                assert item < kv_lens[request]
                selected.append(item)
            if selected:
                values, rope = _page_values(cache, block_table, request, selected)
                logits = impl.scale * (q[row] @ values.T + qr[row] @ rope.T)
                peak = logits.max(dim=-1).values
                exponent = (logits - peak[:, None]).exp()
                mx[0, row], total[0, row] = peak, exponent.sum(dim=-1)
                out[row] = (exponent / exponent.sum(dim=-1, keepdim=True)) @ values
        return out, mx, total

    monkeypatch.setattr(attention.DeviceOperator, "execute_sparse_flash_attention_process", kernel)
    impl = attention.GlmLoopSFAImpl.__new__(attention.GlmLoopSFAImpl)
    impl.scale, impl.window, impl.source_layer_name = 0.7, 3, "source.attn"
    impl.use_selected_pages = selected_pages
    result = impl._execute_sparse_flash_attention_process(
        query, qrope, cache_b, topk, current, current.cum_query_lens, current.seq_lens
    )
    if selected_pages:
        assert not calls
    else:
        assert len(calls) == 2
        assert calls[0][0] is cache_a and calls[0][1] is table_a
        assert calls[1][0] is cache_b and calls[1][1] is table_b
    # The oracle joins unnormalized logits from independently selected
    # physical pages, then invokes torch.softmax exactly once per row.
    for row, end in enumerate(positions[:5]):
        request = int(row >= 2)
        vb, kb = _page_values(cache_b, table_b, request, range(max(0, end - 2), end + 1))
        if choices[row]:
            va, ka = _page_values(cache_a, table_a, request, choices[row])
            vb, kb = torch.cat((va, vb)), torch.cat((ka, kb))
        logits = (query[row] @ vb.T + qrope[row] @ kb.T) * impl.scale
        torch.testing.assert_close(result[row], logits.softmax(dim=-1) @ vb)
    torch.testing.assert_close(result[5], torch.zeros_like(result[5]))


def test_empty_banks_and_multiple_kv_head_statistics():
    output = torch.arange(24, dtype=torch.float32).reshape(3, 4, 2).bfloat16()
    valid_a = torch.tensor([[False, True], [True, False], [False, False]])
    valid_b = torch.tensor([[True, True], [True, False], [False, False]])
    maximum = torch.tensor([[[9999.0, -9999.0]]]).expand(2, 3, 2)
    sums = torch.ones_like(maximum)
    nan = torch.full_like(output, float("nan"))
    first = (torch.where(valid_a.repeat_interleave(2, 1)[..., None], output, nan), maximum, sums)
    second = (torch.where(valid_b.repeat_interleave(2, 1)[..., None], output + 4, nan), maximum, sums)
    merged = merge_attention_banks(first, second, valid_a, valid_b)
    assert merged.dtype == torch.bfloat16
    torch.testing.assert_close(merged[0, :2], output[0, :2] + 4)
    torch.testing.assert_close(merged[0, 2:], output[0, 2:] + 2)
    torch.testing.assert_close(merged[1, :2], output[1, :2] + 2)
    assert not merged[1, 2:].count_nonzero() and not merged[2].count_nonzero()
    with pytest.raises(ValueError, match="statistics"):
        merge_attention_banks((output, maximum.flatten(), sums), second, valid_a, valid_b)


def test_glm_native_allocator_binds_mla_and_indexer_without_copy():
    model = SimpleNamespace(hf_text_config=SimpleNamespace(model_type="glm_loop_text"))
    owner = SimpleNamespace(
        _vllm_config=SimpleNamespace(model_config=model), impl=SimpleNamespace(kv_lora_rank=8, qk_rope_head_dim=4)
    )
    idx = SimpleNamespace(_glm_loop_cache=True, cache_spec=SimpleNamespace(head_size=4, scale_dim=0))
    raw = torch.full((240,), -99.0)
    main = raw.as_strided((3, 1, 3, 12), (64, 36, 12, 1), storage_offset=8)
    index_cache = raw.as_strided((3, 1, 3, 4), (64, 12, 4, 1), storage_offset=48)
    AscendMLAAttention.bind_kv_cache(owner, main)
    indexer.AscendSFAIndexerCache.bind_kv_cache(idx, index_cache)
    assert tuple(t.storage_offset() for t in (*owner.kv_cache, *idx.kv_cache)) == (8, 32, 48)
    assert all(t.stride(0) == 64 for t in (*owner.kv_cache, *idx.kv_cache))
    for plane, value in zip((*owner.kv_cache, *idx.kv_cache), (1, 2, 3)):
        plane[1, 2, 0].fill_(value)
    assert raw[88:96].eq(1).all() and raw[104:108].eq(2).all() and raw[120:124].eq(3).all()
    assert raw[108:112].eq(-99).all() and raw[124:136].eq(-99).all()
    with pytest.raises(ValueError, match="shape"):
        glm_cache_planes(main, (8, 8))
    idx.cache_spec.scale_dim = 2
    with pytest.raises(NotImplementedError, match="unquantized"):
        indexer.AscendSFAIndexerCache.bind_kv_cache(idx, index_cache)


def test_glm_writer_stages_only_live_tokens(monkeypatch):
    raw = torch.full((64 * 39,), -1.0).as_strided((64, 1, 3, 12), (39, 36, 12, 1))
    cache = glm_cache_planes(raw, (8, 4))
    values = torch.arange(24.0).view(2, 12)
    slots = torch.tensor([3 * 47 + 2, 3 * 12])
    impl = attention.GlmLoopSFAImpl.__new__(attention.GlmLoopSFAImpl)
    impl.use_selected_pages = True
    impl.kv_lora_rank, impl.qk_rope_head_dim = 8, 4
    impl.kv_a_layernorm = SimpleNamespace(weight=torch.ones(8), variance_epsilon=1e-6)

    def native(value, gamma, cos, sin, indices, rope, latent, *, epsilon, cache_mode):
        assert latent.shape == (1, 3, 1, 8) and rope.shape == (1, 3, 1, 4)
        assert indices.tolist() == [0, 1] and cache_mode == "PA"
        latent[0, :2, 0].copy_(value.view(2, 12)[:, :8])
        rope[0, :2, 0].copy_(value.view(2, 12)[:, 8:])

    def write(dest, updates, selected):
        assert selected is slots or torch.equal(selected, slots)
        for i, slot in enumerate(selected.tolist()):
            dest[slot // 3, slot % 3].copy_(updates[i])

    monkeypatch.setattr(attention.torch_npu, "npu_kv_rmsnorm_rope_cache", native)
    monkeypatch.setattr(attention, "write_dsa_cache", write)
    assert impl._exec_kv_local(values, None, None, cache, slots, None) == (None, None)
    assert torch.equal(cache[0][47, 2, 0], values[0, :8]) and torch.equal(cache[1][12, 0, 0], values[1, 8:])
    assert cache[0][46].eq(-1).all()


def test_selected_pages_mask_sentinels_and_causal_positions_on_single_bank():
    latent = torch.tensor([3.0, 1.0, float("nan"), 8.0]).view(2, 2, 1, 1)
    rope = torch.zeros_like(latent)
    query = torch.ones(3, 1, 1)
    selected = torch.tensor([[[3, 0, -1, 1]], [[0, 2, -1, 1]], [[-1, 0, 1, 2]]])
    table = torch.tensor([[0, 1]])
    actual = paged_glm_attention(
        query,
        torch.zeros_like(query),
        [((latent, rope), selected, table, torch.tensor([2]), torch.tensor([4]))],
        1000.0,
        2,
        causal_positions=torch.tensor([0, 1, 3]),
    )
    assert actual.flatten().tolist() == [3.0, 3.0, 0.0]


@pytest.mark.parametrize(
    "model_type,expected", [("glm_loop_text", attention.GlmLoopSFAImpl), ("glm5_next_text", sfa_v1.AscendSFAImpl)]
)
def test_backend_factory_and_storage_head_geometry(monkeypatch, model_type, expected):
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
    from vllm.v1.kv_cache_interface import SparseCacheRole

    config = SimpleNamespace(
        model_config=SimpleNamespace(hf_text_config=SimpleNamespace(model_type=model_type), dtype=torch.bfloat16),
        cache_config=SimpleNamespace(block_size=128),
        attention_config=SimpleNamespace(hisparse_config=None),
    )
    monkeypatch.setattr(sfa_v1, "get_current_vllm_config", lambda: config)
    monkeypatch.setattr(
        sfa_v1, "get_ascend_config", lambda: SimpleNamespace(sparse_kv_offload_config=SimpleNamespace(enabled=False))
    )
    monkeypatch.setattr(sfa_v1, "enable_sfa_dcp_replicated_indexer", lambda _: False)
    assert sfa_v1.AscendSFABackend.get_impl_cls() is expected
    layer = AscendMLAAttention.__new__(AscendMLAAttention)
    nn.Module.__init__(layer)
    layer.num_heads, layer.num_kv_heads = 8, 1
    layer.head_size, layer.kv_cache_dtype = 576, "auto"
    layer.sliding_window, layer.topk_buffer_width, layer.indexer = None, 2048, None
    layer.is_draft_layer = False
    layer.impl = SimpleNamespace()
    layer._get_kv_cache_format = lambda _: (576, torch.bfloat16, "auto", False, False, False)
    manager_config = layer.get_kv_cache_config(config)
    assert manager_config.manager_cls is FullAttentionManager
    spec = manager_config.spec
    assert spec.cache_role is SparseCacheRole.SPARSE
    assert spec.query_num_heads == layer.num_heads == 8
    assert spec.num_heads == spec.num_kv_heads == spec.max_tp_shards == 1
    assert spec.real_page_size_bytes == 147456


def test_shared_slot_registers_own_cache_and_reuses_absorbed_tensors(monkeypatch):
    # Exercise the real OOT projection, wrapper, KV owner and backend constructors
    # at TP=2. The first logical slot here consumes its group's shared Top-K.
    text = GlmLoopTextConfig(
        num_hidden_layers=3,
        loop_prelude_layers=1,
        loop_layers=1,
        loop_coda_layers=1,
        first_k_dense_replace=1,
        rms_norm_eps=1e-6,
        qk_rope_head_dim=8,
        index_topk=4,
        index_topk_pattern="FSS",
        indexer_types=["full", "shared", "shared"],
        loop_swa_window=4,
        rope_parameters={"rope_type": "default", "rope_theta": 8_000_000.0, "mrope_section": [1, 1, 2]},
    )
    monkeypatch.setattr(NPUPlatform, "check_and_update_config", lambda *_: None)
    monkeypatch.setattr(parallel_state, "_TP", SimpleNamespace(world_size=2, rank_in_group=0))
    settings = ascend_config.AscendConfig(sparse_kv_offload_config=ascend_config.SparseKVOffloadConfig())
    monkeypatch.setattr(ascend_config, "_ASCEND_CONFIG", settings)
    monkeypatch.setattr(mla_attention, "get_attn_backend", lambda *_args, **_kwargs: sfa_v1.AscendSFABackend)
    monkeypatch.setattr(sfa_v1.torch_npu, "npu_format_cast", lambda weight, fmt: weight)
    config = VllmConfig()
    config.parallel_config.tensor_parallel_size = 2
    config.model_config = SimpleNamespace(hf_config=text, hf_text_config=text, dtype=torch.float32)
    # Follow the same registration entry as the NPU worker, while isolating
    # this process-wide registry from other model tests.
    monkeypatch.setattr(custom_op, "op_registry_oot", dict(custom_op.op_registry_oot))
    monkeypatch.setattr(ascend_utils, "_ASCEND_CUSTOMOP_IS_REIGISTERED", ascend_utils._ASCEND_CUSTOMOP_IS_REIGISTERED)
    ascend_utils.register_ascend_customop(config)
    buffer = torch.zeros(5, 4, dtype=torch.int32)
    with torch.device("cpu"), set_current_vllm_config(config):
        source = attention.GlmLoopAttention(
            vllm_config=config,
            config=text,
            hidden_size=16,
            num_heads=4,
            qk_nope_head_dim=3,
            qk_rope_head_dim=8,
            v_head_dim=5,
            q_lora_rank=7,
            kv_lora_rank=9,
            max_position_embeddings=16,
            cache_config=config.cache_config,
            prefix="layers.1.self_attn",
            topk_indices_buffer=buffer,
        )
        alias = attention.GlmLoopAttention.shared_slot(source, config, "layers.2.self_attn", buffer)
        registry = config.compilation_config.static_forward_context
        first, second = source.mla_attn.mla_attn, alias.mla_attn.mla_attn
        for slot, owner in ((source, first), (alias, second)):
            assert isinstance(slot.mla_attn, attention.AscendMultiHeadLatentAttention)
            assert isinstance(owner, AscendMLAAttention) and isinstance(owner.impl, attention.GlmLoopSFAImpl)
            assert registry[slot.mla_attn.prefix] is slot.mla_attn
            assert registry[slot.mla_attn.prefix + ".attn"] is owner
            assert owner.num_heads == 2 and owner.num_kv_heads == 1
        assert first is not second and first.kv_cache is not second.kv_cache
        assert second.impl.source_layer_name == first.layer_name and first.impl.source_layer_name is None
        assert second.impl.skip_topk and second.impl.indexer is None
        assert isinstance(source.kv_b_proj, ColumnParallelLinear)
        assert first.impl.kv_b_proj is second.impl.kv_b_proj is source.kv_b_proj
        assert first.impl.q_proj is second.impl.q_proj is source.q_b_proj
        assert first.impl.topk_indices_buffer is second.impl.topk_indices_buffer is buffer
        for name in ("o_proj", "fused_qkv_a_proj", "q_a_layernorm", "kv_a_layernorm", "rotary_emb"):
            assert getattr(first.impl, name) is getattr(second.impl, name) is getattr(source, name)
        assert "kv_b_proj" not in alias._modules

        weight = torch.arange(source.kv_b_proj.weight.numel(), dtype=torch.float32).reshape(2, 8, 9)
        source.kv_b_proj.weight.data.copy_(weight.flatten(0, 1))
        first.process_weights_after_loading(torch.float32)
        second.process_weights_after_loading(torch.float32)
        assert first.impl.W_UK_T is second.impl.W_UK_T and first.impl.W_UV is second.impl.W_UV
        torch.testing.assert_close(second.impl.W_UK_T, weight[:, :3])
        torch.testing.assert_close(second.impl.W_UV, weight[:, 3:].transpose(1, 2))


def test_forward_uses_active_owner_mapping_and_independent_indexer_metadata(monkeypatch):
    axes = torch.tensor([0, 1, 2, 0])
    inv = torch.tensor([1, 0.4, 0.15, 0.05])
    positions = torch.tensor([[7, 8, 9], [3, 3, 2], [2, 4, 2]])
    native_metadata = SimpleNamespace(
        num_input_tokens=3, slot_mapping=torch.tensor([8, 9, 10]), cos="original", sin="original"
    )
    mapping = torch.tensor([32, 4, 5])
    kv = object()
    impl = attention.GlmLoopSFAImpl.__new__(attention.GlmLoopSFAImpl)
    impl.rotary_emb = SimpleNamespace(glm_loop_axes=axes, glm_loop_inv_freq=inv)
    owner = SimpleNamespace(layer_name="loop.owner", impl=impl)
    monkeypatch.setattr(
        attention,
        "get_attention_context",
        lambda name: (native_metadata, owner, kv, mapping) if name == owner.layer_name else pytest.fail(name),
    )
    idx_meta = SimpleNamespace(cos="idx-orig", sin="idx-orig")
    monkeypatch.setattr(sfa_v1.AscendSFAImpl, "_get_indexer_attn_metadata", lambda _: idx_meta)

    def run(layer_name, hidden, cache, metadata, output):
        assert layer_name == owner.layer_name and kv is cache and metadata.slot_mapping is mapping
        assert metadata is not native_metadata and metadata.cos.shape == (3, 1, 1, 8)
        angles = positions[axes].T * inv
        expected_cos = angles.cos().repeat(1, 2)[:, None, None, :]
        expected_sin = angles.sin().repeat(1, 2)[:, None, None, :]
        torch.testing.assert_close(metadata.cos, expected_cos)
        torch.testing.assert_close(metadata.sin, expected_sin)
        for triton in (True, False):
            monkeypatch.setattr(attention, "HAS_TRITON", triton)
            local_idx = impl._get_indexer_attn_metadata()
            impl._prepare_indexer_metadata(local_idx, metadata)
            torch.testing.assert_close(local_idx.cos, expected_cos)
            torch.testing.assert_close(local_idx.sin, expected_sin)
        output.copy_(hidden + 2)

    impl.forward = run
    h = torch.randn(3, 5)
    out = torch.empty_like(h)
    attention.glm_loop_mla_forward(positions, h, out, owner.layer_name)
    torch.testing.assert_close(out, h + 2)
    assert idx_meta.cos == "idx-orig" and native_metadata.cos == "original"
    meta = torch.empty(3, 5, device="meta")
    torch.ops.vllm.glm_loop_mla_forward(torch.empty(3, device="meta"), meta, torch.empty_like(meta), "absent")
