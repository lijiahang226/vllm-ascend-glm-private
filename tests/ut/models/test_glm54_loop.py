# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.v1.kv_cache_interface import MLAAttentionSpec

from vllm_ascend.attention import utils as attention_utils
from vllm_ascend.attention.attention_v1 import AscendAttentionState
from vllm_ascend.attention.context_parallel.sfa_cp import AscendSFADCPImpl
from vllm_ascend.attention.sfa_hisparse import AscendHiSparseImpl
from vllm_ascend.attention.sfa_v1 import AscendSFAImpl, AscendSFAMetadataBuilder
from vllm_ascend.hisparse import c8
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


@pytest.mark.parametrize("packed", [False, True])
def test_cann_window_uses_own_pages_and_masks_graph_padding(monkeypatch, packed):
    q = torch.zeros(4, 2, 512, dtype=torch.bfloat16)
    rope = torch.zeros(4, 2, 64, dtype=torch.bfloat16)
    cache = (
        (torch.zeros(2, 128, 1, 656, dtype=torch.float8_e4m3fn),)
        if packed
        else (
            torch.zeros(2, 128, 1, 512, dtype=torch.bfloat16),
            torch.zeros(2, 128, 1, 64, dtype=torch.bfloat16),
        )
    )
    table = torch.tensor([[0, 1], [1, 0]], dtype=torch.int32)
    position = torch.tensor([0, 1, 130, -1])
    sinks = torch.full((2,), -torch.inf)
    maximum = torch.ones(1, 4, 2)
    mass = torch.full_like(maximum, 2)
    op = Mock(return_value=(q + 7, maximum, mass))
    lookup = Mock(return_value=op)
    monkeypatch.setattr(loop_module, "get_cann_sfa_lse_op", lookup)
    output, lse = loop_module._cann_window_state(
        q, rope, cache, table, torch.tensor([3, 4]), torch.tensor([131, 0]), position, sinks, 0.2
    )
    lookup.assert_called_once_with(packed)
    args, kwargs = op.call_args
    assert args[1] is cache[0] and args[2] is cache[0]
    assert kwargs["block_table"] is table and kwargs["sinks"] is sinks and kwargs["return_softmax_lse"]
    indices = args[3][:, 0]
    torch.testing.assert_close(indices[0, :2], torch.tensor([0, -1], dtype=torch.int32))
    torch.testing.assert_close(indices[1, :3], torch.tensor([0, 1, -1], dtype=torch.int32))
    torch.testing.assert_close(indices[2], torch.arange(3, 131, dtype=torch.int32))
    assert torch.all(indices[3] == -1)
    torch.testing.assert_close(output[:3], q[:3] + 7)
    torch.testing.assert_close(output[3], q[3])
    torch.testing.assert_close(lse[:3], (maximum + mass.log())[0, :3])
    assert torch.isneginf(lse[3]).all()


def test_window_spec_accepts_core_mla_spec():
    from vllm_ascend.utils import vllm_version_is

    source = Mock(layer_name="model.layers.2.attn")
    source_spec = MLAAttentionSpec(block_size=128, num_kv_heads=1, head_size=576, dtype=torch.bfloat16)
    config = SimpleNamespace(compilation_config=SimpleNamespace(static_forward_context={}))
    cache = loop_module.LoopKVCache(source, "model.layers.4.attn", 128, config)
    if vllm_version_is("0.34.0"):
        source.get_kv_cache_spec.return_value = source_spec
        spec = cache.get_kv_cache_spec(config)
    else:
        from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, SlidingWindowManager

        source.get_kv_cache_config.return_value = FullAttentionManager.layer_config(source_spec)
        result = cache.get_kv_cache_config(config)
        assert result.manager_cls is SlidingWindowManager
        source.get_kv_cache_spec.assert_not_called()
        spec = result.spec
    assert spec.block_size == spec.sliding_window == 128
    assert spec.source_layer_index == 2
    assert not spec.uses_packed_sfa_main_cache
    assert cache.hisparse_cache is None


@pytest.mark.parametrize(
    "fused_enabled,pcp_enabled,kernel_view,actual_tokens",
    [
        (False, False, True, 2),
        (True, False, False, 2),
        (False, True, False, 2),
        (True, True, True, 2),
        (True, True, False, 0),
    ],
)
def test_hisparse_fp8_loop_uses_resolved_history_and_its_own_window(
    monkeypatch, attention_update, kernel_view, pcp_enabled, actual_tokens, fused_enabled
):
    impl = AscendHiSparseImpl.__new__(AscendHiSparseImpl)
    impl.pcp_enabled = pcp_enabled
    impl.is_pcp_decode_sharded = True
    impl.enable_sparse_sfa_c8 = True
    impl.c8_cache_dtype = torch.float8_e4m3fn
    impl.enable_sparse_sfa_turboquant = False
    impl.scale = 0.0625
    impl.sfa_qsfa_tile_size = 128
    history = torch.zeros(2, 128, 656, dtype=torch.uint8).view(torch.float8_e4m3fn)
    indices = torch.tensor([[1], [0]], dtype=torch.int32)
    retained = torch.tensor([[129]], dtype=torch.int32)
    impl.topk_indices_buffer = indices
    impl._loop_decode_kv = (history, retained) if actual_tokens else None
    impl.hisparse_cache = Mock()
    impl.hisparse_cache.runtime.cache_ops.attention_capacity = 256
    impl._stage_prefill_topk = Mock(return_value=(history, retained))
    q_latent = torch.ones(2, 1, 512, dtype=torch.bfloat16)
    q_rope = torch.zeros(2, 1, 64, dtype=torch.bfloat16)
    impl._c8_resident_prefill_view = Mock(return_value=None)
    impl._project_native_qkv = Mock(return_value=(None, None))
    impl._finish_native_qkv = Mock(return_value=(q_latent, q_rope))
    impl._parallel_o_proj = None
    impl._v_up_proj = lambda value: value.squeeze(1)
    impl._finalize_o_proj = lambda value, out: out.copy_(value)
    latent = torch.ones(2, 512).to(torch.float8_e4m3fn)
    rope = torch.zeros(2, 64, dtype=torch.bfloat16)
    scales = torch.ones(2, 4, dtype=torch.float32)
    monkeypatch.setattr(AscendSFAImpl, "_exec_kv_local", Mock(return_value=(rope, latent, scales)))
    source = Mock(impl=impl, layer_name="model.layers.2.attn")
    source.get_kv_cache_spec.return_value = MLAAttentionSpec(
        block_size=128, num_kv_heads=1, head_size=576, dtype=torch.float8_e4m3fn, cache_dtype_str="fp8"
    )
    config = SimpleNamespace(
        compilation_config=SimpleNamespace(static_forward_context={}),
        model_config=SimpleNamespace(enforce_eager=True),
    )
    cache = loop_module.LoopKVCache(source, "loop", 128, config)
    spec = cache.get_kv_cache_spec(config)
    assert (spec.dtype, spec.head_size) == (torch.float8_e4m3fn, 656)
    assert spec.uses_packed_sfa_main_cache
    assert spec.get_block_stride_alignment() % 656 == 0

    window = torch.zeros_like(history.view(torch.uint8)).view(torch.float8_e4m3fn)
    cache.kv_cache = window if kernel_view else window.unsqueeze(1)
    assert cache.get_attn_backend().get_builder_cls() is loop_module.AscendSFAMetadataBuilder
    table = torch.tensor([[0], [1]], dtype=torch.int32)
    local = SimpleNamespace(slot_mapping=torch.tensor([1, 130]), block_table=table)
    local.pcp_slot_mapping = torch.tensor([1, 130, -1, 133] if actual_tokens else [-1, -1, 130, 133])
    gather = Mock(side_effect=lambda payload, dim: torch.cat((payload, payload ^ 1), dim=dim))
    monkeypatch.setattr(loop_module, "get_pcp_group", lambda: SimpleNamespace(all_gather=gather))
    monkeypatch.setattr(loop_module, "get_forward_context", lambda: SimpleNamespace(attn_metadata={"loop": local}))
    scatter = Mock()
    monkeypatch.setattr(loop_module.cache_ops, "scatter_packed_kv", scatter)
    metadata = SimpleNamespace(
        num_actual_tokens=actual_tokens,
        num_input_tokens=2,
        num_decode_tokens=int(bool(actual_tokens)),
        num_decodes=int(bool(actual_tokens)),
        num_prefills=int(bool(actual_tokens)),
        pcp_has_global_prefill=pcp_enabled,
        uses_pcp_sharded_layout=pcp_enabled,
        positions=torch.tensor([5, 7]),
        query_start_loc=torch.tensor([0, 1, 2]) if actual_tokens else torch.zeros(3, dtype=torch.long),
        cum_query_lens=torch.tensor([1, 2]),
        seq_lens=torch.tensor([2, 3]),
        req_id_per_token=torch.tensor([0, 1]),
        cos=q_rope,
        sin=q_rope,
    )

    monkeypatch.setattr(
        loop_module,
        "get_ascend_config",
        lambda: SimpleNamespace(ascend_fusion_config=SimpleNamespace(fusion_ops_two_bank_mla=fused_enabled)),
    )
    impl._try_c8_resident_prefill = Mock(return_value=None)
    impl._c8_physical_attention = Mock(side_effect=lambda q, *a, **kw: (q * 3, torch.zeros(q.shape[:2])))
    fused = Mock(side_effect=lambda query, *args, **kwargs: query * 3)
    monkeypatch.setattr(tilelang_module, "two_bank_mla_tilelang", fused)
    output = torch.empty_like(q_latent.squeeze(1))
    reference = Mock(side_effect=lambda query, *args, **kwargs: query * 3)
    monkeypatch.setattr(loop_module, "two_bank_mla", reference)
    cache.attend(torch.ones(2, 4), None, metadata, output)

    assert impl._loop_decode_kv is None
    impl.hisparse_cache.swap_in.assert_not_called()
    impl.hisparse_cache.resolve_residency.assert_not_called()
    if actual_tokens:
        impl._stage_prefill_topk.assert_called_once()
        if fused_enabled:
            assert fused.call_count == 2
            assert all(call.args[3][0].data_ptr() == window.data_ptr() for call in fused.call_args_list)
            impl._c8_physical_attention.assert_not_called()
        else:
            fused.assert_not_called()
            assert reference.call_count == 2
            assert all(call.kwargs["separate_banks"] for call in reference.call_args_list)
    else:
        impl._stage_prefill_topk.assert_not_called()
        fused.assert_not_called()
    assert scatter.call_args.args[2].data_ptr() == window.data_ptr()
    payload, _, _, slots, valid_rows = scatter.call_args.args
    assert valid_rows is None
    if pcp_enabled:
        gather.assert_called_once()
        torch.testing.assert_close(payload[:2], gather.call_args.args[0])
        torch.testing.assert_close(payload[2:], payload[:2] ^ 1)
        torch.testing.assert_close(slots, local.pcp_slot_mapping)
    else:
        gather.assert_not_called()
        assert payload.shape == (2, 656)
        torch.testing.assert_close(slots, local.slot_mapping)
    torch.testing.assert_close(output, torch.full_like(output, 3 if actual_tokens else 0))


@pytest.mark.parametrize("legacy", [False, True])
def test_hisparse_loop1_retains_exact_decode_view_and_indices(monkeypatch, legacy):
    monkeypatch.setattr(
        "vllm_ascend.attention.sfa_hisparse.vllm_version_is", lambda version: legacy and version == "0.35.0"
    )
    impl = AscendHiSparseImpl.__new__(AscendHiSparseImpl)
    impl.has_kv_reuse_cache = True
    impl.enable_sparse_sfa_c8 = False
    impl.index_group_index = 0
    cache, physical = torch.empty(2, 2, 3), torch.tensor([[1, 0]], dtype=torch.int32)
    impl.index_group = Mock()
    impl.index_group.physical_kv_cache.return_value = cache
    table = torch.tensor([[0]])
    resolver = Mock(return_value=physical)
    runtime = SimpleNamespace(cache_ops=SimpleNamespace(attention_capacity=0))
    if legacy:
        impl.hisparse_cache = SimpleNamespace(runtime=runtime, source_block_table=table, swap_in=resolver)
    else:
        impl.hisparse_cache = SimpleNamespace(runtime=runtime, host_block_table=table, resolve_residency=resolver)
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

    resolver.assert_called_once()
    assert resolver.call_args.kwargs["block_table"] is table
    retained_cache, retained_indices = impl._loop_decode_kv
    assert retained_cache is cache and retained_indices is physical


@pytest.mark.parametrize("indices_are_mapped", [False, True])
def test_hisparse_tilelang_decode_reuses_physical_history(monkeypatch, indices_are_mapped):
    backing = torch.zeros((2, 2, 128, 656), dtype=torch.uint8).view(torch.float8_e4m3fn)
    history, window = backing[:, 1], backing[:, 0]
    virtual = torch.tensor([[128, -1, 0, 128], [-1, -1, -1, -1]], dtype=torch.int32)
    physical = torch.tensor([[256, -1, 0, 256], [-1, -1, -1, -1]], dtype=torch.int32)
    table = torch.tensor([[0, 1]], dtype=torch.int32)
    query = torch.ones((2, 1, 512), dtype=torch.bfloat16)
    rope = query[..., :64]
    metadata = SimpleNamespace(
        num_decode_tokens=2,
        num_decodes=1,
        uses_pcp_sharded_layout=True,
        positions=torch.tensor([3, 0]),
        query_start_loc=torch.tensor([0, 1]),
        seq_lens=torch.tensor([4]),
    )
    impl = Mock()
    impl._loop_decode_kv = (history, physical if indices_are_mapped else virtual)
    impl.hisparse_cache.runtime.cache_ops.attention_capacity = int(indices_are_mapped)
    impl.sfa_qsfa_tile_size = 128
    impl.scale = 0.0625
    fused = Mock(return_value=query)
    monkeypatch.setattr(tilelang_module, "two_bank_mla_tilelang", fused)

    batches = loop_module._hisparse_two_bank_batches(impl, query, rope, virtual, metadata, window, table, 128)
    result = loop_module._run_two_bank_attention(batches, 128, impl.scale, impl.sfa_qsfa_tile_size)

    assert result is query and impl._loop_decode_kv is None
    impl._c8_physical_attention.assert_not_called()
    impl.hisparse_cache.swap_in.assert_not_called()
    impl.hisparse_cache.resolve_residency.assert_not_called()
    (history_view,), (window_view,), rows = fused.call_args.args[2:5]
    assert history_view.data_ptr() == history.data_ptr()
    assert history_view.shape == (384, 128, 1, 656) and history_view.stride(1) == 0
    assert window_view.data_ptr() == window.data_ptr()
    assert window_view.stride(0) == window.stride(0)
    torch.testing.assert_close(fused.call_args.args[5], physical)
    torch.testing.assert_close(rows, (torch.arange(rows.shape[-1], dtype=rows.dtype) * 128).expand_as(rows))
    assert fused.call_args.args[7][-1] == 0 and fused.call_args.kwargs["query_positions"] is None
    if indices_are_mapped:
        with pytest.raises(ValueError, match="requires an Ascend 950 NPU"):
            two_bank_mla_tilelang(*fused.call_args.args, **fused.call_args.kwargs)


@pytest.mark.parametrize("num_decode", [0, 1])
@pytest.mark.parametrize("resident", [False, True])
def test_hisparse_tilelang_prefill_and_mixed(monkeypatch, num_decode, resident):
    cache = torch.zeros((2, 128, 656), dtype=torch.uint8).view(torch.float8_e4m3fn)
    window_table = torch.tensor([[0], [1]], dtype=torch.int32)
    resident_table = 1 - window_table[num_decode:]
    query = torch.ones((3, 1, 512), dtype=torch.bfloat16)
    rope = query[..., :64]
    logical = torch.tensor([[0], [1], [2]], dtype=torch.int32)
    staged_rows = logical[num_decode:] + 128
    metadata = SimpleNamespace(
        num_decode_tokens=num_decode,
        num_decodes=num_decode,
        num_actual_tokens=3,
        uses_pcp_sharded_layout=True,
        positions=torch.tensor([7, 11, 15]),
        query_start_loc=torch.tensor([0, 1, 3]),
        cum_query_lens=torch.tensor([1, 3]),
        req_id_per_token=torch.tensor([0, 1, 1]),
        seq_lens=torch.tensor([8, 16]),
    )
    impl = Mock(scale=0.0625, sfa_qsfa_tile_size=128)
    impl._loop_decode_kv = (cache, logical[:num_decode]) if num_decode else None
    impl.hisparse_cache.runtime.cache_ops.attention_capacity = 256
    impl._c8_resident_prefill_view.return_value = (cache, resident_table) if resident else None
    impl._stage_prefill_topk.return_value = (cache, staged_rows)
    calls = []

    def tilelang(q, *args, **kwargs):
        calls.append((q, *args, kwargs))
        return torch.full_like(q, len(calls))

    monkeypatch.setattr(tilelang_module, "two_bank_mla_tilelang", tilelang)
    batches = loop_module._hisparse_two_bank_batches(impl, query, rope, logical, metadata, cache, window_table, 128)
    result = loop_module._run_two_bank_attention(batches, 128, impl.scale, impl.sfa_qsfa_tile_size)

    assert len(calls) == 1 + num_decode
    impl._c8_physical_attention.assert_not_called()
    assert impl._stage_prefill_topk.call_count == int(not resident)
    if num_decode:
        assert impl._loop_decode_kv is None
        torch.testing.assert_close(calls[0][5], logical[:num_decode])
        torch.testing.assert_close(result[:1], torch.ones_like(result[:1]))
    prefill = calls[-1]
    if resident:
        if not num_decode:
            with pytest.raises(ValueError, match="requires an Ascend 950 NPU"):
                two_bank_mla_tilelang(*prefill[:-1], **prefill[-1])
        assert prefill[5] is resident_table
        torch.testing.assert_close(prefill[4], logical[num_decode:])
        torch.testing.assert_close(prefill[-1]["query_positions"], metadata.positions[num_decode:])
        torch.testing.assert_close(prefill[-1]["local_block_table"], window_table[num_decode:])
    else:
        torch.testing.assert_close(prefill[5], staged_rows)
        assert prefill[-1]["query_positions"] is None
    torch.testing.assert_close(result[num_decode:], torch.full_like(result[num_decode:], 1 + num_decode))


@pytest.mark.parametrize("uses_pcp_sharded_layout", [False, True])
def test_hisparse_graph_masks_window_rows_using_live_query_end(attention_update, uses_pcp_sharded_layout):
    query = torch.zeros(2, 1, 512, dtype=torch.bfloat16)
    rope = query[..., :64]
    raw = torch.zeros(2, 128, 656, dtype=torch.uint8)
    raw[..., :512] = torch.ones(512).to(torch.float8_e4m3fn).view(torch.uint8)
    raw[..., -16:] = torch.ones(4).view(torch.uint8)
    raw[1, 1, :512] = torch.full((512,), 5.0).to(torch.float8_e4m3fn).view(torch.uint8)
    window = raw.view(torch.float8_e4m3fn)
    table = torch.tensor([[1, 0], [0, 1]], dtype=torch.int32)
    logical = torch.zeros((2, 128), dtype=torch.int32)
    logical[0].fill_(-1)
    logical[0, 0] = 129
    metadata = SimpleNamespace(
        num_decodes=2,
        num_decode_tokens=2,
        uses_pcp_sharded_layout=uses_pcp_sharded_layout,
        positions=torch.tensor([0, 128]),
        query_start_loc=torch.tensor([0, 1, 2]),
        seq_lens=torch.tensor([1, 129]),
    )
    impl = Mock()
    impl.hisparse_cache.runtime.cache_ops.attention_capacity = 256

    def run():
        impl._loop_decode_kv = (window, logical)
        batches = loop_module._hisparse_two_bank_batches(impl, query, rope, logical, metadata, window, table, 128)
        return loop_module._run_two_bank_attention(batches, 128, 0.0625, 128, fused=False)

    # Zero logits give equal weight to history row 129 (5) and the only live window row (1).
    assert torch.all(run()[0] == 3)

    if uses_pcp_sharded_layout:
        metadata.seq_lens[-1] = 0
        metadata.positions[-1] = 0
    else:
        metadata.query_start_loc[-1] = 1
    second = run()
    assert torch.all(second[0] == 3)
    assert torch.all(second[1] == 0)


@pytest.mark.parametrize("add_kv_head", [False, True], ids=["index-cache", "sfa-layout"])
def test_a3_main_sfa_indices_preserve_valid_prefix_and_multiplicity(add_kv_head):
    # Interior holes and future positions must not hide later valid entries.
    # Use a strided input and preserve its content: this buffer belongs to the source layer.
    indices = torch.tensor([[3, -1, 1, 9, 3, -4], [2, 1, -1, 0, 1, 0], [3, 2, 1, 0, -1, 5]])
    indices = indices.repeat_interleave(2, dim=-1)[:, ::2]
    if add_kv_head:
        indices = indices.unsqueeze(1)
    original = indices.clone()
    actual, counts = loop_module._main_sfa_indices(indices, torch.tensor([3, 1, -1]))
    torch.testing.assert_close(counts, torch.tensor([3, 4, 0], dtype=torch.int32))
    expected = torch.tensor([[3, 1, 3, -1, -1, -1], [1, 0, 1, 0, -1, -1], [-1] * 6], dtype=torch.int32)
    torch.testing.assert_close(actual, expected.unsqueeze(1))
    torch.testing.assert_close(indices, original)


@pytest.mark.parametrize(
    "case",
    [
        "target",
        "three-d-indices",
        "a5",
        "eager",
        "cpu",
        "prefill",
        "spec",
        "chunk",
        "pcp",
        "packed",
        "fp16",
        "heads",
        "small-k",
        "short-table",
        "single-cache",
        "strided-cache",
    ],
)
def test_a3_main_sfa_dispatch_is_narrow(monkeypatch, case):
    # No device execution: dispatch inspects only the static layout/type and host graph mode.
    hardware = loop_module.AscendDeviceType.A5 if case == "a5" else loop_module.AscendDeviceType.A3
    mode = loop_module.CUDAGraphMode.NONE if case == "eager" else loop_module.CUDAGraphMode.FULL
    monkeypatch.setattr(loop_module, "get_ascend_device_type", lambda: hardware)
    monkeypatch.setattr(loop_module, "get_forward_context", lambda: SimpleNamespace(cudagraph_runtime_mode=mode))
    cache = SimpleNamespace(
        window=128, impl=SimpleNamespace(pcp_enabled=case == "pcp", uses_packed_sfa_main_cache=case == "packed")
    )
    state = {"prefill": AscendAttentionState.ChunkedPrefill, "spec": AscendAttentionState.SpecDecoding}
    metadata = SimpleNamespace(
        attn_state=state.get(case, AscendAttentionState.DecodeOnly),
        max_query_len=2 if case == "chunk" else 1,
        block_table=torch.empty(2, 15 if case == "short-table" else 16, dtype=torch.int32),
        seq_lens=torch.tensor([5, 409], dtype=torch.int32),
        query_start_loc=torch.arange(3, dtype=torch.int32),
    )
    heads = 8 if case == "heads" else 4
    query = SimpleNamespace(
        shape=(2, heads, 512),
        dtype=torch.float16 if case == "fp16" else torch.bfloat16,
        device=SimpleNamespace(type="cpu" if case == "cpu" else "npu"),
    )
    rope = torch.empty(2, heads, 64, dtype=torch.bfloat16)
    main = tuple(torch.empty(2, 128, 1, dim, device="meta", dtype=torch.bfloat16) for dim in (512, 64))
    if case == "single-cache":
        main = main[:1]
    elif case == "strided-cache":
        main = (main[0], torch.empty(2, 128, 1, 128, device="meta", dtype=torch.bfloat16)[..., ::2])
    indices = torch.empty(2, 32 if case == "small-k" else 2048, dtype=torch.int32)
    if case == "three-d-indices":
        indices = indices.unsqueeze(1)
    use_native = loop_module.LoopKVCache._use_a3_main_sfa(cache, metadata, query, rope, main, indices)
    assert use_native == (case in ("target", "three-d-indices"))


def test_a3_hybrid_mla_calls_native_only_for_main_and_merges_mass(monkeypatch, attention_update):
    # Zero queries: each selected entry, including duplicates, contributes unit softmax mass.
    q = torch.zeros(3, 2, 4, dtype=torch.bfloat16)
    qr = torch.zeros_like(q)
    main = tuple(torch.full((3, 128, 1, 4), 8, dtype=torch.bfloat16) for _ in range(2))
    local = tuple(torch.zeros_like(x) for x in main)
    local[0][0].fill_(2)
    local[0][1].fill_(4)
    indices = torch.tensor([[0, -1, 0, 1], [-1, 1, 2, -1], [0, -1, -1, -1]], dtype=torch.int32)
    main_table = torch.tensor([[2], [1], [0], [1]], dtype=torch.int32)
    local_table = torch.tensor([[0], [2], [1], [2]], dtype=torch.int32)
    # TND includes an idle request: token rows must not be confused with request rows.
    starts = torch.tensor([0, 1, 1, 2, 3], dtype=torch.int32)
    lengths = torch.tensor([1, 8, 1, 0], dtype=torch.int32)
    impl = SimpleNamespace(scale=1.0, qk_rope_head_dim=4)

    def native(
        sfa, query, rotary, cache, packed, metadata, ends, kernel_lengths, *, block_table, sparse_mode, return_lse
    ):
        assert sfa is impl and cache is main
        torch.testing.assert_close(query, q)
        torch.testing.assert_close(rotary, qr)
        assert block_table is main_table and sparse_mode == 0 and return_lse
        torch.testing.assert_close(ends, starts[1:])
        # Hardware bounds the prefix count by this length; valid duplicate count can exceed true KV length.
        torch.testing.assert_close(kernel_lengths, torch.tensor([2, 8, 1, 0], dtype=torch.int32))
        torch.testing.assert_close(packed[:, 0], torch.tensor([[0, 0, -1, -1], [-1] * 4, [-1] * 4], dtype=torch.int32))
        # Completely masked rows cannot contribute, even with unspecified native output/LSE storage.
        maximum = torch.full((1, 3, 2), torch.nan)
        total = torch.full_like(maximum, torch.nan)
        maximum[0, 0], total[0, 0] = 0, 2
        out = torch.full_like(q, torch.nan)
        out[0] = 8
        return out, maximum, total

    sfa = Mock(side_effect=native)
    monkeypatch.setattr(loop_module.DeviceOperator, "execute_sparse_flash_attention_process", sfa)
    window = Mock(wraps=loop_module._torch_bank_state)
    monkeypatch.setattr(loop_module, "_torch_bank_state", window)
    result = loop_module.two_bank_mla(
        q,
        qr,
        main,
        local,
        indices,
        main_table,
        starts,
        lengths,
        128,
        1.0,
        local_block_table=local_table,
        separate_banks=True,
        a3_main_impl=impl,
    )
    expected = torch.zeros_like(q)
    expected[0], expected[1] = 6, 4
    torch.testing.assert_close(result, expected)
    sfa.assert_called_once()
    window.assert_called_once()


@pytest.mark.parametrize("use_a3", [False, True], ids=["reference", "a3-native-main"])
def test_later_slot_dispatches_with_source_bank_and_its_own_metadata(monkeypatch, use_a3):
    impl = AscendSFAImpl.__new__(AscendSFAImpl)
    impl._parallel_o_proj = None
    impl.pcp_enabled = False
    impl.enable_sparse_sfa_c8 = False
    impl.enable_sparse_sfa_turboquant = False
    impl.topk_indices_buffer = torch.tensor([[0], [1]])
    impl.scale = 0.5
    query = torch.ones(2, 1, 4)
    impl.preprocess_kv_reuse = Mock(return_value=(query, query))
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
    monkeypatch.setattr(loop_module.LoopKVCache, "_use_a3_main_sfa", lambda *args: use_a3)
    attention = Mock(return_value=query)
    monkeypatch.setattr(loop_module, "two_bank_mla", attention)
    output = torch.empty(2, 4)
    cache.impl.forward(cache.layer_name, torch.ones(2, 4), cache.kv_cache, window, output)
    torch.testing.assert_close(output, torch.ones_like(output))
    assert attention.call_args.kwargs.get("a3_main_impl") is (impl if use_a3 else None)
    assert attention.call_args.args[2] is source.kv_cache
    assert attention.call_args.args[3] is cache.kv_cache
    assert attention.call_args.args[5] is main.block_table
    assert attention.call_args.kwargs["local_block_table"] is window.block_table
    assert impl.preprocess_kv_reuse.call_args.kwargs["attn_metadata"] is window
    assert main.cos is None and main.sin is None
    impl.kv_reuse_prolog_weight_uk = torch.empty(3)
    assert cache.impl.kv_reuse_prolog_weight_uk is impl.kv_reuse_prolog_weight_uk


def test_later_slot_dcp_uses_owner_topk_and_live_window_positions(monkeypatch):
    impl = AscendSFADCPImpl.__new__(AscendSFADCPImpl)
    impl._parallel_o_proj = None
    impl.pcp_enabled = False
    impl.enable_sparse_sfa_c8 = False
    impl.enable_sparse_sfa_turboquant = False
    impl.topk_indices_buffer = torch.tensor([[5], [7], [-1]], dtype=torch.int32)
    query = torch.ones(2, 1, 4)
    impl.preprocess_kv_reuse = Mock(return_value=(query, query))
    impl._v_up_proj = lambda value: value.flatten(1)
    impl._finalize_o_proj = lambda value, output: output.copy_(value)
    impl._execute_sparse_flash_attention_process = Mock(return_value=(query * 2, torch.zeros(2, 1, 1)))
    source = Mock(impl=impl, layer_name="model.layers.2.attn", kv_cache=(torch.empty(1),))
    config = SimpleNamespace(compilation_config=SimpleNamespace(static_forward_context={}))
    cache = loop_module.LoopKVCache(source, "model.layers.4.attn", 3, config)
    cache.kv_cache = (torch.empty(2),)
    main = SimpleNamespace(num_actual_tokens=2, cum_query_lens=torch.tensor([2]), seq_lens=torch.tensor([130]))
    window = SimpleNamespace(
        num_input_tokens=2,
        cos=torch.ones(2, 1, 1, 4),
        sin=torch.zeros(2, 1, 1, 4),
        slot_mapping=torch.tensor([8, 9]),
        positions=torch.tensor([0, 129, 777]),
        cum_query_lens=torch.tensor([2]),
        seq_lens=torch.tensor([130]),
    )
    context = SimpleNamespace(attn_metadata={source.layer_name: main, cache.layer_name: window})
    monkeypatch.setattr(loop_module, "get_forward_context", lambda: context)
    window_attention = Mock(return_value=(query * 4, torch.zeros(1, 2, 1), torch.ones(1, 2, 1)))
    monkeypatch.setattr(loop_module.DeviceOperator, "execute_sparse_flash_attention_process", window_attention)

    output = torch.empty(2, 4)
    cache.impl.forward(cache.layer_name, torch.ones(2, 4), cache.kv_cache, window, output)

    assert cache.get_attn_backend().get_builder_cls() is AscendSFAMetadataBuilder
    torch.testing.assert_close(output, torch.full_like(output, 3))
    indexed_args, indexed_kwargs = impl._execute_sparse_flash_attention_process.call_args
    assert indexed_args[2] is source.kv_cache and indexed_kwargs["return_lse"]
    torch.testing.assert_close(indexed_args[3], torch.tensor([[[5]], [[7]]], dtype=torch.int32))
    window_args, window_kwargs = window_attention.call_args
    assert window_args[3] is cache.kv_cache and window_args[5] is window
    assert window_kwargs == {"sparse_mode": 0, "return_lse": True}
    torch.testing.assert_close(window_args[4], torch.tensor([[[0, -1, -1]], [[129, 128, 127]]], dtype=torch.int32))


@pytest.mark.parametrize("use_prolog", [True, False], ids=["prolog", "native"])
@pytest.mark.parametrize(
    "mode",
    ["prefill", "prefill-no-cache", "prefill-cache-hit", "mixed", "decode", "decode-c16", "spec-decode", "pcp-prefill"],
)
def test_loop2_preprocessing_writes_only_window_slots(monkeypatch, attention_update, use_prolog, mode):
    fused = mode != "decode-c16"
    state = {
        "prefill": AscendAttentionState.ChunkedPrefill,
        "prefill-no-cache": AscendAttentionState.PrefillNoCache,
        "prefill-cache-hit": AscendAttentionState.PrefillCacheHit,
        "mixed": AscendAttentionState.SpecDecoding,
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
        num_decode_tokens=1 if mode == "mixed" else (0 if mode.startswith("prefill") else 2),
        attn_state=state,
        pcp_has_global_prefill=mode == "pcp-prefill",
        cos=torch.ones(3, 1, 1, 8),
        sin=torch.zeros(3, 1, 1, 8),
        slot_mapping=torch.tensor([4, 5, -1]),
        block_table=torch.tensor([[1]]),
        query_start_loc=torch.tensor([0, 2]),
        seq_lens=torch.tensor([2]),
    )
    window = SimpleNamespace(slot_mapping=torch.tensor([8, 9, -1]), block_table=torch.tensor([[2]]))
    if mode == "pcp-prefill":
        main.num_input_tokens = main.num_actual_tokens
        main.positions = torch.tensor([0, 1, -1])
        for metadata in (main, window):
            metadata.uses_pcp_sharded_layout = True
            metadata.num_prefills = 0
            metadata.pcp_has_global_prefill = True
        window.pcp_prolog_local_slots = window.pcp_slot_mapping = window.slot_mapping[:2]
    context = SimpleNamespace(attn_metadata={"loop": window})
    monkeypatch.setattr(loop_module, "get_forward_context", lambda: context)
    wait_window = Mock()
    save_window = Mock()
    monkeypatch.setattr(loop_module, "wait_for_kv_layer_from_connector", wait_window)
    monkeypatch.setattr(loop_module, "maybe_save_kv_layer_to_connector", save_window)
    tilelang = Mock(return_value=query + 4)
    torch_banks = Mock(return_value=query + 4)
    monkeypatch.setattr(tilelang_module, "two_bank_mla_tilelang", tilelang)
    monkeypatch.setattr(loop_module, "two_bank_mla", torch_banks)
    monkeypatch.setattr(
        loop_module,
        "get_ascend_config",
        lambda: SimpleNamespace(ascend_fusion_config=SimpleNamespace(fusion_ops_two_bank_mla=True)),
    )
    impl = AscendSFAImpl.__new__(AscendSFAImpl)
    impl.pcp_enabled = mode == "pcp-prefill"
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
    impl._parallel_o_proj = None
    impl._finalize_o_proj = Mock()
    impl._v_up_proj = Mock()

    def gather_window(cache, metadata):
        assert cache is window_cache and metadata is window
        save_window.assert_not_called()
        cache[0][2, 2].fill_(9)

    impl._sync_pcp_kv_cache = Mock(side_effect=gather_window)

    def check_save(*_):
        impl._finalize_o_proj.assert_called_once()
        if use_prolog and mode == "pcp-prefill":
            impl._sync_pcp_kv_cache.assert_called_once_with(window_cache, window)
            assert (window_cache[0][2, 2] == 9).all()

    save_window.side_effect = check_save
    source = Mock(impl=impl)
    config = SimpleNamespace(compilation_config=SimpleNamespace(static_forward_context={}))
    loop = loop_module.LoopKVCache(source, "loop", 128, config)
    loop.kv_cache = window_cache
    impl.topk_indices_buffer = torch.tensor([[0], [1], [-1]])
    before = backing.clone()

    def write_window(cache, slots, attn_metadata):
        wait_window.assert_called_once_with(loop.layer_name)
        save_window.assert_not_called()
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
    save_window.assert_called_once()
    saved_name, saved_cache = save_window.call_args.args
    assert saved_name == loop.layer_name and saved_cache[0] is window_cache[0]
    before[2, :2].fill_(7)
    if use_prolog and mode == "pcp-prefill":
        before[2, 2].fill_(9)
    torch.testing.assert_close(backing, before, rtol=0, atol=0)


@pytest.mark.parametrize("pcp_enabled", [False, True])
@pytest.mark.parametrize("global_prefill", [False, True])
@pytest.mark.parametrize(
    "state,decode_tokens",
    [
        (AscendAttentionState.PrefillNoCache, 0),
        (AscendAttentionState.PrefillCacheHit, 0),
        (AscendAttentionState.ChunkedPrefill, 0),
        (AscendAttentionState.SpecDecoding, 1),
        (AscendAttentionState.SpecDecoding, 2),
        (AscendAttentionState.DecodeOnly, 2),
    ],
)
def test_two_bank_fusion_accepts_pcp_prefill_metadata(monkeypatch, pcp_enabled, global_prefill, state, decode_tokens):
    monkeypatch.setattr(
        loop_module,
        "get_ascend_config",
        lambda: SimpleNamespace(ascend_fusion_config=SimpleNamespace(fusion_ops_two_bank_mla=True)),
    )
    cache = SimpleNamespace(impl=SimpleNamespace(enable_sparse_sfa_c8=True, pcp_enabled=pcp_enabled))
    metadata = SimpleNamespace(
        attn_state=state,
        num_actual_tokens=2,
        num_decode_tokens=decode_tokens,
        pcp_has_global_prefill=global_prefill,
    )
    query = torch.empty(2, 1, 512, dtype=torch.bfloat16)
    rotary = torch.empty(2, 1, 64, dtype=torch.bfloat16)
    assert loop_module.LoopKVCache._use_fused_attention(cache, metadata, query, rotary, (), torch.empty(0))


@pytest.mark.parametrize(
    "case",
    [
        "decode",
        "kv-head-indices",
        "off",
        "a3",
        "cpu",
        "pcp",
        "prefill",
        "spec",
        "chunk",
        "window",
        "page",
        "small-k",
        "packed",
        "packed-window",
        "fp16",
        "fp16-kv",
        "rope-dim",
    ],
)
def test_two_bank_bf16_decode_opt_in(monkeypatch, case):
    monkeypatch.setattr(
        loop_module,
        "get_ascend_config",
        lambda: SimpleNamespace(ascend_fusion_config=SimpleNamespace(fusion_ops_two_bank_mla=case != "off")),
    )
    monkeypatch.setattr(
        loop_module,
        "get_ascend_device_type",
        lambda: (loop_module.AscendDeviceType.A3 if case == "a3" else loop_module.AscendDeviceType.A5),
    )
    state = {"prefill": AscendAttentionState.ChunkedPrefill, "spec": AscendAttentionState.SpecDecoding}
    meta = SimpleNamespace(
        attn_state=state.get(case, AscendAttentionState.DecodeOnly), max_query_len=2 if case == "chunk" else 1
    )
    query = SimpleNamespace(
        device=SimpleNamespace(type="cpu" if case == "cpu" else "npu"),
        shape=(3, 4, 512),
        dtype=torch.float16 if case == "fp16" else torch.bfloat16,
    )
    rope = torch.empty(3, 4, 32 if case == "rope-dim" else 64, device="meta", dtype=query.dtype)
    main = tuple(
        torch.empty(3, 64 if case == "page" else 128, 1, dim, device="meta", dtype=torch.bfloat16) for dim in (512, 64)
    )
    local = tuple(
        torch.empty(4, 128, 1, dim, device="meta", dtype=torch.float16 if case == "fp16-kv" else torch.bfloat16)
        for dim in (512, 64)
    )
    impl = SimpleNamespace(
        enable_sparse_sfa_c8=False, pcp_enabled=case == "pcp", uses_packed_sfa_main_cache=case == "packed"
    )
    cache = SimpleNamespace(
        impl=impl, kv_cache=local[:1] if case == "packed-window" else local, window=64 if case == "window" else 128
    )
    indices = torch.empty(3, 64 if case == "small-k" else 2048, dtype=torch.int32)
    if case == "kv-head-indices":
        indices = indices.unsqueeze(1)
    assert loop_module.LoopKVCache._use_fused_attention(cache, meta, query, rope, main, indices) == (
        case in ("decode", "kv-head-indices")
    )


@pytest.mark.parametrize("actual_tokens", [0, 3])
def test_pcp_loop_preserves_absolute_positions_and_empty_rank_cache_work(monkeypatch, actual_tokens):
    query = torch.zeros(4, 64, 512, dtype=torch.bfloat16)
    rotary = torch.zeros(4, 64, 64, dtype=torch.bfloat16)
    main_cache = (torch.empty(1, 128, 1, 656, dtype=torch.float8_e4m3fn),)
    window_cache = (torch.empty_like(main_cache[0]),)
    slots = torch.tensor([0, 1, 2, -1])
    window = SimpleNamespace(block_table=torch.tensor([[0]]))
    metadata = SimpleNamespace(
        num_actual_tokens=actual_tokens,
        num_input_tokens=4,
        num_decode_tokens=0,
        num_prefills=1,
        uses_pcp_sharded_layout=True,
        pcp_has_global_prefill=True,
        positions=torch.tensor([3, 7, 8, 0]),
        query_start_loc=torch.tensor([0, actual_tokens]),
        seq_lens=torch.tensor([9]),
        block_table=torch.tensor([[0]]),
        cos=torch.ones(4, 1, 1, 64),
        sin=torch.zeros(4, 1, 1, 64),
    )
    impl = SimpleNamespace(
        pcp_enabled=True,
        is_pcp_decode_sharded=True,
        enable_sparse_sfa_c8=True,
        uses_packed_sfa_main_cache=True,
        sfa_qsfa_tile_size=128,
        scale=0.0625,
        topk_indices_buffer=torch.zeros(4, 1, 2048, dtype=torch.int32),
        _get_sfa_kv_slot_mapping=Mock(return_value=slots),
        preprocess_kv_reuse=Mock(return_value=(query, rotary)),
        _prefetch_o_proj_in_preprocess=Mock(),
        _prefetch_o_proj_before_attention=Mock(),
        _v_up_proj=Mock(),
        _finalize_o_proj=Mock(),
    )
    source = Mock(impl=impl)
    config = SimpleNamespace(compilation_config=SimpleNamespace(static_forward_context={}))
    cache = loop_module.LoopKVCache(source, "loop", 128, config)
    cache.kv_cache = window_cache
    fused = Mock(return_value=query[:actual_tokens] + 1)
    monkeypatch.setattr(tilelang_module, "two_bank_mla_tilelang", fused)
    monkeypatch.setattr(loop_module, "get_forward_context", lambda: SimpleNamespace(attn_metadata={"loop": window}))
    monkeypatch.setattr(
        loop_module,
        "get_ascend_config",
        lambda: SimpleNamespace(ascend_fusion_config=SimpleNamespace(fusion_ops_two_bank_mla=True)),
    )
    cache.attend(torch.zeros(4, 8), main_cache, metadata, torch.empty(4, 8))
    impl._get_sfa_kv_slot_mapping.assert_called_once_with(window)
    assert impl.preprocess_kv_reuse.call_args.kwargs["slot_mapping"] is slots
    assert impl.preprocess_kv_reuse.call_args.kwargs["target_cache"] is window_cache
    if actual_tokens:
        assert fused.call_args.kwargs["query_positions"].data_ptr() == metadata.positions.data_ptr()
        torch.testing.assert_close(fused.call_args.kwargs["query_positions"], torch.tensor([3, 7, 8]))
    else:
        fused.assert_not_called()
    latent = impl._v_up_proj.call_args.args[0]
    assert latent.shape == query.shape
    torch.testing.assert_close(latent[actual_tokens:], torch.zeros_like(query[actual_tokens:]))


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


def test_dcp_bank_merge_matches_union():
    torch.manual_seed(29)
    scores = torch.randn(2, 9) * 30
    values = torch.randn(9, 5)
    left, right = scores[:, :4], scores[:, 4:]
    merged = loop_module.merge_bank_attention(
        left.softmax(-1) @ values[:4],
        left.logsumexp(-1, keepdim=True),
        right.softmax(-1) @ values[4:],
        right.logsumexp(-1, keepdim=True),
    )
    torch.testing.assert_close(merged, scores.softmax(-1) @ values)


def test_dcp_bank_merge_handles_empty_graph_rows():
    indexed = torch.tensor([2, torch.nan, torch.nan], dtype=torch.bfloat16).view(3, 1, 1)
    window = torch.tensor([torch.nan, 6, torch.nan], dtype=torch.bfloat16).view(3, 1, 1)
    indexed_lse = torch.tensor([0, -torch.inf, -torch.inf]).view(3, 1, 1)
    window_lse = torch.tensor([-torch.inf, 0, -torch.inf]).view(3, 1, 1)
    merged = loop_module.merge_bank_attention(indexed, indexed_lse, window, window_lse)
    torch.testing.assert_close(merged.flatten(), torch.tensor([2, 6, 0], dtype=torch.bfloat16))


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
    assert LoopConfig.from_hf_config(config) == LoopConfig(26, 54, 128, cycles=3)
    config.loop_cycles = 1
    with pytest.raises(ValueError, match="at least two loop cycles"):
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


@pytest.mark.parametrize("dtype", [torch.int8, torch.float8_e4m3fn])
def test_tilelang_accepts_packed_physical_history_on_host(dtype):
    inputs = tilelang_inputs()
    inputs[2] = (torch.empty(4, 1, 1, 20, dtype=dtype),)
    inputs[3] = (torch.empty(1, 4, 1, 20, dtype=dtype),)
    inputs[2] = (inputs[2][0].expand(-1, 4, -1, -1),)
    with pytest.raises(ValueError, match="Ascend 950"):
        two_bank_mla_tilelang(*inputs, quant_block_size=8)


@pytest.mark.parametrize("explicit_positions", [False, True])
def test_physical_slots_match_original_kernel_addressing(explicit_positions):
    block, window = 4, 6
    starts, lengths = torch.tensor([0, 2, 3]), torch.tensor([2, 11])
    positions = torch.tensor([0, 1, 9, 0]) if explicit_positions else None
    slots = torch.tensor([[37, -1, -1], [37, 37, 2], [15, -1, 33], [9, 1, 3]], dtype=torch.int32)
    sliding = torch.tensor([[5, -1, -1], [2, 7, 1]])
    idx, history, local, new_starts, lens = c8.physical_slot_tables(
        slots, sliding, starts, lengths, positions, block, window
    )
    raw = torch.arange(40)
    bank = raw.view(-1, 1).expand(-1, block)
    assert bank.data_ptr() == raw.data_ptr() and history.data_ptr() == slots.data_ptr()
    torch.testing.assert_close(new_starts, torch.arange(5))
    assert lens[-1] == 0
    for row, real_pos in enumerate((0, 1, 9 if explicit_positions else 10)):
        pos = lens[row].item() - 1
        valid = (idx[row] <= pos) & (history[row, idx[row].long() // block] >= 0)
        torch.testing.assert_close(valid, slots[row] >= 0)
        selected = idx[row, valid].long()
        got = bank[history[row, selected // block].long(), selected % block]
        torch.testing.assert_close(got, slots[row, valid].long())
        for age in range(window):
            p, real = pos - age, real_pos - age
            page = local[row, p // block].item() if p >= 0 else -1
            got = page * block + p % block if page >= 0 else -1
            want = sliding[int(row == 2), real // block].item() * block + real % block if real >= 0 else -1
            assert got == want


def test_physical_window_cache_lifetime(monkeypatch):
    c8._fixed_slot_index_cache.cache_clear()
    slots = torch.tensor([[7, -1]], dtype=torch.int32)
    table = torch.tensor([[4, 3]], dtype=torch.int32)
    starts, lengths = torch.tensor([0, 1]), torch.tensor([5])
    arange = Mock(wraps=torch.arange)
    search = Mock(wraps=torch.searchsorted)
    monkeypatch.setattr(torch, "arange", arange)
    monkeypatch.setattr(torch, "searchsorted", search)

    def build(rows, view, step):
        return c8.physical_slot_tables(rows, view, starts, lengths, None, 4, 4, step_cache=step)

    step = {}
    scaled = c8.scaled_window_table(table, 2, step)
    assert scaled.tolist() == [[8, 6]]
    assert c8.scaled_window_table(table[:], 2, step) is scaled
    assert c8.scaled_window_table(table, 3, step).tolist() == [[12, 9]]
    assert c8.scaled_window_table(table, 2, {}) is not scaled
    first = build(slots, table, step)
    other_slots = torch.tensor([[-1, 9]], dtype=torch.int32)
    second = build(other_slots, table[:], step)
    assert second[2] is first[2] and second[4] is first[4]
    assert second[1] is other_slots and second[0].data_ptr() == first[0].data_ptr()
    assert search.call_count == 1
    assert build(slots, table.clone(), step)[2] is not first[2]
    table.fill_(6)
    fresh = build(other_slots, table, {})
    assert fresh[2].tolist() == [[6, 6]] and first[2].tolist() == [[4, 3]]
    assert fresh[3].data_ptr() == first[3].data_ptr()
    # Starts and columns also share the same int64 range in this shape.
    assert search.call_count == 3 and arange.call_count == 2


def test_tilelang_requires_npu_for_nonempty_inputs():
    with pytest.raises(ValueError, match="Ascend 950"):
        two_bank_mla_tilelang(*tilelang_inputs())


@pytest.mark.parametrize("positions", [torch.tensor([[0]]), torch.tensor([0.0])])
def test_tilelang_rejects_invalid_absolute_positions(positions):
    with pytest.raises(ValueError, match="query_positions"):
        two_bank_mla_tilelang(*tilelang_inputs(), query_positions=positions)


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


@pytest.mark.parametrize("padding_request", [False, True])
@pytest.mark.parametrize("heads,storage_dtype", [(64, torch.float8_e4m3fn), (8, torch.float8_e4m3fn), (64, torch.int8)])
def test_tilelang_masks_pcp_graph_padding_with_zero_positions(padding_request, heads, storage_dtype):
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("requires an Ascend NPU")
    pytest.importorskip("tilelang")
    query = torch.zeros(32, heads, 512, device="npu", dtype=torch.bfloat16)
    rope = query[:, :, :64].contiguous()
    scales = torch.ones(1, 128, 1, 4, device="npu", dtype=torch.float32)
    key_rope = torch.zeros(1, 128, 1, 64, device="npu", dtype=torch.bfloat16)

    def bank(value):
        payload = torch.full((1, 128, 1, 512), value, device="npu", dtype=torch.bfloat16).to(storage_dtype)
        return (
            torch.cat((payload.view(torch.uint8), key_rope.view(torch.uint8), scales.view(torch.uint8)), -1).view(
                storage_dtype
            ),
        )

    global_cache, local_cache = bank(1), bank(2)
    indices = torch.zeros(32, 1, 2048, device="npu", dtype=torch.int32)
    starts = torch.tensor([0, 1, 32] if padding_request else [0, 1], device="npu", dtype=torch.int32)
    lengths = torch.tensor([1, 0] if padding_request else [1], device="npu", dtype=torch.int32)
    table = torch.zeros(lengths.numel(), 1, device="npu", dtype=torch.int32)
    positions = torch.zeros(32, device="npu", dtype=torch.int64)

    def attend():
        return two_bank_mla_tilelang(
            query,
            rope,
            global_cache,
            local_cache,
            indices,
            table,
            starts,
            lengths,
            128,
            0.0625,
            quant_block_size=128,
            query_positions=positions,
        )

    expected = torch.zeros_like(query)
    expected[0].fill_(1)
    torch.testing.assert_close(attend(), expected, rtol=0, atol=0)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        output = attend()
    if padding_request:
        lengths[1] = 31
        positions[1:] = torch.arange(31, device="npu")
        window_count = (positions.float() + 1)[:, None, None]
        expected = ((2048 + 2 * window_count) / (2048 + window_count)).to(query.dtype).expand_as(query)
        graph.replay()
        torch.npu.synchronize()
        torch.testing.assert_close(output, expected, rtol=0, atol=0)
        lengths[1] = 0
        expected = torch.zeros_like(query)
        expected[0].fill_(1)
    graph.replay()
    torch.npu.synchronize()
    torch.testing.assert_close(output, expected, rtol=0, atol=0)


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
