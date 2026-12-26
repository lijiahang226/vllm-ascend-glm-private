# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import vllm.envs as vllm_envs
from test_glm54_model import config

from vllm_ascend.attention import sfa_v1
from vllm_ascend.attention.context_parallel.sfa_cp import AscendSFADCPImpl
from vllm_ascend.attention.sfa_v1 import AscendSFAImpl, AscendSFAMetadata
from vllm_ascend.models.glm54 import loop as loop_module
from vllm_ascend.models.glm54.config import LoopConfig, validate_glm54_config
from vllm_ascend.models.glm54.layout import (
    Glm54Layout,
    default_glm54_pp_partition,
    expanded_index_pattern,
    glm54_inbound_anchor,
    glm54_loop_cuts,
    glm54_pp_cuts,
    glm54_stage_plans,
)
from vllm_ascend.models.glm54.loop import LoopKVCache


def checkpoint_indexer_types():
    """The checkpoint's indexer roles: full at layers 0-2 and at every fourth layer."""
    return ["full" if index < 3 or index % 4 == 2 else "shared" for index in range(78)]


@pytest.mark.parametrize("dcp_size", [1, 8])
def test_dp8_allows_decode_context_parallelism_with_expert_parallel(dcp_size):
    value = config()
    value.parallel_config.data_parallel_size = 8
    value.parallel_config.tensor_parallel_size = 8
    value.parallel_config.decode_context_parallel_size = dcp_size
    value.parallel_config.enable_expert_parallel = True
    assert validate_glm54_config(value) == LoopConfig(2, 4, 128)


@pytest.mark.parametrize(("tp", "pcp", "dcp"), [(1, 8, 1), (1, 8, 8), (2, 2, 2), (2, 2, 4)])
def test_pcp_dp2_config_allows_sfa_topologies_and_validates_the_pp_partition(monkeypatch, tp, pcp, dcp):
    value = config()
    value.parallel_config.tensor_parallel_size = tp
    value.parallel_config.prefill_context_parallel_size = pcp
    value.parallel_config.decode_context_parallel_size = dcp
    value.parallel_config.data_parallel_size = 2
    assert validate_glm54_config(value) == LoopConfig(2, 4, 128)
    value.parallel_config.pipeline_parallel_size = 2
    # Upstream's even split of the 8 execution slots shares the loop's two layers between the stages.
    monkeypatch.setattr(vllm_envs, "VLLM_PP_LAYER_PARTITION", None, raising=False)
    if tp == 1:
        assert validate_glm54_config(value) == LoopConfig(2, 4, 128)
    else:
        with pytest.raises(ValueError, match="stages that share the loop require TP=1"):
            validate_glm54_config(value)
    monkeypatch.setattr(vllm_envs, "VLLM_PP_LAYER_PARTITION", "2,6")
    assert validate_glm54_config(value) == LoopConfig(2, 4, 128)


def test_pp_stages_that_share_the_loop_need_tensor_parallel_1_and_eager_execution(monkeypatch):
    value = config()
    value.parallel_config.pipeline_parallel_size = 2
    monkeypatch.setattr(vllm_envs, "VLLM_PP_LAYER_PARTITION", "4,4")
    assert validate_glm54_config(value) == LoopConfig(2, 4, 128)
    value.parallel_config.tensor_parallel_size = 2
    with pytest.raises(ValueError, match="stages that share the loop require TP=1"):
        validate_glm54_config(value)
    value.parallel_config.tensor_parallel_size = 1
    value.model_config.enforce_eager = False
    with pytest.raises(ValueError, match="stages that share the loop require eager execution"):
        validate_glm54_config(value)


@pytest.mark.parametrize(
    ("partition", "message"),
    [
        # The partition counts execution slots, not the 6 physical layers.
        ("4,4,0", "does not match"),
        ("2,4", "does not match"),
        ("0,8", "stage 0 owns no layers; every stage needs at least one"),
        # A stage that shares the loop runs the same layers in every cycle.
        ("3,5", "stage 0 runs 1 of the 4 loop executions"),
    ],
)
def test_pp_partition_must_cover_the_slots_and_give_every_stage_whole_cycles(monkeypatch, partition, message):
    value = config()
    value.parallel_config.pipeline_parallel_size = 2
    monkeypatch.setattr(vllm_envs, "VLLM_PP_LAYER_PARTITION", partition)
    with pytest.raises(ValueError, match=message):
        validate_glm54_config(value)


def test_pp_stages_outside_the_loop_must_start_on_a_full_indexer(monkeypatch):
    value = config()
    value.model_config.hf_config.indexer_types = ["full", "shared"] * 3
    value.parallel_config.pipeline_parallel_size = 2
    monkeypatch.setattr(vllm_envs, "VLLM_PP_LAYER_PARTITION", "1,7")
    with pytest.raises(ValueError, match="stage 1 starts at layer 1, which reuses the top-k indices"):
        validate_glm54_config(value)
    # Inside the loop the rule bends: the stage before sends the table along.
    monkeypatch.setattr(vllm_envs, "VLLM_PP_LAYER_PARTITION", "4,4")
    assert validate_glm54_config(value) == LoopConfig(2, 4, 128)
    value.parallel_config.pipeline_parallel_size = 4
    monkeypatch.setattr(vllm_envs, "VLLM_PP_LAYER_PARTITION", "0,0,2,6")
    with pytest.raises(ValueError, match="stage 0 owns no layers; every stage needs at least one"):
        validate_glm54_config(value)
    for partition in ("2,6", "2,4,2"):
        value.parallel_config.pipeline_parallel_size = partition.count(",") + 1
        monkeypatch.setattr(vllm_envs, "VLLM_PP_LAYER_PARTITION", partition)
        assert validate_glm54_config(value) == LoopConfig(2, 4, 128)


@pytest.mark.parametrize(
    ("field", "message"),
    [
        ("mtp", "MTP requires PP=1"),
        ("pd", "PD requires PP=1"),
        ("hisparse", "HiSparse requires PP=1"),
        ("vision", "multimodal requires PP=1"),
    ],
)
def test_pp_rejects_the_combinations_that_are_not_validated(monkeypatch, field, message):
    value = config()
    value.parallel_config.pipeline_parallel_size = 2
    monkeypatch.setattr(vllm_envs, "VLLM_PP_LAYER_PARTITION", "2,6")
    if field == "mtp":
        value.speculative_config = SimpleNamespace(method="mtp")
    elif field == "pd":
        value.kv_transfer_config = SimpleNamespace(kv_connector="MooncakeConnectorV2", kv_role="kv_both")
    elif field == "hisparse":
        value.attention_config = SimpleNamespace(hisparse_config=object())
        value.cache_config.cache_dtype = "fp8"
    else:
        value.model_config.hf_text_config = config().model_config.hf_config
    with pytest.raises(ValueError, match=message):
        validate_glm54_config(value)


def checkpoint_layout_config():
    """The checkpoint's 78 physical layers: 26 prelude, 28 loop, 24 coda, two cycles."""
    value = config()
    text = value.model_config.hf_config
    text.loop_prelude_layers, text.loop_layers, text.loop_cycles, text.loop_coda_layers = 26, 28, 2, 24
    text.loop_swa_window, text.num_hidden_layers = 128, 78
    text.indexer_types = checkpoint_indexer_types()
    return value


@pytest.mark.parametrize("partition", ["26,80", "26,56,24", "14,12,56,24", "1,1,4,4,4,4,4,4,56,4,4,4,4,4,4"])
def test_checkpoint_layout_accepts_the_balanced_pp_partition(monkeypatch, partition):
    value = checkpoint_layout_config()
    value.parallel_config.pipeline_parallel_size = partition.count(",") + 1
    monkeypatch.setattr(vllm_envs, "VLLM_PP_LAYER_PARTITION", partition)
    assert validate_glm54_config(value) == LoopConfig(26, 54, 128)


@pytest.mark.parametrize(
    "partition",
    [
        "26,32,24,24",
        "34,24,24,24",
        "26,32,48",
        "42,64",
        "26,8,8,8,32,24",
        # Cuts inside a group of layers sharing one indexer: the table travels with the hand-off.
        "54,52",
        "26,28,28,24",
        "28,78",
        "26,26,30,24",
    ],
)
def test_checkpoint_layout_shares_the_loop_even_between_full_indexer_layers(monkeypatch, partition):
    value = checkpoint_layout_config()
    value.parallel_config.pipeline_parallel_size = partition.count(",") + 1
    monkeypatch.setattr(vllm_envs, "VLLM_PP_LAYER_PARTITION", partition)
    assert validate_glm54_config(value) == LoopConfig(26, 54, 128)


@pytest.mark.parametrize(
    ("partition", "message"),
    [
        # Before and after the loop, a stage may not start on a layer that reuses the previous stage's top-k indices.
        ("3,103", "stage 1 starts at layer 3, which reuses the top-k indices"),
        ("83,23", "stage 1 starts at layer 83, which reuses the top-k indices"),
        # Every stage runs whole cycles.
        ("27,79", "stage 0 runs 1 of the 56 loop executions"),
    ],
)
def test_checkpoint_layout_rejects_cuts_outside_the_loop_that_are_not_full_indexer_layers(
    monkeypatch, partition, message
):
    value = checkpoint_layout_config()
    value.parallel_config.pipeline_parallel_size = partition.count(",") + 1
    monkeypatch.setattr(vllm_envs, "VLLM_PP_LAYER_PARTITION", partition)
    with pytest.raises(ValueError, match=message):
        validate_glm54_config(value)


@pytest.mark.parametrize(
    ("partition", "overlapped"),
    [
        ("26,28,28,24", True),
        ("26,32,24,24", True),
        ("34,24,24,24", True),
        # The loop's last stage must not be the pipeline's, and must run no coda layers.
        ("26,32,48", False),
        ("54,52", False),
    ],
)
def test_overlapped_loop_needs_a_coda_only_stage_after_the_loop(monkeypatch, partition, overlapped):
    value = checkpoint_layout_config()
    value.parallel_config.pipeline_parallel_size = partition.count(",") + 1
    monkeypatch.setattr(vllm_envs, "VLLM_PP_LAYER_PARTITION", partition)
    monkeypatch.setenv("VLLM_GLM54_LOOP_PIPELINE", "1")
    if overlapped:
        assert validate_glm54_config(value) == LoopConfig(26, 54, 128)
    else:
        with pytest.raises(ValueError, match="needs a stage after the loop's last one that runs coda layers only"):
            validate_glm54_config(value)
    monkeypatch.setenv("VLLM_GLM54_LOOP_PIPELINE", "0")
    assert validate_glm54_config(value) == LoopConfig(26, 54, 128)


def test_eight_stage_pipeline_cuts_the_loop_four_ways(monkeypatch):
    """Eight cards: the loop on four stages of seven layers each, the prelude and the coda on two stages each."""
    value = checkpoint_layout_config()
    value.parallel_config.pipeline_parallel_size = 8
    # Upstream's even split hands the third stage 13 of the 56 loop executions.
    monkeypatch.setattr(vllm_envs, "VLLM_PP_LAYER_PARTITION", None, raising=False)
    with pytest.raises(ValueError, match="stage 2 runs 13 of the 56 loop executions"):
        validate_glm54_config(value)
    monkeypatch.setattr(vllm_envs, "VLLM_PP_LAYER_PARTITION", "14,12,14,14,14,14,12,12")
    monkeypatch.setenv("VLLM_GLM54_LOOP_PIPELINE", "1")
    assert validate_glm54_config(value) == LoopConfig(26, 54, 128)
    layout = Glm54Layout(26, 28, 2, 78)
    plans = glm54_stage_plans(layout, [14, 12, 14, 14, 14, 14, 12, 12])
    assert plans[0].loop_stages == 4
    assert (plans[0].loop_first_rank, plans[5].coda, plans[6].prelude) == (2, (0, 0), (0, 0))
    assert [plan.loop for plan in plans] == [None, None, (0, 7), (7, 14), (14, 21), (21, 28), None, None]
    inside = [((0, 0), (0, 0)) for _ in range(4)]
    assert [(plan.prelude, plan.coda) for plan in plans] == [
        ((0, 14), (0, 0)),
        ((14, 26), (0, 0)),
        *inside,
        ((0, 0), (82, 94)),
        ((0, 0), (94, 106)),
    ]
    # No cut of the loop falls on a full indexer: the second, third and fourth loop stages read the
    # table the stage before selected, as on the four-stage pipeline.
    pattern = expanded_index_pattern(checkpoint_indexer_types(), layout)
    assert [glm54_inbound_anchor(layout, pattern, cut) for cut in (33, 40, 47)] == [30, 38, 46]
    # The loop is the region that keeps the stages busiest: it has 56 of the 106 executions.
    assert [plan.slots(layout) for plan in plans][2] == (*range(26, 33), *range(54, 61))
    # Six stages: the prelude and the coda whole, as the four-stage pipeline has them.
    monkeypatch.setattr(vllm_envs, "VLLM_PP_LAYER_PARTITION", "26,14,14,14,14,24")
    value.parallel_config.pipeline_parallel_size = 6
    assert validate_glm54_config(value) == LoopConfig(26, 54, 128)


def test_pp_partition_errors_name_a_balanced_partition(monkeypatch):
    value = checkpoint_layout_config()
    value.parallel_config.pipeline_parallel_size = 4
    # Upstream's even split hands the second stage 27 of the 56 loop executions.
    monkeypatch.setattr(vllm_envs, "VLLM_PP_LAYER_PARTITION", None, raising=False)
    with pytest.raises(
        ValueError, match="stage 1 runs 27 of the 56 loop executions.*VLLM_PP_LAYER_PARTITION=14,12,56,24"
    ):
        validate_glm54_config(value)


def test_balanced_pp_partition_cuts_only_outside_the_loop():
    layout = Glm54Layout(26, 28, 2, 78)
    pattern = expanded_index_pattern(checkpoint_indexer_types(), layout)
    # Pass 1 keeps the checkpoint's every-fourth full indexer; pass 2 only reuses them,
    # so the full slots jump from 50 to 82.
    assert [slot for slot, role in enumerate(pattern) if role == "F"] == [0, 1, 2, *range(6, 54, 4), *range(82, 106, 4)]
    assert pattern[54:82] == "S" * 28
    # A stage sharing the loop starts on one of the loop's full indexers.
    assert glm54_loop_cuts(layout, pattern) == [*range(30, 54, 4)]
    cuts = [1, 2, *range(6, 27, 4), *range(82, 103, 4)]
    assert glm54_pp_cuts(layout, pattern, 0, layout.effective_layers) == cuts
    assert default_glm54_pp_partition(layout, pattern, 2) == [26, 80]
    assert default_glm54_pp_partition(layout, pattern, 3) == [26, 56, 24]
    assert default_glm54_pp_partition(layout, pattern, 4) == [14, 12, 56, 24]
    widest = default_glm54_pp_partition(layout, pattern, 15)
    assert widest[8] == 56 and widest.count(4) == 12 and widest.count(1) == 2
    with pytest.raises(ValueError, match="at most 15 pipeline stages"):
        default_glm54_pp_partition(layout, pattern, 16)
    # A stage that continues the loop may start on a shared layer: it then reads layer 38's table.
    assert glm54_inbound_anchor(layout, pattern, 40) == 38
    assert glm54_inbound_anchor(layout, pattern, 39) == 38
    assert [cut for cut in range(28) if glm54_inbound_anchor(layout, pattern, cut) is not None] == [27]
    for cut in (26, 30, 42, 82, 83, 105):
        assert glm54_inbound_anchor(layout, pattern, cut) is None
    assert glm54_pp_cuts(layout, pattern, 0, 26) == [1, 2, *range(6, 26, 4)]
    assert glm54_pp_cuts(layout, pattern, 82, 106) == [*range(86, 103, 4)]


@pytest.mark.parametrize(("num_actual", "prefill"), [(2, True), (0, True), (2, False)])
def test_stacked_loop_uses_window_slots_and_gathers_main_history(monkeypatch, num_actual, prefill):
    impl = AscendSFADCPImpl.__new__(AscendSFADCPImpl)
    impl.pcp_enabled, impl.is_pcp_decode_sharded = True, False
    impl.enable_sparse_sfa_c8 = impl.enable_sparse_sfa_turboquant = False
    impl.qk_rope_head_dim = 2
    impl.kv_reuse_prolog_weight_uk = None
    impl.topk_indices_buffer = torch.zeros(2, 1, dtype=torch.int32)
    hidden = torch.ones(2, 4)
    query = hidden.view(2, 1, 4)
    impl._project_native_qkv = Mock(return_value=(hidden, hidden))
    impl._q_proj_and_k_up_proj = Mock(return_value=(query, query))
    impl.rope_single = Mock(return_value=query)
    impl._exec_kv_local = Mock(return_value=(None, None))
    impl._start_o_proj_weight_gather = Mock()
    impl._v_up_proj = lambda value: value.flatten(1)
    impl._finalize_o_proj = lambda value, out: out.copy_(value)
    impl._record_dcp_kv_gather_context = Mock()
    main_cache = (torch.empty(1),)
    source = Mock(impl=impl)
    cache = LoopKVCache(
        source, "window", 128, SimpleNamespace(compilation_config=SimpleNamespace(static_forward_context={}))
    )
    cache.kv_cache = (torch.empty(1),)
    main = SimpleNamespace(
        num_actual_tokens=num_actual,
        num_input_tokens=2,
        uses_pcp_sharded_layout=True,
        num_prefills=int(prefill and num_actual > 0),
        pcp_has_global_prefill=prefill,
        cos=hidden,
        sin=hidden,
    )
    # Mixed step: decode row 0 is replicated, the two prefill rows have different owners.
    slots = torch.tensor([8, 11, -1, 15] if num_actual else [-1, -1, 11, 15])
    window = AscendSFAMetadata.__new__(AscendSFAMetadata)
    window.slot_mapping, window.pcp_slot_mapping = slots[:2], slots
    window.num_input_tokens = 2
    window.num_decode_tokens = min(num_actual, 1) if prefill else 2
    window.uses_pcp_sharded_layout = True
    window.num_prefills, window.pcp_has_global_prefill = main.num_prefills, prefill
    monkeypatch.setattr(loop_module, "get_forward_context", lambda: SimpleNamespace(attn_metadata={"window": window}))
    monkeypatch.setattr(sfa_v1, "get_pcp_group", lambda: SimpleNamespace(world_size=2))
    monkeypatch.setattr(sfa_v1, "all_gather_async", lambda value, _: (torch.cat([value, value]), None))
    attend = Mock(return_value=query)
    monkeypatch.setattr(cache, "_attend_dcp", attend)
    output = torch.empty_like(hidden)
    cache.attend(hidden, main_cache, main, output)
    _, _, _, written_cache, written_slots, written_metadata = impl._exec_kv_local.call_args.args
    assert written_cache is cache.kv_cache and written_metadata is window
    expected_slots = slots[[0, 1, 3]] if prefill and num_actual else slots
    torch.testing.assert_close(written_slots, expected_slots if prefill else slots[:2])
    if prefill:
        impl._record_dcp_kv_gather_context.assert_called_once_with(main_cache, main)
    else:
        impl._record_dcp_kv_gather_context.assert_not_called()
    if num_actual:
        attend.assert_called_once()
        assert attend.call_args.args[3] is main_cache
        assert attend.call_args.args[4] is main and attend.call_args.args[5] is window
    else:
        attend.assert_not_called()
    torch.testing.assert_close(output, hidden if num_actual else torch.zeros_like(hidden))


def test_loop_prolog_gathers_window_kv_with_window_slot_mapping():
    impl = AscendSFAImpl.__new__(AscendSFAImpl)
    impl.pcp_enabled = True
    impl.is_pcp_decode_sharded = True
    impl.kv_reuse_prolog_weight_uk = torch.empty(1)
    hidden = torch.randn(4, 8)
    window = (torch.empty(3, 4, 1, 8),)
    metadata = SimpleNamespace(
        uses_pcp_sharded_layout=True,
        pcp_prolog_local_slots=torch.tensor([8, 9, -1, -1]),
    )
    impl._sfa_preprocess_prolog_v3 = Mock(return_value=(None, hidden, hidden, None))
    impl._sync_pcp_kv_cache = Mock()
    impl.preprocess_kv_reuse(
        hidden, hidden, hidden, target_cache=window, slot_mapping=torch.arange(32), attn_metadata=metadata
    )
    args = impl._sfa_preprocess_prolog_v3.call_args.args
    assert args[1] is window and args[4] is metadata.pcp_prolog_local_slots
    impl._sync_pcp_kv_cache.assert_called_once_with(window, metadata)


def test_empty_pcp_rank_still_gathers_window_kv_and_projects_output(monkeypatch):
    impl = SimpleNamespace(pcp_enabled=True, is_pcp_decode_sharded=True)
    impl._get_sfa_kv_slot_mapping = Mock(return_value=torch.arange(32))
    impl.preprocess_kv_reuse = Mock(return_value=(torch.zeros(4, 2, 8), torch.zeros(4, 2, 4)))
    impl._start_o_proj_weight_gather = Mock()
    impl._v_up_proj = Mock(side_effect=lambda value: value.flatten(1))
    impl._finalize_o_proj = Mock(side_effect=lambda value, output: output.copy_(value))
    source = Mock(impl=impl)
    value = SimpleNamespace(compilation_config=SimpleNamespace(static_forward_context={}))
    cache = LoopKVCache(source, "loop", 128, value)
    cache.kv_cache = (torch.empty(3, 4, 1, 8),)
    metadata = SimpleNamespace(
        num_actual_tokens=0,
        num_input_tokens=4,
        uses_pcp_sharded_layout=True,
        cos=torch.ones(4, 1, 1, 4),
        sin=torch.zeros(4, 1, 1, 4),
    )
    window_metadata = object()
    monkeypatch.setattr(
        loop_module, "get_forward_context", lambda: SimpleNamespace(attn_metadata={"loop": window_metadata})
    )
    output = torch.full((4, 16), float("nan"))
    cache.attend(torch.zeros(4, 16), (), metadata, output)
    impl.preprocess_kv_reuse.assert_called_once()
    assert impl.preprocess_kv_reuse.call_args.kwargs["target_cache"] is cache.kv_cache
    impl._finalize_o_proj.assert_called_once()
    torch.testing.assert_close(output, torch.zeros_like(output))
