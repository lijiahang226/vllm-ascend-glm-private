# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from test_glm54_model import config

from vllm_ascend.attention.sfa_v1 import AscendSFAImpl
from vllm_ascend.models.glm54 import loop as loop_module
from vllm_ascend.models.glm54.config import LoopConfig, validate_glm54_config
from vllm_ascend.models.glm54.loop import LoopKVCache


@pytest.mark.parametrize("dcp_size", [1, 8])
def test_dp8_allows_decode_context_parallelism_with_expert_parallel(dcp_size):
    value = config()
    value.parallel_config.data_parallel_size = 8
    value.parallel_config.tensor_parallel_size = 8
    value.parallel_config.decode_context_parallel_size = dcp_size
    value.parallel_config.enable_expert_parallel = True
    assert validate_glm54_config(value) == LoopConfig(2, 4, 128)


def test_pcp8_dp2_config_keeps_pp_and_dcp_guards():
    value = config()
    value.parallel_config.prefill_context_parallel_size = 8
    value.parallel_config.data_parallel_size = 2
    assert validate_glm54_config(value) == LoopConfig(2, 4, 128)
    for field, message in (("pipeline_parallel_size", "PP=1"), ("decode_context_parallel_size", "DCP=1 with PCP")):
        setattr(value.parallel_config, field, 2)
        with pytest.raises(ValueError, match=message):
            validate_glm54_config(value)
        setattr(value.parallel_config, field, 1)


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
