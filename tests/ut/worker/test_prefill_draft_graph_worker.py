# SPDX-License-Identifier: Apache-2.0

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from vllm.config.compilation import CUDAGraphMode

from vllm_ascend.worker import prefill_draft_graph_worker as draft_worker


@pytest.mark.parametrize("failure", [None, "capture", "missing_break"])
def test_prefill_draft_capture_uses_its_own_mode_and_update_stream(monkeypatch, failure):
    worker = draft_worker.PrefillDraftGraphWorker.__new__(draft_worker.PrefillDraftGraphWorker)
    worker.model_config = SimpleNamespace(enforce_eager=True, seed=123)
    worker.local_rank = 0
    target = SimpleNamespace(cudagraph_mode=CUDAGraphMode.NONE, graphs={})
    compilation = SimpleNamespace(cudagraph_mode=CUDAGraphMode.NONE)
    config = SimpleNamespace(compilation_config=compilation)
    update_stream = object()
    capture = SimpleNamespace(num_graphs=2, num_eager_breaks=int(failure != "missing_break"))
    descriptor = Mock(num_tokens=2048)
    manager = SimpleNamespace(
        captured_token_counts=lambda: [2, 4, 6],
        breakable_cg_runner=SimpleNamespace(entries={descriptor: SimpleNamespace(capture=capture)}),
    )
    speculator = SimpleNamespace(
        vllm_config=config,
        speculative_config=SimpleNamespace(method="mtp", enforce_eager=False),
        num_speculative_steps=1,
        pcp_manager=SimpleNamespace(pcp_world_size=8),
        update_stream=None,
        prefill_cudagraph_manager=manager,
    )
    worker.model_runner = SimpleNamespace(
        speculator=speculator,
        cudagraph_manager=target,
        max_num_reqs=3,
        draft_context=nullcontext,
        scheduler_config=SimpleNamespace(max_num_batched_tokens=16384),
    )

    warmup_result = object()
    warmup = Mock(return_value=warmup_result)
    monkeypatch.setattr(draft_worker.NPUWorker, "compile_or_warm_up_model", warmup)
    monkeypatch.setattr(draft_worker, "torch_cuda_wrapper", nullcontext)
    monkeypatch.setattr(draft_worker, "communicator_switch", nullcontext)
    monkeypatch.setattr(draft_worker, "set_random_seed", Mock())
    monkeypatch.setattr(draft_worker.torch.npu, "Stream", lambda: update_stream)

    def init_graph(mode):
        warmup.assert_called_once_with()
        assert speculator.update_stream is update_stream
        assert mode == CUDAGraphMode.FULL_AND_PIECEWISE
        assert speculator.vllm_config is not config
        draft_compilation = speculator.vllm_config.compilation_config
        assert draft_compilation.decode_cudagraph_capture_request_sizes == [1, 2, 3]
        assert draft_compilation.max_decode_cudagraph_capture_tokens == 6
        assert draft_compilation.use_breakable_cudagraph
        assert draft_compilation.prefill_cudagraph_capture_token_sizes == [2048]
        assert compilation.cudagraph_mode == CUDAGraphMode.NONE
        assert target.graphs == {}

    speculator.init_cudagraph_manager = Mock(side_effect=init_graph)
    speculator.capture = Mock(side_effect=RuntimeError("capture failed") if failure == "capture" else None)
    if failure == "capture":
        with pytest.raises(RuntimeError, match="capture failed"):
            worker.compile_or_warm_up_model()
    elif failure == "missing_break":
        with pytest.raises(RuntimeError, match="attention break"):
            worker.compile_or_warm_up_model()
    else:
        assert worker.compile_or_warm_up_model() is warmup_result

    speculator.init_cudagraph_manager.assert_called_once()
    speculator.capture.assert_called_once()
    assert speculator.vllm_config is config
