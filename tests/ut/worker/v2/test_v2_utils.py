# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import sys
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import vllm.distributed.device_communicators.cuda_communicator as cuda_comm_mod

from vllm_ascend.worker.v2 import utils as v2_utils


def test_v2_utils_context_managers_switch_and_restore():
    fake_cuda = MagicMock()
    fake_npu = MagicMock()
    fake_npu.graph.return_value = nullcontext()
    original_comm = cuda_comm_mod.CudaCommunicator
    npu_cls = object()

    with (
        patch.object(v2_utils, "torch", SimpleNamespace(cuda=fake_cuda, npu=fake_npu)),
        patch.object(v2_utils, "breakable_cudagraph", MagicMock()),
        patch.object(v2_utils, "weak_ref_workspaces") as weak_ref,
        patch.object(v2_utils, "get_graph_params", return_value="graph"),
        patch.object(v2_utils, "get_draft_graph_params", return_value="draft"),
        patch.object(
            v2_utils,
            "get_ascend_config",
            return_value=SimpleNamespace(ascend_compilation_config=SimpleNamespace(enable_super_kernel=False)),
        ),
        patch.object(v2_utils.logger, "info_once", create=True),
        patch.object(v2_utils.logger, "debug"),
        patch(
            "vllm_ascend.distributed.device_communicators.npu_communicator.NPUCommunicator",
            npu_cls,
        ),
    ):
        with v2_utils.torch_cuda_wrapper():
            assert fake_cuda.Event is fake_npu.Event
            assert fake_cuda.graph is v2_utils.torch_npu_graph_wrapper
            assert fake_cuda.is_current_stream_capturing is fake_npu.is_current_stream_capturing
            assert v2_utils.breakable_cudagraph.weak_ref_tensor is v2_utils.weak_ref_tensor
        # Mapping is process-wide and must survive runner init so GPU V2
        # load_model / PrefetchOffloader can query capture state on NPU.
        assert fake_cuda.is_current_stream_capturing is fake_npu.is_current_stream_capturing

        with v2_utils.communicator_switch():
            assert cuda_comm_mod.CudaCommunicator is npu_cls
        assert cuda_comm_mod.CudaCommunicator is original_comm

        with v2_utils.torch_npu_graph_wrapper("capture"):
            pass
        weak_ref.assert_any_call("graph")
        weak_ref.assert_any_call("draft")
        assert weak_ref.call_count == 2


def test_v41_source_rope_prepares_only_installed_builders(monkeypatch):
    events = []

    class PlainRoPEBuilder:
        def prepare_source_rope(self):
            events.append(("rope", self))

    class PCPBuilder(PlainRoPEBuilder):
        @staticmethod
        def prepare_shared_buffers(builders):
            events.append(("share", builders))

    class PCPIndexer(PCPBuilder):
        pass

    # The GLM builders have no V4.1 hooks. Mark the optional V4.1 modules
    # unavailable even on old vLLM releases where they could otherwise import.
    monkeypatch.setitem(sys.modules, "vllm_ascend.attention.dsa_v41", None)
    monkeypatch.setitem(sys.modules, "vllm_ascend.attention.context_parallel.dsa_v41_cp", None)
    plain, pcp, indexer = PlainRoPEBuilder(), PCPBuilder(), PCPIndexer()
    runner = SimpleNamespace(attn_groups=[[SimpleNamespace(metadata_builders=[object()])]])
    v2_utils.prepare_v41_source_rope(runner)
    assert not events

    runner.attn_groups = [
        [SimpleNamespace(metadata_builders=[plain, pcp])],
        [SimpleNamespace(metadata_builders=[indexer])],
    ]
    v2_utils.prepare_v41_source_rope(runner)
    assert events == [("rope", plain), ("rope", pcp), ("rope", indexer), ("share", [pcp, indexer])]
