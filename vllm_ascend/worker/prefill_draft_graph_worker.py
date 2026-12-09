# SPDX-License-Identifier: Apache-2.0

"""Opt-in worker for capturing a prefill MTP draft with an eager target."""

from copy import copy

import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.logger import init_logger
from vllm.utils.torch_utils import set_random_seed
from vllm.v1.worker.worker_base import CompilationTimes

from vllm_ascend.worker.v2.utils import communicator_switch, torch_cuda_wrapper
from vllm_ascend.worker.worker import NPUWorker

logger = init_logger(__name__)


class PrefillDraftGraphWorker(NPUWorker):
    """Capture the V2 draft separately from the target model."""

    @torch.inference_mode()
    def compile_or_warm_up_model(self) -> CompilationTimes:
        runner = self.model_runner
        target = getattr(runner, "cudagraph_manager", None)
        if not self.model_config.enforce_eager or target is None or target.cudagraph_mode != CUDAGraphMode.NONE:
            raise RuntimeError("PrefillDraftGraphWorker requires an eager V2 target")

        speculator = runner.speculator
        if (
            speculator is None
            or speculator.speculative_config.method not in ("mtp", "deepseek_mtp")
            or speculator.speculative_config.enforce_eager
            or speculator.num_speculative_steps != 1
            or speculator.pcp_manager is None
        ):
            raise RuntimeError("PrefillDraftGraphWorker requires PCP and one graph-enabled MTP step")

        local_tokens, remainder = divmod(
            runner.scheduler_config.max_num_batched_tokens, speculator.pcp_manager.pcp_world_size
        )
        if remainder or local_tokens < 1:
            raise ValueError("P draft graph requires an evenly sharded full prefill chunk")
        times = super().compile_or_warm_up_model()

        # Only the draft graph managers consume this compilation configuration.
        original_config = speculator.vllm_config
        draft_config = copy(original_config)
        compilation = copy(original_config.compilation_config)
        draft_config.compilation_config = compilation
        compilation.cudagraph_mode = CUDAGraphMode.FULL_AND_PIECEWISE
        compilation.use_breakable_cudagraph = True
        max_reqs = runner.max_num_reqs
        compilation.decode_cudagraph_capture_request_sizes = [
            1 << power for power in range((max_reqs - 1).bit_length())
        ] + [max_reqs]
        compilation.prefill_cudagraph_capture_token_sizes = [local_tokens]
        # The draft batch includes the target token and one speculative token per request.
        compilation.max_cudagraph_capture_size = 2 * max_reqs
        compilation.max_decode_cudagraph_capture_tokens = 2 * max_reqs
        compilation.cudagraph_num_of_warmups = 1

        speculator.vllm_config = draft_config
        try:
            with torch_cuda_wrapper(), communicator_switch(), runner.draft_context():
                # Eager target initialization leaves the update stream unset.
                speculator.update_stream = torch.npu.Stream()
                speculator.init_cudagraph_manager(compilation.cudagraph_mode)
                speculator.capture()
        finally:
            speculator.vllm_config = original_config

        manager = speculator.prefill_cudagraph_manager
        graphs = manager.captured_token_counts()
        piecewise_runner = manager.breakable_cg_runner
        if not graphs or target.graphs or piecewise_runner is None:
            raise RuntimeError(f"Unexpected ACL graph capture for prefill: target={len(target.graphs)}, draft={graphs}")
        entry = next((entry for key, entry in piecewise_runner.entries.items() if key.num_tokens == local_tokens), None)
        capture = entry.capture if entry is not None else None
        if capture is None or capture.num_graphs < 2 or capture.num_eager_breaks < 1:
            raise RuntimeError(f"Missing piecewise P draft graph with an attention break for {local_tokens} tokens")
        set_random_seed(self.model_config.seed)
        if self.local_rank == 0:
            logger.info(
                "Prefill MTP ACL capture complete with eager target. Draft full sizes: %s, prefill local tokens: %d",
                graphs,
                local_tokens,
            )
        return times
