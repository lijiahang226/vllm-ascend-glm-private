"""Bind fixed QLI descriptors to an eager NPU launch."""

from functools import lru_cache, partial

import torch

_MAX_PREFILL_BLOCKS = 32


@lru_cache
def prefill_block_limit(device: torch.device) -> int:
    """Keep the persistent prefill grid within one wave of Cube cores."""
    try:
        cores = int(torch.npu.get_device_properties(device).cube_core_num)
    except (AttributeError, RuntimeError, TypeError, ValueError):
        return _MAX_PREFILL_BLOCKS
    return min(cores, _MAX_PREFILL_BLOCKS) if cores > 0 else _MAX_PREFILL_BLOCKS


def bind_launch(artifact, views, *, block_num, stream):
    fallback = partial(artifact, *views, block_num=block_num, stream=stream)
    try:
        from catlass.base_dsl.jit_executor import _resolved_dyn_ubuf_bytes
        from catlass.execution import launch_kernel

        module = artifact.jit_module
        print_config = module.print_config
        if (
            print_config.uses_scalar_print
            or print_config.uses_tensor_print
            or print_config.print_argument_layout
            or print_config.simt_print_formats is not None
        ):
            return fallback
        executor = artifact._get_executor()
        if int(executor.device) != torch.npu.current_device():
            raise ValueError("cannot bind a QLI artifact loaded on another NPU")
        payload = module.execution_args.generate_launch_payload(views)
        launch = partial(
            launch_kernel,
            function_handle=executor.function_handle,
            stream=stream,
            block_num=block_num,
            payload=payload,
            dyn_ubuf_bytes=_resolved_dyn_ubuf_bytes(module, 0),
            print_config=print_config,
            device_id=executor.device,
        )
    except (ImportError, AttributeError, TypeError):
        return fallback

    def run():
        # The payload only contains addresses; keep the descriptors and
        # executor alive through the lifetime of the bound callable.
        launch()

    run._keepalive = (fallback, executor)
    return run
