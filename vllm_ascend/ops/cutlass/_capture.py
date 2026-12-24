"""Tensor lifetimes for queued sparse attention launches on the capture stream."""


def launch_owners(tensors):
    import torch

    if not torch.npu.is_current_stream_capturing():
        return tensors

    # The graph pool owns scratch space and callers retain external buffers.
    # Use zero-copy DLPack aliases only for the queued packet's lifetime.
    # TorchNPU 2.14 recordStream skips externally managed storage, avoiding
    # pending events that block npugraph_ex pool checkpoints. The kernel
    # arguments are still bound to the original tensors.
    return tuple(torch.from_dlpack(t) for t in tensors)
