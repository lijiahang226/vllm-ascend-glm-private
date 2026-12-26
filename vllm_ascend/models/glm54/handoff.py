# SPDX-License-Identifier: Apache-2.0

"""Moving tensors between the stages of a pipeline: hand-offs, and single tensors sent without metadata."""

from collections import ChainMap

import torch
from vllm.v1.worker.gpu_worker import AsyncIntermediateTensors


def receive_tensor(group, buffer, src):
    """Posts the receive of one tensor of a known shape into ``buffer`` and returns the work.

    Nothing goes ahead of it on the link, so posting it does not wait for the sender.
    """
    return torch.distributed.irecv(buffer, src=group.ranks[src], group=group.device_group)


def send_tensor(group, tensor, dst):
    """Posts the send of one tensor, without metadata; the caller keeps ``tensor`` alive until it has gone."""
    return torch.distributed.isend(tensor, dst=group.ranks[dst], group=group.device_group)


class PartialHandOff(AsyncIntermediateTensors):
    """A hand-off whose missing keys read as given default tensors.

    The model runner copies every key a stage declares out of the hand-off it
    is given. A stage whose peers send it less than that, on some of their
    messages, is handed one of these: the last stage sharing the GLM-5.4 loop
    is handed the finished loop, which has no loop input to carry.
    """

    def __init__(self, tensors, defaults, comm_handles=None, comm_postprocess=None):
        super().__init__(tensors, comm_handles=comm_handles, comm_postprocess=comm_postprocess)
        self._defaults = defaults

    def __getattribute__(self, name):
        if name == "tensors":
            if not object.__getattribute__(self, "_comm_waited"):
                object.__getattribute__(self, "wait_for_comm")()
            return ChainMap(object.__getattribute__(self, "tensors"), object.__getattribute__(self, "_defaults"))
        return super().__getattribute__(name)
