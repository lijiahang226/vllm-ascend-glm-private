# SPDX-License-Identifier: Apache-2.0
"""Numerical A3 W8A8 MegaMoe preflight. Run with torchrun on all EP ranks."""

import os

import torch
import torch.distributed as dist
import torch_npu

from vllm_ascend.ops.fused_moe.moe_utils import _get_cann_mega_moe_quant_settings, load_cann_mega_moe_ops
from vllm_ascend.quantization.quant_type import QuantType
from vllm_ascend.utils import bootstrap_custom_op_env


def check_shared_expert():
    rank, world = dist.get_rank(), dist.get_world_size()
    group = dist.new_group(backend="hccl")
    group._get_backend(torch.device("npu")).get_hccl_comm_name(rank)
    allocate, mega = load_cann_mega_moe_ops()
    mode, dtype, wtype = _get_cann_mega_moe_quant_settings(QuantType.W8A8)
    hidden, intermediate, topk = 6144, 2048, 8
    buffer = allocate(
        group, world * topk, 32, topk, hidden, intermediate, dispatch_quant_mode=mode, dispatch_quant_out_dtype=dtype
    )

    # Each token is a constant vector. With all-one weights and reciprocal
    # fan-in scales each projection is a mean, so SiLU(x) * x is the exact
    # routed expert result. Give the shared expert a distinct sign and scale.
    def matrix(k, n, value):
        return torch_npu.npu_format_cast(torch.full((k, n), value, dtype=torch.int8, device="npu"), 29)

    def scale(n, value):
        return torch.full((n,), value, dtype=torch.float32).view(torch.int32).to(torch.int64).npu()

    w1 = matrix(hidden, 2 * intermediate, 1)
    w2 = matrix(intermediate, hidden, 1)
    s1 = scale(2 * intermediate, 1 / hidden)
    s2 = scale(hidden, 1 / intermediate)
    shared = dict(
        shared_l1_weights=[matrix(hidden, 2 * intermediate, 2)],
        shared_l2_weights=[matrix(intermediate, hidden, -1)],
        shared_l1_weights_sf=[scale(2 * intermediate, 0.5 / hidden)],
        shared_l2_weights_sf=[scale(hidden, 0.5 / intermediate)],
        shared_expert_quant_out_dtype=dtype,
        shared_weight1_type=wtype,
        shared_weight2_type=wtype,
    )
    values = torch.tensor([0.5, 1.0, 1.5, 2.0, 0.75, 1.25]).unsqueeze(1)
    x = values.expand(-1, hidden).contiguous().to(device="npu", dtype=torch.bfloat16)
    ids = (torch.arange(topk, dtype=torch.int32) + rank * topk).expand(len(values), -1).contiguous().npu()

    def run(factor, **kwargs):
        probs = torch.zeros(ids.shape, dtype=torch.float32)
        probs[:, 0] = factor
        out, counts = mega(
            x,
            ids,
            probs.npu(),
            [w1] * topk,
            [w2] * topk,
            buffer,
            l1_weights_sf=[s1] * topk,
            l2_weights_sf=[s2] * topk,
            weight1_type=wtype,
            weight2_type=wtype,
            **kwargs,
        )
        return out.float().cpu(), counts.cpu()

    routed, counts = run(1.0)
    isolated, _ = run(0.0, **shared)
    combined, fused_counts = run(2.5, **shared)
    control, _ = run(1.0)
    expected = (torch.nn.functional.silu(values) * values).expand_as(routed)
    failed = torch.zeros(1, device="npu", dtype=torch.int32)
    try:
        torch.testing.assert_close(counts, fused_counts)
        torch.testing.assert_close(routed, control, rtol=0, atol=0)
        for name, actual, factor in [("routed", routed, 1.0), ("shared", isolated, -0.5), ("combined", combined, 2.0)]:
            torch.testing.assert_close(
                actual, expected * factor, rtol=0.03, atol=0.005, msg=lambda msg, case=name: f"{case}: {msg}"
            )
    except AssertionError as error:
        print(f"rank={rank}: {error}", flush=True)
        failed.fill_(1)
    dist.all_reduce(failed)
    if failed.cpu().item():
        raise AssertionError("The installed A3 MegaMoe kernel failed the shared expert check")
    if rank == 0:
        print(f"A3 W8A8 MegaMoe shared expert passed on all {world} ranks.")


if __name__ == "__main__":
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    # Match the worker before casting the INT8 weights to FRACTAL_NZ.
    torch.npu.config.allow_internal_format = True
    dist.init_process_group("hccl")
    try:
        bootstrap_custom_op_env()
        check_shared_expert()
    finally:
        dist.destroy_process_group()
