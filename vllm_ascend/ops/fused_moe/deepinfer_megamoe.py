# SPDX-License-Identifier: Apache-2.0
"""W8A8 MegaMoE using DeepInfer's fused Ascend kernel.

The A5 build bundles the routed-FP8 and CANN-compatible epilogue extension.
Both expert GEMMs use FP8 activations. Shared experts run inside the kernel.
"""

import torch
import torch_npu
from vllm.logger import logger

from vllm_ascend.distributed.parallel_state import get_mc2_group
from vllm_ascend.third_party.deepgemm import get_megamoe_num_cores, load_deepgemm


def prepare_weights(layer):
    """Replace ND storage with fused-kernel storage, retaining one weight copy."""
    if hasattr(layer, "deepinfer_moe_shape"):
        return  # GLM-5.4 loop passes reuse the same physical MoE layer.
    pairs = []
    for prefix in ("w13", "w2"):
        weight = getattr(layer, prefix + "_weight").data
        scale = getattr(layer, prefix + "_weight_scale").data
        if weight.dtype != torch.float8_e4m3fn or weight.ndim != 3:
            raise ValueError("DeepInfer fused W8A8 requires three-dimensional MXFP8 routed weights")
        pairs.append((weight, scale.contiguous().view(torch.uint8).reshape(*weight.shape[:2], -1).view(torch.int16)))
    shape = (pairs[0][0].shape[0], pairs[0][0].shape[2], pairs[1][0].shape[2])
    if shape[1] % 256 or shape[2] % 256:
        raise ValueError("DeepInfer W8A8 requires hidden and intermediate dimensions divisible by 256")
    if pairs[0][0].shape[1] != 2 * shape[2] or pairs[1][0].shape[:2] != shape[:2]:
        raise ValueError("DeepInfer W8A8 routed GMM1/GMM2 dimensions do not match")
    transformed = load_deepgemm().transform_weights_for_mega_moe(*pairs)
    for prefix, (weight, scale) in zip(("w13", "w2"), transformed):
        parameter = getattr(layer, prefix + "_weight")
        scale_parameter = getattr(layer, prefix + "_weight_scale")
        parameter.data = weight.reshape(parameter.shape)
        scale_parameter.data = scale.view(torch.uint8).reshape(scale_parameter.shape)
        setattr(layer, "deepinfer_" + prefix + "_weight", weight)
        setattr(layer, "deepinfer_" + prefix + "_scale", scale)
        # The fused comm hook consumes the transformed tensors above. These
        # views preserve the quant-method payload ABI without allocating copies.
        setattr(layer, "cann_mega_moe_" + prefix + "_weight_list", list(parameter.data.unbind()))
        setattr(layer, "cann_mega_moe_" + prefix + "_weight_scale_list", list(scale_parameter.data.unbind()))
    layer.deepinfer_moe_shape = shape


def _shared_weights(layer, weights):
    if getattr(weights, "shared_w1", None) is None:
        return None, None
    if not hasattr(layer, "deepinfer_shared_weights"):

        def pair(weight, scale):
            if isinstance(weight, list):
                if len(weight) != 1:
                    raise ValueError("DeepInfer shared experts require one merged weight tensor")
                weight, scale = weight[0], scale[0]
            if weight.dtype != torch.float8_e4m3fn or weight.ndim != 2:
                raise ValueError("DeepInfer shared experts require ND MXFP8 weights")
            return weight, scale.contiguous().view(torch.uint8).reshape(weight.shape[0], -1).view(torch.int16)

        layer.deepinfer_shared_weights = load_deepgemm().transform_weights_for_mega_moe(
            pair(weights.shared_w1, weights.shared_w1_scale),
            pair(weights.shared_w2, weights.shared_w2_scale),
        )
    return layer.deepinfer_shared_weights


def run_megamoe(dispatcher, inp, weights):
    """Quantize input, then fuse dispatch, both GEMMs, SwiGLU and combine."""
    layer = inp.layer
    if getattr(inp, "dynamic_eplb", False):
        raise ValueError("DeepInfer fused W8A8 has not qualified dynamic EPLB")
    activation = getattr(inp.activation, "value", inp.activation)
    if activation != "silu" or inp.routing.apply_router_weight_on_input:
        raise ValueError("DeepInfer W8A8 requires SwiGLU and output router weighting")
    if inp.hidden_states.dtype != torch.bfloat16:
        raise ValueError("DeepInfer W8A8 requires BF16 hidden states")
    if not hasattr(layer, "deepinfer_moe_shape"):
        raise RuntimeError("DeepInfer W8A8 weights must be transformed before inference")
    local_experts, hidden, intermediate = layer.deepinfer_moe_shape
    tokens = inp.hidden_states.shape[0]
    capacity = dispatcher.max_num_tokens_per_rank
    if tokens > capacity:
        raise ValueError(f"DeepInfer received {tokens} tokens; registered capacity is {capacity}")
    if not 0 < inp.topk_ids.shape[1] < 32:
        raise ValueError("DeepInfer CANN-compatible combine requires positive top-k below 32")
    shared_w1, shared_w2 = _shared_weights(layer, weights)
    num_shared = 0 if shared_w1 is None else shared_w1[0].shape[0] * shared_w1[0].shape[1] // (2 * intermediate)
    shape = (
        local_experts * dispatcher.ep_world_size,
        capacity,
        inp.topk_ids.shape[1],
        hidden,
        intermediate,
        num_shared,
    )
    # The dispatcher belongs to the shared comm implementation, not each layer.
    # Capacity is rank-invariant. Reusing storage avoids 75 symmetric allocations.
    deep_gemm = load_deepgemm()
    if not hasattr(dispatcher, "deepinfer_symm_buffer"):
        dispatcher.deepinfer_symm_buffer = deep_gemm.SymmBuffer(
            get_mc2_group().device_group,
            *shape[:5],
            num_shared_experts=num_shared,
            mma_type="fp8xfp8",
            num_ai_cores=get_megamoe_num_cores(),
        )
        logger.info("DeepInfer MegaMoE EP group AI cores=%d", dispatcher.deepinfer_symm_buffer.num_ai_cores)
        dispatcher.deepinfer_buffer_shape = shape
    elif dispatcher.deepinfer_buffer_shape != shape:
        raise ValueError("Sequential DeepInfer layers must use the same registered buffer configuration")
    buffer = dispatcher.deepinfer_symm_buffer
    if tokens:
        quantized, scale = torch_npu.npu_dynamic_mx_quant(
            inp.hidden_states, dst_type=torch.float8_e4m3fn, round_mode="rint", scale_alg=0
        )
        buffer.x[:tokens].copy_(quantized)
        buffer.x_sf[:tokens].copy_(scale.contiguous().view(torch.uint8).reshape(tokens, -1).view(torch.int16))
    buffer.topk_idx[:tokens].copy_(inp.topk_ids)
    probabilities = inp.topk_weights.to(torch.float32)
    if num_shared:
        probabilities = probabilities * getattr(layer, "ascend_megamoe_fold_scale", 1.0)
    buffer.topk_weights[:tokens].copy_(probabilities)
    output = torch.empty_like(inp.hidden_states)
    # Even an empty local rank must participate: peers can dispatch tokens to
    # its experts. A local early return would break the EP collective.
    deep_gemm.fp8_fp4_mega_moe(
        output,
        (layer.deepinfer_w13_weight, layer.deepinfer_w13_scale),
        (layer.deepinfer_w2_weight, layer.deepinfer_w2_scale),
        buffer,
        shared_l1_weights=shared_w1,
        shared_l2_weights=shared_w2,
        activation_clamp=(getattr(layer, "mega_moe_activation_kwargs", None) or {}).get("activation_clamp"),
        cann_compatible=True,
    )
    return output, buffer.expert_recv_count.sum(dim=0, dtype=torch.int64)
