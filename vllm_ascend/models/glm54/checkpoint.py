# SPDX-License-Identifier: Apache-2.0

import torch


def check_unquantized_glm54_weight(name: str, tensor: torch.Tensor) -> None:
    if tensor.dtype != torch.float8_e4m3fn and not name.endswith(".weight_scale_inv"):
        return
    # The upstream indexer loader resolves this pair into the fused dense projection.
    if name.endswith((".self_attn.indexer.wk.weight", ".self_attn.indexer.wk.weight_scale_inv")):
        return
    raise ValueError(
        f"GLM-5.4 unquantized checkpoint contains an unconverted FP8 tensor: {name}. "
        "Dequantize FP8 weights with their block scales to BF16 and remove the consumed scale tensors."
    )
