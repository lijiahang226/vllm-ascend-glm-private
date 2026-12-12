# CATLASS quantized sparse flash attention

This package contains the Ascend CATLASS DSL implementation of the QSFA Pass1 decode operator.
It targets Ascend 950DT (architecture 3510). Install `ascend-catlass-dsl==2.2.1` in the NPU environment to use it.
The module compiles the kernel on its first invocation. Call it on the current NPU stream.

For GLM-5.4 serving, pass `--kv-cache-dtype fp8` and
`--additional-config '{"ascend_fusion_config":{"fusion_ops_catlass_qsfa":true}}'`.
Pass1 decode supports eager execution and `FULL_DECODE_ONLY` with live query offsets,
KV lengths and page tables. Use TP1 with DCP1, or TP8 with PCP1 and DCP1.

For target decode with PCP1 and DCP1, layers that share the same TopK selection
can reuse its physical KV row numbers. Each layer still reads its own KV cache.
The model translates each new selection on every replay using the live request
boundaries, KV lengths and page table. A different page layout or cache capacity
requires a fresh translation. This works for single and batched requests,
including MTP3 and MTP5, with no additional option.

```python
from vllm_ascend.ops.cutlass.qsfa.qsfa import run

output, _ = run(
    query, 2, ori_kv=packed_kv, ori_sparse_indices=indices,
    ori_block_table=page_table, cu_seqlens_q=query_offsets,
    seqused_ori_kv=kv_lengths, rope_head_dim=64, softmax_scale=0.0625,
    ori_mask_mode=3, layout_q="TND", layout_kv="PA_BSND",
)
```

The BF16 query has shape `[T, 64, 576]`. The paged cache has shape `[pages, 128, 1, 656]`.
Each token contains 512 FP8 E4M3FN latent bytes, 64 BF16 rotary values and four FP32 dequantization scales.
Supply contiguous INT32 sparse indices of shape `[T, 1, 2048]` and a logical-to-physical page table for each request.
The INT32 query offsets include the initial zero. KV lengths specify the visible sequence length per request.
The output has shape `[T, 64, 512]` and dtype BF16.

## QSFA in a compiled model

Import `model_attention` from `vllm_ascend.ops.cutlass.qsfa.model_attention`
and call it with `(query, packed_kv, indices, page_table, kv_lengths, scale)`.
This entry uses equal query spans and packed causal TopK indices. It includes
the release's zero-valued sink. GLM-5.4 Pass1 supplies explicit query offsets
and uses a sink-free softmax.

Warm the operator for the target shape before capture. Use one fixed input
shape per graph. With `npugraph_ex` and `clone_input=False`, keep the original
input buffers and update their contents in place before replay.

## QSMLA CSA in a compiled model

Import `attention` from `vllm_ascend.ops.cutlass.qsmla_csa_model_graph`.
Pass the BF16 queries, packed ORI and CMP pools, separate INT32 page tables,
CMP TopK indices, and the two INT32 sequence length tensors, in that order.
Use equal query spans, 128-token pages, and at most 8,192 columns per page
table. The returned BF16 output has shape `[T, 64, 512]`. Pass `lse=True` to also
receive FP32 log-sum-exp values of shape `[1, T, 64]`.

For capture and replay, use the fixed-shape buffer rules above. Each replay
reads both banks' current sequence lengths and page tables from those buffers.

## Standalone gather + QSFA

[Gather + QSFA](qsfa_gather.md) provides the upstream CATLASS fused operator
and independent launch/capture entry points. It has no model or HiSparse
runtime dispatch in this repository.
