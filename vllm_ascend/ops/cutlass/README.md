# CATLASS quantized sparse flash attention

This package contains the Ascend CATLASS DSL implementation of the QSFA Pass1 decode operator.
It targets Ascend 950DT (architecture 3510). Install `ascend-catlass-dsl==2.2.1` in the NPU environment to use it.
Source the CANN toolkit environment so Python can import `acl`, then run `python -m catlass.bc_compile` to prepare the DSL bitcode.
The module compiles the kernel on its first invocation. Call it on the current NPU stream.

For GLM-5.4 serving, pass `--enforce-eager --kv-cache-dtype fp8` and
`--additional-config '{"ascend_fusion_config":{"fusion_ops_catlass_qsfa":true}}'`.
The switch applies to Pass1 decode with TP1, PCP1 and DCP1.

```python
from vllm_ascend.ops.cutlass.mixed_quant_sparse_flash_mla_quant_mode2 import run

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
