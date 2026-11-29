# TileLang sparse decode operators

These optional Python entry points target a single Ascend 950DT with the Ascend build of TileLang 0.1.15 and CANN 9.3.
Construct one instance per execution stream on the current NPU. Both operators reuse their output buffers.
Clone the result to retain it across calls. Pass contiguous NPU tensors on the same device.

GLM-5.4 can opt into each operator through `--additional-config`. For example,
`--additional-config '{"ascend_fusion_config":{"fusion_ops_tilelang_qsfa":true}}'`
enables QSFA and `fusion_ops_tilelang_qli` enables QLI. Use `--enforce-eager` to
exercise these paths. The switches have separate decode shape and cache dtype
requirements. See [Additional Configuration](../../../docs/source/user_guide/configuration/additional_config.md).

## Quantized sparse flash attention (QSFA)

```python
from vllm_ascend.ops.tilelang.qsfa import QSFA

attention = QSFA(query, sparse_indices)
output = attention(query, packed_kv, sparse_indices, block_table, kv_lengths)
```

The TP1 Pass1 schedule handles a fixed batch of 1–50 requests, with six query tokens per request (MTP5).
The BF16 query is shaped `[6B, 64, 576]`. The INT32 sparse indices are shaped `[6B, 1, 2048]` and identify
logical token positions. The INT32 page table is shaped `[B, 1024]`, with 128 tokens per page,
and the INT32 length vector is shaped `[B]`. The tuned workload uses 131,072 KV tokens per request.

The FP8 E4M3FN cache is shaped `[pages, 128, 1, 656]`. Each token stores 512 FP8 latent bytes, 64 BF16 rotary
components, then four FP32 dequantization scales (one per 128 latent components). Attention uses a softmax scale
of 0.0625 and returns `[6B, 64, 512]` in BF16.

## Quantized lightning indexer (QLI)

```python
from vllm_ascend.ops.tilelang.qli import Indexer

indexer = Indexer(batch=capacity, length=kv_tokens)
indices = indexer(query, paged_keys, query_scales, head_weights, key_scales, block_table)
```

Choose capacity 1–64 and a fixed KV length of 16,384 or 921,600. Each call accepts a batch up to that capacity,
with five query tokens per request. Supply FP8 E4M3FN queries `[5B, 32, 128]` and keys `[pages, 128, 1, 128]`,
FP32 query scales and head weights `[5B, 32]`, FP32 key scales `[pages, 128, 1]`, and an INT32 page table
`[B, kv_tokens / 128]`. The result contains 2,048 causal logical token indices per query in descending score order,
shaped `[5B, 1, 2048]` with dtype INT32. Equal scores may produce different valid index orders.
