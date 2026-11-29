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

attention = QSFA(query, sparse_indices, query_lengths=query_lengths)
output = attention(query, packed_kv, sparse_indices, block_table, kv_lengths)
```

The TP1 Pass1 entry accepts 1–10,000 requests. Set `query_lengths` to a uniform count from 1 to 15, or to a CPU list
or tuple of per-request counts. The default is six. Let T be the total number of query tokens. Six-token batches of
up to 50 requests use the original tuned schedules.
The BF16 query is shaped `[T, 64, 576]`. The INT32 sparse indices are shaped `[T, 1, 2048]` and identify
logical token positions. The INT32 page table is shaped `[B, 1024]`, with 128 tokens per page,
and the INT32 length vector is shaped `[B]`. The tuned workload uses 131,072 KV tokens per request.

The FP8 E4M3FN cache is shaped `[pages, 128, 1, 656]`. Each token stores 512 FP8 latent bytes, 64 BF16 rotary
components, then four FP32 dequantization scales (one per 128 latent components). Attention uses a softmax scale
of 0.0625 and returns `[T, 64, 512]` in BF16.

## Quantized lightning indexer (QLI)

```python
from vllm_ascend.ops.tilelang.qli import Indexer

indexer = Indexer(batch=capacity, length=kv_tokens, query_tokens=initial_tokens)
indices = indexer(query, paged_keys, query_scales, head_weights, key_scales, block_table, query_lengths=query_lengths)
```

Choose capacity 1–10,000 and a fixed KV length of 16,384 or 921,600. Each call accepts a batch up to that capacity,
with 1–15 query tokens per request. Uniform calls infer the token count from the query and table shapes. For mixed
lengths, pass a CPU sequence of counts in request order. The constructor uses `query_tokens` to compile the first
scoring kernel, defaulting to five. Supply FP8 E4M3FN queries `[T, 32, 128]` and keys `[pages, 128, 1, 128]`,
FP32 query scales and head weights `[T, 32]`, FP32 key scales `[pages, 128, 1]`, and an INT32 page table
`[B, kv_tokens / 128]`. The result contains 2,048 causal logical token indices per query in descending score order,
shaped `[T, 1, 2048]` with dtype INT32. Equal scores may produce different valid index orders.

For 16,384 KV tokens and uniform 15-token requests, QLI processes up to 1,280 score rows at a time (80 MiB of
FP32 scores). Other QLI workloads process up to 320 score rows per chunk. Small mixed batches at the shorter
KV length can group requests into widths of 1, 4, 8, and 15. Left padding preserves the causal cutoff of each live
query. QSFA processes up to 4,096 query rows per launch. Its general streaming path chooses the number of rows
per block independently for full chunks and the final chunk. The complete inputs, outputs and physical KV pool
must fit on the device. Page tables may share physical pages across requests.
