# TileLang sparse attention and indexing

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
up to 50 requests use the original tuned schedules for sparse widths above 512.
The BF16 query is shaped `[T, 64, 576]`. The INT32 sparse indices are shaped `[T, 1, K]` and identify
logical token positions, with 1 to 2,048 indices per query. The INT32 page table has one row per request
and 1 to 1,024 columns, with 128 tokens per page. The INT32 length vector is shaped `[B]`.
Each row must cover the declared KV length for that request. The tuned workload uses 131,072 KV tokens per request.
For up to 512 indices the operator rounds the width up to a multiple of 128. A 128-slot tile computes
the per-head maximum and completes softmax in one kernel. A 512-slot row streams four tiles and checks for
heads that need stable recomputation. The 256- and 384-slot paths retain the stable-softmax schedule.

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
FP32 query scales and BF16 or FP32 head weights `[T, 32]`, FP32 key scales `[pages, 128, 1]`, and an INT32 page table
`[B, kv_tokens / 128]`. The result contains 2,048 causal logical token indices per query in descending score order,
shaped `[T, 1, 2048]` with dtype INT32. Equal scores may produce different valid index orders.

For 16,384 KV tokens and uniform 15-token requests, QLI processes up to 1,280 score rows at a time (80 MiB of
FP32 scores). Other QLI workloads process up to 320 score rows per chunk. At 16K KV, mixed batches of up to
640 query rows may combine different request lengths into a small number of scoring launches. The schedule
accepts at most 50% extra rows for padding, saves at least three launches relative to grouping by exact length,
and keeps each scoring chunk within the 320-row bound. Left padding preserves the causal cutoff of each live
query. QSFA processes up to 4,096 query rows per launch. Its general streaming path chooses the number of rows
per block independently for full chunks and the final chunk. The complete inputs, outputs and physical KV pool
must fit on the device. Page tables may share physical pages across requests.

The vLLM switches apply to unpadded causal eager decode at TP1, PCP1 and DCP1. QSFA also handles pure prefill
chunks with at least 2,048 cached tokens per request, physical K=2,048, and a uniform chunk of 64, 128, 256, 384,
or 512 new tokens. The scheduler checks the cached prefix on the host. The kernel uses the live device KV lengths
to compute each query's causal boundary. With speculation enabled the route requires exact host lengths.
QSFA uses the existing backend selection for initial prompts, mixed prefill/decode batches, graph execution and other layouts.

The QLI switch also handles pure causal prefill for batches of one, two, or four requests when the host can
establish that each final KV length is below 2,048. Every visible key fits in the output. The kernel reads the
live device lengths and packed request offsets, then writes the ascending logical indices followed by -1.
The indexer still updates its K cache. Longer prompts use the existing selection backend.
The standalone QSFA constructor accepts `prefill=True` for uniform chunks of up to 4,096 new tokens.

## Compare with Ascend C

Run the same arguments and seed on the same idle 950DT for each backend. For example:

```bash
python benchmarks/benchmark_tilelang_sparse_decode.py qli 15 mixed 16384 out_tl --weight-dtype bfloat16
python benchmarks/benchmark_tilelang_sparse_decode.py qli 15 mixed 16384 out_v1 --weight-dtype bfloat16 --backend ascend-c-v1
python benchmarks/benchmark_tilelang_sparse_decode.py qli 15 mixed 16384 out_v2 --weight-dtype bfloat16 --backend ascend-c-v2
python benchmarks/benchmark_tilelang_sparse_decode.py qsfa 1 256 4352 out_chunk --phase prefill
python benchmarks/benchmark_tilelang_sparse_decode.py qsfa 1 256 4352 out_chunk_native --phase prefill --backend ascend-c-v1
python benchmarks/benchmark_tilelang_sparse_decode.py qli 1 1024 1024 out_prompt --phase prefill --weight-dtype bfloat16
```

For QSFA, specify the total KV length including new tokens, up to 131,072, and either `tilelang` or `ascend-c-v1`.
For example, 256 new queries and 4,352 KV tokens describe a prefill chunk with a 4,096-token cached prefix.
The benchmark calls the requested operator directly and counts each causal, selected query/key pair. The JSON includes the P50 sum
of device kernel durations, raw samples, useful MFU, and effective MBU computed from logical bytes. HBM transactions
can differ from logical bytes when requests share pages or cache lines are reused. The two ideal times use
432 TFLOP/s for QSFA or 865 TFLOP/s for QLI and 4 TB/s for bandwidth. The larger ideal time is the roofline
target for that input. Both percentages can reach 100% simultaneously only when the two ideal times coincide.
