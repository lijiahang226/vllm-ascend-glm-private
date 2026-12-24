# TileLang operator layout

TileLang operator implementations live under `vllm_ascend/ops/tilelang/`, with
their operator documents in `docs/`.

This inventory covers every non-`__init__.py` Python module under this package,
including launch wrappers, utilities, and TileLang kernel definitions.

Warmup uses the shared upstream JIT registry. The generic
`ascend_jit_warmup.py` stays at the package root.

## Adding or moving an operator

Paths below are relative to `vllm_ascend/ops/tilelang/`.

| Operator ownership | Implementation | Operator document |
| --- | --- | --- |
| Model-layer, attention, runner, or utility operator | `<operator>.py` or `<functional-dir>/<operator>.py` | `docs/<operator>.md` |

Use functional subdirectories when grouping related operators. Use the
[operator documentation template](docs/tilelang_description_specification.md)
for the operator document. When adding or moving a module, update this
inventory, production imports, warmup registrations, tests and mock targets,
and documentation examples and links together.

## Shared infrastructure

| Module | Purpose |
| --- | --- |
| [ascend_jit_warmup.py](ascend_jit_warmup.py) | Ascend `VllmTileLangJitKernel` adapter with NPU device ownership and ACL Graph capture checks. |

## Operators

| Module | Production callers | Documentation |
| --- | --- | --- |
| [candidate_block_max.py](candidate_block_max.py) | DeepSeek V4.1 C1 indexer | [Candidate block scores](docs/candidate_block_max.md) |
| [candidate_compact_lengths.py](candidate_compact_lengths.py) | DeepSeek V4.1 C1 indexer | [Visible token counts](docs/candidate_compact_lengths.md) |
| [restore_candidate_indices.py](restore_candidate_indices.py) | DeepSeek V4.1 C1 indexer | [Logical token indices](docs/restore_candidate_indices.md) |
| [gdn_recoverssm/_jit.py](gdn_recoverssm/_jit.py) | `vllm_ascend.ops.tilelang.gdn_recoverssm` (shared `AscendTileLangJitKernel` adapter) | [docs/gdn_recoverssm.md](docs/gdn_recoverssm.md) |
| [gdn_recoverssm/verify.py](gdn_recoverssm/verify.py) | `vllm_ascend.ops.tilelang.gdn_recoverssm_adapter` (A5 GDN RecoverSSM verify) | [docs/gdn_recoverssm.md](docs/gdn_recoverssm.md) |
| [gdn_recoverssm/commit.py](gdn_recoverssm/commit.py) | `vllm_ascend.ops.tilelang.gdn_recoverssm_adapter` (A5 GDN RecoverSSM commit) | [docs/gdn_recoverssm.md](docs/gdn_recoverssm.md) |
| [gdn_recoverssm/compact.py](gdn_recoverssm/compact.py) | `vllm_ascend.ops.tilelang.gdn_recoverssm.commit` (conv history DMA compaction) | [docs/gdn_recoverssm.md](docs/gdn_recoverssm.md) |

## TileLang sparse decode operators

These optional Python entry points target a single Ascend 950DT with the Ascend build of TileLang 0.1.15 and CANN 9.3.
Construct one instance per execution stream on the current NPU. Both operators reuse their output buffers.
Clone the result to retain it across calls. Pass contiguous NPU tensors on the same device.

GLM-5.4 can opt into each operator through `--additional-config`. For example,
`--additional-config '{"ascend_fusion_config":{"fusion_ops_tilelang_qsfa":true}}'`
enables QSFA and `fusion_ops_tilelang_qli` enables QLI. Use `--enforce-eager` to
exercise these paths. The switches have separate decode shape and cache dtype
requirements. See [Additional Configuration](../../../docs/source/user_guide/configuration/additional_config.md).

### Quantized sparse flash attention (QSFA)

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

### Quantized lightning indexer (QLI)

```python
from vllm_ascend.ops.tilelang.qli import Indexer

indexer = Indexer(length=kv_length_upper_bound)
indices = indexer(
    query, paged_keys, query_scales, head_weights, key_scales, block_table,
    query_start_loc=query_offsets, seq_lens=kv_lengths,
)
```

QLI accepts any positive request count that fits the device memory and INT32 metadata,
with independently varying query counts and KV lengths. There is no fixed batch cap.
`length` is a host-known **upper bound** in tokens, not one of two required exact lengths. It must cover
every device KV length in the call. A changing history, partial last page, or mixed-length batch does
not require a new kernel. Geometry (head count, head dimension and page size) is JIT-specialized.
The standard GLM-5.4 geometry scores 512-key tiles, caches query data and pipelines matrix multiplication
with vector reduction. Four consecutive physical pages use a combined DMA; fragmented pages retain paged gathers.
Other supported geometries use the general paged scorer; batch sizes do not select a tuning lookup table.

Supply these contiguous tensors on the same NPU:

| Input | Shape | Dtype |
| --- | --- | --- |
| Query | `[T, H, D]` | FP8 E4M3FN |
| Paged keys | `[pages, P, 1, D]` | FP8 E4M3FN |
| Query scales and head weights | `[T, H]` | FP32 |
| Key scales | `[pages, P, 1]` | FP32 |
| Page table | `[B, table_width]` | INT32 |
| Query offsets | `[B+1]` | INT32 |
| KV lengths | `[B]` | INT32 |

`H` is 1–128, `D` is 64, 128 or 256, and `P` is 64, 128 or 256. GLM-5.4's TP1 indexer uses
`H=32, D=128, P=128`. `T` is the sum of query counts. Offsets must start at zero, be nondecreasing,
and end at `T`. For query `t` in request `r`, the visible prefix is
`max(0, kv_lengths[r] - query_offsets[r+1] + t + 1)`. Live page-table entries must identify allocated
cache pages and the table must cover each request's length. Unused entries are never dereferenced.
The caller supplies valid metadata; the operator does not synchronize device lengths to the CPU to validate them.

The output is `[T, 1, 2048]` INT32, containing causal logical token indices in descending score order.
When fewer than 2048 keys are visible, remaining entries are `-1`. Equal scores may select different
valid indices. Scoring uses FP32 accumulation and selection remains exact. Short histories combine sorting and output
in one launch. Larger workloads sample a threshold and filter candidates; candidate underflow triggers
full exact selection, and overflowing partitions contribute their exact Top-2048. Remaining shapes use
partition Top-2048 and four-way merging. Sampling never silently truncates candidates. Dispatch uses
history capacity and total query work, without a table of individual batch IDs.

Scores, candidates, threshold/filter metadata and merge scratch share one reusable workspace with a
512 MiB target, processing query rows in chunks. This larger target reduces repeated launches for large
batches; small calls allocate only the required storage. For example, B100/L131073/Q6 uses about 423 MiB.
At least one padded score row and its candidates must fit, so extremely large contexts can exceed that target.
The output buffer is separate. A workspace belongs to one execution stream and its returned output aliases
reusable storage; clone it if it must survive the next call.

The model integration uses existing CPU upper bounds to choose the active capacity and device lengths
for masking. It shrinks the scan range after long requests finish while retaining allocated workspace.
It remains opt-in, eager-only, Ascend 950, TP1/PCP1/DCP1, FP8 cache and Top-2048. Unsupported configurations
use the existing backend. This change does not enable TileLang QLI for prefill, graph replay or distributed KV caches.

Device query offsets and KV lengths are required on every call, including equal-length batches.
All histories use the same variable-length implementation; there are no fixed-length kernels or
five-queries-per-request defaults. Update `indexer.length` when the host upper bound changes.

The implementation follows one call chain: `Indexer` in `indexer.py` validates metadata and reuses
workspace; `compile_scores` in `scoring.py` selects general or pipelined paged scoring; `TopK` in
`topk.py` selects direct, partition or pivot selection. The three selection kernels share the device
sorting and merge helpers in `topk_primitives.py`. Selection thresholds and workspace planning live
in `topk.py`, independently of batch IDs.

Scoring and selection compile lazily on first use, with in-process kernel caching. Changing request
counts or device lengths reuses dynamic kernels; first use of a different geometry or selection
variant may compile another kernel. Warm up the intended variants before measuring steady-state latency.

Prepared launchers cache argument descriptors and workspace views, while tensor addresses, device
metadata and the current stream remain live on every call. No device-to-host metadata synchronization
is added. Unsupported TileLang adapter ABIs retain the normal launcher.

Run the accuracy matrix on Ascend 950 with:

```bash
pytest -q tests/e2e/pull_request/one_card/test_tilelang_qli_varlen.py tests/e2e/pull_request/one_card/test_tilelang_qli_selection.py
```

It covers every batch size 1–100 and larger batches of 101/128/256/512, ragged queries, causal and page boundaries, lengths through 1,048,576,
the supported geometry combinations, equal scores, signed weights and workspace reuse. Reference scores
are calculated independently in FP32; tests also reject duplicate/out-of-range indices and invalid padding.
Additional tests exercise in-place device metadata updates, separate streams, chunk-workspace aliasing,
and selection overflow/underflow, negative scores and sentinel padding through 4,194,304 score positions.
