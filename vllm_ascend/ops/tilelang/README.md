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

Group related operators by function or algorithm family. Do not name a
directory after a model just because it is the only caller.

Use the [operator documentation template](docs/tilelang_description_specification.md)
for each operator. When adding or moving a module, update this
inventory, production imports, warmup registrations, tests and mock targets,
and documentation examples and links together.

## GDN RecoverSSM adapter

The adapter exposes the same Verify and Commit entry points for Triton and
TileLang. It registers warmup after KV cache initialization and loads the
TileLang operator package only when the selected backend requires it.
The adapter reuses the Qwen4 GDN target selector for warmup, Verify and
Commit. Without TileLang, MTP1 through MTP3 skip TileLang warmup and use
Triton for both Verify and Commit. Other models and draft counts retain Triton.

With TileLang on supported hardware, MTP1 through MTP3 use Chunked Verify
for eligible BF16 inputs. The adapter checks the actual Q/K and checkpoint
views and selects Triton Recurrent Verify for other supported layouts.
Commit is selected independently. MTP1 and MTP2 use TileLang Commit for
BF16 checkpoints and Triton for FP32. MTP3 uses TileLang Commit for both.

The [attention context](../../attention/recoverssm_gdn.py) owns the layer
caches, plan storage and shared address tables. The adapter registers warmup
and resolves per-device kernels without storing them in the context.

## Shared infrastructure

| Module | Purpose |
| --- | --- |
| [ascend_jit_warmup.py](ascend_jit_warmup.py) | Ascend `VllmTileLangJitKernel` adapter with NPU device ownership and ACL Graph capture checks. |

## Operators

| Module | Production callers | Documentation |
| --- | --- | --- |
| [gdn_recoverssm_adapter.py](gdn_recoverssm_adapter.py) | GDN attention, group commit and Qwen model warmup | [GDN RecoverSSM adapter](#gdn-recoverssm-adapter) |
| [candidate_block_max.py](candidate_block_max.py) | DeepSeek V4.1 C1 indexer | [Candidate block scores](docs/candidate_block_max.md) |
| [candidate_compact_lengths.py](candidate_compact_lengths.py) | DeepSeek V4.1 C1 indexer | [Visible token counts](docs/candidate_compact_lengths.md) |
| [restore_candidate_indices.py](restore_candidate_indices.py) | DeepSeek V4.1 C1 indexer | [Logical token indices](docs/restore_candidate_indices.md) |
| [gdn_recoverssm/_jit.py](gdn_recoverssm/_jit.py) | `vllm_ascend.ops.tilelang.gdn_recoverssm` (shared `AscendTileLangJitKernel` adapter) | [docs/gdn_recoverssm.md](docs/gdn_recoverssm.md) |
| [gdn_recoverssm/verify.py](gdn_recoverssm/verify.py) | `vllm_ascend.ops.tilelang.gdn_recoverssm_adapter` (A5 GDN RecoverSSM verify) | [docs/gdn_recoverssm.md](docs/gdn_recoverssm.md) |
| [gdn_recoverssm/commit.py](gdn_recoverssm/commit.py) | `vllm_ascend.ops.tilelang.gdn_recoverssm_adapter` (A5 GDN RecoverSSM commit) | [docs/gdn_recoverssm.md](docs/gdn_recoverssm.md) |
| [gdn_recoverssm/compact.py](gdn_recoverssm/compact.py) | `vllm_ascend.ops.tilelang.gdn_recoverssm.commit` (conv history DMA compaction) | [docs/gdn_recoverssm.md](docs/gdn_recoverssm.md) |
| [kimi/kda_recoverssm.py](kimi/kda_recoverssm.py) | [Kimi KDA](../kimi_kda.py) speculative decode | [KDA RecoverSSM Verify](docs/kda_recoverssm.md) |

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

indexer = Indexer(batch=capacity, length=kv_tokens)
indices = indexer(query, paged_keys, query_scales, head_weights, key_scales, block_table)
```

Choose capacity 1–64 and a fixed KV length of 16,384 or 921,600. Each call accepts a batch up to that capacity,
with five query tokens per request. Supply FP8 E4M3FN queries `[5B, 32, 128]` and keys `[pages, 128, 1, 128]`,
FP32 query scales and head weights `[5B, 32]`, FP32 key scales `[pages, 128, 1]`, and an INT32 page table
`[B, kv_tokens / 128]`. The result contains 2,048 causal logical token indices per query in descending score order,
shaped `[5B, 1, 2048]` with dtype INT32. Equal scores may produce different valid index orders.
