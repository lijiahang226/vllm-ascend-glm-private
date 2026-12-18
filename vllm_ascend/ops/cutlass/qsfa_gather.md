# CATLASS gather + QSFA

The original gather + quant-mode-2 sparse attention operator comes from
`maomaodedipan/flashinfer-ascend` commit
`d4c369e48b6a509c71031300c41d32f005201a0c`, directory
`flashinfer/catlass_dsl/attention/mixed_quant_sparse_flash_sfa_gather`.
The Apache-2.0 license is retained in `LICENSE.sfa-gather`.

The scope is the operator and its independent entry points. Model dispatch,
HiSparse Loop1 integration, residency planning, stream dependencies, workspace
profiling and connector integration belong to the caller.

## Standalone interface

```python
from vllm_ascend.ops.cutlass.qsfa_gather_kernel import run_full_miss_fused

output = run_full_miss_fused(
    query,
    host_device_address,
    host_rows,
    hot,
    host_physical_rows,
    hot_physical_rows,
    miss_counts=miss_counts,
    softmax_scale=0.0625,
    sparse_mode=0,
    decode_batch=True,
)
```

| Argument | Contract |
| --- | --- |
| `query` | Contiguous NPU BF16 `[T, H, 576]`; the wrapper accepts `1 <= H <= 64` and pads the head tile. |
| `host_device_address` | Device-visible integer address of a live registered Host allocation, not an ordinary CPU tensor pointer. |
| `host_rows` | Number of 656-byte records, within the upstream 16,385-page limit. |
| `hot` | Contiguous NPU uint8 `[pages, 128, 1, 656]`; modified in place at live miss destinations. |
| `host_physical_rows` | Contiguous NPU int32 `[T, 2048]`, containing plain physical Host rows. |
| `hot_physical_rows` | Contiguous NPU int32 `[T, 2048]`, containing plain flattened Hot row IDs. |
| `miss_counts` | Optional contiguous NPU int32 `[T]`; the first count columns are Host misses, remaining columns read existing Hot. Omit for full refill. |
| `sparse_mode` | `0` or `3`, following the upstream visibility metadata convention. |
| `decode_batch` | True models T sequences with one query each; false models one sequence with T queries. |
| Result | NPU BF16 `[T, H, 512]`. |

Each record contains 512 FP8 E4M3FN latent bytes, 64 BF16 RoPE values and four
FP32 scales. The kernel attends over all 2,048 supplied columns. Partial refill
changes the source pool and write traffic; it does not shorten the attention
selection. The caller must provide valid physical sources, valid destinations,
and a plan whose concurrent refill writes do not conflict.

These are the upstream plain-row arguments. They do not contain the removed
local bit29/bit30 ownership/routing flags. Core's compact unique request-union
copy list is not automatically a complete per-query attention selection.
The caller must construct the full plan and preserve the intended attention
references; this module performs no union expansion or resolver adaptation.

## Single-wave HiSparse graph decode

With CATLASS QSFA enabled, HiSparse can send the two contiguous BF16 query
tensors directly to `try_gather_qsfa_decode`. It accepts `[T, 64, 512]` NoPE
and `[T, 64, 64]` RoPE on the same NPU, for two or more rows fitting in one
wave of Cube cores. The resolver supplies the same physical plan, including
a live int32 miss count for each row. The int32 tensor `num_valid_rows` has
shape `[1]` and points to the last query offset on the device. Keep it live
along with the plan across graph replays.

For target verification with MTP depth `m`, a full request contributes
`1 + m` rows. The kernel reads physical slots after TopK selection. Longer
sequences can change these addresses and the number of misses, while the
plan width stays at 2,048. Each block combines one query in L1 and processes
up to sixteen 128-column tiles. When the last source is negative, both
Vector cores scan the resolved IDs and tell the Cube core where to stop.
A hit has source zero. Holes before the last valid tile stay masked. An
empty selection runs one masked tile and returns zero.

The kernel loads each selected KV record from Host or Hot and writes owned
misses once. A negative miss destination suppresses that write. Online softmax
maintains FP32 running maxima and sums and rescales earlier PV results
when the maximum changes. Large scores require no second attention pass.
Rows outside the live boundary write zeros without reading the plan or
writing to Hot.

The graph caller falls back to `run_full_miss_fused` and masks padding for
unsupported layouts, a single row or multiple waves. This keeps cross-row
prefetch for larger batches. Eager decode and compact draft decode with
per-row `valid_counts` retain their existing dispatch.

## Compilation and graph helpers

Use CATLASS DSL 2.3.1 on Ascend950/A5 (architecture 3510).
Compilation uses `compile_with_cache_lock` from `compiler.py`. The HiSparse
decode warmup prepares the single-wave executable with two rows when the
configured capacity allows it. Each graph capture binds its own tensors
and registered Host address.

The upstream `run` dispatcher and `capture_full_miss_graph` helper are retained.
The latter warms and captures a standalone `torch.npu.NPUGraph`. Keep input
shapes, storage and the registered Host mapping alive through replay and until
all queued work has completed. Caller-owned synchronization and Host
registration are required. Standalone graph helpers do not establish model
ACLGraph integration or acceptance.

The upstream process-level executor, metadata and pointer caches are retained.
Use a fixed device and serialized caller for the standalone entry points;
concurrent multithreaded/multistream use is unvalidated. Compile variants depend
on query/head geometry and pipeline options.

## Validation

In `tests/e2e/pull_request/one_card/test_hisparse_attention.py`,
`test_gather_qsfa_decode_graph` exercises the HiSparse graph entry on
Ascend 950 for MTP depths 3 and 5 on both sides of the wave boundary.
It compares per-head results with FP32 attention and checks
all Hot bytes and adjacent pages. The same graph replays different live
boundaries, mixed misses and hits, invalid entries, large scores and NaN
padding. `test_mtp_qsfa_replay_uses_per_row_lengths` covers compact MTP.
