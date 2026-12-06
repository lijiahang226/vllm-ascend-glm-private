# Standalone CATLASS gather + QSFA

This module imports the gather + quant-mode-2 sparse attention operator from
`maomaodedipan/flashinfer-ascend` commit
`f5a9d4ad227af2dc0408de393d145a24dd7121fe`, directory
`flashinfer/catlass_dsl/attention/mixed_quant_sparse_flash_sfa_gather`.
The Apache-2.0 license is retained in `LICENSE.sfa-gather`.

The scope is the operator and its independent entry points. Model dispatch,
HiSparse Loop1 integration, residency planning, stream dependencies, workspace
profiling and connector integration belong to the caller.

## Interface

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
| `host_rows` | Number of 656-byte records; positive and within the upstream 8,193-page limit. |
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

## Compilation and graph helpers

Use the existing Ascend950/A5 CATLASS environment (architecture 3510; the
existing ops README specifies `ascend-catlass-dsl==2.2.1`). Both compilation sites
reuse `compile_with_cache_lock` from the existing `compiler.py`.
Compilation happens on the first invocation of a new specialization. There is
no model-startup registration, configuration flag or automatic serving call.

The upstream `run` dispatcher and `capture_full_miss_graph` helper are retained.
The latter warms and captures a standalone `torch.npu.NPUGraph`. Keep input
shapes, storage and the registered Host mapping alive through replay and until
all queued work has completed. Caller-owned synchronization and Host
registration are required. Standalone graph helpers do not establish model
ACLGraph integration or acceptance.

The upstream process-level executor, metadata and pointer caches are retained.
Use a fixed device and serialized caller for the standalone entry points;
concurrent multithreaded/multistream use is unvalidated. Compile variants depend
on query/head geometry and pipeline options. Compilation counts, memory and
latency have not been measured in this repository.

## Local changes and validation

The upstream source retains its Host/Hot layout and prefix-miss ABI. Local
changes are source attribution, repository formatting, and reuse of the existing
compile lock at the two Python compilation sites. The upstream DSL functions,
pipeline, bounds checks, grid selection and caches retain their original
implementation. No operator algorithm or correctness fixes are included.

There is no Triton metadata bridge, HiSparse callback, profiling workspace,
model configuration or Loop1 call site in this change. There is no separate
release-note fragment because this imports an operator for subsequent caller
integration without changing serving behavior.

**Hardware testing is pending.** NPU JIT compilation, operator accuracy,
byte-exact refill, standalone graph replay and performance have not been run
locally. Static source checks do not prove these properties. Validation on A5
should compare exact Hot bytes and attention output against a reference for
full/partial/zero misses, 8/64 heads, two-/three-wave execution, pool boundaries,
large query values and fixed-buffer graph replay. No runtime or speedup claim
is made.
