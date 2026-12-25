# FlashInfer Ascend CATLASS operators for GLM-5.4

## GLM-5.4 public API deployment

The GLM indexer and its prefill and decode warmups use
`flashinfer.attention.quant_lightning_indexer` with `backend="catlass_dsl"`.
Use [PR 206](https://gitcode.com/Ascend/flashinfer-ascend/pull/206)
at `c1a996d8` with master `c2f80e40` for the GLM QSFA and QSMLA APIs.
[PR 198](https://gitcode.com/Ascend/flashinfer-ascend/pull/198) at
`1c4b5a4d` adds the profiling launcher. Use the matching CPython 3.12 AArch64
wheel from [catlass-dist](https://gitcode.com/init__zhb__/catlass-dist/tree/b2270b60)
(Git blob `dd8b0e9327ab2d7b41bfbe4e6fbeeaebb81abd16`). PR 206 alone lacks
the GLM attention updates.
[PR 214](https://gitcode.com/Ascend/flashinfer-ascend/pull/214) at
`d2218639` selects the D192 schedule for both split and packed queries
across available Cube counts. The public `mla_prolog_opt` API is unchanged.
[PR 220](https://gitcode.com/Ascend/flashinfer-ascend/pull/220) at
`433a0d29` adds asynchronous launch and caller-owned NPUGraph capture.
The packaging script passes the two PR 198 profiling arguments to the fixed
Eager plan. The public API and the common launcher remain unchanged.

Prepare the dependency on each host using a Git
version with the merge-tree --merge-base option.

```bash
bash tools/prepare_glm54_flashinfer.sh /path/to/flashinfer-ascend flashinfer-glm.tar.gz
mkdir -p ./flashinfer-glm
tar -xzf flashinfer-glm.tar.gz -C ./flashinfer-glm
export PYTHONPATH="$PWD/flashinfer-glm${PYTHONPATH:+:$PYTHONPATH}"
export TASK_QUEUE_ENABLE=1
```

Extract into a fresh directory and keep the package metadata with the Python files.
The script checks the final tree `0d7af10d5ed96eeeb8e1f3672186f38d9bf65e5c`.
See the [GLM-5.4 example](../../../examples/disaggregated_prefill_v1/glm54_catlass/README.md)
for decode graph routing and a one-card check. Use separate CATLASS compiler cache directories for concurrent cold
workers. The GLM path keeps the live page table and sequence lengths for graph
replay. The decode warmup preserves batch size and query span for MTP tiling.
The legacy QLI copy below is unused by the public serving path.

The profiling launcher reports tensors marked by the DSL when its launch
arguments are supported. Verify the input and output fields in the exported
trace. Public API tensor layouts and internal kernel arguments can differ.

## Historical vendored sources

The vendored sources target Ascend 950 (3510). The upstream runners and
kernel entry points retain their original argument lists. GLM uses local
bindings for graph capture, cache storage and parallel execution.

| Operator | Upstream revision | Serving integration |
| --- | --- | --- |
| MLA Prolog Opt | [master at 008fb594](https://gitcode.com/Ascend/flashinfer-ascend/tree/008fb594161a23ca1064e8bce72bc8dab8645c51/flashinfer/catlass_dsl/attention/mla_prolog_opt) | `mla_prolog.py` binds the NZ projections to `mla_prolog_opt.kernels.mla_prolog_kernel`. |
| Quantized sparse flash attention | [PR 149 at a860e518](https://gitcode.com/Ascend/flashinfer-ascend/pull/149) | `qsfa/model_attention.py` and `qsfa/qsfa.py` support explicit offsets, shared page translation and DCP LSE. |
| Mixed quantized sparse flash MLA | [PR 149 at a860e518](https://gitcode.com/Ascend/flashinfer-ascend/pull/149) | `mixed_quant_sparse_flash_mla/glm_attention.py` binds both 656-byte KV banks to the CSA resolver and shared online attention kernel. |
| Quantized lightning indexer | [PR 120 at 2e03a5eb](https://gitcode.com/Ascend/flashinfer-ascend/pull/120) | `quant_lightning_indexer` calls `CatlassDslQuantLightningIndexerRunner` with the current page table and sequence lengths. |

The pinned PR heads are `a860e518a9605dbe5b25a9f4d49a14ab57fa792f` and
`2e03a5eb5b3d88ef5902574550b07e3d63a147dc`. The vendored sources use
package-relative imports, the shared compile lock and the TorchNPU task
queue. The FlashInfer registry is unnecessary. See [the license](LICENSE.flashinfer).

## Serving

The tested runtime uses `ascend-catlass 2.3.1.dev20261201`, PyTorch 2.10.0
and torch-npu 2.10.0.post7. Source the CANN environment before starting
workers. The packaged `launcher.cpp` builds in the PyTorch extension cache
on first use and requires the C++ toolchain, Ninja and CANN headers.

Merge the following options into the GLM-5.4 command. Keep existing parallel
and speculative decoding options for the deployment.

```bash
--block-size 128 --quantization mxfp8 --kv-cache-dtype fp8 \
--attention-config '{"indexer_kv_dtype":"mxfp8"}' \
--additional-config '{"ascend_fusion_config":{"fusion_ops_two_bank_mla":false,"fusion_ops_catlass_qli":true,"fusion_ops_catlass_qsfa":true,"fusion_ops_catlass_qsmla_csa":true}}'
```

MLA Prolog is selected automatically for eligible GLM geometry, weights
and cache layout. The other three routes follow the existing fusion flags.
Unsupported batches retain the existing backend. Check the worker log for
`FlashInfer CATLASS` messages and fallback warnings. The one-card test
`tests/e2e/pull_request/one_card/test_cutlass_glm54_dispatch.py` checks
actual kernel launches with synthetic projections and live NPU buffers.

## Interface boundaries

* **MLA Prolog** uses the public `flashinfer.attention.mla_prolog_opt` API
  with seven outputs. GLM packs
  physical draft slots on device and retains the four query outputs. The
  64-head GLM route uses `query_layout=1` during warmup and execution.
  It writes BF16 `[T,64,576]` in NoPE (512) then RoPE (64) order and
  returns an empty separate RoPE output. The SFA adapter exposes two
  views of this buffer. QSFA and QSMLA read the original buffer directly
  when the views are adjacent and densely packed. HiSparse gather and
  other head counts retain split outputs. For D192, normalized queries
  are rounded before MX quantization and the MM3 rotary tail stays in
  FP32 until the final BF16 store.
* **QSFA** accepts BF16 queries of shape `[T,64,576]`, an inline KV cache
  of shape `[P,128,1,656]`, logical Top-2048 indices, a page table and live
  lengths. Omitting `sinks` now counts only valid keys. Provide FP32
  logits explicitly to add per-head sink mass. With no sink, an empty
  row has zero output and negative infinite LSE. Shared translations
  retain all 2048 physical IDs and the eight-word trailer per row. Reuse
  them only for the same TopK write and KV layout.
* **QSMLA** uses the same 656-byte inline FP8/BF16/FP32 layout for both
  banks as QSFA. Each token holds 512 FP8 bytes, 64 BF16 rotary values
  and four FP32 scales. The upstream resolver accepts live INT32
  `cu_seqlens_q` for ragged batches. It prepends the ORI window to the
  CMP history and the common `online_attention_kernel` normalizes both
  banks together. Empty rows have zero output and zero LSE. Only the
  DCP merge adapter maps an empty shard's LSE to negative infinity.
  It expresses pre-masked history and explicit window positions as
  single-row requests to the same resolver.
* Both operators process up to 8192 rows per launch. The vLLM paths
  reuse the scheduler's validated offsets on device to avoid reading them
  back for each layer. The graph ABI still accepts `cache_prefill_kv`.
  The new kernel selects the cache policy internally.
* **QLI** consumes MXFP8 query and key tensors with 128-token pages. The
  selection is unordered. The GLM adapter chunks long prefill at 4096
  rows and adjusts the visible causal ends for each request.

Warm up the relevant signatures before graph capture. Keep the original
input buffers alive and update the offsets, lengths and page tables in place.
[Gather + QSFA](qsfa_gather.md) remains the fused HiSparse refill path.
