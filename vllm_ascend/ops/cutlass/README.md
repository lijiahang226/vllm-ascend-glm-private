# FlashInfer Ascend CATLASS operators for GLM-5.4

The vendored sources target Ascend 950 (3510). The upstream runners and
kernel entry points retain their original argument lists. GLM uses local
bindings for graph capture, cache storage and parallel execution.

| Operator | Upstream revision | Serving integration |
| --- | --- | --- |
| MLA Prolog Opt | [master at 008fb594](https://gitcode.com/Ascend/flashinfer-ascend/tree/008fb594161a23ca1064e8bce72bc8dab8645c51/flashinfer/catlass_dsl/attention/mla_prolog_opt) | `mla_prolog.py` binds the NZ projections to `mla_prolog_opt.kernels.mla_prolog_kernel`. |
| Quantized sparse flash attention | [PR 149 at d4c0c0f1](https://gitcode.com/Ascend/flashinfer-ascend/pull/149) | `qsfa/model_attention.py` and `qsfa/qsfa.py` support explicit offsets, shared page translation and DCP LSE. |
| Mixed quantized sparse flash MLA | [PR 149 at d4c0c0f1](https://gitcode.com/Ascend/flashinfer-ascend/pull/149) | `mixed_quant_sparse_flash_mla/glm_attention.py` partitions query rows and launches the CSA resolver and joint softmax. |
| Quantized lightning indexer | [PR 120 at 2e03a5eb](https://gitcode.com/Ascend/flashinfer-ascend/pull/120) | `quant_lightning_indexer` calls `CatlassDslQuantLightningIndexerRunner` with the current page table and sequence lengths. |

The pinned PR heads are `d4c0c0f151068293ff6e1208911695a0d813fe72` and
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

* **MLA Prolog** exposes the upstream `mla_prolog_opt.runner.run` with seven
  outputs. GLM binds per-call workspaces for asynchronous execution, packs
  physical draft slots on device and retains the four query outputs. For
  D192 it rounds normalized queries before MX quantization and keeps the
  rotary tail in FP32 in the MM3 allocation until the final BF16 store.
* **QSFA** accepts BF16 queries of shape `[T,64,576]`, an inline KV cache
  of shape `[P,128,1,656]`, logical Top-2048 indices, a page table and live
  lengths. The upstream runner defaults to a zero-logit sink. GLM uses
  explicit INT32 offsets starting at zero and initializes the online
  softmax denominator to zero inside the kernel. Only valid keys contribute.
  An empty row returns zero output and negative infinite LSE. A shared
  physical translation is valid only for the same TopK write and layout.
* **QSMLA** accepts separate window and sparse banks. The upstream runner
  consumes `[P,128,1,648]` page-planar data with eight E8M0 scales per token
  and equal query spans. GLM shares the inline 656-byte cache with Pass1.
  Its private specialization reads 512 FP8 bytes, 64 BF16 rotary values
  and four FP32 scales per token. Both banks use the same joint softmax.
  The two layouts cannot be interchanged by reshaping a tensor. Ragged
  requests are split at their query boundaries. DCP can supply explicit
  logical positions to a separate resolver.
* **QLI** consumes MXFP8 query and key tensors with 128-token pages. The
  selection is unordered. The GLM adapter chunks long prefill at 4096
  rows and adjusts the visible causal ends for each request.

Warm up the relevant signatures before graph capture. Keep the original
input buffers alive and update the offsets, lengths and page tables in place.
[Gather + QSFA](qsfa_gather.md) remains the fused HiSparse refill path.
