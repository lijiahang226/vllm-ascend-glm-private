# GLM-5.4 PD serving with CATLASS

This checkout ports the December 5 r4 CATLASS PD deployment of GLM-5.4 OPD
MXFP8 to `glm54-day0`. Prefill and Decode workers use the same checkout.
The KV transfer role, parallel configuration and execution mode select the
corresponding attention paths.

The r4 source uses CATLASS QSFA, QLI and QSMLA CSA. QSFA and QSMLA preserve
logical KV order when physical pages arrive in a different order. QLI
runs on the real query rows and pads unused PCP index rows with `-1` for
downstream attention. Device captures from r4 recorded
`online_attention_kernel`, `qli_scores` and `csa_kernel` on D.

The original r4 deployment measured GSM8K 97.88% (1291/1319), AIME 2026 96.67% (29/30), and
GPQA Diamond 89.39% (177/198). The separate GLM Verifier first-token runs
collected 100 valid short and 100 valid long samples against the B300 OPD
MXFP8 reference. Top-1 agreement was 100% for both groups. Top-5 overlap
was 94.00% on 10 scored short prompts and 86.67% on 9 scored long prompts.
The maximum absolute common-token logprob difference was 4.0139 and
the formal GLM Verifier verdict was FAIL.

Decode uses the PA128 QLI score and TopK kernels for uniform
FULL_DECODE_ONLY captures on Ascend 950DT. The decode width is one plus the
configured number of speculative tokens. MTP3 and MTP5 use four and six
queries per request, respectively, and support multiple requests per batch.
Replay reads live KV lengths
and page tables from device tensors. Warm up PA128 on the capture stream
before recording the graph. Eager decode with known host lengths can use
the PA128 host-length dispatcher.

## Runtime setup

- **D (decode)** uses the source in this checkout. Put the unpacked
  `ascend_catlass` 2.3.1 development wheel
  (`2.3.1.dev20261201` in the tested environment) on `PYTHONPATH` ahead
  of the installed CATLASS package. Keep the base CATLASS DSL 2.2.1
  distribution installed for the existing QSFA and QSMLA CSA bindings.
  Use `kv_consumer`, TP1, `FULL_DECODE_ONLY` and five MTP draft tokens.
- **P (prefill)** puts the same unpacked CATLASS DSL development wheel
  on `PYTHONPATH`. Use `kv_producer`, TP1, PCP8, eager mode, a 16,384-token
  prefill chunk and one MTP draft token. The PCP indexer uses FP32 QK and
  head accumulation in this configuration.

Use an MXFP8 model, a 135,000-token context limit, FP8 KV cache, 128-token blocks and
`--attention-config '{"indexer_kv_dtype":"mxfp8"}'` on both roles. Unset
`VLLM_BATCH_INVARIANT` and set `GLM54_PD_PAGEABLE_STAGING=1` to reproduce the
measured configuration.

Enable these fusion options in `--additional-config` on both roles. Each
option gives its CATLASS operator priority. An unsupported batch or
configuration logs a warning and uses the existing backend.

```json
{
  "ascend_fusion_config": {
    "fusion_ops_catlass_qsfa": true,
    "fusion_ops_catlass_qsmla_csa": true,
    "fusion_ops_catlass_qli": true
  }
}
```

## FlashInfer PR 222 attention

Use the [package build script](../../../tools/prepare_glm54_flashinfer.sh)
for both roles and extract it into a fresh directory. Restart workers and
recapture graphs after replacing the dependency. Existing QSFA and QSMLA
switches select the public `flashinfer.glm_v5` entries. Ordinary eager calls
reuse dispatch metadata for matching layouts. Each call binds the current
page tables and lengths and allocates independent outputs.

On Ascend 950, check for one `online_attention_kernel` per public QSFA call
and one `csa_attention_kernel` per public QSMLA call. Separate page resolution
kernels should disappear. HiSparse retains Gather + QSFA when it needs
fused host refill. For already resolved history, the adapter presents a page
per TopK column and one request per query. Invalid pages preserve holes before
later valid entries. The Window bank uses at most two pages per query and a
live right-aligned end. Neither bank requires a copy of the KV payload.

## FlashInfer MLA Prolog graphs

Build the [pinned FlashInfer package](../../../vllm_ascend/ops/cutlass/README.md)
and export `TASK_QUEUE_ENABLE=1` before starting workers. Restart every rank
after replacing the package. MLA follows the existing model execution mode.
QLI, QSFA and QSMLA keep their own switches.

- **Decode** uses the target worker's actual FULL buckets, including speculative
  verification. Preparation compiles each layout once per device with one example
  row and validates the weights and C8 storage of each layer. Ordinary layers
  use packed Q. HiSparse uses split Q and the physical Resident mapping.
  HiSparse Window passes bind their own physical pages and slots. MTP uses
  the draft prefill and decode capture sizes and translates interleaved KV
  slots on device. With MXFP8 weights and FP8 HiSparse caching, FULL capture
  fails if an MLA Prolog would use the native operator. Dynamic weight
  updates and PIECEWISE retain their existing paths. Rebuild graphs after
  changing KV storage or repacking weights. Replay rejects a retired binding.
- **Prefill** runs the target model with `--enforce-eager`. MX quantization
  and FlashInfer MLA Prolog run eagerly, including full 16,384-token PCP8
  chunks. Kernel compilation during warmup does not record a graph. Use
  `"enforce_eager": false` in the MTP speculative config to capture the
  one-token draft separately.

For a single-device check, run the following from this checkout in the worker
environment. Set `FLASHINFER_TEST_NPU_DEVICE` to the chosen local device index.

```bash
TASK_QUEUE_ENABLE=1 python examples/disaggregated_prefill_v1/glm54_catlass/check_mla_graph.py
```

The check supplies synthetic NZ weights and a minimal forward context. It
compares both Q slices, indexer norm and scale, and KV bytes against FlashInfer
Eager across three changes of inputs and slots, including padding. It uses the
base SFA preprocessing entry with a physical target for the HiSparse layout.
For decode validation check each rank's package, capability, layer counts,
layout and capture routes. For GLM-5.4 HiSparse with MTP5, check each full
device step for 106 target and five draft `_mla_prolog_kernel` calls and
zero `MlaPrologV3` calls, excluding warmup and partial steps.
Use a single-device export with at least three consecutive decode steps.
The checker excludes the first and last steps and reports each distinct
combination of target, draft and native counts.

```bash
python examples/disaggregated_prefill_v1/glm54_catlass/check_decode_mla_trace.py /path/to/kernel_details.csv
```

Measure the PCP interval through attention separately from Prolog latency.
