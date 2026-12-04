# GLM-5.4 PD serving with CATLASS

The decode checkout uses the external QLI for uniform six-token
`FULL_DECODE_ONLY` captures on Ascend 950DT. For a batch of one, the
`qli_scores` kernel computes scores and selects Top-2048 in the same launch.
Larger captured batches launch the score and selection kernels separately.
Warm up the external QLI on the capture stream before recording the graph.

## Runtime setup

- **D (decode)** uses the source in this checkout. Put the unpacked
  `ascend_catlass` 2.3.1 development wheel
  (`2.3.1.dev20261201` in the tested environment) on `PYTHONPATH` ahead
  of the installed CATLASS package. Keep the base CATLASS DSL 2.2.1
  distribution installed for the existing QSFA and QSMLA CSA bindings.
  Use `kv_consumer`, TP1, `FULL_DECODE_ONLY` and five MTP draft tokens.
- **P (prefill)** uses CATLASS DSL 2.2.1. Apply the following patch from
  the repository root in a separate checkout before starting the P workers.
  Use `kv_producer`, TP1, PCP8, eager mode and a 16,384-token prefill chunk.

```shell
git apply examples/disaggregated_prefill_v1/glm54_catlass/prefill-runtime.patch
```

Use an MXFP8 model, FP8 KV cache, 128-token blocks and
`--attention-config '{"indexer_kv_dtype":"mxfp8"}'` on both roles. Set
`VLLM_BATCH_INVARIANT=1` and `GLM54_PD_PAGEABLE_STAGING=1`. When deploying
a separately built FP32 AscendC vendor package, put it before the bundled
runtime vendor's exact path in `ASCEND_CUSTOM_OPP_PATH`.

Enable these three fusion options in `--additional-config` on both roles.

```json
{
  "ascend_fusion_config": {
    "fusion_ops_catlass_qsfa": true,
    "fusion_ops_catlass_qsmla_csa": true,
    "fusion_ops_catlass_qli": true
  }
}
```
