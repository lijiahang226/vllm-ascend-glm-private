# GLM-5.4 PD serving with CATLASS

This checkout records the highest measured long-prompt accuracy for the
December 5 CATLASS PD tests. D uses the source checked in here. P applies
the prefill patch from this directory. The P patch includes the QLI PCP
tail-padding fix. QLI runs on the real query rows, then pads the unused
index rows with `-1` for the downstream attention.

GLM Verifier collected 100 valid first-token samples against the GLM-5.4
B300 OPD MXFP8 reference. Nine of the ten long prompts were scoreable.
Top-1 agreement was 100%, Top-5 overlap was 84.44%, and the maximum
absolute logprob difference was 2.7888. The formal verdict was FAIL.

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
- **P (prefill)** puts the same unpacked CATLASS DSL development wheel
  on `PYTHONPATH`. Apply the following patch from the repository root
  in a separate checkout before starting the P workers.
  Use `kv_producer`, TP1, PCP8, eager mode and a 16,384-token prefill chunk.

```shell
git apply examples/disaggregated_prefill_v1/glm54_catlass/prefill-runtime.patch
```

Use an MXFP8 model, FP8 KV cache, 128-token blocks and
`--attention-config '{"indexer_kv_dtype":"mxfp8"}'` on both roles. Unset
`VLLM_BATCH_INVARIANT` and set `GLM54_PD_PAGEABLE_STAGING=1` to reproduce
the measured configuration.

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
