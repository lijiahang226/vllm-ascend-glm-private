# GLM-5.4 PD serving with CATLASS

This checkout captures the vLLM Ascend source for the December 5 r4
CATLASS PD deployment of GLM-5.4 OPD MXFP8, ported to `glm54-day0`. Nodes
22 and 23 use the checked-in Decode source. Apply the Prefill patch for
nodes 12 and 21, then apply `prefill-node21.patch` on node 21 for its
archived profiling guard.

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
  on `PYTHONPATH`. Apply the corresponding patches in a separate checkout
  before starting the P workers. Use `kv_producer`, TP1, PCP8, eager mode,
  a 16,384-token prefill chunk and one MTP draft token.

```shell
git apply --whitespace=nowarn examples/disaggregated_prefill_v1/glm54_catlass/prefill-runtime.patch
# Apply the following on the second P node after the first patch.
git apply --whitespace=nowarn examples/disaggregated_prefill_v1/glm54_catlass/prefill-node21.patch
```

Use an MXFP8 model, a 135,000-token context limit, FP8 KV cache, 128-token blocks and
`--attention-config '{"indexer_kv_dtype":"mxfp8"}'` on both roles. Unset
`VLLM_BATCH_INVARIANT` and set `GLM54_PD_PAGEABLE_STAGING=1` and
`GLM54_REQUIRE_CATLASS_ATTENTION=1` to reproduce the measured configuration.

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
