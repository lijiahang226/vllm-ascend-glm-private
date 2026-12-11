# GLM-5.4 prefill with MTP draft ACL graphs

Apply these settings to the prefill instance of a disaggregated GLM-5.4 deployment with prefill context parallelism (PCP). Keep the existing PCP and KV transfer settings, including the `kv_producer` role.

```bash
export VLLM_USE_V2_MODEL_RUNNER=1

vllm serve "$MODEL_PATH" \
  --enforce-eager \
  --max-num-batched-tokens 16384 \
  --speculative-config '{"method":"deepseek_mtp","num_speculative_tokens":1,"enforce_eager":false,"quantization":"mxfp8"}' \
  "$@"
```

Supply the usual prefill deployment arguments through the script's positional arguments. The default `NPUWorker` keeps the target eager and captures the single-step MTP draft when `speculative_config.enforce_eager` is explicitly `false`. It uses request buckets up to `--max-num-seqs`. For example, `--max-num-seqs 32` captures draft token sizes 2, 4, 8, 16, 32, and 64. Startup logs report the captured sizes.

The worker also captures a piecewise graph for the full prefill chunk on each PCP rank. With PCP 8 and `--max-num-batched-tokens 16384`, the local graph has 2048 tokens. Attention runs eagerly between graph segments so it can use the chunk's current block tables, lengths, and MRoPE. Other local prefill sizes run eagerly when replay would require padding.
