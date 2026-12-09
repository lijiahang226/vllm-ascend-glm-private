# GLM-5.4 HiSparse

GLM-5.4 can use the existing local HiSparse connector for its first-pass Main
KV cache while retaining the second-pass Window cache on device. Enable both
the attention configuration and the connector:

```bash
vllm serve <model> \
  --dtype bfloat16 \
  --kv-cache-dtype int8 \
  --attention-config '{"indexer_kv_dtype":"int8","hisparse_config":{"eager_host_mirror":true}}' \
  --kv-transfer-config '{"kv_connector":"HiSparseConnector","kv_role":"kv_both","kv_connector_extra_config":{"host_pool_gib":8}}' \
  --additional-config '{"enable_cpu_binding":false}' \
  --enforce-eager
```

Size the host pool, device KV budget, context length and concurrency for the
model and workload. The example host pool size is illustrative. INT8 KV uses
the standard device adaptor and requires a 512-element latent vector and
64-element RoPE vector. Packed FP8 retains the existing backend capability
requirements; accepting the configuration does not establish hardware or
model accuracy support.

For decode graphs, replace `--enforce-eager` with
`--compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}'`.
The existing MTP configuration is also available. Pipeline, prefill-context
and decode-context parallel sizes must remain one. External KV transfer,
prefill/decode disaggregation and connector composition are not supported
by this GLM-5.4 path.

## Cache ownership and attention

Main keeps the existing HiSparse Host, Resident and Hot owners, shared Indexer
groups, transfer events and block lifecycle. Window is an independent HMA
device cache. Its views retain the allocator's offsets and page strides;
binding them does not copy or requantize KV payloads.

During decode, the second pass reuses the first pass's physical TopK selection
and reads that layer's existing physical cache. It does not repeat the swap
or reset the Indexer group. During prefill, it restages each layer using the
existing Host/Resident plan. Second-pass KV writes target Window only.

Main and Window attention return output, softmax maximum and exponential sum.
Their statistics are merged in FP32 to implement one joint softmax, including
empty banks and duplicate selected entries. Quantized attention retains the
existing backend's dequantization and matrix-product precision contract.

## Backend extension

Model orchestration uses cache layouts and the existing operator interfaces,
without selecting a chip model. A new backend must provide the packed C8
layout, physical attention statistics, device attention statistics and the
existing HiSparse transfer contract. Backend precision and graph replay must
be validated before enabling a new dtype or device capability. Window
ownership and the two-bank merge can then be reused.

HiSparse metrics are sampled periodically. Zero reported misses immediately
after a short request do not establish that all KV accesses were resident.
