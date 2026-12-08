# GLM-5.4 Pass2 QSMLA on Ascend A2 and A3

QSMLA combines the sliding-window KV cache from Pass2 and the sparse Top-K KV cache
from Pass1 in one attention operation. The GLM-5.4 adapter uses the existing
656-byte INT8 KV records with BF16 RoPE and FP32 scales.

QSMLA V8 reads the signed INT8 PA_BSND records directly. Each record stores
512 bytes of NoPE, 128 bytes of BF16 RoPE, and four FP32 scales, one per
128 NoPE channels. The query and attention output use BF16 TND with last
dimensions 576 and 512. The optional FP32 log-sum-exp has shape `[1, T, H]`.

Build vLLM Ascend with custom kernels enabled in the CANN environment for the
target SoC. The A3 wheel packages the signed INT8 QSMLA kernel from
[ops-transformer commit 42eb0f38](https://gitcode.com/a632589030/ops-transformer/tree/42eb0f387a0bc281ea6b6394115aff01838d837f/attention/mixed_quant_sparse_flash_mla)
in its custom OPP vendor directory.

```bash
SOC_VERSION=ascend910_93 COMPILE_CUSTOM_KERNELS=1 python -m pip install --no-build-isolation .
```

Use the matching `ascend910b` value for `SOC_VERSION` on A2. The binding prefers the packaged
operator and verifies that its ABI marker and both ACLNN entry points resolve
to the same shared library. Existing deployments with a separately activated
V8 vendor carrying the GLM-5.4 ABI marker can continue using that vendor.

Serve GLM-5.4 with `--kv-cache-dtype int8`. With the QSMLA operator available, compatible
Pass2 requests dispatch to QSMLA in both prefill and decode. The kernel runs
4, 8, 16 and 64 query heads natively. The binding pads other head counts to the
next native size and pads sparse indices to Top-2048. The kernel reads live
lengths and query offsets on each ACL Graph replay and writes zero attention
and negative-infinity LSE for padding rows. In sharded DCP, the replicated
window contributes on one rank and the DCP reduction combines the per-rank
outputs and LSE.

The operator expects a 128-token window, 128-token KV pages and page tables
with up to 8,192 columns. HiSparse uses its physical cache path. Batch-invariant
execution uses V8's CANN deterministic level-3 path when the operator is
available. The existing attention backend remains the fallback for unsupported
inputs or deployments without the V8 OPP.

Run the operator precision test on a single A2 or A3 after installing the wheel.

```bash
pytest -q tests/e2e/pull_request/one_card/test_glm54_a3_qsmla.py
```

The test compares the output and log-sum-exp against a CPU joint-softmax
reference for signed INT8 records, including sparse rows with no valid keys
and query padding.
