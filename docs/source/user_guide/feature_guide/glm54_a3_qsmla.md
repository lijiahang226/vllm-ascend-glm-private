# GLM-5.4 Pass2 QSMLA on Ascend A2 and A3

QSMLA combines the sliding-window KV cache from Pass2 and the sparse Top-K KV cache
from Pass1 in one attention operation. The GLM-5.4 adapter uses the existing
656-byte INT8 KV records with BF16 RoPE and FP32 scales.

QSMLA V8 reads the signed INT8 PA_BSND records directly. Each record stores
512 bytes of NoPE, 128 bytes of BF16 RoPE, and four FP32 scales, one per
128 NoPE channels. The query and attention output use BF16 TND with last
dimensions 576 and 512. The optional FP32 log-sum-exp has shape `[1, T, H]`.

Build the operator package with the CANN environment for your Ascend runtime.
Run these commands from the ops-transformer checkout, substituting the path to
your vLLM Ascend checkout.
[GitCode QSMLA source](https://gitcode.com/a632589030/ops-transformer/tree/QSMLA/attention/mixed_quant_sparse_flash_mla)

```bash
source /path/to/cann/set_env.sh
git checkout --detach b481ee4aa541e92176d61892278a0d8849ca4912
git apply /path/to/vllm-ascend/csrc/attention/mixed_quant_sparse_flash_mla_a3/glm54-int8-v8-abi.patch
bash build.sh --pkg --soc=ascend910_93 \
  --ops=mixed_quant_sparse_flash_mla \
  --vendor_name=glm54_qsmla -j16
```

Use `--soc=ascend910b` for A2.

The patch gives the V8 OPP a version marker so the binding can distinguish its
ACLNN entry points from other packages with the same operator name. Install
and activate the vendor package before importing the vLLM Ascend extension.

```bash
bash /path/to/generated-package.run --quiet --install-path=/path/to/custom-opp
vendor=/path/to/custom-opp/vendors/glm54_qsmla_transformer
export ASCEND_CUSTOM_OPP_PATH="$vendor${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
export LD_LIBRARY_PATH="$vendor/op_api/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

Build the vLLM Ascend extension from this checkout for the PyTorch binding.

Serve GLM-5.4 with `--kv-cache-dtype int8`. With the V8 OPP loaded, compatible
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

Run the operator precision test on a single A2 or A3 after activating the vendor
environment and building the PyTorch extension.

```bash
pytest -q tests/e2e/pull_request/one_card/test_glm54_a3_qsmla.py
```

The test compares the output and log-sum-exp against a CPU joint-softmax
reference for signed INT8 records, including sparse rows with no valid keys
and query padding.
