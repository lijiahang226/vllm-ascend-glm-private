# GLM-5.4 signed INT8 QSMLA

The A2 and A3 custom operator builds package the arch22 Ascend C implementation from
[ops-transformer at 42eb0f38](https://gitcode.com/a632589030/ops-transformer/tree/42eb0f387a0bc281ea6b6394115aff01838d837f/attention/mixed_quant_sparse_flash_mla)
under the CANN Open Software License Agreement v2.0 (see LICENSE).
The private operator type is `MixedQuantSparseFlashMlaGlm`. Its ACLNN entry points
and host checkers have distinct names so they can coexist with the CANN operator.
The exported `aclnnMixedQuantSparseFlashMlaGlmInt8V8Abi` identifies the
656-byte signed INT8 PA_BSND layout for the model binding.

Build from the repository root with the matching CANN environment activated,
for example `SOC_VERSION=ascend910_93 COMPILE_CUSTOM_KERNELS=1 pip wheel --no-deps --no-build-isolation .` on A3.
The wheel uses the existing `_cann_ops_custom/vendors/custom_transformer` package.
