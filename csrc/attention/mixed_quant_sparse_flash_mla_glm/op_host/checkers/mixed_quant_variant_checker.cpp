/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See the License for the specific language governing permissions and limitations under the License.
 */

#include "mixed_quant_variant_checker.h"
#include "log/log.h"

namespace optiling {
namespace qsmla_glm_checker {
namespace {
const char* Op(const CheckContext& context)
{
    return context.opName == nullptr ? "MixedQuantSparseFlashMlaGlm" : context.opName;
}

std::string LayoutToString(Layout layout)
{
    switch (layout) {
        case Layout::BSND:
            return "BSND";
        case Layout::TND:
            return "TND";
        case Layout::PA_BBND:
            return "PA_BBND";
        default:
            return "UNKNOWN";
    }
}

// A PA_BSND physical page is one contiguous 128 x 656 = 83968-byte block.
bool IsPaBsndBlockStride(const std::vector<int64_t>& strides)
{
    if (strides.empty()) {
        return false;
    }
    constexpr int64_t kRecBytes = 656;
    constexpr int64_t kBlockBytes = kRecBytes * 128;
    return strides[0] == kBlockBytes &&
           (strides.size() == 1 || (strides.size() == 4 && strides[1] == kRecBytes && strides[3] == 1));
}

// The shared sparse_flash_mla checkers are presented a 608-wide INT8 shape
// view of the PA_BSND tensor; MixedQuantSparseFlashMlaGlmChecker already
// validated the real 656-byte record before the view was installed.
bool IsPaBsndShape(const TensorParam& kv)
{
    return kv.shape != nullptr && kv.shape->GetDimNum() == 4 && kv.shape->GetDim(1) == 128 &&
           kv.shape->GetDim(2) == 1 && (kv.shape->GetDim(3) == 656 || kv.shape->GetDim(3) == 608);
}
} // namespace

ge::graphStatus MixedQuantVariantChecker::CheckSinglePara(const CheckContext& context) const
{
    // ---- V6.0 A3 model-only locked contract ------------------------------
    OP_CHECK_IF(context.npuArch != NpuArch::DAV_2201,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(Op(context), "npu_arch",
                                                      std::to_string(static_cast<int32_t>(context.npuArch)).c_str(),
                                                      "V6.0 model-only supports only Ascend A2/A3 (arch22)"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(context.quantMode != 2,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(Op(context), "quant_mode",
                                                      std::to_string(context.quantMode).c_str(),
                                                      "V6.0 model-only requires quant_mode=2"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(context.qLayout != Layout::TND,
                OP_LOGE_FOR_INVALID_VALUE(Op(context), "layout_q", LayoutToString(context.qLayout).c_str(), "TND"),
                return ge::GRAPH_FAILED);
    // The parser maps PA_BSND onto the paged-attention descriptor. Any other KV
    // layout is rejected there; re-assert here against descriptor drift.
    OP_CHECK_IF(context.kvLayout != Layout::PA_BBND,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(Op(context), "layout_kv",
                                                      LayoutToString(context.kvLayout),
                                                      "V6.0 model-only requires PA_BSND"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(context.topkValueMode != 1,
                OP_LOGE_FOR_INVALID_VALUE(Op(context), "topk_value_mode",
                                          std::to_string(context.topkValueMode).c_str(), "1"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(context.ropeHeadDim != 64,
                OP_LOGE_FOR_INVALID_VALUE(Op(context), "rope_head_dim", std::to_string(context.ropeHeadDim).c_str(),
                                          "64"),
                return ge::GRAPH_FAILED);
    // V6.3 Card 2: native small N1. TP8 (N1=8) and TP16 (N1=4) no longer have
    // to zero-pad q up to 64; N1=16 is the M=16 Cube tile and N1=64 keeps the
    // V6.1 geometry unchanged.
    const bool nativeN1 = (context.qNumHeads == 4 || context.qNumHeads == 8 || context.qNumHeads == 16 ||
                           context.qNumHeads == 64);
    OP_CHECK_IF(!nativeN1 || context.qHeadDim != 576,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                    Op(context), "head dimensions",
                    "V6.3 model-only CSA requires N1 in {4, 8, 16, 64}, KV_N=1, Q/K=576 (D_nope=512, D_rope=64) and "
                    "out=512"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(context.oriSparseIndices.present || context.cmpResidualKv.present ||
                    context.oriTopkLength.present || context.cmpTopkLength.present,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                    Op(context), "optional inputs",
                    "ori_sparse_indices, cmp_residual_kv and the topk-length inputs are not part of the V6.0 "
                    "model contract"),
                return ge::GRAPH_FAILED);
    // sinks is part of the op ABI but the V6.0 model contract has no sinks.
    OP_CHECK_IF(context.sinks.present,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(Op(context), "sinks",
                                                         "V6.0 model-only does not support sinks"),
                return ge::GRAPH_FAILED);
    // V6.1: the operator is fully self-contained; there is no metadata input,
    // so the metadata shape/size contract is gone with it.
    OP_CHECK_IF(!context.oriKv.present || !context.cmpKv.present || !context.cmpSparseIndices.present,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(Op(context), "CSA inputs",
                                                         "V6.0 model-only requires ori_kv, cmp_kv and "
                                                         "cmp_sparse_indices"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(context.cmpRatio != 1 || context.cmpTopk != 2048 || context.oriMaskMode != 4 ||
                    (context.cmpMaskMode != 0 && context.cmpMaskMode != 3) || context.oriWinLeft != 127 ||
                    context.oriWinRight != 0,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                    Op(context), "CSA attributes",
                    "V6.0 model-only requires cmp_ratio=1, topk=2048, ori_mask_mode=4 (window 127/0) and "
                    "cmp_mask_mode 0 or 3"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(context.oriBlockSize != 128 || context.cmpBlockSize != 128,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(Op(context), "KV block size",
                                                         "V6.0 model-only requires ori/cmp block_size=128"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(!IsPaBsndShape(context.oriKv) || !IsPaBsndShape(context.cmpKv),
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                    Op(context), "ori_kv/cmp_kv",
                    "PA_BSND requires (blocks, 128, 1, 656) KV shapes: 512B signed INT8 NoPE, 128B BF16 RoPE and "
                    "16B 4 x FP32 scale (group=128)"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(!context.oriBlockTable.present || !context.cmpBlockTable.present ||
                    context.oriBlockTable.shape == nullptr || context.cmpBlockTable.shape == nullptr ||
                    context.oriBlockTable.shape->GetDimNum() != 2 || context.cmpBlockTable.shape->GetDimNum() != 2 ||
                    context.oriBlockTable.shape->GetDim(1) <= 0 || context.cmpBlockTable.shape->GetDim(1) <= 0 ||
                    context.oriBlockTable.shape->GetDim(1) > 8192 || context.cmpBlockTable.shape->GetDim(1) > 8192,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                    Op(context), "ori_block_table/cmp_block_table", "V6.0 model-only requires page table widths in "
                                                                    "[1, 8192]"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(!IsPaBsndBlockStride(context.oriKvStrides) || !IsPaBsndBlockStride(context.cmpKvStrides),
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                    Op(context), "KV stride",
                    "V6.0 model-only requires contiguous 83968-byte (128 x 656) PA_BSND physical blocks"),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

} // namespace qsmla_glm_checker
} // namespace optiling
