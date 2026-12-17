/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "quant_lightning_indexer_tiling.h"

#include <cstring>
#include <limits>

#include "../op_kernel/quant_lightning_indexer_template_tiling_key.h"

namespace optiling {
namespace {

constexpr uint32_t QUERY_INDEX = 0;
constexpr uint32_t KEY_INDEX = 1;
constexpr uint32_t WEIGHTS_INDEX = 2;
constexpr uint32_t QUERY_SCALE_INDEX = 3;
constexpr uint32_t KEY_SCALE_INDEX = 4;
constexpr uint32_t ACTUAL_SEQ_Q_INDEX = 5;
constexpr uint32_t ACTUAL_SEQ_K_INDEX = 6;
constexpr uint32_t BLOCK_TABLE_INDEX = 7;

constexpr uint32_t ATTR_QUERY_QUANT_MODE_INDEX = 0;
constexpr uint32_t ATTR_KEY_QUANT_MODE_INDEX = 1;
constexpr uint32_t ATTR_QUERY_LAYOUT_INDEX = 2;
constexpr uint32_t ATTR_KEY_LAYOUT_INDEX = 3;
constexpr uint32_t ATTR_SPARSE_COUNT_INDEX = 4;
constexpr uint32_t ATTR_SPARSE_MODE_INDEX = 5;
constexpr uint32_t ATTR_PRE_TOKENS_INDEX = 6;
constexpr uint32_t ATTR_NEXT_TOKENS_INDEX = 7;
constexpr uint32_t ATTR_KEY_STRIDE0_INDEX = 8;
constexpr uint32_t ATTR_KEY_SCALE_STRIDE0_INDEX = 9;

constexpr int64_t HEAD_DIM_LIMIT = 128;
constexpr int64_t SPARSE_LIMIT = 2048;
constexpr int64_t G_SIZE_LIMIT = 64;
constexpr int64_t BLOCK_SIZE_LIMIT = 1024;
constexpr int64_t BLOCK_SIZE_FACTOR = 16;
constexpr int64_t FULL_WINDOW_TOKENS = std::numeric_limits<int64_t>::max();

bool FitsUint32(int64_t value)
{
    return value >= 0 && value <= static_cast<int64_t>(std::numeric_limits<uint32_t>::max());
}

uint64_t CalcArch22WorkspaceSize(const platform_ascendc::PlatformAscendC& platform, uint32_t aicNum)
{
    constexpr uint64_t mm1ResBytes = 512ULL * 512ULL * sizeof(float) * 2ULL;
    constexpr uint64_t ldResBytes = 2ULL * 8ULL * 2ULL * 2048ULL * sizeof(float);
    constexpr uint64_t ldParamBytes = 2ULL * 8ULL * 16ULL * sizeof(int64_t);
    return platform.GetLibApiWorkSpaceSize() + (mm1ResBytes + ldResBytes + ldParamBytes) * aicNum;
}

ge::graphStatus TilingPrepareForVllmAscendQuantLightningIndexer(gert::TilingParseContext* /* context */)
{
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingForVllmAscendQuantLightningIndexer(gert::TilingContext* context)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE("VllmAscendQuantLightningIndexer", "TilingContext is null"),
                return ge::GRAPH_FAILED);
    const char* opName = context->GetNodeName() != nullptr ? context->GetNodeName() : "VllmAscendQuantLightningIndexer";

    auto* platformInfo = context->GetPlatformInfo();
    OP_CHECK_IF(platformInfo == nullptr, OP_LOGE(opName, "PlatformInfo is null"), return ge::GRAPH_FAILED);
    auto platform = platform_ascendc::PlatformAscendC(platformInfo);
    const uint32_t aivNum = platform.GetCoreNumAiv();
    const uint32_t aicNum = platform.GetCoreNumAic();
    OP_CHECK_IF(aicNum == 0 || aivNum == 0, OP_LOGE(opName, "Core count is 0"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(platform.GetCurNpuArch() != NpuArch::DAV_2201, OP_LOGE(opName, "Only Ascend 910_93 (DAV_2201) is supported"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(context->GetWorkspaceSizes(1) == nullptr || context->GetRawTilingData() == nullptr,
                OP_LOGE(opName, "WorkspaceSizes or RawTilingData is null"), return ge::GRAPH_FAILED);

    const auto* queryDesc = context->GetInputDesc(QUERY_INDEX);
    const auto* keyDesc = context->GetInputDesc(KEY_INDEX);
    const auto* weightsDesc = context->GetInputDesc(WEIGHTS_INDEX);
    const auto* qScaleDesc = context->GetInputDesc(QUERY_SCALE_INDEX);
    const auto* kScaleDesc = context->GetInputDesc(KEY_SCALE_INDEX);
    const auto* outDesc = context->GetOutputDesc(0);

    const auto* queryShape = context->GetInputShape(QUERY_INDEX);
    const auto* keyShape = context->GetInputShape(KEY_INDEX);
    const auto* weightsShape = context->GetInputShape(WEIGHTS_INDEX);
    const auto* qScaleShape = context->GetInputShape(QUERY_SCALE_INDEX);
    const auto* kScaleShape = context->GetInputShape(KEY_SCALE_INDEX);
    const auto* outShape = context->GetOutputShape(0);

    const auto* seqQDesc = context->GetOptionalInputDesc(ACTUAL_SEQ_Q_INDEX);
    const auto* seqKDesc = context->GetOptionalInputDesc(ACTUAL_SEQ_K_INDEX);
    const auto* blockTableDesc = context->GetOptionalInputDesc(BLOCK_TABLE_INDEX);
    const auto* seqQTensor = context->GetOptionalInputTensor(ACTUAL_SEQ_Q_INDEX);
    const auto* seqKTensor = context->GetOptionalInputTensor(ACTUAL_SEQ_K_INDEX);
    const auto* blockTableTensor = context->GetOptionalInputTensor(BLOCK_TABLE_INDEX);
    const auto* attrs = context->GetAttrs();
    OP_CHECK_IF(queryDesc == nullptr || keyDesc == nullptr || weightsDesc == nullptr || qScaleDesc == nullptr ||
                    kScaleDesc == nullptr || outDesc == nullptr || queryShape == nullptr || keyShape == nullptr ||
                    weightsShape == nullptr || qScaleShape == nullptr || kScaleShape == nullptr ||
                    outShape == nullptr || seqQDesc == nullptr || seqKDesc == nullptr || blockTableDesc == nullptr ||
                    seqQTensor == nullptr || seqKTensor == nullptr || blockTableTensor == nullptr || attrs == nullptr,
                OP_LOGE(opName, "Missing required QLI input, output, or attrs"), return ge::GRAPH_FAILED);

    const int64_t* qQuantMode = attrs->GetInt(ATTR_QUERY_QUANT_MODE_INDEX);
    const int64_t* kQuantMode = attrs->GetInt(ATTR_KEY_QUANT_MODE_INDEX);
    const char* layoutQuery = attrs->GetStr(ATTR_QUERY_LAYOUT_INDEX);
    const char* layoutKey = attrs->GetStr(ATTR_KEY_LAYOUT_INDEX);
    const int64_t* sparseCountPtr = attrs->GetInt(ATTR_SPARSE_COUNT_INDEX);
    const int64_t* sparseModePtr = attrs->GetInt(ATTR_SPARSE_MODE_INDEX);
    const int64_t* preTokensPtr = attrs->GetInt(ATTR_PRE_TOKENS_INDEX);
    const int64_t* nextTokensPtr = attrs->GetInt(ATTR_NEXT_TOKENS_INDEX);
    const int64_t* keyStride0Ptr = attrs->GetInt(ATTR_KEY_STRIDE0_INDEX);
    const int64_t* kScaleStride0Ptr = attrs->GetInt(ATTR_KEY_SCALE_STRIDE0_INDEX);
    OP_CHECK_IF(qQuantMode == nullptr || kQuantMode == nullptr || layoutQuery == nullptr || layoutKey == nullptr ||
                    sparseCountPtr == nullptr || sparseModePtr == nullptr || preTokensPtr == nullptr ||
                    nextTokensPtr == nullptr,
                OP_LOGE(opName, "Missing required QLI attributes"), return ge::GRAPH_FAILED);

    OP_CHECK_IF(*qQuantMode != 0 || *kQuantMode != 0, OP_LOGE(opName, "Only per-token-head quant_mode=0 is supported"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(std::strcmp(layoutQuery, "TND") != 0 || std::strcmp(layoutKey, "PA_BSND") != 0,
                OP_LOGE(opName, "Only layout_query=TND and layout_key=PA_BSND are supported"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(*sparseCountPtr <= 0 || *sparseCountPtr > SPARSE_LIMIT,
                OP_LOGE(opName, "sparse_count must be in (0, 2048]"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(*sparseModePtr != 0 && *sparseModePtr != 3,
                OP_LOGE(opName, "sparse_mode must be 0 or 3"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(*preTokensPtr != FULL_WINDOW_TOKENS || *nextTokensPtr != FULL_WINDOW_TOKENS,
                OP_LOGE(opName, "pre_tokens and next_tokens must be INT64_MAX"), return ge::GRAPH_FAILED);

    OP_CHECK_IF(queryDesc->GetDataType() != ge::DT_INT8 || keyDesc->GetDataType() != ge::DT_INT8 ||
                    weightsDesc->GetDataType() != ge::DT_FLOAT16 || qScaleDesc->GetDataType() != ge::DT_FLOAT16 ||
                    kScaleDesc->GetDataType() != ge::DT_FLOAT16 || outDesc->GetDataType() != ge::DT_INT32 ||
                    seqQDesc->GetDataType() != ge::DT_INT32 || seqKDesc->GetDataType() != ge::DT_INT32 ||
                    blockTableDesc->GetDataType() != ge::DT_INT32,
                OP_LOGE(opName, "QLI requires INT8 Q/K, FP16 weights/scales, and INT32 seq_lens/block_table/output"),
                return ge::GRAPH_FAILED);

    const auto& qDims = queryShape->GetStorageShape();
    const auto& kDims = keyShape->GetShape();
    const auto& wDims = weightsShape->GetStorageShape();
    const auto& qsDims = qScaleShape->GetStorageShape();
    const auto& ksDims = kScaleShape->GetShape();
    const auto& outDims = outShape->GetStorageShape();
    const auto& btDims = blockTableTensor->GetStorageShape();
    const auto& seqQDims = seqQTensor->GetStorageShape();
    OP_CHECK_IF(qDims.GetDimNum() != 3 || kDims.GetDimNum() != 4 || wDims.GetDimNum() != 2 ||
                    qsDims.GetDimNum() != 2 || ksDims.GetDimNum() != 3 || outDims.GetDimNum() != 3 ||
                    btDims.GetDimNum() != 2 || seqQDims.GetDimNum() != 1,
                OP_LOGE(opName, "Invalid tensor rank for TND/PA_BSND QLI"), return ge::GRAPH_FAILED);

    const int64_t tSize = qDims.GetDim(0);
    const int64_t n1Size = qDims.GetDim(1);
    const int64_t headDim = qDims.GetDim(2);
    const int64_t blockCount = kDims.GetDim(0);
    const int64_t blockSize = kDims.GetDim(1);
    const int64_t n2Size = kDims.GetDim(2);
    const int64_t bSize = seqQDims.GetDim(0);
    const int64_t maxBlocks = btDims.GetDim(1);
    OP_CHECK_IF(tSize <= 0 || bSize <= 0 || blockCount <= 0 || maxBlocks <= 0 || headDim != HEAD_DIM_LIMIT ||
                    n2Size != 1 || n1Size <= 0 || n1Size > G_SIZE_LIMIT ||
                    blockSize <= 0 || blockSize > BLOCK_SIZE_LIMIT || (blockSize % BLOCK_SIZE_FACTOR) != 0,
                OP_LOGE(opName, "Invalid QLI shape dimensions"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(kDims.GetDim(3) != headDim || wDims.GetDim(0) != tSize || wDims.GetDim(1) != n1Size ||
                    qsDims.GetDim(0) != tSize || qsDims.GetDim(1) != n1Size ||
                    ksDims.GetDim(0) != blockCount || ksDims.GetDim(1) != blockSize || ksDims.GetDim(2) != n2Size ||
                    btDims.GetDim(0) != bSize || outDims.GetDim(0) != tSize || outDims.GetDim(1) != n2Size ||
                    outDims.GetDim(2) != *sparseCountPtr,
                OP_LOGE(opName, "Mismatched QLI tensor shapes"), return ge::GRAPH_FAILED);
    const auto& seqKDims = seqKTensor->GetStorageShape();
    OP_CHECK_IF(seqKDims.GetDimNum() != 1 || seqKDims.GetDim(0) != bSize,
                OP_LOGE(opName, "actual_seq_lengths_key must match batch size"), return ge::GRAPH_FAILED);

    const int64_t keyStride0Attr = keyStride0Ptr != nullptr ? *keyStride0Ptr : -1;
    const int64_t kScaleStride0Attr = kScaleStride0Ptr != nullptr ? *kScaleStride0Ptr : -1;
    OP_CHECK_IF((keyStride0Attr < 0 && keyStride0Attr != -1) || (kScaleStride0Attr < 0 && kScaleStride0Attr != -1),
                OP_LOGE(opName, "key_stride0 and key_dequant_scale_stride0 must be >= 0 or -1"),
                return ge::GRAPH_FAILED);
    const int64_t keyStride0 = keyStride0Attr != -1 ? keyStride0Attr : blockSize * n2Size * headDim;
    const int64_t kScaleStride0 = kScaleStride0Attr != -1 ? kScaleStride0Attr : blockSize;
    OP_CHECK_IF(maxBlocks > static_cast<int64_t>(std::numeric_limits<uint32_t>::max()) / blockSize,
                OP_LOGE(opName, "maxBlocks * blockSize overflows uint32_t"), return ge::GRAPH_FAILED);
    const int64_t s2Size = maxBlocks * blockSize;
    OP_CHECK_IF(!FitsUint32(bSize) || !FitsUint32(tSize) || !FitsUint32(n2Size) || !FitsUint32(n1Size) ||
                    !FitsUint32(s2Size) || !FitsUint32(*sparseCountPtr) || !FitsUint32(keyStride0) ||
                    !FitsUint32(kScaleStride0) || !FitsUint32(blockSize) || !FitsUint32(maxBlocks) ||
                    !FitsUint32(*sparseModePtr),
                OP_LOGE(opName, "QLI tiling parameter overflows uint32_t"), return ge::GRAPH_FAILED);

    const uint32_t blockDim = platform.CalcTschBlockDim(aivNum, aicNum, aivNum);
    context->SetBlockDim(blockDim);
    context->GetWorkspaceSizes(1)[0] = CalcArch22WorkspaceSize(platform, aicNum);

    QLITilingData tilingData;
    tilingData.set_bSize(static_cast<uint32_t>(bSize));
    tilingData.set_tSize(static_cast<uint32_t>(tSize));
    tilingData.set_n2Size(static_cast<uint32_t>(n2Size));
    tilingData.set_gSize(static_cast<uint32_t>(n1Size));
    tilingData.set_s1Size(0U);
    tilingData.set_s2Size(static_cast<uint32_t>(s2Size));
    tilingData.set_sparseCount(static_cast<uint32_t>(*sparseCountPtr));
    tilingData.set_keyStride0(static_cast<uint32_t>(keyStride0));
    tilingData.set_keyDequantScaleStride0(static_cast<uint32_t>(kScaleStride0));
    tilingData.set_usedCoreNum(blockDim);
    tilingData.set_blockSize(static_cast<uint32_t>(blockSize));
    tilingData.set_maxBlockNumPerBatch(static_cast<uint32_t>(maxBlocks));
    tilingData.set_sparseMode(static_cast<uint32_t>(*sparseModePtr));
    tilingData.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tilingData.GetDataSize());

    uint32_t qSelector = QLI_LAYOUT_TND;
    uint32_t kSelector = QLI_LAYOUT_PA_BSND;
    const bool eligible = aicNum == 24 && aivNum == 48 && blockDim == 24 && bSize <= 32 &&
        n1Size == 32 && blockSize == 128 && *sparseModePtr == 3 && *sparseCountPtr == 2048;
    if (eligible) {
        const bool q6 = (tSize == 6 * bSize);
        if (q6 && bSize == 1) {
            kSelector = QLI_ARCH22_PA_B1_LONG_SELECTOR;
        } else if (q6 && bSize >= 2) {
            qSelector = QLI_ARCH22_Q_B8_MID_SEED_SELECTOR;
        } else if (bSize == 1 && maxBlocks >= 64 && (tSize == 4096 || tSize == 8192)) {
            kSelector = QLI_ARCH22_PA_KV8K_PREFILL_SELECTOR;
        } else if (tSize >= 608 * bSize) {
            qSelector = QLI_ARCH22_Q_B8_PREFILL_SELECTOR;
        }
        // Single-token decode (tSize == bSize) and all other shapes route cleanly
        // to the lean Baseline/Short kernel (QLI_LAYOUT_TND + QLI_LAYOUT_PA_BSND).
    }

    const uint32_t tilingKey = GET_TPL_TILING_KEY(
        static_cast<uint32_t>(ge::DT_INT8), static_cast<uint32_t>(ge::DT_INT8), static_cast<uint32_t>(ge::DT_INT32),
        1U, qSelector, kSelector);
    context->SetTilingKey(tilingKey);
    context->SetScheduleMode(1);
    return ge::GRAPH_SUCCESS;
}

} // namespace

IMPL_OP_OPTILING(VllmAscendQuantLightningIndexer)
    .Tiling(TilingForVllmAscendQuantLightningIndexer)
    .TilingParse<QLICompileInfo>(TilingPrepareForVllmAscendQuantLightningIndexer);

} // namespace optiling
