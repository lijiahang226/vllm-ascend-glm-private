/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QUANT_LIGHTNING_INDEXER_COMMON_H
#define QUANT_LIGHTNING_INDEXER_COMMON_H

namespace QLICommon {

template <typename Q_T, typename K_T, typename OUT_T>
struct QLIType {
    using queryType = Q_T;
    using keyType = K_T;
    using outputType = OUT_T;
};

struct RunInfo {
    uint32_t loop = 0;
    uint32_t bN2Idx = 0;
    uint32_t bIdx = 0;
    uint32_t n2Idx = 0;
    uint32_t gS1Idx = 0;
    uint32_t s2Idx = 0;

    uint32_t actS1Size = 1;
    uint32_t actS2Size = 1;
    uint32_t actMBaseSize = 0;
    uint32_t actualSingleProcessSInnerSize = 0;

    uint64_t tensorQueryOffset = 0;
    uint64_t tensorWeightsOffset = 0;
    uint64_t indiceOutOffset = 0;

    bool isFirstS2InnerLoop = false;
    bool isLastS2InnerLoop = false;
    bool isAllLoopEnd = false;
    bool isValid = false;
};

struct TempLoopInfo {
    uint32_t bN2Idx = 0;
    uint32_t bIdx = 0U;
    uint32_t n2Idx = 0U;
    uint32_t gS1Idx = 0U;
    uint32_t gS1LoopEnd = 0U;
    uint32_t s2LoopEnd = 0U;
    uint32_t actS1Size = 1U;
    uint32_t actS2Size = 0U;
    bool curActSeqLenIsZero = false;
    uint32_t actMBaseSize = 0U;
    uint32_t mBasicSizeTail = 0U;
    uint32_t s2BasicSizeTail = 0U;
};

struct ConstInfo {
    static constexpr uint32_t FIA_SYNC_MODE2 = 2;
    static constexpr uint32_t BUFFER_SIZE_BYTE_32B = 32;
    static constexpr int INVALID_IDX = -1;

    uint32_t syncC1V1 = 0U;
    uint32_t syncC1V0 = 2U;
    uint32_t syncV1C1 = 0U;
    uint32_t syncV0C1 = 1U;

    uint32_t mBaseSize = 1U;
    uint32_t s1BaseSize = 1U;
    uint32_t s2BaseSize = 1U;

    uint64_t batchSize = 0ULL;
    uint64_t tSize = 0ULL;
    uint64_t gSize = 0ULL;
    uint64_t qHeadNum = 0ULL;
    uint64_t kHeadNum = 1ULL;
    uint64_t headDim = 128ULL;
    uint64_t keyStride0 = 0ULL;
    uint64_t keyDequantScaleStride0 = 0ULL;
    uint64_t sparseCount = 2048ULL;
    uint64_t kSeqSize = 0ULL;
    uint64_t qSeqSize = 1ULL;
    uint32_t kCacheBlockSize = 0U;
    uint32_t maxBlockNumPerBatch = 0U;
    bool attenMaskFlag = false;

    uint32_t actualLenQDims = 0U;
    uint32_t actualLenDims = 0U;
};

struct SplitCoreInfo {
    uint32_t s2Start = 0U;
    uint32_t s2End = 0U;
    uint32_t bN2Start = 0U;
    uint32_t bN2End = 0U;
    uint32_t gS1Start = 0U;
    uint32_t gS1End = 0U;
    bool isLD = false;
};

constexpr uint32_t BASE_TOPK = 2048;
constexpr uint32_t BASE_TOPK_VALUE_IDX_SIZE = 4096;
constexpr uint32_t LD_PARAM_NUM = 16;

template <typename T>
__aicore__ inline T Align(T num, T rnd)
{
    return (rnd == 0) ? 0 : (((num) + (rnd) - 1) / (rnd) * (rnd));
}

template <typename T1, typename T2>
__aicore__ inline T1 Min(T1 a, T2 b)
{
    return (a > b) ? static_cast<T1>(b) : a;
}

template <typename T1, typename T2>
__aicore__ inline T1 Max(T1 a, T2 b)
{
    return (a > b) ? a : static_cast<T1>(b);
}

template <typename T>
__aicore__ inline T CeilDiv(T num, T rnd)
{
    return (rnd == 0) ? 0 : (((num) + (rnd) - 1) / (rnd));
}

} // namespace QLICommon

#endif // QUANT_LIGHTNING_INDEXER_COMMON_H
