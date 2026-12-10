/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file quant_lightning_indexer_kernel_arch22.h
 * \brief
 */

#ifndef B8PREFILL_quant_lightning_indexer_KERNEL_H
#define B8PREFILL_quant_lightning_indexer_KERNEL_H

#include <type_traits>

#include "kernel_operator.h"
#include "kernel_operator_list_tensor_intf.h"
#include "kernel_tiling/kernel_tiling.h"
#include "lib/matmul_intf.h"
#include "lib/matrix/matmul/tiling.h"
#include "../quant_lightning_indexer_common.h"
namespace QLIB8PrefillKernel {
template <typename QLIT>
constexpr bool FOUR_SCORE_SLOT_LAYOUT =
#if !defined(__TILING_KEY__) || (__TILING_KEY__ == 1157825026ULL)
    QLIT::pageAttention && QLIT::layout == QLICommon::LI_LAYOUT::TND &&
    QLIT::keyLayout == QLICommon::LI_LAYOUT::PA_BSND &&
    std::is_same_v<typename QLIT::queryType, int8_t> && std::is_same_v<typename QLIT::keyType, int8_t> &&
    std::is_same_v<typename QLIT::outputType, int32_t> && std::is_same_v<typename QLIT::scaleType, half> &&
    std::is_same_v<typename QLIT::weightType, half>;
#else
    false;
#endif

template <typename QLIT>
__aicore__ inline uint32_t ScoreSlotCount(const QLICommon::ConstInfo& info)
{
    if constexpr (FOUR_SCORE_SLOT_LAYOUT<QLIT>) {
        return info.tSize == 32768 ? 4U : 2U;
    }
    return 2U;
}
} // namespace QLIB8PrefillKernel

namespace QLIB8PrefillKernel {
template <typename QLIT>
constexpr bool PAIRED_WS_LAYOUT = FOUR_SCORE_SLOT_LAYOUT<QLIT>;

template <typename QLIT>
__aicore__ inline bool PairedWsEnabled(const QLICommon::ConstInfo& info)
{
    return ScoreSlotCount<QLIT>(info) == 4;
}
template <typename QLIT>
__aicore__ inline bool UseFourRowN128(const QLICommon::ConstInfo& c, const QLICommon::RunInfo& r)
{
    if constexpr (PAIRED_WS_LAYOUT<QLIT>) {
        return PairedWsEnabled<QLIT>(c) && c.maxBlockNumPerBatch == 128 &&
            c.actualLenQDims && c.actualLenDims && c.s1BaseSize == 4 &&
            r.actS1Size == 4096 && r.actS2Size == 16384 && r.actMBaseSize == 128 &&
            r.actualSingleProcessSInnerSize == 2048;
    }
    return false;
}

constexpr uint32_t B8_FIRST_HALF_READY = 3;

template <typename QLIT>
__aicore__ inline bool SplitB8ScoreWindow(const QLICommon::ConstInfo& c, const QLICommon::RunInfo& r)
{
    if (!UseFourRowN128<QLIT>(c, r)) {
        return false;
    }
    const uint64_t firstRow = static_cast<uint64_t>(r.gS1Idx) * 4 + 1;
    const uint64_t firstRowVisible = r.actS2Size - r.actS1Size + firstRow;
    return (static_cast<uint64_t>(r.s2Idx) + 1) * c.s2BaseSize <= firstRowVisible;
}

} // namespace QLIB8PrefillKernel

#include "quant_lightning_indexer_service_cube_arch22.h"
#include "quant_lightning_indexer_service_vector_arch22.h"

namespace QLIB8PrefillKernel {
using namespace QLICommon;
using namespace QLIB8PrefillServiceVec;
using namespace matmul;
using AscendC::CacheMode;
using AscendC::CrossCoreSetFlag;
using AscendC::CrossCoreWaitFlag;

// 由于S2循环前，RunInfo还没有赋值，使用TempLoopInfo临时存放B、N、S1轴相关的信息；同时减少重复计算
struct TempLoopInfo {
    uint32_t bN2Idx = 0;
    uint32_t bIdx = 0U;
    uint32_t n2Idx = 0U;
    uint32_t gS1Idx = 0U;
    uint32_t gS1LoopEnd = 0U;  // gS1方向循环的结束Idx
    uint32_t s2LoopEnd = 0U;   // S2方向循环的结束Idx
    uint32_t actS1Size = 1ULL; // 当前Batch循环处理的S1轴的实际大小
    uint32_t actS2Size = 0ULL;
    bool curActSeqLenIsZero = false;
    bool needDealActS1LessThanS1 = false; // S1的实际长度小于shape的S1长度时，是否需要清理输出
    uint32_t actMBaseSize = 0U;           // m轴(gS1)方向实际大小
    uint32_t mBasicSizeTail = 0U;         // gS1方向循环的尾基本块大小
    uint32_t s2BasicSizeTail = 0U;        // S2方向循环的尾基本块大小
};

template <typename QLIT>
class QLIPreload {
public:
    __aicore__ inline QLIPreload(){};
    __aicore__ inline void Init(__gm__ uint8_t* query, __gm__ uint8_t* key, __gm__ uint8_t* weights,
                                __gm__ uint8_t* queryScale, __gm__ uint8_t* keyScale, __gm__ uint8_t* actualSeqLengthsQ,
                                __gm__ uint8_t* actualSeqLengthsK, __gm__ uint8_t* blockTable,
                                __gm__ uint8_t* sparseIndices, __gm__ uint8_t* workspace,
                                const QLITilingData* __restrict tiling, TPipe* tPipe);
    __aicore__ inline void Process();

    // =================================类型定义区=================================
    using Q_T = typename QLIT::queryType;
    using K_T = typename QLIT::keyType;
    using OUT_T = typename QLIT::outputType;
    static constexpr bool PAGE_ATTENTION = QLIT::pageAttention;
    static constexpr LI_LAYOUT Q_LAYOUT_T = QLIT::layout;
    static constexpr LI_LAYOUT K_LAYOUT_T = QLIT::keyLayout;

    using MM1_OUT_T = float;

    QLIMatmul<QLIT> matmulService;
    QLIVector<QLIT> vectorService;

    // =================================常量区=================================
    static constexpr uint32_t SYNC_C1_V1_FLAG = 4;
    static constexpr uint32_t SYNC_V1_C1_FLAG = 5;

    static constexpr uint32_t S1_BASE_SIZE = 4;
    static constexpr uint32_t DECODE_S1_BASE_SIZE = 6; // Set to 4 for the two-row-loop control.
    static constexpr uint32_t DECODE_QUERY_LEN = 6;
    static constexpr uint32_t DECODE_MIN_BATCH = 16;
    static constexpr uint32_t DECODE_MIN_KV_LEN = 256 * 1024;
    static constexpr uint32_t DECODE_SINGLE_BATCH_KV_LEN = 1024 * 1024;
    static constexpr uint32_t DECODE_MID_BATCH = 32;
    static constexpr uint32_t DECODE_MID_KV_LEN = 32 * 1024;
    static constexpr uint32_t S2_BASE_SIZE = 2048;
    static constexpr uint32_t HEAD_DIM = 128;
    static constexpr uint32_t K_HEAD_NUM = 1;
    static constexpr uint32_t GM_ALIGN_BYTES = 512;
    static constexpr uint32_t LI_QUANT_PRELOAD_TASK_CACHE_SIZE = 2;

    static constexpr int64_t LD_PREFETCH_LEN = 2;
    // for workspace double
    static constexpr uint32_t WS_DOUBLE = 2;

protected:
    TPipe* pipe = nullptr;

    // offset
    uint64_t queryCoreOffset = 0ULL;
    uint64_t keyScaleCoreOffset = 0ULL;
    uint64_t keyCoreOffset = 0ULL;
    uint64_t weightsCoreOffset = 0ULL;
    uint64_t indiceOutCoreOffset = 0ULL;

    // ================================Global Buffer区=================================
    GlobalTensor<Q_T> queryGm;
    GlobalTensor<K_T> keyGm;
    GlobalTensor<half> weightsGm;

    GlobalTensor<int32_t> indiceOutGm;
    GlobalTensor<int32_t> blockTableGm;

    GlobalTensor<uint32_t> actualSeqLengthsGmQ;
    GlobalTensor<uint32_t> actualSeqLengthsGm;

    // ================================类成员变量====================================
    // aic、aiv核信息
    uint32_t tmpBlockIdx = 0U;
    uint32_t aiCoreIdx = 0U;
    uint32_t knownLdWindows_ = 0;
    bool uniformB8RunInfo_ = false;
    bool prepackedWeights_ = false;
    bool singleWindowDirect_ = false;
    uint32_t usedCoreNum = 0U;

    TempLoopInfo tempLoopInfo{};
    QLICommon::ConstInfo constInfo{};
    QLICommon::SplitCoreInfo splitCoreInfo{};

    // ================================Init functions==================================
    __aicore__ inline void InitTilingData(const QLITilingData* __restrict tilingData);
    __aicore__ inline void InitBuffers();
    __aicore__ inline bool UseDecodeTwoRowTiles(const QLITilingData* __restrict tiling, bool& highBatchLongKv,
                                               bool& useUniformThreeRowQk);
    __aicore__ inline void InitActualSeqLen(__gm__ uint8_t* actualSeqLengthsQ, __gm__ uint8_t* actualSeqLengthsK);
    // ================================Split Core================================
    __aicore__ inline void SplitCore(uint32_t curCoreIdx, uint32_t& coreNum, QLICommon::SplitCoreInfo& info);
    __aicore__ inline bool UseB8TailRedistribution(uint32_t packedQ);
    __aicore__ inline uint32_t GetS2BaseBlockNumOnMask(uint32_t s1gIdx, uint32_t actS1Size, uint32_t actS2Size);
    __aicore__ inline uint32_t EqualWidthRunEnd(uint32_t groups, uint32_t width, uint32_t q, uint32_t kv);
    __aicore__ inline uint32_t GetTotalBaseBlockNum();
    // ================================Process functions================================
    __aicore__ inline void ProcessMain();
    __aicore__ inline void ProcessBaseBlock(uint32_t loop, uint64_t s2LoopIdx,
                                            QLICommon::RunInfo runInfo[LI_QUANT_PRELOAD_TASK_CACHE_SIZE], bool prepackNextWeights = false);
    __aicore__ inline void ProcessDecode();
    __aicore__ inline void ProcessInvalid();
    // ================================Params Calc=====================================
    __aicore__ inline void CalcGS1LoopParams(uint32_t bN2Idx);
    __aicore__ inline void GetBN2Idx(uint32_t bN2Idx);
    __aicore__ inline uint32_t GetActualSeqLen(uint32_t bIdx, uint32_t actualLenDims, bool isAccumSeq,
                                               GlobalTensor<uint32_t>& actualSeqLengthsGm, uint32_t defaultSeqLen);
    __aicore__ inline void GetS1S2ActualSeqLen(uint32_t bIdx, uint32_t& actS1Size, uint32_t& actS2Size);
    __aicore__ inline void CalcS2LoopParams(uint32_t bN2LoopIdx, uint32_t gS1LoopIdx);
    __aicore__ inline void CalcRunInfo(uint32_t loop, uint32_t s2LoopIdx, QLICommon::RunInfo& runInfo);
    __aicore__ inline void DealActSeqLenIsZero(uint32_t bIdx, uint32_t n2Idx, uint32_t s1Start);
};

template <typename QLIT>
__aicore__ inline void QLIPreload<QLIT>::InitTilingData(const QLITilingData* __restrict tilingData)
{
    usedCoreNum = tilingData->usedCoreNum;
    constInfo.batchSize = tilingData->bSize;
    constInfo.qHeadNum = constInfo.gSize = tilingData->gSize;
    constInfo.kSeqSize = tilingData->s2Size;
    constInfo.qSeqSize = tilingData->s1Size;
    constInfo.attenMaskFlag = (tilingData->sparseMode == 3);
    constInfo.kCacheBlockSize = tilingData->blockSize;
    constInfo.keyStride0 = tilingData->keyStride0;
    constInfo.keyDequantScaleStride0 = tilingData->keyDequantScaleStride0;
    constInfo.maxBlockNumPerBatch = tilingData->maxBlockNumPerBatch;
    constInfo.sparseCount = tilingData->sparseCount;
    constInfo.outputLayout = Q_LAYOUT_T; // 输出和输入形状一致
    if (Q_LAYOUT_T == LI_LAYOUT::TND) {
        constInfo.isAccumSeqS1 = true;
    }
    if (K_LAYOUT_T == LI_LAYOUT::TND) {
        constInfo.isAccumSeqS2 = true;
    }

    constInfo.kHeadNum = K_HEAD_NUM;
    constInfo.headDim = HEAD_DIM;

    constInfo.s1BaseSize = S1_BASE_SIZE;
    constInfo.s2BaseSize = S2_BASE_SIZE;
    constInfo.mBaseSize = constInfo.s1BaseSize * constInfo.gSize;
}

template <typename QLIT>
__aicore__ inline void QLIPreload<QLIT>::InitBuffers()
{
    if ASCEND_IS_AIV {
        vectorService.SetKnownLd(knownLdWindows_ != 0);
        vectorService.InitBuffers(pipe, singleWindowDirect_ || knownLdWindows_ != 0);
    } else {
        matmulService.InitBuffers(pipe);
    }
}

template <typename QLIT>
__aicore__ inline void QLIPreload<QLIT>::InitActualSeqLen(__gm__ uint8_t* actualSeqLengthsQ,
                                                          __gm__ uint8_t* actualSeqLengthsK)
{
    if (actualSeqLengthsQ == nullptr) {
        constInfo.actualLenQDims = 0;
    } else {
        constInfo.actualLenQDims = constInfo.batchSize;
        actualSeqLengthsGmQ.SetGlobalBuffer((__gm__ uint32_t*)actualSeqLengthsQ, constInfo.actualLenQDims);
    }
    if (actualSeqLengthsK == nullptr) {
        constInfo.actualLenDims = 0;
    } else {
        constInfo.actualLenDims = constInfo.batchSize;
        actualSeqLengthsGm.SetGlobalBuffer((__gm__ uint32_t*)actualSeqLengthsK, constInfo.actualLenDims);
    }
}

template <typename QLIT>
__aicore__ inline uint32_t QLIPreload<QLIT>::GetActualSeqLen(uint32_t bIdx, uint32_t actualLenDims, bool isAccumSeq,
                                                             GlobalTensor<uint32_t>& actualSeqLengthsGm,
                                                             uint32_t defaultSeqLen)
{
    if (actualLenDims == 0) {
        return defaultSeqLen;
    } else if (isAccumSeq && bIdx > 0) {
        return actualSeqLengthsGm.GetValue(bIdx) - actualSeqLengthsGm.GetValue(bIdx - 1);
    } else {
        return actualSeqLengthsGm.GetValue(bIdx);
    }
}

template <typename QLIT>
__aicore__ inline void QLIPreload<QLIT>::GetS1S2ActualSeqLen(uint32_t bIdx, uint32_t& actS1Size, uint32_t& actS2Size)
{
    actS1Size = GetActualSeqLen(bIdx, constInfo.actualLenQDims, constInfo.isAccumSeqS1, actualSeqLengthsGmQ,
                                constInfo.qSeqSize);
    actS2Size =
        GetActualSeqLen(bIdx, constInfo.actualLenDims, constInfo.isAccumSeqS2, actualSeqLengthsGm, constInfo.kSeqSize);
}

template <typename QLIT>
__aicore__ inline bool QLIPreload<QLIT>::UseDecodeTwoRowTiles(const QLITilingData* __restrict tiling, bool& highBatchLongKv,
                                               bool& useUniformThreeRowQk)
{
    highBatchLongKv = false;
    useUniformThreeRowQk = false;
    if constexpr (!PAGE_ATTENTION || Q_LAYOUT_T != LI_LAYOUT::TND || K_LAYOUT_T != LI_LAYOUT::PA_BSND ||
                  !std::is_same_v<Q_T, int8_t> || !std::is_same_v<K_T, int8_t> ||
                  !std::is_same_v<OUT_T, int32_t> || !std::is_same_v<typename QLIT::weightType, half> ||
                  !std::is_same_v<typename QLIT::scaleType, half>) {
        return false;
    }
    bool longBucket = constInfo.batchSize >= DECODE_MIN_BATCH && constInfo.kSeqSize >= DECODE_MIN_KV_LEN;
    bool midBucket = constInfo.batchSize == DECODE_MID_BATCH && constInfo.kSeqSize >= DECODE_MID_KV_LEN;
    bool singleBucket = constInfo.batchSize == 1 && constInfo.kSeqSize >= DECODE_SINGLE_BATCH_KV_LEN;
    if ((!longBucket && !midBucket && !singleBucket) || tiling->tSize != constInfo.batchSize * DECODE_QUERY_LEN ||
        constInfo.kCacheBlockSize != 128 || constInfo.gSize != 32 ||
        !constInfo.attenMaskFlag || constInfo.sparseCount != BASE_TOPK ||
        constInfo.actualLenQDims == 0 || constInfo.actualLenDims == 0) {
        return false;
    }
    const bool uniformBucket =
        constInfo.headDim == 128 &&
        ((constInfo.batchSize == 16 && constInfo.kSeqSize == DECODE_MIN_KV_LEN) ||
         (constInfo.batchSize == DECODE_MID_BATCH &&
          (constInfo.kSeqSize == DECODE_MID_KV_LEN || constInfo.kSeqSize == 2 * DECODE_MIN_KV_LEN)));
    bool allRequestsUseFullKv = uniformBucket;

    // AIC and both AIVs must agree on one workspace and split-core layout for the launch.
    // Keep each bucket eligible across the entire batch; requests cannot mix buckets.
    for (uint32_t batch = 0; batch < constInfo.batchSize; ++batch) {
        uint32_t queryLen;
        uint32_t kvLen;
        GetS1S2ActualSeqLen(batch, queryLen, kvLen);
        if (queryLen != DECODE_QUERY_LEN || kvLen > constInfo.kSeqSize) {
            return false;
        }
        allRequestsUseFullKv = allRequestsUseFullKv && kvLen == constInfo.kSeqSize;
        longBucket = longBucket && kvLen >= DECODE_MIN_KV_LEN;
        midBucket = midBucket && kvLen == DECODE_MID_KV_LEN;
        singleBucket = singleBucket && kvLen == DECODE_SINGLE_BATCH_KV_LEN;
        if (!longBucket && !midBucket && !singleBucket) {
            return false;
        }
    }
    highBatchLongKv = longBucket;
    useUniformThreeRowQk = (longBucket || midBucket) && allRequestsUseFullKv;
    return true;
}

template <typename QLIT>
__aicore__ inline uint32_t QLIPreload<QLIT>::GetS2BaseBlockNumOnMask(uint32_t s1gIdx, uint32_t actS1Size,
                                                                     uint32_t actS2Size)
{
    if (actS2Size == 0) {
        return 0;
    }
    uint32_t s1Offset = constInfo.s1BaseSize * s1gIdx;
    int32_t validS2LenBase = static_cast<int32_t>(actS2Size) - static_cast<int32_t>(actS1Size);
    int32_t validS2Len = s1Offset + validS2LenBase + constInfo.s1BaseSize;
    validS2Len = Min(validS2Len, static_cast<int32_t>(actS2Size));
    validS2Len = Max(validS2Len, 1);
    return (validS2Len + constInfo.s2BaseSize - 1) / constInfo.s2BaseSize;
}

template <typename QLIT>
__aicore__ inline uint32_t QLIPreload<QLIT>::EqualWidthRunEnd(
    uint32_t groups, uint32_t width, uint32_t q, uint32_t kv)
{
    // The number of causal tiles stays constant until (g + 1)*S + K - Q crosses width*W.
    if (width == CeilDiv(kv, constInfo.s2BaseSize)) {
        return groups;
    }
    const int64_t lastGroup =
        (static_cast<int64_t>(width) * constInfo.s2BaseSize - kv + q) / constInfo.s1BaseSize;
    return Min(groups, static_cast<uint32_t>(lastGroup));
}

template <typename QLIT>
__aicore__ inline uint32_t QLIPreload<QLIT>::GetTotalBaseBlockNum()
{
    uint32_t totalBlockNum = 0;
    uint32_t actS1Size, actS2Size;
    uint32_t s1GBaseNum, s2BaseNum;
    for (uint32_t bIdx = 0; bIdx < constInfo.batchSize; bIdx++) {
        GetS1S2ActualSeqLen(bIdx, actS1Size, actS2Size);
        s1GBaseNum = CeilDiv(actS1Size, constInfo.s1BaseSize);
        if (!constInfo.attenMaskFlag) {
            s2BaseNum = CeilDiv(actS2Size, constInfo.s2BaseSize);
            totalBlockNum += s1GBaseNum * s2BaseNum * constInfo.kHeadNum;
            continue;
        }
        if constexpr (Q_LAYOUT_T == LI_LAYOUT::TND) {
            if (s1GBaseNum >= 32 && actS2Size > 0) {
                for (uint32_t group = 0; group < s1GBaseNum;) {
                    const uint32_t width = GetS2BaseBlockNumOnMask(group, actS1Size, actS2Size);
                    const uint32_t runEnd = EqualWidthRunEnd(s1GBaseNum, width, actS1Size, actS2Size);
                    totalBlockNum += (runEnd - group) * width * constInfo.kHeadNum;
                    group = runEnd;
                }
                continue;
            }
        }
        for (uint32_t s1gIdx = 0; s1gIdx < s1GBaseNum; s1gIdx++) {
            s2BaseNum = GetS2BaseBlockNumOnMask(s1gIdx, actS1Size, actS2Size);
            totalBlockNum += s2BaseNum * constInfo.kHeadNum;
        }
    }
    return totalBlockNum;
}

template <typename QLIT>
__aicore__ inline bool QLIPreload<QLIT>::UseB8TailRedistribution(uint32_t packedQ)
{
    constexpr uint32_t kBatch = 8;
    constexpr uint32_t kCoresPerRequest = 3;
    constexpr uint32_t kQuery = 4096;
    constexpr uint32_t kKv = 16384;
    if (usedCoreNum != kBatch * kCoresPerRequest || GetBlockNum() != usedCoreNum ||
        constInfo.batchSize != kBatch || packedQ != kBatch * kQuery ||
        constInfo.kSeqSize != kKv || constInfo.gSize != 32 || constInfo.headDim != 128 ||
        constInfo.kHeadNum != 1 || constInfo.kCacheBlockSize != 128 ||
        constInfo.s1BaseSize != 4 || constInfo.s2BaseSize != BASE_TOPK ||
        !constInfo.attenMaskFlag || constInfo.sparseCount != BASE_TOPK ||
        !constInfo.actualLenQDims || !constInfo.actualLenDims) {
        return false;
    }
    // Every core takes the same branch, including both of its AIVs.
    for (uint32_t batch = 0; batch < kBatch; ++batch) {
        uint32_t queries, keys;
        GetS1S2ActualSeqLen(batch, queries, keys);
        if (queries != kQuery || keys != kKv) {
            return false;
        }
    }
    return true;
}

// 多核版本，双闭区间。基本原则：计算每个核最少处理的块数, 剩余的部分前面的核每个核多处理一块
template <typename QLIT>
__aicore__ void inline QLIPreload<QLIT>::SplitCore(uint32_t curCoreIdx, uint32_t& coreNum,
                                                   QLICommon::SplitCoreInfo& info)
{
    uint32_t totalBlockNum = GetTotalBaseBlockNum();
    uint32_t minBlockPerCore = totalBlockNum / coreNum;
    uint32_t deal1MoreBlockCoreNum = totalBlockNum % coreNum;
    uint32_t coreIdx = 0;
    uint32_t lastGS1RemainBlockCnt = 0;
    uint32_t coreDealBlockCnt = coreIdx < deal1MoreBlockCoreNum ? minBlockPerCore + 1 : minBlockPerCore;
    coreNum = minBlockPerCore == 0 ? deal1MoreBlockCoreNum : coreNum;

    bool findLastCoreEnd = true;
    uint32_t actS1Size, actS2Size;
    uint32_t s1GBaseNum, s2BaseNum;
    for (uint32_t bN2Idx = 0; bN2Idx < constInfo.batchSize * constInfo.kHeadNum; bN2Idx++) {
        uint32_t bIdx = bN2Idx / constInfo.kHeadNum;
        if (bN2Idx % constInfo.kHeadNum == 0) {
            GetS1S2ActualSeqLen(bIdx, actS1Size, actS2Size);
            s1GBaseNum = CeilDiv(actS1Size, constInfo.s1BaseSize);
            s2BaseNum = CeilDiv(actS2Size, constInfo.s2BaseSize);
        }
        if constexpr (Q_LAYOUT_T == LI_LAYOUT::BSND) {
            if (findLastCoreEnd && (s2BaseNum == 0U || s1GBaseNum == 0U)) {
                info.bN2Start = bN2Idx;
                info.gS1Start = 0;
                info.s2Start = 0;
                findLastCoreEnd = false;
            }
        }
        for (uint32_t gS1Idx = 0; gS1Idx < s1GBaseNum; gS1Idx++) {
            if (constInfo.attenMaskFlag) {
                s2BaseNum = GetS2BaseBlockNumOnMask(gS1Idx, actS1Size, actS2Size);
            }
            if constexpr (Q_LAYOUT_T == LI_LAYOUT::TND) {
                if (constInfo.attenMaskFlag && s1GBaseNum >= 32 && s2BaseNum > 0) {
                    const uint32_t remaining = coreDealBlockCnt - lastGS1RemainBlockCnt;
                    // Leave the group containing the exact core end for the parent loop.
                    if (remaining > s2BaseNum) {
                        const uint32_t runEnd = EqualWidthRunEnd(s1GBaseNum, s2BaseNum, actS1Size, actS2Size);
                        const uint32_t skipped = Min(runEnd - gS1Idx, (remaining - 1) / s2BaseNum);
                        if (findLastCoreEnd) {
                            info.bN2Start = bN2Idx;
                            info.gS1Start = gS1Idx;
                            info.s2Start = 0;
                            findLastCoreEnd = false;
                        }
                        lastGS1RemainBlockCnt += skipped * s2BaseNum;
                        gS1Idx += skipped - 1;
                        continue;
                    }
                }
            }
            if (findLastCoreEnd && s2BaseNum == 0U) {
                info.bN2Start = bN2Idx;
                info.gS1Start = gS1Idx;
                info.s2Start = 0;
                findLastCoreEnd = false;
            }
            for (uint32_t s2Idx = 0; s2Idx < s2BaseNum;) {
                if (findLastCoreEnd) {
                    info.bN2Start = bN2Idx;
                    info.gS1Start = gS1Idx;
                    info.s2Start = s2Idx;
                    findLastCoreEnd = false;
                }
                uint32_t s2RemainBaseNum = s2BaseNum - s2Idx;
                if (lastGS1RemainBlockCnt + s2RemainBaseNum >= coreDealBlockCnt) {
                    info.bN2End = bN2Idx;
                    info.gS1End = gS1Idx;
                    info.s2End = s2Idx + coreDealBlockCnt - lastGS1RemainBlockCnt - 1;

                    if (coreIdx == curCoreIdx) {
                        // S2被切N核，那么只有第一个核需要处理LD，其他核不用
                        if (s2Idx == 0 && info.s2End + 1 < s2BaseNum) {
                            info.isLD = true;
                        }
                        // 最后一个核处理的不是最后一个Batch，表明后面的Batch为空块(S2=0), 调整终点坐标以便清理输出
                        if (coreIdx == coreNum - 1 && info.bN2End != constInfo.batchSize - 1) {
                            info.bN2End = constInfo.batchSize - 1;
                            info.gS1End = 0;
                            info.s2End = 0;
                        }
                        return;
                    }
                    coreIdx++;
                    findLastCoreEnd = true;
                    s2Idx = info.s2End + 1;
                    lastGS1RemainBlockCnt = 0;
                    coreDealBlockCnt = coreIdx < deal1MoreBlockCoreNum ? minBlockPerCore + 1 : minBlockPerCore;
                } else {
                    lastGS1RemainBlockCnt += s2RemainBaseNum;
                    break;
                }
            }
        }
    }
}

template <typename QLIT>
__aicore__ inline void QLIPreload<QLIT>::DealActSeqLenIsZero(uint32_t bIdx, uint32_t n2Idx, uint32_t s1Start)
{
    if ASCEND_IS_AIV {
        if (constInfo.outputLayout == LI_LAYOUT::TND) {
            uint32_t tBase = bIdx == 0 ? 0 : actualSeqLengthsGmQ.GetValue(bIdx - 1);
            uint32_t tSize = actualSeqLengthsGmQ.GetValue(constInfo.batchSize - 1);
            uint32_t s1Count = tempLoopInfo.actS1Size;

            for (uint32_t s1Idx = s1Start; s1Idx < s1Count; s1Idx++) {
                uint64_t indiceOutOffset =
                    (tBase + s1Idx) * constInfo.kHeadNum * constInfo.sparseCount + // T轴、s1轴偏移
                    n2Idx * constInfo.sparseCount;                                 // N2轴偏移
                vectorService.CleanInvalidOutput(indiceOutOffset);
            }
        } else if (constInfo.outputLayout == LI_LAYOUT::BSND) {
            for (uint32_t s1Idx = s1Start; s1Idx < constInfo.qSeqSize; s1Idx++) {
                // B,S1,N2,K
                uint64_t indiceOutOffset = bIdx * constInfo.qSeqSize * constInfo.kHeadNum * constInfo.sparseCount +
                                           s1Idx * constInfo.kHeadNum * constInfo.sparseCount + // B轴、S1轴偏移
                                           n2Idx * constInfo.sparseCount;                       // N2轴偏移
                vectorService.CleanInvalidOutput(indiceOutOffset);
            }
        }
    }
}

template <typename QLIT>
__aicore__ inline void QLIPreload<QLIT>::Init(__gm__ uint8_t* query, __gm__ uint8_t* key, __gm__ uint8_t* weights,
                                              __gm__ uint8_t* queryScale, __gm__ uint8_t* keyScale,
                                              __gm__ uint8_t* actualSeqLengthsQ, __gm__ uint8_t* actualSeqLengthsK,
                                              __gm__ uint8_t* blockTable, __gm__ uint8_t* sparseIndices,
                                              __gm__ uint8_t* workspace, const QLITilingData* __restrict tiling,
                                              TPipe* tPipe)
{
    if ASCEND_IS_AIV {
        tmpBlockIdx = GetBlockIdx(); // vec:0-47
        aiCoreIdx = tmpBlockIdx / 2;
    } else {
        tmpBlockIdx = GetBlockIdx(); // cube:0-23
        aiCoreIdx = tmpBlockIdx;
    }

    InitTilingData(tiling);
    InitActualSeqLen(actualSeqLengthsQ, actualSeqLengthsK);
    bool highBatchLongKv = false;
    bool useUniformThreeRowQk = false;
    const bool useDecodeTwoRowTiles = UseDecodeTwoRowTiles(tiling, highBatchLongKv, useUniformThreeRowQk);
    if (useDecodeTwoRowTiles) {
        constInfo.s1BaseSize = DECODE_S1_BASE_SIZE;
        constInfo.mBaseSize = constInfo.s1BaseSize * constInfo.gSize;
    }

    // A complete S2 window has one AIC owner per query row. Both AIVs
    // write final indices directly; no row needs cross-owner LD records.
    if constexpr (PAGE_ATTENTION && Q_LAYOUT_T == LI_LAYOUT::TND && K_LAYOUT_T == LI_LAYOUT::PA_BSND &&
                  std::is_same_v<Q_T, int8_t> && std::is_same_v<K_T, int8_t> &&
                  std::is_same_v<OUT_T, int32_t> && std::is_same_v<typename QLIT::weightType, half> &&
                  std::is_same_v<typename QLIT::scaleType, half>) {
        if (constInfo.batchSize == 1 && tiling->tSize == 6 && constInfo.s1BaseSize == 4 &&
            constInfo.s2BaseSize == BASE_TOPK && constInfo.kSeqSize <= BASE_TOPK &&
            constInfo.headDim == 128 && constInfo.gSize == 32 && constInfo.kHeadNum == 1 &&
            constInfo.kCacheBlockSize == 128 && constInfo.attenMaskFlag && constInfo.sparseCount == BASE_TOPK &&
            constInfo.actualLenQDims && constInfo.actualLenDims) {
            uint32_t queries, keys;
            GetS1S2ActualSeqLen(0, queries, keys);
            singleWindowDirect_ = queries == 6 && keys >= queries && keys <= constInfo.kSeqSize;
        }
    }

    if ASCEND_IS_AIV {
        if constexpr (PAGE_ATTENTION && Q_LAYOUT_T == LI_LAYOUT::TND && K_LAYOUT_T == LI_LAYOUT::PA_BSND &&
                      std::is_same_v<Q_T, int8_t> && std::is_same_v<K_T, int8_t> &&
                      std::is_same_v<OUT_T, int32_t> && std::is_same_v<typename QLIT::weightType, half> &&
                      std::is_same_v<typename QLIT::scaleType, half>) {
            if (constInfo.batchSize == 1 && tiling->tSize == 6 && constInfo.s1BaseSize == 4 &&
                constInfo.s2BaseSize == BASE_TOPK && constInfo.kSeqSize > BASE_TOPK &&
                constInfo.kSeqSize <= 262144 && constInfo.gSize == 32 && constInfo.headDim == 128 &&
                constInfo.kHeadNum == 1 && constInfo.qHeadNum == 32 && constInfo.kCacheBlockSize == 128 &&
                constInfo.sparseCount == BASE_TOPK && constInfo.attenMaskFlag && constInfo.actualLenQDims &&
                constInfo.actualLenDims && usedCoreNum >= 4 && usedCoreNum <= GetBlockNum()) {
                uint32_t queries, keys;
                GetS1S2ActualSeqLen(0, queries, keys);
                const uint32_t tail = keys % BASE_TOPK;
                if (queries == 6 && keys > BASE_TOPK && keys <= constInfo.kSeqSize &&
                    (tail == 0 || tail >= 6)) {
                    knownLdWindows_ = (keys + BASE_TOPK - 1) / BASE_TOPK;
                }
            }
        }
    }

    // 计算分核
    SplitCore(aiCoreIdx, usedCoreNum, splitCoreInfo);
    if (singleWindowDirect_ && aiCoreIdx >= usedCoreNum) {
        return;
    }

    pipe = tPipe;
    // workspace 内存排布
    // |mm1ResGm(存S)|vec1ResGm(存LD中间结果)|vec1ParamGm(存LD参数)
    // |Core0_mm1ResDB0-Core0_mm1ResDB1-Core1_mm1ResDB0....Core23_mm1ResDB0-Core23_mm1ResDB1|Core0_vec1Res...
    uint64_t offset = 0;

    // mm1开DoubleBuffer
    GlobalTensor<MM1_OUT_T> mm1ResGm; // 存放S
    if constexpr (FOUR_SCORE_SLOT_LAYOUT<QLIT>) {
        if (GetBlockNum() == 24 && constInfo.batchSize == 8 && tiling->tSize == 32768 &&
            constInfo.gSize == 32 && constInfo.headDim == 128 && constInfo.kHeadNum == 1 &&
            (constInfo.kSeqSize == 16384 || constInfo.kSeqSize == 32768) && constInfo.kCacheBlockSize == 128 &&
            constInfo.s1BaseSize == 4 && constInfo.s2BaseSize == BASE_TOPK &&
            constInfo.attenMaskFlag && constInfo.sparseCount == BASE_TOPK) {
            // Save the packed query length for the matching score-workspace layout.
            constInfo.tSize = tiling->tSize;
        }
    }
    uint64_t singleCoreMm1ResSize = WS_DOUBLE * constInfo.s1BaseSize * constInfo.s2BaseSize * sizeof(MM1_OUT_T);
    if constexpr (FOUR_SCORE_SLOT_LAYOUT<QLIT>) {
        if (ScoreSlotCount<QLIT>(constInfo) == 4) {
            singleCoreMm1ResSize *= 2;
        }
    }
    mm1ResGm.SetGlobalBuffer((__gm__ MM1_OUT_T*)(workspace + aiCoreIdx * singleCoreMm1ResSize));
    offset += GetBlockNum() * singleCoreMm1ResSize;

    // ld流程需要ws大小: [aicnum, 2, CeilDiv(constInfo.mBaseSize, constInfo.gSize), topkOut_*2]
    // (aic, 8, 2, 2, 2048)
    // (aic, s1_cube, 头尾, idx/value, K)
    GlobalTensor<float> vec1ResGm; // 存放TopK计算中间结果
    vec1ResGm.SetGlobalBuffer((__gm__ float*)(workspace + offset));
    offset += GetBlockNum() * constInfo.s1BaseSize * WS_DOUBLE * WS_DOUBLE * BASE_TOPK * sizeof(float);

    // (aic, 8, 2, 16)
    // (aic, s1_cube, 头尾，16ele)
    GlobalTensor<int64_t> vec1ParamGm; // 存放LD参数信息
    vec1ParamGm.SetGlobalBuffer((__gm__ int64_t*)(workspace + offset));
    offset += GetBlockNum() * constInfo.s1BaseSize * WS_DOUBLE * LD_PARAM_NUM * sizeof(int64_t);

    GlobalTensor<half> weightWorkspaceGm; // v1阶段处理w*scale后的结果
    uint64_t weightMemSize = BLOCK_CUBE * constInfo.mBaseSize * WS_DOUBLE * sizeof(half);
    if constexpr (PAIRED_WS_LAYOUT<QLIT>) {
        if (PairedWsEnabled<QLIT>(constInfo)) {
            weightMemSize *= 2;
        }
    }
    weightWorkspaceGm.SetGlobalBuffer((__gm__ half*)(workspace + offset + aiCoreIdx * weightMemSize));
    offset += GetBlockNum() * weightMemSize;

    GlobalTensor<half> qScaleGm;
    GlobalTensor<half> kScaleGm;
    if ASCEND_IS_AIV {
        if constexpr (PAGE_ATTENTION && Q_LAYOUT_T == LI_LAYOUT::TND && K_LAYOUT_T == LI_LAYOUT::PA_BSND &&
                      std::is_same_v<Q_T, int8_t> && std::is_same_v<K_T, int8_t> &&
                      std::is_same_v<OUT_T, int32_t> && std::is_same_v<typename QLIT::weightType, half> &&
                      std::is_same_v<typename QLIT::scaleType, half>) {
            bool rotate = !useDecodeTwoRowTiles && constInfo.batchSize == 8 && constInfo.kSeqSize == 16384 &&
                tiling->tSize == 32768 && constInfo.s1BaseSize == 4 && constInfo.s2BaseSize == BASE_TOPK &&
                constInfo.headDim == 128 && constInfo.gSize == 32 && constInfo.kHeadNum == 1 &&
                constInfo.qHeadNum == 32 && constInfo.kCacheBlockSize == 128 &&
                constInfo.maxBlockNumPerBatch * uint64_t(128) == constInfo.kSeqSize &&
                constInfo.attenMaskFlag && constInfo.sparseCount == BASE_TOPK &&
                constInfo.actualLenQDims && constInfo.actualLenDims;
            if (rotate) {
                for (uint32_t request = 0; request < 8; ++request) {
                    uint32_t queries, keys;
                    GetS1S2ActualSeqLen(request, queries, keys);
                    if (queries != 4096 || keys != 16384) {
                        rotate = false;
                        break;
                    }
                }
            }
            vectorService.SetB8Rotate(rotate);
        }
        vectorService.InitParams(constInfo, tiling, useUniformThreeRowQk);
        indiceOutGm.SetGlobalBuffer((__gm__ int32_t*)sparseIndices);
        weightsGm.SetGlobalBuffer((__gm__ half*)weights);
        qScaleGm.SetGlobalBuffer((__gm__ half*)queryScale);
        kScaleGm.SetGlobalBuffer((__gm__ half*)keyScale);
        blockTableGm.SetGlobalBuffer((__gm__ int32_t*)blockTable);
        vectorService.InitVecInputTensor(weightsGm, qScaleGm, kScaleGm, indiceOutGm, blockTableGm);
        vectorService.InitVecWorkspaceTensor(weightWorkspaceGm, mm1ResGm, vec1ResGm, vec1ParamGm);
    } else {
        if constexpr (PAIRED_WS_LAYOUT<QLIT>) {
            bool rotate = !useDecodeTwoRowTiles && constInfo.batchSize == 8 && constInfo.kSeqSize == 16384 &&
                tiling->tSize == 32768 && constInfo.s1BaseSize == 4 && constInfo.s2BaseSize == BASE_TOPK &&
                constInfo.headDim == 128 && constInfo.gSize == 32 && constInfo.kHeadNum == 1 &&
                constInfo.qHeadNum == 32 && constInfo.kCacheBlockSize == 128 &&
                constInfo.maxBlockNumPerBatch * uint64_t(128) == constInfo.kSeqSize &&
                constInfo.attenMaskFlag && constInfo.sparseCount == BASE_TOPK &&
                constInfo.actualLenQDims && constInfo.actualLenDims;
            if (rotate) {
                for (uint32_t request = 0; request < 8; ++request) {
                    uint32_t queries, keys;
                    GetS1S2ActualSeqLen(request, queries, keys);
                    if (queries != 4096 || keys != 16384) {
                        rotate = false;
                        break;
                    }
                }
            }
            matmulService.SetSplitB8Scores(rotate);
        }
        matmulService.InitParams(constInfo, useDecodeTwoRowTiles, highBatchLongKv, useUniformThreeRowQk,
                                 tiling->tSize);
        queryGm.SetGlobalBuffer((__gm__ Q_T*)query);
        if constexpr (PAGE_ATTENTION) {
            blockTableGm.SetGlobalBuffer((__gm__ int32_t*)blockTable);
        }
        keyGm.SetGlobalBuffer((__gm__ K_T*)key);
        matmulService.InitMm1GlobalTensor(blockTableGm, keyGm, queryGm, mm1ResGm, weightWorkspaceGm);
    }
    InitBuffers();
}

template <typename QLIT>
__aicore__ inline void QLIPreload<QLIT>::GetBN2Idx(uint32_t bN2Idx)
{
    tempLoopInfo.bIdx = bN2Idx / constInfo.kHeadNum;
    tempLoopInfo.n2Idx = bN2Idx % constInfo.kHeadNum;
    tempLoopInfo.bN2Idx = bN2Idx;
}

template <typename QLIT>
__aicore__ inline void QLIPreload<QLIT>::CalcS2LoopParams(uint32_t bN2LoopIdx, uint32_t gS1LoopIdx)
{
    tempLoopInfo.gS1Idx = gS1LoopIdx;
    tempLoopInfo.actMBaseSize = constInfo.mBaseSize;
    uint32_t remainedGS1Size = tempLoopInfo.actS1Size * constInfo.gSize - tempLoopInfo.gS1Idx * constInfo.mBaseSize;
    if (remainedGS1Size <= constInfo.mBaseSize && remainedGS1Size > 0) {
        tempLoopInfo.actMBaseSize = tempLoopInfo.mBasicSizeTail;
    }

    bool isEnd = (bN2LoopIdx == splitCoreInfo.bN2End) && (gS1LoopIdx == splitCoreInfo.gS1End);
    uint32_t s2BlockNum;
    if (constInfo.attenMaskFlag) {
        s2BlockNum = GetS2BaseBlockNumOnMask(gS1LoopIdx, tempLoopInfo.actS1Size, tempLoopInfo.actS2Size);
    } else {
        s2BlockNum = (tempLoopInfo.actS2Size + constInfo.s2BaseSize - 1) / constInfo.s2BaseSize;
    }
    tempLoopInfo.s2LoopEnd = isEnd ? splitCoreInfo.s2End : s2BlockNum - 1;
}

template <typename QLIT>
__aicore__ inline void QLIPreload<QLIT>::CalcGS1LoopParams(uint32_t bN2LoopIdx)
{
    GetBN2Idx(bN2LoopIdx);
    GetS1S2ActualSeqLen(tempLoopInfo.bIdx, tempLoopInfo.actS1Size, tempLoopInfo.actS2Size);
    if ((tempLoopInfo.actS2Size == 0) || (tempLoopInfo.actS1Size == 0)) {
        tempLoopInfo.curActSeqLenIsZero = true;
        return;
    }
    tempLoopInfo.curActSeqLenIsZero = false;
    tempLoopInfo.mBasicSizeTail = (tempLoopInfo.actS1Size * constInfo.gSize) % constInfo.mBaseSize;
    tempLoopInfo.mBasicSizeTail =
        (tempLoopInfo.mBasicSizeTail == 0) ? constInfo.mBaseSize : tempLoopInfo.mBasicSizeTail;
    tempLoopInfo.s2BasicSizeTail = tempLoopInfo.actS2Size % constInfo.s2BaseSize;
    tempLoopInfo.s2BasicSizeTail =
        (tempLoopInfo.s2BasicSizeTail == 0) ? constInfo.s2BaseSize : tempLoopInfo.s2BasicSizeTail;

    uint32_t gS1SplitNum = (tempLoopInfo.actS1Size * constInfo.gSize + constInfo.mBaseSize - 1) / constInfo.mBaseSize;
    tempLoopInfo.gS1LoopEnd = (bN2LoopIdx == splitCoreInfo.bN2End) ? splitCoreInfo.gS1End : gS1SplitNum - 1;
    if constexpr (Q_LAYOUT_T == LI_LAYOUT::BSND) {
        if (tempLoopInfo.gS1LoopEnd == gS1SplitNum - 1 && constInfo.qSeqSize > tempLoopInfo.actS1Size) {
            tempLoopInfo.needDealActS1LessThanS1 = true;
        }
    }
}

template <typename QLIT>
__aicore__ inline void QLIPreload<QLIT>::CalcRunInfo(uint32_t loop, uint32_t s2LoopIdx, QLICommon::RunInfo& runInfo)
{
    runInfo.loop = loop;
    runInfo.bIdx = tempLoopInfo.bIdx;
    runInfo.gS1Idx = tempLoopInfo.gS1Idx;
    runInfo.s2Idx = s2LoopIdx;
    runInfo.bN2Idx = tempLoopInfo.bN2Idx;
    runInfo.isValid = s2LoopIdx <= tempLoopInfo.s2LoopEnd;

    if (!runInfo.isValid) {
        return; // 需要验证， v1 时候需要runInfo
    }

    runInfo.actS1Size = tempLoopInfo.actS1Size;
    runInfo.actS2Size = tempLoopInfo.actS2Size;
    // 计算实际基本块size
    runInfo.actMBaseSize = tempLoopInfo.actMBaseSize;
    if constexpr (FOUR_SCORE_SLOT_LAYOUT<QLIT>) {
        if (uniformB8RunInfo_) {
            // The uniform shape guard has checked every cumulative Q length
            // and KV length. No metadata read or tail-size division is needed.
            constexpr uint64_t q = 4096;
            constexpr uint64_t kv = 16384;
            constexpr uint64_t heads = 32;
            constexpr uint64_t dim = 128;
            constexpr uint64_t rowsPerGroup = 4;
            const uint64_t qPrefix = runInfo.bIdx * q;
            const uint64_t keyBegin = runInfo.bIdx * kv + runInfo.s2Idx * BASE_TOPK;
            runInfo.actualSingleProcessSInnerSize = BASE_TOPK;
            runInfo.actualSingleProcessSInnerSizeAlign = BASE_TOPK;
            runInfo.isFirstS2InnerLoop = s2LoopIdx == splitCoreInfo.s2Start;
            runInfo.isLastS2InnerLoop = s2LoopIdx == tempLoopInfo.s2LoopEnd;
            runInfo.isAllLoopEnd = runInfo.bN2Idx == splitCoreInfo.bN2End &&
                runInfo.gS1Idx == splitCoreInfo.gS1End && runInfo.s2Idx == splitCoreInfo.s2End;
            runInfo.tensorQueryOffset = (qPrefix + runInfo.gS1Idx * rowsPerGroup) * heads * dim;
            runInfo.tensorKeyOffset = keyBegin * dim;
            runInfo.tensorKeyScaleOffset = keyBegin;
            runInfo.tensorWeightsOffset = qPrefix * heads;
            runInfo.indiceOutOffset = qPrefix * BASE_TOPK;
            return;
        }
    }
    runInfo.actualSingleProcessSInnerSize = constInfo.s2BaseSize;
    uint32_t s2SplitNum = (tempLoopInfo.actS2Size + constInfo.s2BaseSize - 1) / constInfo.s2BaseSize;
    if (runInfo.s2Idx == s2SplitNum - 1) {
        runInfo.actualSingleProcessSInnerSize = tempLoopInfo.s2BasicSizeTail;
    }
    runInfo.actualSingleProcessSInnerSizeAlign =
        QLICommon::Align((uint32_t)runInfo.actualSingleProcessSInnerSize, QLICommon::ConstInfo::BUFFER_SIZE_BYTE_32B);

    runInfo.isFirstS2InnerLoop = s2LoopIdx == splitCoreInfo.s2Start;
    runInfo.isLastS2InnerLoop = s2LoopIdx == tempLoopInfo.s2LoopEnd;
    runInfo.isAllLoopEnd = (runInfo.bN2Idx == splitCoreInfo.bN2End) && (runInfo.gS1Idx == splitCoreInfo.gS1End) &&
                           (runInfo.s2Idx == splitCoreInfo.s2End);

    if (runInfo.isFirstS2InnerLoop) {
        uint64_t actualSeqQPrefixSum;
        if constexpr (Q_LAYOUT_T == LI_LAYOUT::TND) {
            actualSeqQPrefixSum = (runInfo.bIdx <= 0) ? 0 : actualSeqLengthsGmQ.GetValue(runInfo.bIdx - 1);
        } else { // BSND
            actualSeqQPrefixSum = (runInfo.bIdx <= 0) ? 0 : runInfo.bIdx * constInfo.qSeqSize;
        }
        uint64_t tndBIdxOffset = actualSeqQPrefixSum * constInfo.qHeadNum * constInfo.headDim;
        // B,S1,N1(N2,G),D
        queryCoreOffset = tndBIdxOffset + runInfo.gS1Idx * constInfo.mBaseSize * constInfo.headDim;
        // B,S1,N1(N2,G)/T,N1(N2,G)
        weightsCoreOffset = actualSeqQPrefixSum * constInfo.qHeadNum + runInfo.n2Idx * constInfo.gSize;
        // B,S1,N2,k/T,N2,k
        indiceOutCoreOffset =
            actualSeqQPrefixSum * constInfo.kHeadNum * constInfo.sparseCount + runInfo.n2Idx * constInfo.sparseCount;
    }
    uint64_t actualSeqKPrefixSum;
    if constexpr (K_LAYOUT_T == LI_LAYOUT::TND) { // T N2 D
        actualSeqKPrefixSum = (runInfo.bIdx <= 0) ? 0 : actualSeqLengthsGm.GetValue(runInfo.bIdx - 1);
    } else {
        actualSeqKPrefixSum = (runInfo.bIdx <= 0) ? 0 : runInfo.bIdx * constInfo.kSeqSize;
    }
    uint64_t tndBIdxOffsetForK = actualSeqKPrefixSum * constInfo.kHeadNum * constInfo.headDim;
    keyCoreOffset = tndBIdxOffsetForK + runInfo.s2Idx * constInfo.s2BaseSize * constInfo.kHeadNum * constInfo.headDim;
    keyScaleCoreOffset = (actualSeqKPrefixSum + runInfo.s2Idx * constInfo.s2BaseSize) * constInfo.kHeadNum;
    runInfo.tensorQueryOffset = queryCoreOffset;
    runInfo.tensorKeyOffset = keyCoreOffset;
    runInfo.tensorKeyScaleOffset = keyScaleCoreOffset;
    runInfo.tensorWeightsOffset = weightsCoreOffset;
    runInfo.indiceOutOffset = indiceOutCoreOffset;
}

template <typename QLIT>
__aicore__ inline void QLIPreload<QLIT>::Process()
{
    if (usedCoreNum == 0) {
        // 没有计算任务，直接清理输出
        ProcessInvalid();
        return;
    }

    ProcessMain();
    if (!singleWindowDirect_) {
        ProcessDecode();
    }
}

template <typename QLIT>
__aicore__ inline void QLIPreload<QLIT>::ProcessInvalid()
{
    if ASCEND_IS_AIV {
        uint32_t aivCoreNum = GetBlockNum() * 2; // 2 means c:v = 1:2
        uint64_t totalOutputSize =
            constInfo.batchSize * constInfo.qSeqSize * constInfo.kHeadNum * constInfo.sparseCount;
        uint64_t singleCoreSize =
            QLICommon::Align((totalOutputSize + aivCoreNum - 1) / aivCoreNum, GM_ALIGN_BYTES / sizeof(OUT_T));
        uint64_t baseSize = singleCoreSize * tmpBlockIdx;
        if (baseSize < totalOutputSize) {
            uint64_t dealSize =
                (baseSize + singleCoreSize <= totalOutputSize) ? singleCoreSize : totalOutputSize - baseSize;
            GlobalTensor<OUT_T> output = indiceOutGm[baseSize];
            AscendC::InitGlobalMemory(output, dealSize, constInfo.INVALID_IDX);
        }
    }
}

template <typename QLIT>
__aicore__ inline void QLIPreload<QLIT>::ProcessMain()
{
    if (aiCoreIdx >= usedCoreNum) {
        // 无任务核直接返回
        return;
    }

    if ASCEND_IS_AIV {
        vectorService.AllocEventID();
        CrossCoreSetFlag<QLICommon::ConstInfo::FIA_SYNC_MODE2, PIPE_MTE2>(constInfo.syncV1C1);
        CrossCoreSetFlag<QLICommon::ConstInfo::FIA_SYNC_MODE2, PIPE_MTE2>(constInfo.syncV1C1);
        if constexpr (FOUR_SCORE_SLOT_LAYOUT<QLIT>) {
            if (ScoreSlotCount<QLIT>(constInfo) == 4) {
                CrossCoreSetFlag<QLICommon::ConstInfo::FIA_SYNC_MODE2, PIPE_MTE2>(constInfo.syncV1C1);
                CrossCoreSetFlag<QLICommon::ConstInfo::FIA_SYNC_MODE2, PIPE_MTE2>(constInfo.syncV1C1);
            }
        }
    } else {
        matmulService.AllocEventID();
        CrossCoreSetFlag<QLICommon::ConstInfo::FIA_SYNC_MODE2, PIPE_FIX>(constInfo.syncC1V0);
        CrossCoreSetFlag<QLICommon::ConstInfo::FIA_SYNC_MODE2, PIPE_FIX>(constInfo.syncC1V0);
    }

    QLICommon::RunInfo runInfo[LI_QUANT_PRELOAD_TASK_CACHE_SIZE];

    constexpr uint32_t cut = 1017;
    constexpr uint32_t queryGroups = 1024;
    bool moveTail = false;
    if constexpr (FOUR_SCORE_SLOT_LAYOUT<QLIT>) {
        moveTail = UseB8TailRedistribution(constInfo.tSize);
        uniformB8RunInfo_ = moveTail && constInfo.mBaseSize == 128 && constInfo.qHeadNum == 32;
        if (moveTail) {
            constexpr uint32_t movedGroups = 2;
            if (aiCoreIdx % 3 == 1) {
                // The middle-to-last boundary is already a complete query group
                // in this uniform shape. The earlier split and LD order stay intact.
                splitCoreInfo.gS1End += movedGroups;
                splitCoreInfo.s2End = GetS2BaseBlockNumOnMask(splitCoreInfo.gS1End, 4096, 16384) - 1;
            } else if (aiCoreIdx % 3 == 2) {
                splitCoreInfo.gS1Start += movedGroups;
                splitCoreInfo.s2Start = 0;
                splitCoreInfo.gS1End = cut - 1;
                splitCoreInfo.s2End = GetS2BaseBlockNumOnMask(cut - 1, 4096, 16384) - 1;
            }
        }
    }
    uint32_t gloop = 0;
    for (uint32_t bN2LoopIdx = splitCoreInfo.bN2Start; bN2LoopIdx <= splitCoreInfo.bN2End; bN2LoopIdx++) {
        CalcGS1LoopParams(bN2LoopIdx);
        if (tempLoopInfo.curActSeqLenIsZero) {
            DealActSeqLenIsZero(tempLoopInfo.bIdx, tempLoopInfo.n2Idx, 0U);

            if ASCEND_IS_AIV {
                if (bN2LoopIdx == splitCoreInfo.bN2End && gloop > 0) {
                    if constexpr (PAIRED_WS_LAYOUT<QLIT>) {
                        vectorService.WaitScoreWindow(runInfo[1 - gloop % LI_QUANT_PRELOAD_TASK_CACHE_SIZE]);
                    } else {
                        CrossCoreWaitFlag(constInfo.syncC1V1);
                    }
                    vectorService.ProcessVec1(runInfo[1 - gloop % LI_QUANT_PRELOAD_TASK_CACHE_SIZE]);
                    CrossCoreSetFlag<QLICommon::ConstInfo::FIA_SYNC_MODE2, PIPE_MTE3>(constInfo.syncV1C1); // 反向同步 1
                }
            }
            continue;
        }
        if constexpr (FOUR_SCORE_SLOT_LAYOUT<QLIT>) {
            if (moveTail && aiCoreIdx % 3 == 0) {
                // Finish complete groups before the normal span. Keep the
                // original two cross-core group splits and LD tie precedence.
                const uint32_t originalS2Start = splitCoreInfo.s2Start;
                splitCoreInfo.s2Start = 0;
                for (uint32_t group = cut; group < queryGroups; ++group) {
                    CalcS2LoopParams(bN2LoopIdx, group);
                    for (uint32_t window = 0; window <= tempLoopInfo.s2LoopEnd; ++window) {
                        ProcessBaseBlock(gloop, window, runInfo);
                        ++gloop;
                    }
                }
                // Group 365 is the original cross-core reduction. Transfer only
                // the first complete middle-core group, with all seven windows.
                constexpr uint32_t firstCompleteMiddle = 366;
                CalcS2LoopParams(bN2LoopIdx, firstCompleteMiddle);
                for (uint32_t window = 0; window <= tempLoopInfo.s2LoopEnd; ++window) {
                    ProcessBaseBlock(gloop, window, runInfo);
                    ++gloop;
                }
                splitCoreInfo.s2Start = originalS2Start;
            } else if (moveTail && aiCoreIdx % 3 == 1) {
                // Consume the right-hand part of group 365 in its original
                // launch position and leave the transferred group out of the span.
                CalcS2LoopParams(bN2LoopIdx, splitCoreInfo.gS1Start);
                for (uint32_t window = splitCoreInfo.s2Start; window <= tempLoopInfo.s2LoopEnd; ++window) {
                    ProcessBaseBlock(gloop, window, runInfo);
                    ++gloop;
                }
                splitCoreInfo.gS1Start += 2;
                splitCoreInfo.s2Start = 0;
            }
        }
        for (uint32_t gS1LoopIdx = splitCoreInfo.gS1Start; gS1LoopIdx <= tempLoopInfo.gS1LoopEnd; gS1LoopIdx++) {
            CalcS2LoopParams(bN2LoopIdx, gS1LoopIdx);
            bool isEnd = (bN2LoopIdx == splitCoreInfo.bN2End) && (gS1LoopIdx == splitCoreInfo.gS1End);
            uint32_t extraLoop = isEnd ? LI_QUANT_PRELOAD_TASK_CACHE_SIZE - 1 : 0;
            for (int s2LoopIdx = splitCoreInfo.s2Start; s2LoopIdx <= (tempLoopInfo.s2LoopEnd + extraLoop);
                 s2LoopIdx++) {
                const bool prepackNextWeights = moveTail && gS1LoopIdx < tempLoopInfo.gS1LoopEnd &&
                    s2LoopIdx == tempLoopInfo.s2LoopEnd && s2LoopIdx >= 2;
                ProcessBaseBlock(gloop, s2LoopIdx, runInfo, prepackNextWeights);
                ++gloop;
            }
            splitCoreInfo.s2Start = 0;
        }
        if (tempLoopInfo.needDealActS1LessThanS1) {
            DealActSeqLenIsZero(tempLoopInfo.bIdx, tempLoopInfo.n2Idx, tempLoopInfo.actS1Size);
        }
        splitCoreInfo.gS1Start = 0;
    }

    if ASCEND_IS_AIV {
        vectorService.FreeEventID();
        CrossCoreWaitFlag(constInfo.syncC1V0);
        CrossCoreWaitFlag(constInfo.syncC1V0);
    } else {
        matmulService.FreeEventID();
        CrossCoreWaitFlag(constInfo.syncV1C1);
        CrossCoreWaitFlag(constInfo.syncV1C1);
        if constexpr (FOUR_SCORE_SLOT_LAYOUT<QLIT>) {
            if (ScoreSlotCount<QLIT>(constInfo) == 4) {
                CrossCoreWaitFlag(constInfo.syncV1C1);
                CrossCoreWaitFlag(constInfo.syncV1C1);
            }
        }
    }
}

template <typename QLIT>
__aicore__ inline void QLIPreload<QLIT>::ProcessBaseBlock(uint32_t loop, uint64_t s2LoopIdx,
                                                          QLICommon::RunInfo runInfo[LI_QUANT_PRELOAD_TASK_CACHE_SIZE],
                                                          bool prepackNextWeights)
{
    int32_t curTaskId = loop % LI_QUANT_PRELOAD_TASK_CACHE_SIZE;
    QLICommon::RunInfo& curRunInfo = runInfo[curTaskId];
    QLICommon::RunInfo& lastRunInfo = runInfo[1 - curTaskId];

    CalcRunInfo(loop, s2LoopIdx, curRunInfo);

    if (curRunInfo.isValid) {
        if ASCEND_IS_AIC {
            if (curRunInfo.isFirstS2InnerLoop) {
                if constexpr (PAIRED_WS_LAYOUT<QLIT>) {
                    matmulService.PrefetchUniformB8Query(curRunInfo);
                }
                CrossCoreWaitFlag(constInfo.syncV0C1);
            }
            CrossCoreWaitFlag(constInfo.syncV1C1); // 反向同步 1
            matmulService.ComputeMm1(curRunInfo);
            CrossCoreSetFlag<QLICommon::ConstInfo::FIA_SYNC_MODE2, PIPE_FIX>(constInfo.syncC1V1);
            if (curRunInfo.isLastS2InnerLoop) {
                CrossCoreSetFlag<QLICommon::ConstInfo::FIA_SYNC_MODE2, PIPE_FIX>(constInfo.syncC1V0); // 反向同步 0
            }
        } else {
            if (curRunInfo.isFirstS2InnerLoop) {
                if (!prepackedWeights_) {
                    CrossCoreWaitFlag(constInfo.syncC1V0);
                    vectorService.ProcessVec0(curRunInfo);
                    CrossCoreSetFlag<QLICommon::ConstInfo::FIA_SYNC_MODE2, PIPE_MTE3>(constInfo.syncV0C1);
                }
                prepackedWeights_ = false;
            }
        }
    }

    if (lastRunInfo.isValid) {
        if ASCEND_IS_AIV {
            if constexpr (PAIRED_WS_LAYOUT<QLIT>) {
                vectorService.WaitScoreWindow(lastRunInfo);
            } else {
                CrossCoreWaitFlag(constInfo.syncC1V1);
            }
            if constexpr (FOUR_SCORE_SLOT_LAYOUT<QLIT>) {
                if (prepackNextWeights && lastRunInfo.gS1Idx == curRunInfo.gS1Idx && lastRunInfo.s2Idx > 0) {
                    // The penultimate score flag proves Cube has already loaded
                    // this group's weights. The next loop may reuse its GM bank.
                    QLICommon::RunInfo next = curRunInfo;
                    ++next.loop;
                    ++next.gS1Idx;
                    next.s2Idx = 0;
                    next.isFirstS2InnerLoop = true;
                    next.isLastS2InnerLoop = false;
                    next.isAllLoopEnd = false;
                    next.actualSingleProcessSInnerSize = BASE_TOPK;
                    next.actualSingleProcessSInnerSizeAlign = BASE_TOPK;
                    CrossCoreWaitFlag(constInfo.syncC1V0);
                    vectorService.ProcessVec0(next);
                    CrossCoreSetFlag<QLICommon::ConstInfo::FIA_SYNC_MODE2, PIPE_MTE3>(constInfo.syncV0C1);
                    prepackedWeights_ = true;
                }
            }
            vectorService.ProcessVec1(lastRunInfo);
            CrossCoreSetFlag<QLICommon::ConstInfo::FIA_SYNC_MODE2, PIPE_MTE3>(constInfo.syncV1C1); // 反向同步 1
        }
        lastRunInfo.isValid = false;
    }
}

template <typename QLIT>
__aicore__ inline void QLIPreload<QLIT>::ProcessDecode()
{
    if ASCEND_IS_AIV {
        vectorService.InitLDBuffers(pipe);
        ICachePreLoad(LD_PREFETCH_LEN);
        SyncAll();
        if (knownLdWindows_ != 0) {
            if (tmpBlockIdx < 6) {
                // SplitCore assigns two equal-width groups in contiguous flat-task order.
                const uint32_t small = 2 * knownLdWindows_ / usedCoreNum;
                const uint32_t extra = 2 * knownLdWindows_ - small * usedCoreNum;
                const uint32_t wideEnd = extra * (small + 1);
                const bool firstGroup = tmpBlockIdx < 4;
                const uint32_t begin = firstGroup ? 0 : knownLdWindows_;
                const uint32_t end = begin + knownLdWindows_ - 1;
                const uint32_t first = begin < wideEnd ? begin / (small + 1) : extra + (begin - wideEnd) / small;
                const uint32_t last = end < wideEnd ? end / (small + 1) : extra + (end - wideEnd) / small;
                // Four rows occupy slots 0..3, the partial two-row group occupies slots 1,2.
                const uint32_t slot = firstGroup ? tmpBlockIdx : tmpBlockIdx - 3;
                vectorService.ProcessLD(first, slot, last, tmpBlockIdx * BASE_TOPK);
            }
            return;
        }
        constexpr uint32_t SINGLE_OWNER_LD_CORES = 24;
        // In the B1 six-row bucket the existing selector already proved actual Q=6 and
        // KV=1Mi. One S2 group spans all 24 cubes, with its only LD owner at cube 0.
        const bool distributeLd = constInfo.batchSize == 1 && constInfo.s1BaseSize == DECODE_QUERY_LEN &&
            constInfo.s2BaseSize == BASE_TOPK && constInfo.kHeadNum == 1 &&
            usedCoreNum == SINGLE_OWNER_LD_CORES && GetBlockNum() == SINGLE_OWNER_LD_CORES;
        if (distributeLd) {
            if (tmpBlockIdx < DECODE_QUERY_LEN) {
                vectorService.ProcessLD(0, tmpBlockIdx);
            }
        } else if (splitCoreInfo.isLD) {
            vectorService.ProcessLD();
        }
    }
}
} // namespace QLIB8PrefillKernel
#endif // B8PREFILL_quant_lightning_indexer_KERNEL_H
