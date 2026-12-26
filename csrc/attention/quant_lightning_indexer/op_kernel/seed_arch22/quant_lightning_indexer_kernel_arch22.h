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

#ifndef SEED_quant_lightning_indexer_KERNEL_H
#define SEED_quant_lightning_indexer_KERNEL_H

#include <type_traits>

#include "kernel_operator.h"
#include "kernel_operator_list_tensor_intf.h"
#include "kernel_tiling/kernel_tiling.h"
#include "lib/matmul_intf.h"
#include "lib/matrix/matmul/tiling.h"
#include "../quant_lightning_indexer_common.h"
#include "quant_lightning_indexer_service_cube_arch22.h"
#include "quant_lightning_indexer_service_vector_arch22.h"

namespace QLISeedKernel {
using namespace QLICommon;
using namespace QLISeedServiceVec;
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
    __aicore__ inline uint32_t GetS2BaseBlockNumOnMask(uint32_t s1gIdx, uint32_t actS1Size, uint32_t actS2Size);
    __aicore__ inline uint32_t GetTotalBaseBlockNum();
    // ================================Process functions================================
    __aicore__ inline void ProcessMain();
    __aicore__ inline void ProcessBaseBlock(uint32_t loop, uint64_t s2LoopIdx,
                                            QLICommon::RunInfo runInfo[LI_QUANT_PRELOAD_TASK_CACHE_SIZE]);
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
    // The B16 middle-width Seed route can drop the second Q group when each cube
    // still owns at least two K tiles. All MIX lanes read the same runtime lengths.
    if (constInfo.batchSize == 16 && constInfo.maxBlockNumPerBatch >= 129 && constInfo.maxBlockNumPerBatch <= 512 &&
        tiling->tSize == constInfo.batchSize * DECODE_QUERY_LEN && usedCoreNum != 0 &&
        constInfo.kCacheBlockSize == 128 && constInfo.gSize == 32 && constInfo.headDim == 128 &&
        constInfo.kHeadNum == 1 && constInfo.attenMaskFlag && constInfo.sparseCount == BASE_TOPK &&
        constInfo.s1BaseSize == S1_BASE_SIZE && constInfo.s2BaseSize == BASE_TOPK && constInfo.actualLenQDims != 0 && constInfo.actualLenDims != 0 &&
        static_cast<uint64_t>(constInfo.maxBlockNumPerBatch) * constInfo.kCacheBlockSize == constInfo.kSeqSize) {
        uint32_t totalKvTiles = 0;
        for (uint32_t batch = 0; batch < constInfo.batchSize; ++batch) {
            uint32_t queryLen;
            uint32_t kvLen;
            GetS1S2ActualSeqLen(batch, queryLen, kvLen);
            if (queryLen != DECODE_QUERY_LEN || kvLen < DECODE_QUERY_LEN || kvLen > constInfo.kSeqSize) {
                return false;
            }
            totalKvTiles += CeilDiv(kvLen, constInfo.s2BaseSize);
        }
        useUniformThreeRowQk = totalKvTiles >= 2 * usedCoreNum;
        // highBatchLongKv remains false, keeping the existing N128 full-window and M64 tail paths.
        return useUniformThreeRowQk;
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
        ((constInfo.batchSize == 16 &&
          (constInfo.kSeqSize == DECODE_MIN_KV_LEN || constInfo.kSeqSize == 2 * DECODE_MIN_KV_LEN ||
           constInfo.kSeqSize == 4 * DECODE_MIN_KV_LEN)) ||
         (constInfo.batchSize == DECODE_MID_BATCH &&
          (constInfo.kSeqSize == DECODE_MID_KV_LEN || constInfo.kSeqSize == 2 * DECODE_MIN_KV_LEN ||
           constInfo.kSeqSize == 4 * DECODE_MIN_KV_LEN)));
    bool allRequestsUseFullKv = uniformBucket;
    bool b16SixRows = uniformBucket && constInfo.batchSize == 16 && constInfo.kHeadNum == 1 &&
        constInfo.qHeadNum == 32 &&
        static_cast<uint64_t>(constInfo.maxBlockNumPerBatch) * constInfo.kCacheBlockSize == constInfo.kSeqSize;

    // AIC and both AIVs must agree on one workspace and split-core layout for the launch.
    // Keep each bucket eligible across the entire batch; requests cannot mix buckets.
    for (uint32_t batch = 0; batch < constInfo.batchSize; ++batch) {
        uint32_t queryLen;
        uint32_t kvLen;
        GetS1S2ActualSeqLen(batch, queryLen, kvLen);
        if (queryLen != DECODE_QUERY_LEN || kvLen > constInfo.kSeqSize) {
            return false;
        }
        // All six causal rows must have at least one valid score in this request.
        b16SixRows = b16SixRows && kvLen >= DECODE_QUERY_LEN;
        allRequestsUseFullKv = allRequestsUseFullKv && kvLen == constInfo.kSeqSize;
        longBucket = longBucket && kvLen >= DECODE_MIN_KV_LEN;
        midBucket = midBucket && kvLen == DECODE_MID_KV_LEN;
        singleBucket = singleBucket && kvLen == DECODE_SINGLE_BATCH_KV_LEN;
        if (!b16SixRows && !longBucket && !midBucket && !singleBucket) {
            return false;
        }
    }
    highBatchLongKv = longBucket || b16SixRows;
    useUniformThreeRowQk = b16SixRows || ((longBucket || midBucket) && allRequestsUseFullKv);
    return true;
}

// 多核版本，双闭区间。基本原则：计算每个核最少处理的块数, 剩余的部分前面的核每个核多处理一块

#define QLI_VARIANT_SEED
#include "../quant_lightning_indexer_schedule_impl.h"
#undef QLI_VARIANT_SEED

} // namespace QLISeedKernel
#endif // SEED_quant_lightning_indexer_KERNEL_H
