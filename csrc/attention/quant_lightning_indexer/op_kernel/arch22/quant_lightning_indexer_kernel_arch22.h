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

#ifndef quant_lightning_indexer_KERNEL_H
#define quant_lightning_indexer_KERNEL_H

#include <type_traits>

#include "kernel_operator.h"
#include "kernel_operator_list_tensor_intf.h"
#include "kernel_tiling/kernel_tiling.h"
#include "lib/matmul_intf.h"
#include "lib/matrix/matmul/tiling.h"
#include "../quant_lightning_indexer_common.h"
#include "quant_lightning_indexer_service_cube_arch22.h"
#include "quant_lightning_indexer_service_vector_arch22.h"

namespace QLIKernel {
using namespace QLICommon;
using namespace QLIServiceVec;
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
    static constexpr bool SUPPORTS_SINGLE_WINDOW_DIRECT = PAGE_ATTENTION && Q_LAYOUT_T == LI_LAYOUT::TND && K_LAYOUT_T == LI_LAYOUT::PA_BSND &&
        std::is_same_v<Q_T, int8_t> && std::is_same_v<K_T, int8_t> &&
        std::is_same_v<OUT_T, int32_t> && std::is_same_v<typename QLIT::weightType, half> &&
        std::is_same_v<typename QLIT::scaleType, half>;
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
    __aicore__ inline uint32_t GetS2BaseBlockNumOnMask(uint32_t s1gIdx, uint32_t actS1Size, uint32_t actS2Size);
    __aicore__ inline uint32_t EqualWidthRunEnd(uint32_t groups, uint32_t width, uint32_t q, uint32_t kv);
    template <bool checkSingleWindow>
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
template <bool checkSingleWindow>
__aicore__ inline uint32_t QLIPreload<QLIT>::GetTotalBaseBlockNum()
{
    uint32_t totalBlockNum = 0;
    uint32_t actS1Size, actS2Size;
    uint32_t s1GBaseNum, s2BaseNum;
    for (uint32_t bIdx = 0; bIdx < constInfo.batchSize; bIdx++) {
        GetS1S2ActualSeqLen(bIdx, actS1Size, actS2Size);
        if constexpr (checkSingleWindow) {
            singleWindowDirect_ = singleWindowDirect_ && actS1Size == DECODE_QUERY_LEN &&
                actS2Size >= actS1Size && actS2Size <= constInfo.kSeqSize;
        }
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

// 多核版本，双闭区间。基本原则：计算每个核最少处理的块数, 剩余的部分前面的核每个核多处理一块
template <typename QLIT>
__aicore__ void inline QLIPreload<QLIT>::SplitCore(uint32_t curCoreIdx, uint32_t& coreNum,
                                                   QLICommon::SplitCoreInfo& info)
{
    uint32_t totalBlockNum;
    if constexpr (SUPPORTS_SINGLE_WINDOW_DIRECT) {
        // The same scan on every core checks all requests before any AIV skips LD.
        totalBlockNum = singleWindowDirect_ ? GetTotalBaseBlockNum<true>() : GetTotalBaseBlockNum<false>();
    } else {
        totalBlockNum = GetTotalBaseBlockNum<false>();
    }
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
    if constexpr (SUPPORTS_SINGLE_WINDOW_DIRECT) {
        singleWindowDirect_ = tiling->tSize == static_cast<uint64_t>(constInfo.batchSize) * DECODE_QUERY_LEN &&
            constInfo.s1BaseSize == 4 && constInfo.s2BaseSize == BASE_TOPK && constInfo.kSeqSize <= BASE_TOPK &&
            constInfo.headDim == 128 && constInfo.gSize == 32 && constInfo.kHeadNum == 1 &&
            constInfo.kCacheBlockSize == 128 && constInfo.attenMaskFlag && constInfo.sparseCount == BASE_TOPK &&
            constInfo.actualLenQDims && constInfo.actualLenDims;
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
    uint64_t singleCoreMm1ResSize = WS_DOUBLE * constInfo.s1BaseSize * constInfo.s2BaseSize * sizeof(MM1_OUT_T);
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
                if constexpr (SUPPORTS_SINGLE_WINDOW_DIRECT) {
                    vectorService.ProcessKnownLD(first, slot, last, tmpBlockIdx * BASE_TOPK);
                } else {
                vectorService.ProcessLD(first, slot, last, tmpBlockIdx * BASE_TOPK);
                }
#line 914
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

#define QLI_VARIANT_DEFAULT
#include "../quant_lightning_indexer_schedule_impl.h"
#undef QLI_VARIANT_DEFAULT

} // namespace QLIKernel
#endif // quant_lightning_indexer_KERNEL_H
