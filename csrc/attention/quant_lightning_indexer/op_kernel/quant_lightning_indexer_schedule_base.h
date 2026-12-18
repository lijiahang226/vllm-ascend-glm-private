/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QUANT_LIGHTNING_INDEXER_SCHEDULE_BASE_H
#define QUANT_LIGHTNING_INDEXER_SCHEDULE_BASE_H

#include "kernel_operator.h"
#include "quant_lightning_indexer_common.h"

namespace QLIKernel {

using namespace AscendC;
using namespace QLICommon;

template <typename QLIT, typename CubeSvc, typename VecSvc>
class QLIScheduleBase {
public:
    using Q_T = typename QLIT::queryType;
    using K_T = typename QLIT::keyType;
    using OUT_T = typename QLIT::outputType;
    using MM1_OUT_T = float;

    static constexpr uint32_t S1_BASE_SIZE = 4;
    static constexpr uint32_t DECODE_S1_BASE_SIZE = 6;
    static constexpr uint32_t S2_BASE_SIZE = 2048;
    static constexpr uint32_t HEAD_DIM = 128;
    static constexpr uint32_t K_HEAD_NUM = 1;
    static constexpr uint32_t GM_ALIGN_BYTES = 512;
    static constexpr uint32_t TASK_CACHE_SIZE = 2;
    static constexpr int64_t LD_PREFETCH_LEN = 2;
    static constexpr uint32_t WS_DOUBLE = 2;

protected:
    __aicore__ inline void InitCoreIds()
    {
        tmpBlockIdx = GetBlockIdx();
        if ASCEND_IS_AIV {
            aiCoreIdx = tmpBlockIdx / 2;
        } else {
            aiCoreIdx = tmpBlockIdx;
        }
    }

    __aicore__ inline void InitTilingDataBase(const QLITilingData* __restrict tilingData)
    {
        usedCoreNum = tilingData->usedCoreNum;
        constInfo.batchSize = tilingData->bSize;
        constInfo.tSize = tilingData->tSize;
        constInfo.qHeadNum = constInfo.gSize = tilingData->gSize;
        constInfo.kSeqSize = tilingData->s2Size;
        constInfo.qSeqSize = tilingData->s1Size;
        constInfo.attenMaskFlag = (tilingData->sparseMode == 3);
        constInfo.kCacheBlockSize = tilingData->blockSize;
        constInfo.keyStride0 = tilingData->keyStride0;
        constInfo.keyDequantScaleStride0 = tilingData->keyDequantScaleStride0;
        constInfo.maxBlockNumPerBatch = tilingData->maxBlockNumPerBatch;
        constInfo.sparseCount = tilingData->sparseCount;
        constInfo.kHeadNum = K_HEAD_NUM;
        constInfo.headDim = HEAD_DIM;
        constInfo.s1BaseSize = S1_BASE_SIZE;
        constInfo.s2BaseSize = S2_BASE_SIZE;
        constInfo.mBaseSize = constInfo.s1BaseSize * static_cast<uint32_t>(constInfo.gSize);
    }

    __aicore__ inline void InitActualSeqLen(__gm__ uint8_t* actualSeqLengthsQ, __gm__ uint8_t* actualSeqLengthsK)
    {
        if (actualSeqLengthsQ == nullptr) {
            constInfo.actualLenQDims = 0;
        } else {
            constInfo.actualLenQDims = static_cast<uint32_t>(constInfo.batchSize);
            actualSeqLengthsGmQ.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(actualSeqLengthsQ),
                                                constInfo.actualLenQDims);
        }
        if (actualSeqLengthsK == nullptr) {
            constInfo.actualLenDims = 0;
        } else {
            constInfo.actualLenDims = static_cast<uint32_t>(constInfo.batchSize);
            actualSeqLengthsGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(actualSeqLengthsK),
                                               constInfo.actualLenDims);
        }
    }

    __aicore__ inline uint32_t ClampSeqVal(uint32_t raw, uint32_t upper) const
    {
        const int32_t val = static_cast<int32_t>(raw);
        if (val <= 0) {
            return 0U;
        }
        return Min(static_cast<uint32_t>(val), upper);
    }

    __aicore__ inline uint32_t GetQPrefix(uint32_t bIdx) const
    {
        if (bIdx == 0 || constInfo.actualLenQDims == 0) {
            return 0U;
        }
        return ClampSeqVal(actualSeqLengthsGmQ.GetValue(bIdx - 1), static_cast<uint32_t>(constInfo.tSize));
    }

    __aicore__ inline void GetS1S2ActualSeqLen(uint32_t bIdx, uint32_t& actS1Size, uint32_t& actS2Size)
    {
        if (constInfo.actualLenQDims == 0) {
            actS1Size = static_cast<uint32_t>(constInfo.qSeqSize);
        } else {
            const uint32_t qTotal = static_cast<uint32_t>(constInfo.tSize);
            const uint32_t qStart = GetQPrefix(bIdx);
            const uint32_t qEnd = ClampSeqVal(actualSeqLengthsGmQ.GetValue(bIdx), qTotal);
            actS1Size = qEnd > qStart ? (qEnd - qStart) : 0U;
        }
        const uint32_t maxK = static_cast<uint32_t>(constInfo.kSeqSize);
        actS2Size = constInfo.actualLenDims == 0 ? maxK : ClampSeqVal(actualSeqLengthsGm.GetValue(bIdx), maxK);
    }

    __aicore__ inline uint32_t GetS2BaseBlockNumOnMask(uint32_t s1gIdx, uint32_t actS1Size, uint32_t actS2Size) const
    {
        if (actS2Size == 0) {
            return 0;
        }
        const uint32_t s1Offset = constInfo.s1BaseSize * s1gIdx;
        const int32_t validS2LenBase = static_cast<int32_t>(actS2Size) - static_cast<int32_t>(actS1Size);
        int32_t validS2Len = static_cast<int32_t>(s1Offset) + validS2LenBase + static_cast<int32_t>(constInfo.s1BaseSize);
        validS2Len = Min(validS2Len, static_cast<int32_t>(actS2Size));
        validS2Len = Max(validS2Len, 1);
        return (static_cast<uint32_t>(validS2Len) + constInfo.s2BaseSize - 1) / constInfo.s2BaseSize;
    }

    __aicore__ inline uint32_t EqualWidthRunEnd(uint32_t groups, uint32_t width, uint32_t q, uint32_t kv) const
    {
        if (kv == 0 || width * constInfo.s2BaseSize >= kv) {
            return groups;
        }
        const int64_t limit = static_cast<int64_t>(width) * constInfo.s2BaseSize + q - kv;
        return limit <= 0 ? 0U : Min(groups, static_cast<uint32_t>(limit / constInfo.s1BaseSize));
    }

    __aicore__ inline uint32_t GetTotalBaseBlockNum()
    {
        uint32_t totalBlockNum = 0;
        uint32_t actS1Size = 0;
        uint32_t actS2Size = 0;
        for (uint32_t bIdx = 0; bIdx < constInfo.batchSize; ++bIdx) {
            GetS1S2ActualSeqLen(bIdx, actS1Size, actS2Size);
            const uint32_t s1GBaseNum = CeilDiv(actS1Size, constInfo.s1BaseSize);
            if (!constInfo.attenMaskFlag) {
                totalBlockNum += s1GBaseNum * CeilDiv(actS2Size, constInfo.s2BaseSize) *
                                 static_cast<uint32_t>(constInfo.kHeadNum);
                continue;
            }
            for (uint32_t s1gIdx = 0; s1gIdx < s1GBaseNum; ++s1gIdx) {
                const uint32_t s2BaseNum = GetS2BaseBlockNumOnMask(s1gIdx, actS1Size, actS2Size);
                if (s1GBaseNum >= 32 && s2BaseNum > 0) {
                    const uint32_t runEnd = EqualWidthRunEnd(s1GBaseNum, s2BaseNum, actS1Size, actS2Size);
                    totalBlockNum += (runEnd - s1gIdx) * s2BaseNum * static_cast<uint32_t>(constInfo.kHeadNum);
                    s1gIdx = runEnd - 1;
                    continue;
                }
                totalBlockNum += s2BaseNum * static_cast<uint32_t>(constInfo.kHeadNum);
            }
        }
        return totalBlockNum;
    }

    __aicore__ inline void SplitCoreBase(uint32_t curCoreIdx, uint32_t& coreNum, SplitCoreInfo& info,
                                         bool balanceFirstBoundary = false)
    {
        const uint32_t totalBlockNum = GetTotalBaseBlockNum();
        const bool moveFirstBoundary = balanceFirstBoundary && totalBlockNum == 5120 && coreNum == 24;
        constexpr uint32_t movedGroups = 26;
        const uint32_t minBlockPerCore = totalBlockNum / coreNum;
        const uint32_t deal1MoreBlockCoreNum = totalBlockNum % coreNum;
        uint32_t coreIdx = 0;
        uint32_t lastGS1RemainBlockCnt = 0;
        uint32_t coreDealBlockCnt = coreIdx < deal1MoreBlockCoreNum ? minBlockPerCore + 1 : minBlockPerCore;
        if (moveFirstBoundary) {
            coreDealBlockCnt += movedGroups;
        }
        coreNum = minBlockPerCore == 0 ? deal1MoreBlockCoreNum : coreNum;

        bool findLastCoreEnd = true;
        uint32_t actS1Size = 0;
        uint32_t actS2Size = 0;
        uint32_t s1GBaseNum = 0;
        uint32_t s2BaseNum = 0;
        for (uint32_t bN2Idx = 0; bN2Idx < constInfo.batchSize * constInfo.kHeadNum; ++bN2Idx) {
            const uint32_t bIdx = bN2Idx / static_cast<uint32_t>(constInfo.kHeadNum);
            if (bN2Idx % constInfo.kHeadNum == 0) {
                GetS1S2ActualSeqLen(bIdx, actS1Size, actS2Size);
                s1GBaseNum = CeilDiv(actS1Size, constInfo.s1BaseSize);
                s2BaseNum = CeilDiv(actS2Size, constInfo.s2BaseSize);
            }
            for (uint32_t gS1Idx = 0; gS1Idx < s1GBaseNum; ++gS1Idx) {
                if (constInfo.attenMaskFlag) {
                    s2BaseNum = GetS2BaseBlockNumOnMask(gS1Idx, actS1Size, actS2Size);
                }
                if (constInfo.attenMaskFlag && s1GBaseNum >= 32 && s2BaseNum > 0) {
                    const uint32_t remaining = coreDealBlockCnt - lastGS1RemainBlockCnt;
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
                    const uint32_t s2RemainBaseNum = s2BaseNum - s2Idx;
                    if (lastGS1RemainBlockCnt + s2RemainBaseNum >= coreDealBlockCnt) {
                        info.bN2End = bN2Idx;
                        info.gS1End = gS1Idx;
                        info.s2End = s2Idx + coreDealBlockCnt - lastGS1RemainBlockCnt - 1;
                        if (coreIdx == curCoreIdx) {
                            if (s2Idx == 0 && info.s2End + 1 < s2BaseNum) {
                                info.isLD = true;
                            }
                            if (coreIdx == coreNum - 1 && info.bN2End != constInfo.batchSize - 1) {
                                info.bN2End = static_cast<uint32_t>(constInfo.batchSize) - 1;
                                info.gS1End = 0;
                                info.s2End = 0;
                            }
                            return;
                        }
                        ++coreIdx;
                        findLastCoreEnd = true;
                        s2Idx = info.s2End + 1;
                        lastGS1RemainBlockCnt = 0;
                        coreDealBlockCnt = coreIdx < deal1MoreBlockCoreNum ? minBlockPerCore + 1 : minBlockPerCore;
                        if (moveFirstBoundary && coreIdx == 1) {
                            coreDealBlockCnt -= movedGroups;
                        }
                    } else {
                        lastGS1RemainBlockCnt += s2RemainBaseNum;
                        break;
                    }
                }
            }
        }
    }

    __aicore__ inline void InitWorkspaceBase(__gm__ uint8_t* workspace, bool sixRowLayout,
                                             GlobalTensor<MM1_OUT_T>& mm1ResGm, GlobalTensor<float>& vec1ResGm,
                                             GlobalTensor<int64_t>& vec1ParamGm,
                                             GlobalTensor<half>& weightWorkspaceGm, uint32_t mm1RingDepth = WS_DOUBLE)
    {
        uint64_t offset = 0;
        const uint64_t singleCoreMm1ResSize =
            static_cast<uint64_t>(mm1RingDepth) * constInfo.s1BaseSize * constInfo.s2BaseSize * sizeof(MM1_OUT_T);
        mm1ResGm.SetGlobalBuffer(reinterpret_cast<__gm__ MM1_OUT_T*>(workspace + aiCoreIdx * singleCoreMm1ResSize));
        offset += GetBlockNum() * singleCoreMm1ResSize;

        vec1ResGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspace + offset));
        offset += GetBlockNum() * constInfo.s1BaseSize * WS_DOUBLE * WS_DOUBLE * BASE_TOPK * sizeof(float);

        vec1ParamGm.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(workspace + offset));
        offset += GetBlockNum() * constInfo.s1BaseSize * WS_DOUBLE * LD_PARAM_NUM * sizeof(int64_t);

        const uint64_t weightMemSize = BLOCK_CUBE * constInfo.mBaseSize * WS_DOUBLE * sizeof(half);
        weightWorkspaceGm.SetGlobalBuffer(
            reinterpret_cast<__gm__ half*>(workspace + offset + aiCoreIdx * weightMemSize));

        if (sixRowLayout) {
            weightWorkspaceGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(
                workspace + GetBlockNum() * singleCoreMm1ResSize + aiCoreIdx * weightMemSize));
            vec1ResGm.SetGlobalBuffer(
                reinterpret_cast<__gm__ float*>(workspace + GetBlockNum() * (singleCoreMm1ResSize + weightMemSize)));
        }
    }

    __aicore__ inline void DealActSeqLenIsZero(uint32_t bIdx, uint32_t n2Idx, uint32_t s1Start)
    {
        if ASCEND_IS_AIV {
            const uint32_t tBase = GetQPrefix(bIdx);
            for (uint32_t s1Idx = s1Start + (tmpBlockIdx % 2); s1Idx < tempLoopInfo.actS1Size; s1Idx += 2) {
                const uint64_t outOffset =
                    (tBase + s1Idx) * constInfo.kHeadNum * constInfo.sparseCount + n2Idx * constInfo.sparseCount;
                vectorService.CleanInvalidOutput(static_cast<int64_t>(outOffset));
            }
        }
    }

    __aicore__ inline void CalcGS1LoopParams(uint32_t bN2LoopIdx)
    {
        tempLoopInfo.bIdx = bN2LoopIdx / static_cast<uint32_t>(constInfo.kHeadNum);
        tempLoopInfo.n2Idx = bN2LoopIdx % static_cast<uint32_t>(constInfo.kHeadNum);
        tempLoopInfo.bN2Idx = bN2LoopIdx;
        GetS1S2ActualSeqLen(tempLoopInfo.bIdx, tempLoopInfo.actS1Size, tempLoopInfo.actS2Size);
        if (tempLoopInfo.actS2Size == 0 || tempLoopInfo.actS1Size == 0) {
            tempLoopInfo.curActSeqLenIsZero = true;
            return;
        }
        tempLoopInfo.curActSeqLenIsZero = false;
        tempLoopInfo.mBasicSizeTail = (tempLoopInfo.actS1Size * static_cast<uint32_t>(constInfo.gSize)) % constInfo.mBaseSize;
        if (tempLoopInfo.mBasicSizeTail == 0) {
            tempLoopInfo.mBasicSizeTail = constInfo.mBaseSize;
        }
        tempLoopInfo.s2BasicSizeTail = tempLoopInfo.actS2Size % constInfo.s2BaseSize;
        if (tempLoopInfo.s2BasicSizeTail == 0) {
            tempLoopInfo.s2BasicSizeTail = constInfo.s2BaseSize;
        }
        const uint32_t gS1SplitNum =
            (tempLoopInfo.actS1Size * static_cast<uint32_t>(constInfo.gSize) + constInfo.mBaseSize - 1) /
            constInfo.mBaseSize;
        tempLoopInfo.gS1LoopEnd = (bN2LoopIdx == splitCoreInfo.bN2End) ? splitCoreInfo.gS1End : gS1SplitNum - 1;
    }

    __aicore__ inline void CalcS2LoopParamsBase(uint32_t bN2LoopIdx, uint32_t gS1LoopIdx)
    {
        tempLoopInfo.gS1Idx = gS1LoopIdx;
        tempLoopInfo.actMBaseSize = constInfo.mBaseSize;
        const uint32_t remainedGS1Size =
            tempLoopInfo.actS1Size * static_cast<uint32_t>(constInfo.gSize) - tempLoopInfo.gS1Idx * constInfo.mBaseSize;
        if (remainedGS1Size <= constInfo.mBaseSize && remainedGS1Size > 0) {
            tempLoopInfo.actMBaseSize = tempLoopInfo.mBasicSizeTail;
        }
        const bool isEnd = (bN2LoopIdx == splitCoreInfo.bN2End) && (gS1LoopIdx == splitCoreInfo.gS1End);
        const uint32_t s2BlockNum =
            constInfo.attenMaskFlag ? GetS2BaseBlockNumOnMask(gS1LoopIdx, tempLoopInfo.actS1Size, tempLoopInfo.actS2Size)
                                    : CeilDiv(tempLoopInfo.actS2Size, constInfo.s2BaseSize);
        tempLoopInfo.s2LoopEnd = isEnd ? splitCoreInfo.s2End : s2BlockNum - 1;
    }

    __aicore__ inline void CalcRunInfoBase(uint32_t loop, uint32_t s2LoopIdx, RunInfo& runInfo, uint32_t jump = 0)
    {
        runInfo.loop = loop;
        runInfo.bIdx = tempLoopInfo.bIdx;
        runInfo.n2Idx = tempLoopInfo.n2Idx;
        runInfo.gS1Idx = tempLoopInfo.gS1Idx;
        runInfo.s2Idx = s2LoopIdx;
        runInfo.bN2Idx = tempLoopInfo.bN2Idx;
        runInfo.isValid = s2LoopIdx <= tempLoopInfo.s2LoopEnd;
        if (!runInfo.isValid) {
            return;
        }
        if (jump != 0) {
            const uint32_t count = tempLoopInfo.s2LoopEnd + 1;
            runInfo.s2Idx = (s2LoopIdx + jump) % count;
        }
        runInfo.actS1Size = tempLoopInfo.actS1Size;
        runInfo.actS2Size = tempLoopInfo.actS2Size;
        runInfo.actMBaseSize = tempLoopInfo.actMBaseSize;
        runInfo.actualSingleProcessSInnerSize = constInfo.s2BaseSize;
        const uint32_t s2SplitNum = CeilDiv(tempLoopInfo.actS2Size, constInfo.s2BaseSize);
        if (runInfo.s2Idx == s2SplitNum - 1) {
            runInfo.actualSingleProcessSInnerSize = tempLoopInfo.s2BasicSizeTail;
        }
        runInfo.isFirstS2InnerLoop = (s2LoopIdx == splitCoreInfo.s2Start);
        runInfo.isLastS2InnerLoop = (s2LoopIdx == tempLoopInfo.s2LoopEnd);
        runInfo.isAllLoopEnd = (runInfo.bN2Idx == splitCoreInfo.bN2End) && (runInfo.gS1Idx == splitCoreInfo.gS1End) &&
                               (runInfo.s2Idx == splitCoreInfo.s2End);
        if (runInfo.isFirstS2InnerLoop) {
            const uint64_t qPrefix = GetQPrefix(runInfo.bIdx);
            queryCoreOffset = qPrefix * constInfo.qHeadNum * constInfo.headDim +
                              static_cast<uint64_t>(runInfo.gS1Idx) * constInfo.mBaseSize * constInfo.headDim;
            weightsCoreOffset = qPrefix * constInfo.qHeadNum + runInfo.n2Idx * constInfo.gSize;
            indiceOutCoreOffset =
                qPrefix * constInfo.kHeadNum * constInfo.sparseCount + runInfo.n2Idx * constInfo.sparseCount;
        }
        runInfo.tensorQueryOffset = queryCoreOffset;
        runInfo.tensorWeightsOffset = weightsCoreOffset;
        runInfo.indiceOutOffset = indiceOutCoreOffset;
    }

    __aicore__ inline void ProcessInvalid()
    {
        if ASCEND_IS_AIV {
            const uint32_t aivCoreNum = GetBlockNum() * 2;
            const uint64_t totalRows = constInfo.tSize != 0 ? constInfo.tSize : constInfo.batchSize * constInfo.qSeqSize;
            const uint64_t totalOutputSize = totalRows * constInfo.kHeadNum * constInfo.sparseCount;
            const uint64_t singleCoreSize =
                QLICommon::Align((totalOutputSize + aivCoreNum - 1) / aivCoreNum,
                                 static_cast<uint64_t>(GM_ALIGN_BYTES / sizeof(OUT_T)));
            const uint64_t baseSize = singleCoreSize * tmpBlockIdx;
            if (baseSize < totalOutputSize) {
                const uint64_t dealSize =
                    (baseSize + singleCoreSize <= totalOutputSize) ? singleCoreSize : totalOutputSize - baseSize;
                GlobalTensor<OUT_T> output = indiceOutGm[baseSize];
                InitGlobalMemory(output, dealSize, constInfo.INVALID_IDX);
            }
        }
    }

    // Standard double-buffered AIC/AIV pipeline with PIPE_MTE2 score credit return on ALL drain paths.
    __aicore__ inline void ProcessBaseBlockBase(uint32_t loop, uint32_t s2LoopIdx, RunInfo runInfo[TASK_CACHE_SIZE],
                                                uint32_t jump = 0)
    {
        const uint32_t curTaskId = loop % TASK_CACHE_SIZE;
        RunInfo& curRunInfo = runInfo[curTaskId];
        RunInfo& lastRunInfo = runInfo[1 - curTaskId];
        CalcRunInfoBase(loop, s2LoopIdx, curRunInfo, jump);

        if (curRunInfo.isValid) {
            if ASCEND_IS_AIC {
                if (curRunInfo.isFirstS2InnerLoop) {
                    CrossCoreWaitFlag(constInfo.syncV0C1);
                }
                CrossCoreWaitFlag(constInfo.syncV1C1);
                matmulService.ComputeMm1(curRunInfo);
                CrossCoreSetFlag<ConstInfo::FIA_SYNC_MODE2, PIPE_FIX>(constInfo.syncC1V1);
                if (curRunInfo.isLastS2InnerLoop) {
                    CrossCoreSetFlag<ConstInfo::FIA_SYNC_MODE2, PIPE_FIX>(constInfo.syncC1V0);
                }
            } else {
                if (curRunInfo.isFirstS2InnerLoop) {
                    CrossCoreWaitFlag(constInfo.syncC1V0);
                    vectorService.ProcessVec0(curRunInfo);
                    CrossCoreSetFlag<ConstInfo::FIA_SYNC_MODE2, PIPE_MTE3>(constInfo.syncV0C1);
                }
            }
        }
        if (lastRunInfo.isValid) {
            if ASCEND_IS_AIV {
                CrossCoreWaitFlag(constInfo.syncC1V1);
                vectorService.ProcessVec1(lastRunInfo);
                CrossCoreSetFlag<ConstInfo::FIA_SYNC_MODE2, PIPE_MTE2>(constInfo.syncV1C1);
            }
            lastRunInfo.isValid = false;
        }
    }

    // Keep the final tile drain for a trailing empty request out of the hot loop.
    __aicore__ __attribute__((noinline)) void DrainBeforeEmpty(const RunInfo& last)
    {
        CrossCoreWaitFlag(constInfo.syncC1V1);
        vectorService.ProcessVec1(last);
        CrossCoreSetFlag<ConstInfo::FIA_SYNC_MODE2, PIPE_MTE2>(constInfo.syncV1C1);
    }

    template <bool SkipEmpty = false, uint32_t Mm1RingDepth = WS_DOUBLE>
    __aicore__ inline void ProcessMainBase()
    {
        if (aiCoreIdx >= usedCoreNum) {
            return;
        }
        if ASCEND_IS_AIV {
            for (uint32_t c = 0; c < Mm1RingDepth; ++c) {
                CrossCoreSetFlag<ConstInfo::FIA_SYNC_MODE2, PIPE_MTE2>(constInfo.syncV1C1);
            }
        } else {
            matmulService.AllocEventID();
            CrossCoreSetFlag<ConstInfo::FIA_SYNC_MODE2, PIPE_FIX>(constInfo.syncC1V0);
            CrossCoreSetFlag<ConstInfo::FIA_SYNC_MODE2, PIPE_FIX>(constInfo.syncC1V0);
        }

        RunInfo runInfo[TASK_CACHE_SIZE];
        uint32_t gloop = 0;
        for (uint32_t bN2LoopIdx = splitCoreInfo.bN2Start; bN2LoopIdx <= splitCoreInfo.bN2End; ++bN2LoopIdx) {
            CalcGS1LoopParams(bN2LoopIdx);
            if (tempLoopInfo.curActSeqLenIsZero) {
                if constexpr (SkipEmpty) {
                    // Known ranges exclude empty requests. Their output has a separate owner.
                    continue;
                }
                DealActSeqLenIsZero(tempLoopInfo.bIdx, tempLoopInfo.n2Idx, 0U);
                if ASCEND_IS_AIV {
                    if (bN2LoopIdx == splitCoreInfo.bN2End && gloop > 0) {
                        DrainBeforeEmpty(runInfo[1 - gloop % TASK_CACHE_SIZE]);
                    }
                }
                continue;
            }
            for (uint32_t gS1LoopIdx = splitCoreInfo.gS1Start; gS1LoopIdx <= tempLoopInfo.gS1LoopEnd; ++gS1LoopIdx) {
                CalcS2LoopParamsBase(bN2LoopIdx, gS1LoopIdx);
                const bool isEnd = (bN2LoopIdx == splitCoreInfo.bN2End) && (gS1LoopIdx == splitCoreInfo.gS1End);
                const uint32_t extraLoop = isEnd ? (TASK_CACHE_SIZE - 1) : 0;
                for (uint32_t s2LoopIdx = splitCoreInfo.s2Start; s2LoopIdx <= tempLoopInfo.s2LoopEnd + extraLoop;
                     ++s2LoopIdx) {
                    ProcessBaseBlockBase(gloop++, s2LoopIdx, runInfo);
                }
                splitCoreInfo.s2Start = 0;
            }
            splitCoreInfo.gS1Start = 0;
        }

        if ASCEND_IS_AIV {
            CrossCoreWaitFlag(constInfo.syncC1V0);
            CrossCoreWaitFlag(constInfo.syncC1V0);
        } else {
            matmulService.FreeEventID();
            for (uint32_t c = 0; c < Mm1RingDepth; ++c) {
                CrossCoreWaitFlag(constInfo.syncV1C1);
            }
        }
    }

    CubeSvc matmulService;
    VecSvc vectorService;
    TPipe* pipe = nullptr;

    uint64_t queryCoreOffset = 0ULL;
    uint64_t weightsCoreOffset = 0ULL;
    uint64_t indiceOutCoreOffset = 0ULL;

    GlobalTensor<Q_T> queryGm;
    GlobalTensor<K_T> keyGm;
    GlobalTensor<half> weightsGm;
    GlobalTensor<int32_t> indiceOutGm;
    GlobalTensor<int32_t> blockTableGm;
    GlobalTensor<uint32_t> actualSeqLengthsGmQ;
    GlobalTensor<uint32_t> actualSeqLengthsGm;

    uint32_t tmpBlockIdx = 0U;
    uint32_t aiCoreIdx = 0U;
    uint32_t usedCoreNum = 0U;

    TempLoopInfo tempLoopInfo{};
    ConstInfo constInfo{};
    SplitCoreInfo splitCoreInfo{};
};

} // namespace QLIKernel

#endif // QUANT_LIGHTNING_INDEXER_SCHEDULE_BASE_H
