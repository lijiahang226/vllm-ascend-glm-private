/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QUANT_LIGHTNING_INDEXER_VECTOR_BASE_H
#define QUANT_LIGHTNING_INDEXER_VECTOR_BASE_H

#include "kernel_operator.h"
#include "quant_lightning_indexer_common.h"
#include "quant_lightning_indexer_vector_primitives.h"

namespace QLIKernel {

using namespace AscendC;
using namespace QLICommon;

template <typename QLIT>
class QLIVectorBase {
public:
    using MM1_OUT_T = float;

    __aicore__ inline void InitParamsBase(const ConstInfo& constInfo)
    {
        constInfo_ = constInfo;
        blockS2StartIdx_ = 0;
        gSize_ = static_cast<int32_t>(constInfo.gSize);
        qHeadNum_ = static_cast<int32_t>(constInfo.qHeadNum);
        s1BaseSize_ = static_cast<int32_t>(constInfo.s1BaseSize);
        s2BaseSize_ = static_cast<int32_t>(constInfo.s2BaseSize);
        kCacheBlockSize_ = static_cast<int32_t>(constInfo.kCacheBlockSize);
        maxBlockNumPerBatch_ = static_cast<int32_t>(constInfo.maxBlockNumPerBatch);
        blockId_ = static_cast<int32_t>(GetBlockIdx());
    }

    __aicore__ inline void InitVecInputTensor(GlobalTensor<half> weightsGmIn, GlobalTensor<half> qScaleGmIn,
                                              GlobalTensor<half> kScaleGmIn, GlobalTensor<int32_t> indiceOutGmIn,
                                              GlobalTensor<int32_t> blockTableGmIn)
    {
        weightsGm = weightsGmIn;
        qScaleGm = qScaleGmIn;
        kScaleGm = kScaleGmIn;
        indiceOutGm = indiceOutGmIn;
        blockTableGm = blockTableGmIn;
    }

    __aicore__ inline void InitVecWorkspaceTensor(GlobalTensor<half> vec0OutGmIn, GlobalTensor<MM1_OUT_T> mm1ResGmIn,
                                                  GlobalTensor<float> vec1ResGmIn, GlobalTensor<int64_t> vec1ParamGmIn)
    {
        vec0OutGm = vec0OutGmIn;
        mm1ResGm = mm1ResGmIn;
        vec1ResGm = vec1ResGmIn;
        vec1ParamGm = vec1ParamGmIn;
    }

    __aicore__ inline void InitLDBuffers(TPipe* pipe)
    {
        pipe->Reset();
        pipe->InitBuffer(ldToBeMrgBuf_, BASE_TOPK_VALUE_IDX_SIZE * mrgListNum_ * sizeof(float));
        pipe->InitBuffer(ldTmpBuf_, BASE_TOPK_VALUE_IDX_SIZE * mrgListNum_ * sizeof(float));
        pipe->InitBuffer(ldOutValueBuf_, BASE_TOPK * sizeof(float));
        pipe->InitBuffer(ldOutIdxBuf_, BASE_TOPK * sizeof(int32_t));
    }

    __aicore__ inline void CleanInvalidOutput(int64_t invalidS1offset)
    {
        LocalTensor<float> valueULocal = outQueue_.AllocTensor<float>();
        LocalTensor<int32_t> idxULocal = valueULocal.template ReinterpretCast<int32_t>();
        Duplicate(idxULocal, constInfo_.INVALID_IDX, static_cast<int32_t>(constInfo_.sparseCount));
        outQueue_.EnQue<float>(valueULocal);
        valueULocal = outQueue_.DeQue<float>();
        QLIVecOps::CopyOut(indiceOutGm[invalidS1offset], idxULocal, static_cast<int64_t>(constInfo_.sparseCount));
        outQueue_.FreeTensor(valueULocal);
    }

    __aicore__ inline void InitLdParamsSentinel()
    {
        LocalTensor<float> tmpBuff = outQueue_.AllocTensor<float>();
        Duplicate(tmpBuff.template ReinterpretCast<int32_t>(), -1, 2 * (s1BaseSize_ / 2) * static_cast<int32_t>(paramNum_) * 2);
        outQueue_.EnQue<float>(tmpBuff);
        tmpBuff = outQueue_.DeQue<float>();
        const int64_t wsInfoOffset = (blockId_ / 2) * s1BaseSize_ * 2 * static_cast<int64_t>(paramNum_) +
                                     (blockId_ % 2) * (s1BaseSize_ / 2) * 2 * static_cast<int64_t>(paramNum_);
        DataCopyPad(vec1ParamGm[wsInfoOffset], tmpBuff.template ReinterpretCast<int64_t>(),
                    {1, static_cast<uint16_t>((s1BaseSize_ / 2) * 2 * paramNum_ * sizeof(int64_t)), 0, 0});
        outQueue_.FreeTensor(tmpBuff);
    }

    template <bool PACKED_FOUR_ROWS, bool PACKED_TWO_ROWS = false>
    __aicore__ inline void ProcessVec0Base(const RunInfo& info, bool packFourRows = PACKED_FOUR_ROWS,
                                           bool packTwoRows = PACKED_TWO_ROWS)
    {
        if (blockId_ % 2 != 0) {
            return;
        }
        const int32_t cuBaseS1Idx = static_cast<int32_t>(info.gS1Idx) * s1BaseSize_;
        const int64_t vec0OutGmOffset = (info.loop % 2) * (static_cast<int64_t>(s1BaseSize_) * gSize_ * BLOCK_CUBE);
        const int64_t weightGmOffset = static_cast<int64_t>(info.tensorWeightsOffset) + static_cast<int64_t>(cuBaseS1Idx) * qHeadNum_;
        const int32_t cuS1ProcNum =
            cuBaseS1Idx + s1BaseSize_ > static_cast<int32_t>(info.actS1Size)
                ? static_cast<int32_t>(info.actS1Size) % s1BaseSize_
                : s1BaseSize_;
        const int32_t cuProcEleNum = static_cast<int32_t>(QLICommon::Align(static_cast<uint32_t>(cuS1ProcNum * gSize_), 32U));

        LocalTensor<half> inWeightsUb = inQueue_.AllocTensor<half>();
        LocalTensor<half> inQScaleUb = inWeightsUb[cuProcEleNum];
        DataCopyPadExtParams<half> padParams{false, 0, 0, 0};
        DataCopyExtParams copyInParams;
        copyInParams.blockCount = 1;
        copyInParams.blockLen = static_cast<uint32_t>(cuS1ProcNum * gSize_ * sizeof(half));
        copyInParams.srcStride = 0;
        copyInParams.dstStride = 0;
        copyInParams.rsv = 0;
        DataCopyPad(inWeightsUb, weightsGm[weightGmOffset], copyInParams, padParams);
        DataCopyPad(inQScaleUb, qScaleGm[weightGmOffset], copyInParams, padParams);

        inQueue_.EnQue<half>(inWeightsUb);
        inWeightsUb = inQueue_.DeQue<half>();
        Mul(inWeightsUb, inWeightsUb, inQScaleUb, cuProcEleNum);
        PipeBarrier<PIPE_V>();

        LocalTensor<half> resUb = outQueue_.AllocTensor<half>();
        if constexpr (PACKED_FOUR_ROWS) {
            (void)packTwoRows;
            if (packFourRows) {
                constexpr uint32_t rowElements = 32 * 16;
                constexpr uint64_t masks[4] = {0xFFFEFFFEFFFEFFFEULL, 0xFFFDFFFDFFFDFFFDULL,
                                               0xFFFBFFFBFFFBFFFBULL, 0xFFF7FFF7FFF7FFF7ULL};
                Brcb(resUb, inWeightsUb, 16, {1, 8});
                PipeBarrier<PIPE_V>();
                for (uint32_t row = 0; row < 4; ++row) {
                    uint64_t mask[2] = {masks[row], masks[row]};
                    Duplicate(resUb[row * rowElements], static_cast<half>(0), mask, 4, 1, 8);
                }
            } else {
                Brcb(resUb, inWeightsUb, static_cast<uint8_t>(cuProcEleNum / 8), {1, 8});
            }
        } else if constexpr (PACKED_TWO_ROWS) {
            (void)packFourRows;
            if (packTwoRows) {
                constexpr uint32_t rowElements = 32 * 16;
                Brcb(resUb, inWeightsUb, static_cast<uint8_t>(cuProcEleNum / 8), {1, 8});
                PipeBarrier<PIPE_V>();
                for (uint32_t row = 0; row < static_cast<uint32_t>(cuS1ProcNum); ++row) {
                    const uint64_t m = (row & 1U) == 0U ? 0xFFFEFFFEFFFEFFFEULL : 0xFFFDFFFDFFFDFFFDULL;
                    uint64_t mask[2] = {m, m};
                    Duplicate(resUb[row * rowElements], static_cast<half>(0), mask, 4, 1, 8);
                }
            } else {
                Brcb(resUb, inWeightsUb, static_cast<uint8_t>(cuProcEleNum / 8), {1, 8});
            }
        } else {
            (void)packFourRows;
            (void)packTwoRows;
            Brcb(resUb, inWeightsUb, static_cast<uint8_t>(cuProcEleNum / 8), {1, 8});
        }
        inQueue_.FreeTensor(inWeightsUb);

        outQueue_.EnQue<half>(resUb);
        resUb = outQueue_.DeQue<half>();
        DataCopyParams copyOutParams;
        copyOutParams.blockCount = 1;
        copyOutParams.blockLen = static_cast<uint16_t>(cuS1ProcNum * gSize_ * BLOCK_CUBE * sizeof(half));
        copyOutParams.srcStride = 0;
        copyOutParams.dstStride = 0;
        DataCopyPad(vec0OutGm[vec0OutGmOffset], resUb, copyOutParams);
        outQueue_.FreeTensor(resUb);
    }

    template <bool COALESCE_RUNS = false>
    __aicore__ inline void GetKeyScale(const RunInfo& runInfo, const LocalTensor<half>& resUb, int64_t batchId,
                                       int64_t startS2, int64_t getLen)
    {
        DataCopyPadExtParams<half> padParams{false, 0, 0, 0};
        DataCopyExtParams copyInParams;
        copyInParams.srcStride = 0;
        copyInParams.dstStride = 0;
        copyInParams.blockCount = 1;
        copyInParams.rsv = 0;

        int32_t startBlockTableIdx = static_cast<int32_t>(startS2 / kCacheBlockSize_);
        const int32_t startBlockTableOffset = static_cast<int32_t>(startS2 % kCacheBlockSize_);
        const int64_t blockTableBatchOffset = batchId * static_cast<int64_t>(maxBlockNumPerBatch_);

        if constexpr (!COALESCE_RUNS) {
            (void)runInfo;
        }
        if constexpr (COALESCE_RUNS) {
            constexpr int32_t pageSize = 128;
            if (runInfo.actS1Size <= 6 && maxBlockNumPerBatch_ > 16 && maxBlockNumPerBatch_ <= 64 &&
                kCacheBlockSize_ == pageSize && constInfo_.keyDequantScaleStride0 == pageSize &&
                startBlockTableOffset == 0 && getLen > pageSize) {
                const int32_t pageCount = static_cast<int32_t>(CeilDiv(getLen, static_cast<int64_t>(pageSize)));
                const int64_t tableStart = blockTableBatchOffset + startBlockTableIdx;
                int32_t firstPage = blockTableGm.GetValue(tableStart);
                int32_t previousPage = firstPage;
                int32_t runStart = 0;
                for (int32_t page = 1; page < pageCount; ++page) {
                    const int32_t nextPage = blockTableGm.GetValue(tableStart + page);
                    if (static_cast<int64_t>(nextPage) != static_cast<int64_t>(previousPage) + 1) {
                        copyInParams.blockLen = static_cast<uint32_t>((page - runStart) * pageSize * sizeof(half));
                        QLIVecOps::SetWaitFlag<HardEvent::S_MTE2>(HardEvent::S_MTE2);
                        DataCopyPad(resUb[runStart * pageSize],
                                    kScaleGm[static_cast<uint64_t>(firstPage) * pageSize], copyInParams, padParams);
                        firstPage = nextPage;
                        runStart = page;
                    }
                    previousPage = nextPage;
                }
                copyInParams.blockLen = static_cast<uint32_t>((getLen - static_cast<int64_t>(runStart) * pageSize) * sizeof(half));
                QLIVecOps::SetWaitFlag<HardEvent::S_MTE2>(HardEvent::S_MTE2);
                DataCopyPad(resUb[runStart * pageSize], kScaleGm[static_cast<uint64_t>(firstPage) * pageSize],
                            copyInParams, padParams);
                return;
            }
        }

        int32_t resUbBaseOffset = 0;
        if (startBlockTableOffset > 0) {
            const int32_t firstPartLen =
                kCacheBlockSize_ - startBlockTableOffset > getLen
                    ? static_cast<int32_t>(getLen)
                    : (kCacheBlockSize_ - startBlockTableOffset);
            copyInParams.blockLen = static_cast<uint32_t>(firstPartLen * sizeof(half));
            const uint64_t blockId =
                static_cast<uint64_t>(blockTableGm.GetValue(blockTableBatchOffset + startBlockTableIdx));
            QLIVecOps::SetWaitFlag<HardEvent::S_MTE2>(HardEvent::S_MTE2);
            DataCopyPad(resUb, kScaleGm[blockId * constInfo_.keyDequantScaleStride0 + startBlockTableOffset],
                        copyInParams, padParams);
            ++startBlockTableIdx;
            getLen -= firstPartLen;
            resUbBaseOffset = firstPartLen;
        }
        const int32_t getLoopNum = static_cast<int32_t>(CeilDiv(getLen, static_cast<int64_t>(kCacheBlockSize_)));
        copyInParams.blockLen = static_cast<uint32_t>(kCacheBlockSize_ * sizeof(half));
        for (int32_t i = 0; i < getLoopNum; ++i) {
            if (i == getLoopNum - 1) {
                copyInParams.blockLen =
                    static_cast<uint32_t>((getLen - static_cast<int64_t>(i) * kCacheBlockSize_) * sizeof(half));
            }
            const uint64_t blockId =
                static_cast<uint64_t>(blockTableGm.GetValue(blockTableBatchOffset + startBlockTableIdx + i));
            QLIVecOps::SetWaitFlag<HardEvent::S_MTE2>(HardEvent::S_MTE2);
            DataCopyPad(resUb[resUbBaseOffset + i * kCacheBlockSize_],
                        kScaleGm[blockId * constInfo_.keyDequantScaleStride0], copyInParams, padParams);
        }
    }

    __aicore__ inline void WriteRowIndices(const LocalTensor<float>& pairs, uint64_t outOffset)
    {
        LocalTensor<uint32_t> idxULocal = outQueue_.AllocTensor<uint32_t>();
        QLIVecOps::ExtractIndex(idxULocal, pairs.template ReinterpretCast<uint32_t>(), BASE_TOPK);
        PipeBarrier<PIPE_V>();
        outQueue_.EnQue<uint32_t>(idxULocal);
        idxULocal = outQueue_.DeQue<uint32_t>();
        QLIVecOps::CopyOut(indiceOutGm[outOffset], idxULocal.template ReinterpretCast<int32_t>(),
                           static_cast<int64_t>(constInfo_.sparseCount));
        outQueue_.FreeTensor(idxULocal);
    }

    template <bool COALESCE_RUNS>
    __aicore__ inline void ProcessBaselineVec1(const RunInfo& info)
    {
        const int32_t cuBaseS1Idx = static_cast<int32_t>(info.gS1Idx) * s1BaseSize_;
        const int32_t cuBaseS2Idx = static_cast<int32_t>(info.s2Idx) * s2BaseSize_;
        int64_t mmGmOffset = (info.loop % 2) * (static_cast<int64_t>(s1BaseSize_) * s2BaseSize_);

        int32_t cuS1BeginIdxPerAiv = cuBaseS1Idx;
        const int32_t cuS1ProcNum =
            cuS1BeginIdxPerAiv + s1BaseSize_ > static_cast<int32_t>(info.actS1Size)
                ? static_cast<int32_t>(info.actS1Size) % s1BaseSize_
                : s1BaseSize_;
        const int32_t cuS1ProcNumPerAiv = (blockId_ % 2 == 0) ? CeilDiv(cuS1ProcNum, 2) : (cuS1ProcNum / 2);
        cuS1BeginIdxPerAiv += (blockId_ % 2) * CeilDiv(cuS1ProcNum, 2);
        mmGmOffset += (blockId_ % 2) * CeilDiv(cuS1ProcNum, 2) * s2BaseSize_;

        if (info.loop != 0 && info.s2Idx == 0) {
            blockS2StartIdx_ = 0;
        } else if (info.loop == 0) {
            blockS2StartIdx_ = info.s2Idx;
        }
        int32_t cuRealAcSeq = static_cast<int32_t>(info.actS2Size);
        if (constInfo_.attenMaskFlag) {
            cuRealAcSeq = static_cast<int32_t>(info.actS2Size) - (static_cast<int32_t>(info.actS1Size) - cuS1BeginIdxPerAiv);
        }
        const uint32_t ldS1Offset = (blockId_ % 2 == 0) ? static_cast<uint32_t>(s1BaseSize_ / 2 - cuS1ProcNumPerAiv) : 0U;

        for (int32_t innerS1Idx = 0; innerS1Idx < cuS1ProcNumPerAiv; ++innerS1Idx) {
            if (constInfo_.attenMaskFlag) {
                cuRealAcSeq += 1;
            }
            const int32_t cuS2Len = cuBaseS2Idx + s2BaseSize_ >= cuRealAcSeq ? cuRealAcSeq - cuBaseS2Idx : s2BaseSize_;
            const int32_t cuS1Idx = cuS1BeginIdxPerAiv + innerS1Idx;
            if (cuRealAcSeq > 0 && cuS2Len > 0) {
                const int32_t cuS2LenVecAlign = CeilDiv(cuS2Len, s2BaseSize_) * s2BaseSize_;
                LocalTensor<float> mmInUb = inQueue_.AllocTensor<float>();
                LocalTensor<float> kScaleUb = mmInUb[cuS2LenVecAlign];
                LocalTensor<half> kScaleTUb = kScaleUb.template ReinterpretCast<half>()[cuS2LenVecAlign];
                DataCopyPadExtParams<float> padParams{false, 0, 0, 0};
                DataCopyExtParams copyInParams{1, static_cast<uint32_t>(cuS2Len * sizeof(float)), 0, 0, 0};
                DataCopyPad(mmInUb, mm1ResGm[mmGmOffset + innerS1Idx * s2BaseSize_], copyInParams, padParams);
                GetKeyScale<COALESCE_RUNS>(info, kScaleTUb, info.bIdx, cuBaseS2Idx, cuS2Len);
                inQueue_.EnQue<float>(mmInUb);
                mmInUb = inQueue_.DeQue<float>();
                Cast(kScaleUb, kScaleTUb, RoundMode::CAST_NONE, cuS2Len);
                PipeBarrier<PIPE_V>();
                Mul(mmInUb, mmInUb, kScaleUb, cuS2Len);
                PipeBarrier<PIPE_V>();

                LocalTensor<float> rolling = globalTopkUb_[innerS1Idx * BASE_TOPK_VALUE_IDX_SIZE];
                const bool firstTile = info.isFirstS2InnerLoop && cuS2LenVecAlign == static_cast<int32_t>(BASE_TOPK);
                LocalTensor<float> work = tmpBuf_.Get<float>();
                LocalTensor<float> sortBuff = firstTile ? rolling : work;
                LocalTensor<float> sortIndiceUb = sortBuff[cuS2LenVecAlign];
                PipeBarrier<PIPE_V>();
                if (cuS2Len < cuS2LenVecAlign) {
                    Duplicate(sortBuff.template ReinterpretCast<int32_t>(), QLIVecOps::NEG_INF, cuS2LenVecAlign);
                    PipeBarrier<PIPE_V>();
                }
                Adds(sortBuff, mmInUb, 0.0f, cuS2Len);
                PipeBarrier<PIPE_V>();
                inQueue_.FreeTensor(mmInUb);

                LocalTensor<int32_t> sortIndiceUbInt = sortIndiceUb.template ReinterpretCast<int32_t>();
                if (cuS2LenVecAlign != cuS2Len) {
                    Duplicate(sortIndiceUbInt, QLIVecOps::INVALID_INDEX, cuS2LenVecAlign);
                    PipeBarrier<PIPE_V>();
                }
                Adds(sortIndiceUbInt, globalTopkIndice_, cuBaseS2Idx, cuS2Len);
                PipeBarrier<PIPE_V>();

                LocalTensor<float> tmpSortBuf = firstTile ? work : sortBuff[2 * cuS2LenVecAlign];
                QLIVecOps::SortAll(sortBuff, tmpSortBuf, sortIndiceUbInt.template ReinterpretCast<uint32_t>(),
                                   cuS2LenVecAlign);
                PipeBarrier<PIPE_V>();
                if (!firstTile) {
                    QLIVecOps::MergeSort(rolling, BASE_TOPK, sortBuff, cuS2LenVecAlign, tmpSortBuf, false);
                    PipeBarrier<PIPE_V>();
                }

                const bool isS2End = cuBaseS2Idx + s2BaseSize_ >= cuRealAcSeq;
                const bool needCopyOutGm = (blockS2StartIdx_ == 0) && isS2End;
                const bool needCopyWsGm = info.isAllLoopEnd || isS2End;
                const uint64_t outOffset =
                    info.indiceOutOffset + static_cast<uint64_t>(cuS1Idx) * constInfo_.sparseCount;
                if (needCopyOutGm) {
                    WriteRowIndices(rolling, outOffset);
                } else if (needCopyWsGm) {
                    LocalTensor<int64_t> paramUb = paramBuf_.Get<int64_t>();
                    PublishLdRecord(rolling, paramUb, ldS1Offset, innerS1Idx, isS2End, outOffset);
                }
            } else if (cuRealAcSeq <= 0) {
                CleanInvalidOutput(static_cast<int64_t>(
                    info.indiceOutOffset + static_cast<uint64_t>(cuS1Idx) * constInfo_.sparseCount));
            }
        }
        if (info.isLastS2InnerLoop) {
            blockS2StartIdx_ = 0;
        }
    }

    __aicore__ inline void PublishLdRecord(const LocalTensor<float>& pairs, LocalTensor<int64_t>& paramUb,
                                           uint32_t ldS1Offset, int32_t innerS1Idx, bool isS2End, uint64_t outOffset)
    {
        int64_t wsOffset =
            (blockId_ / 2) * static_cast<int64_t>(s1BaseSize_) * 2 * BASE_TOPK_VALUE_IDX_SIZE +
            (blockId_ % 2) * static_cast<int64_t>(s1BaseSize_ / 2) * 2 * BASE_TOPK_VALUE_IDX_SIZE +
            static_cast<int64_t>(ldS1Offset + innerS1Idx) * 2 * BASE_TOPK_VALUE_IDX_SIZE;
        int64_t wsInfoOffset =
            (blockId_ / 2) * static_cast<int64_t>(s1BaseSize_) * 2 * paramNum_ +
            (blockId_ % 2) * static_cast<int64_t>(s1BaseSize_ / 2) * 2 * paramNum_ +
            static_cast<int64_t>(ldS1Offset + innerS1Idx) * 2 * paramNum_;
        QLIVecOps::SetWaitFlag<HardEvent::MTE3_S>(HardEvent::MTE3_S);
        paramUb.SetValue(0, static_cast<int64_t>(1));
        paramUb.SetValue(4, static_cast<int64_t>(isS2End));
        paramUb.SetValue(8, static_cast<int64_t>(outOffset));
        if (blockS2StartIdx_ == 0) {
            wsInfoOffset += paramNum_;
            wsOffset += BASE_TOPK_VALUE_IDX_SIZE;
        }
        QLIVecOps::SetWaitFlag<HardEvent::S_MTE3>(HardEvent::S_MTE3);
        QLIVecOps::CopyOut(vec1ParamGm[wsInfoOffset], paramUb, LD_PARAM_NUM);
        QLIVecOps::SetWaitFlag<HardEvent::V_MTE3>(HardEvent::V_MTE3);
        QLIVecOps::CopyOut(vec1ResGm[wsOffset], pairs, BASE_TOPK_VALUE_IDX_SIZE);
        QLIVecOps::SetWaitFlag<HardEvent::MTE3_V>(HardEvent::MTE3_V);
    }

    __aicore__ inline void MergeLdRow(int32_t curCubeId, uint32_t innerS1Idx)
    {
        LocalTensor<float> curValueIdxUb = ldToBeMrgBuf_.Get<float>();
        LocalTensor<float> tmpUb = ldTmpBuf_.Get<float>();
        int32_t tmpCubeId = curCubeId;
        uint32_t accListNum = 0;
        int64_t valueOffset = 0;
        int64_t wsOffset = static_cast<int64_t>(tmpCubeId) * s1BaseSize_ * 2 * BASE_TOPK_VALUE_IDX_SIZE +
                           static_cast<int64_t>(innerS1Idx) * 2 * BASE_TOPK_VALUE_IDX_SIZE +
                           BASE_TOPK_VALUE_IDX_SIZE;
        QLIVecOps::SetWaitFlag<HardEvent::V_MTE2>(HardEvent::V_MTE2);
        QLIVecOps::SetWaitFlag<HardEvent::S_MTE2>(HardEvent::S_MTE2);
        DataCopyPad(curValueIdxUb, vec1ResGm[wsOffset],
                    {1, static_cast<uint16_t>(BASE_TOPK_VALUE_IDX_SIZE * sizeof(int32_t)), 0, 0},
                    {true, 0, 0, 0});
        ++accListNum;
        valueOffset += BASE_TOPK_VALUE_IDX_SIZE;

        ++tmpCubeId;
        int64_t wsInfoOffset = static_cast<int64_t>(tmpCubeId) * s1BaseSize_ * 2 * paramNum_ +
                               static_cast<int64_t>(innerS1Idx) * 2 * paramNum_;
        int64_t needFd = vec1ParamGm.GetValue(wsInfoOffset);
        int64_t isS2End = vec1ParamGm.GetValue(wsInfoOffset + 4);
        const int64_t outOffset = vec1ParamGm.GetValue(wsInfoOffset + 8);
        LocalTensor<float> mergedResult = curValueIdxUb;
        bool merged = false;

        while (needFd == 1) {
            wsOffset = static_cast<int64_t>(tmpCubeId) * s1BaseSize_ * 2 * BASE_TOPK_VALUE_IDX_SIZE +
                       static_cast<int64_t>(innerS1Idx) * 2 * BASE_TOPK_VALUE_IDX_SIZE;
            QLIVecOps::SetWaitFlag<HardEvent::V_MTE2>(HardEvent::V_MTE2);
            QLIVecOps::SetWaitFlag<HardEvent::S_MTE2>(HardEvent::S_MTE2);
            DataCopyPad(curValueIdxUb[valueOffset], vec1ResGm[wsOffset],
                        {1, static_cast<uint16_t>(BASE_TOPK_VALUE_IDX_SIZE * sizeof(int32_t)), 0, 0},
                        {true, 0, 0, 0});
            valueOffset += BASE_TOPK_VALUE_IDX_SIZE;
            ++accListNum;

            if (accListNum == mrgListNum_) {
                MrgSort4Info params;
                params.elementLengths[0] = BASE_TOPK;
                params.elementLengths[1] = BASE_TOPK;
                params.elementLengths[2] = BASE_TOPK;
                params.elementLengths[3] = BASE_TOPK;
                params.ifExhaustedSuspension = true;
                params.validBit = 0b1111;
                params.repeatTimes = 1;
                MrgSortSrcList<float> srcList;
                srcList.src1 = curValueIdxUb[0];
                srcList.src2 = curValueIdxUb[BASE_TOPK_VALUE_IDX_SIZE];
                srcList.src3 = curValueIdxUb[2 * BASE_TOPK_VALUE_IDX_SIZE];
                srcList.src4 = curValueIdxUb[3 * BASE_TOPK_VALUE_IDX_SIZE];
                QLIVecOps::SetWaitFlag<HardEvent::MTE2_V>(HardEvent::MTE2_V);
                MrgSort(tmpUb, srcList, params);
                PipeBarrier<PIPE_V>();
                mergedResult = tmpUb;
                merged = true;
                accListNum = 1;
                if (isS2End == 1) {
                    break;
                }
                DataCopy(curValueIdxUb, tmpUb, BASE_TOPK_VALUE_IDX_SIZE);
                PipeBarrier<PIPE_V>();
                valueOffset = BASE_TOPK_VALUE_IDX_SIZE;
            }
            if (isS2End == 1) {
                break;
            }
            ++tmpCubeId;
            wsInfoOffset = static_cast<int64_t>(tmpCubeId) * s1BaseSize_ * 2 * paramNum_ +
                           static_cast<int64_t>(innerS1Idx) * 2 * paramNum_;
            needFd = vec1ParamGm.GetValue(wsInfoOffset);
            isS2End = vec1ParamGm.GetValue(wsInfoOffset + 4);
        }

        if (accListNum != 1) {
            MrgSort4Info params;
            params.elementLengths[0] = BASE_TOPK;
            params.elementLengths[1] = BASE_TOPK;
            params.elementLengths[2] = BASE_TOPK;
            params.elementLengths[3] = BASE_TOPK;
            params.ifExhaustedSuspension = true;
            params.validBit = static_cast<uint8_t>((1U << accListNum) - 1U);
            params.repeatTimes = 1;
            MrgSortSrcList<float> srcList;
            srcList.src1 = curValueIdxUb[0];
            srcList.src2 = curValueIdxUb[BASE_TOPK_VALUE_IDX_SIZE];
            srcList.src3 = curValueIdxUb[2 * BASE_TOPK_VALUE_IDX_SIZE];
            srcList.src4 = curValueIdxUb[3 * BASE_TOPK_VALUE_IDX_SIZE];
            QLIVecOps::SetWaitFlag<HardEvent::MTE2_V>(HardEvent::MTE2_V);
            MrgSort(tmpUb, srcList, params);
            PipeBarrier<PIPE_V>();
            mergedResult = tmpUb;
            merged = true;
        }
        if (!merged) {
            QLIVecOps::SetWaitFlag<HardEvent::MTE2_V>(HardEvent::MTE2_V);
        }

        LocalTensor<uint32_t> outIdxUb = ldOutIdxBuf_.Get<uint32_t>();
        QLIVecOps::ExtractIndex(outIdxUb, mergedResult.template ReinterpretCast<uint32_t>(), BASE_TOPK);
        QLIVecOps::SetWaitFlag<HardEvent::V_MTE3>(HardEvent::V_MTE3);
        QLIVecOps::SetWaitFlag<HardEvent::S_MTE3>(HardEvent::S_MTE3);
        DataCopyPad(indiceOutGm[outOffset], outIdxUb.template ReinterpretCast<int32_t>(),
                    {1, static_cast<uint16_t>(constInfo_.sparseCount * sizeof(int32_t)), 0, 0});
        QLIVecOps::SetWaitFlag<HardEvent::MTE3_V>(HardEvent::MTE3_V);
    }

    __aicore__ inline void ProcessLDBase()
    {
        const int32_t curCubeId = blockId_ / 2;
        uint32_t s1LdStartIdx = 0;
        uint32_t s1ProcNum = 0;
        const uint64_t paramGmCoreOffset = static_cast<uint64_t>(curCubeId) * s1BaseSize_ * 2 * paramNum_;
        for (uint32_t innerS1Idx = 0; innerS1Idx < static_cast<uint32_t>(s1BaseSize_); ++innerS1Idx) {
            if (vec1ParamGm.GetValue(paramGmCoreOffset + innerS1Idx * 2 * paramNum_ + paramNum_) == 1) {
                s1LdStartIdx = (s1ProcNum == 0) ? innerS1Idx : s1LdStartIdx;
                ++s1ProcNum;
            }
        }
        if (s1ProcNum == 0) {
            return;
        }

        uint32_t s1VecNum = CeilDiv(s1ProcNum, 2U);
        if (blockId_ % 2 == 1) {
            s1LdStartIdx += s1VecNum;
            s1VecNum = s1ProcNum - s1VecNum;
        }

        for (uint32_t innerS1Idx = s1LdStartIdx; innerS1Idx < s1LdStartIdx + s1VecNum; ++innerS1Idx) {
            MergeLdRow(curCubeId, innerS1Idx);
        }
    }

protected:
    GlobalTensor<MM1_OUT_T> mm1ResGm;
    GlobalTensor<float> vec1ResGm;
    GlobalTensor<int64_t> vec1ParamGm;
    GlobalTensor<half> weightsGm;
    GlobalTensor<half> qScaleGm;
    GlobalTensor<half> kScaleGm;
    GlobalTensor<half> vec0OutGm;
    GlobalTensor<int32_t> indiceOutGm;
    GlobalTensor<int32_t> blockTableGm;

    TQue<QuePosition::VECIN, 1> inQueue_;
    TQue<QuePosition::VECOUT, 1> outQueue_;

    TBuf<TPosition::VECCALC> sortOutBuf_;
    TBuf<TPosition::VECCALC> indexBuf_;
    TBuf<TPosition::VECCALC> paramBuf_;
    TBuf<TPosition::VECCALC> tmpBuf_;

    TBuf<> ldToBeMrgBuf_;
    TBuf<> ldTmpBuf_;
    TBuf<> ldOutValueBuf_;
    TBuf<> ldOutIdxBuf_;

    LocalTensor<int32_t> globalTopkIndice_;
    LocalTensor<float> globalTopkUb_;

    int32_t blockId_ = -1;
    int64_t blockS2StartIdx_ = 0;
    int32_t gSize_ = 0;
    int32_t qHeadNum_ = 0;
    int32_t s1BaseSize_ = 0;
    int32_t s2BaseSize_ = 0;
    int32_t kCacheBlockSize_ = 0;
    int32_t maxBlockNumPerBatch_ = 0;
    uint32_t mrgListNum_ = 4;
    uint32_t paramNum_ = LD_PARAM_NUM;
    ConstInfo constInfo_{};
};

} // namespace QLIKernel

#endif // QUANT_LIGHTNING_INDEXER_VECTOR_BASE_H
