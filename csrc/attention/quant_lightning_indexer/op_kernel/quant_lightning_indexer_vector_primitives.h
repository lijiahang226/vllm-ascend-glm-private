/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QUANT_LIGHTNING_INDEXER_VECTOR_PRIMITIVES_H
#define QUANT_LIGHTNING_INDEXER_VECTOR_PRIMITIVES_H

#include "kernel_operator.h"

namespace QLIVecOps {

constexpr int32_t NEG_INF = static_cast<int32_t>(0xFF800000U);
constexpr int32_t INVALID_INDEX = -1;
constexpr uint8_t VEC_REPEAT_MAX = 255;
constexpr uint8_t B32_VEC_ELM_NUM = 64;
constexpr uint8_t B32_VEC_REPEAT_STRIDE = 8;
constexpr uint64_t VEC_REPEAT_BYTES = 256;
constexpr int32_t CONST_TWO = 2;
constexpr int64_t VALUE_AND_INDEX_NUM = 2;
constexpr int64_t BLOCK_BYTES = 32;
constexpr int64_t MRG_QUE_1 = 1;
constexpr int64_t MRG_QUE_2 = 2;
constexpr int64_t MRG_QUE_3 = 3;
constexpr int64_t MRG_BLOCK_2 = 2;
constexpr int64_t MRG_BLOCK_3 = 3;
constexpr int64_t MRG_BLOCK_4 = 4;

template <AscendC::HardEvent event>
__aicore__ inline void SetWaitFlag(AscendC::HardEvent evt)
{
    event_t eventId = static_cast<event_t>(GetTPipePtr()->FetchEventID(evt));
    AscendC::SetFlag<event>(eventId);
    AscendC::WaitFlag<event>(eventId);
}

template <typename T>
__aicore__ inline void CopyOut(const AscendC::GlobalTensor<T>& dstGm, const AscendC::LocalTensor<T>& srcUb,
                               int64_t copyCount)
{
    AscendC::DataCopyParams params;
    params.blockCount = 1;
    params.blockLen = static_cast<uint16_t>(copyCount * sizeof(T));
    params.srcStride = 0;
    params.dstStride = 0;
    AscendC::DataCopyPad(dstGm, srcUb, params);
}

// Initializes eleNum (multiple of 64) words to interleaved (-inf, -1) pairs.
__aicore__ inline void InitSortOutBuf(const AscendC::LocalTensor<float>& src, int64_t eleNum)
{
    uint64_t mask1[2] = {0x5555555555555555ULL, 0};
    uint64_t mask0[2] = {0xaaaaaaaaaaaaaaaaULL, 0};
    int64_t repeatNum = eleNum / B32_VEC_ELM_NUM;
    int64_t forLoop = repeatNum / VEC_REPEAT_MAX;
    int64_t forRemain = repeatNum % VEC_REPEAT_MAX;
    for (int64_t i = 0; i < forLoop; ++i) {
        AscendC::Duplicate(src.template ReinterpretCast<int32_t>()[i * VEC_REPEAT_MAX * B32_VEC_ELM_NUM], NEG_INF,
                           mask1, VEC_REPEAT_MAX, 1, B32_VEC_REPEAT_STRIDE);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Duplicate(src.template ReinterpretCast<int32_t>()[i * VEC_REPEAT_MAX * B32_VEC_ELM_NUM],
                           INVALID_INDEX, mask0, VEC_REPEAT_MAX, 1, B32_VEC_REPEAT_STRIDE);
    }
    if (forRemain > 0) {
        AscendC::Duplicate(src.template ReinterpretCast<int32_t>()[forLoop * VEC_REPEAT_MAX * B32_VEC_ELM_NUM],
                           NEG_INF, mask1, static_cast<uint8_t>(forRemain), 1, B32_VEC_REPEAT_STRIDE);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Duplicate(src.template ReinterpretCast<int32_t>()[forLoop * VEC_REPEAT_MAX * B32_VEC_ELM_NUM],
                           INVALID_INDEX, mask0, static_cast<uint8_t>(forRemain), 1, B32_VEC_REPEAT_STRIDE);
    }
    AscendC::PipeBarrier<PIPE_V>();
}

__aicore__ inline void SortAll(AscendC::LocalTensor<float>& src, AscendC::LocalTensor<float>& tmp,
                               const AscendC::LocalTensor<uint32_t>& indices, int64_t logitsNum)
{
    int64_t sort32Repeats = logitsNum / BLOCK_BYTES;
    AscendC::Sort32(tmp, src, indices, static_cast<uint32_t>(sort32Repeats));
    AscendC::PipeBarrier<PIPE_V>();

    int64_t mrgGroups = sort32Repeats;
    int64_t mrgElements = BLOCK_BYTES;
    int64_t i = 0;
    AscendC::LocalTensor<float> srcTensor;
    AscendC::LocalTensor<float> dstTensor;
    while (true) {
        if (i % CONST_TWO == 0) {
            srcTensor = tmp;
            dstTensor = src;
        } else {
            srcTensor = src;
            dstTensor = tmp;
        }
        AscendC::MrgSort4Info params;
        params.elementLengths[0] = static_cast<uint16_t>(mrgElements);
        params.elementLengths[MRG_QUE_1] = static_cast<uint16_t>(mrgElements);
        params.elementLengths[MRG_QUE_2] = static_cast<uint16_t>(mrgElements);
        params.elementLengths[MRG_QUE_3] = static_cast<uint16_t>(mrgElements);
        params.ifExhaustedSuspension = false;
        params.validBit = 0b1111;

        AscendC::MrgSortSrcList<float> srcList;
        srcList.src1 = srcTensor[0];
        srcList.src2 = srcTensor[MRG_QUE_1 * VALUE_AND_INDEX_NUM * mrgElements];
        srcList.src3 = srcTensor[MRG_QUE_2 * VALUE_AND_INDEX_NUM * mrgElements];
        srcList.src4 = srcTensor[MRG_QUE_3 * VALUE_AND_INDEX_NUM * mrgElements];
        if (mrgGroups <= MRG_BLOCK_4) {
            params.repeatTimes = 1;
            if (mrgGroups == 1) {
                break;
            } else if (mrgGroups == MRG_BLOCK_2) {
                params.validBit = 0b0011;
            } else if (mrgGroups == MRG_BLOCK_3) {
                params.validBit = 0b0111;
            }
            AscendC::MrgSort<float>(dstTensor, srcList, params);
            i += 1;
            AscendC::PipeBarrier<PIPE_V>();
            break;
        } else {
            params.repeatTimes = static_cast<uint8_t>(mrgGroups / MRG_BLOCK_4);
            AscendC::MrgSort<float>(dstTensor, srcList, params);
            i += 1;
            mrgElements = mrgElements * MRG_BLOCK_4;
            mrgGroups = mrgGroups / MRG_BLOCK_4;
        }
        AscendC::PipeBarrier<PIPE_V>();
    }
    if (i % CONST_TWO == 0) {
        AscendC::DataCopy(src, tmp, static_cast<uint32_t>(logitsNum * VALUE_AND_INDEX_NUM));
        AscendC::PipeBarrier<PIPE_V>();
    }
}

__aicore__ inline void MergeToFree(const AscendC::LocalTensor<float>& mrgDst, int32_t mrgDstNum,
                                   AscendC::LocalTensor<float>& mrgSrc, int32_t mrgSrcNum,
                                   AscendC::LocalTensor<float>& tmpTensor, bool allowEarlyStop)
{
    AscendC::MrgSort4Info params;
    params.elementLengths[0] = static_cast<uint16_t>(mrgSrcNum);
    params.elementLengths[1] = static_cast<uint16_t>(mrgDstNum);
    params.ifExhaustedSuspension = allowEarlyStop && (mrgSrcNum == mrgDstNum);
    params.validBit = 0b0011;
    params.repeatTimes = 1;

    AscendC::MrgSortSrcList<float> srcList;
    srcList.src1 = mrgSrc;
    srcList.src2 = mrgDst;

    AscendC::MrgSort<float>(tmpTensor, srcList, params);
    AscendC::PipeBarrier<PIPE_V>();
}

__aicore__ inline void MergeSort(const AscendC::LocalTensor<float>& mrgDst, int32_t mrgDstNum,
                                 AscendC::LocalTensor<float>& mrgSrc, int32_t mrgSrcNum,
                                 AscendC::LocalTensor<float>& tmpTensor, bool allowEarlyStop)
{
    MergeToFree(mrgDst, mrgDstNum, mrgSrc, mrgSrcNum, tmpTensor, allowEarlyStop);
    AscendC::DataCopy(mrgDst, tmpTensor, static_cast<uint32_t>(mrgDstNum * VALUE_AND_INDEX_NUM));
    AscendC::PipeBarrier<PIPE_V>();
}

__aicore__ inline void MergeFourRuns(AscendC::LocalTensor<float> dst, AscendC::LocalTensor<float> src,
                                     uint16_t run, uint8_t repeats)
{
    AscendC::MrgSort4Info params;
    params.elementLengths[0] = run;
    params.elementLengths[1] = run;
    params.elementLengths[2] = run;
    params.elementLengths[3] = run;
    params.ifExhaustedSuspension = false;
    params.validBit = 0b1111;
    params.repeatTimes = repeats;
    AscendC::MrgSortSrcList<float> srcList;
    srcList.src1 = src[0];
    srcList.src2 = src[2 * run];
    srcList.src3 = src[4 * run];
    srcList.src4 = src[6 * run];
    AscendC::MrgSort<float>(dst, srcList, params);
    AscendC::PipeBarrier<PIPE_V>();
}

__aicore__ inline void ExtractIndex(const AscendC::LocalTensor<uint32_t>& idxULocal,
                                    const AscendC::LocalTensor<uint32_t>& sortLocal, int64_t extractNum)
{
    AscendC::GatherMaskParams gatherMaskParams;
    gatherMaskParams.repeatTimes =
        static_cast<uint16_t>(AscendC::Ceil(extractNum * sizeof(float) * VALUE_AND_INDEX_NUM, VEC_REPEAT_BYTES));
    gatherMaskParams.src0BlockStride = 1;
    gatherMaskParams.src0RepeatStride = B32_VEC_REPEAT_STRIDE;
    gatherMaskParams.src1RepeatStride = 0;
    uint64_t rsvdCnt = 0;
    uint8_t src1Pattern = 2;
    AscendC::GatherMask(idxULocal, sortLocal, src1Pattern, false, static_cast<uint32_t>(0), gatherMaskParams, rsvdCnt);
    AscendC::PipeBarrier<PIPE_V>();
}

__aicore__ inline void RegularRankPad(const AscendC::LocalTensor<int32_t>& dst, uint32_t used, uint32_t capacity,
                                      int32_t fill)
{
    constexpr uint32_t block = 8U;
    const uint32_t tail = used % block;
    uint32_t aligned = used - tail;
    if (tail != 0) {
        uint64_t mask[2] = {((1ULL << block) - 1) & ~((1ULL << tail) - 1), 0};
        AscendC::Duplicate(dst[aligned], fill, mask, 1, 1, B32_VEC_REPEAT_STRIDE);
        aligned += block;
    }
    if (aligned < capacity) {
        AscendC::Duplicate(dst[aligned], fill, static_cast<int32_t>(capacity - aligned));
    }
}

__aicore__ inline bool SurvivingTie(AscendC::LocalTensor<float> sorted, AscendC::LocalTensor<float> scratch,
                                    AscendC::LocalTensor<uint32_t> offsets, uint32_t count)
{
    if (count < 2) {
        return false;
    }
    const uint32_t pairs = count - 1;
    const uint32_t n = (pairs + 63) / 64 * 64;
    auto left = scratch;
    auto right = scratch[1024];
    auto bits = scratch[2048].ReinterpretCast<uint8_t>();
    AscendC::Gather(left, sorted, offsets, static_cast<uint32_t>(0), n);
    AscendC::Gather(right, sorted, offsets, static_cast<uint32_t>(8), n);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Compare(bits, left, right, AscendC::CMPMODE::EQ, n);
    SetWaitFlag<AscendC::HardEvent::V_S>(AscendC::HardEvent::V_S);
    auto words = bits.ReinterpretCast<uint32_t>();
    uint32_t hit = 0;
    for (uint32_t w = 0; w < pairs / 32; ++w) {
        hit |= words.GetValue(w);
    }
    if (pairs % 32 != 0) {
        hit |= words.GetValue(pairs / 32) & ((1U << (pairs % 32)) - 1U);
    }
    SetWaitFlag<AscendC::HardEvent::S_V>(AscendC::HardEvent::S_V);
    return hit != 0;
}

// Produce max(abs_bits >> 1) in a finite positive FP32 encoding. NaN/Inf reach
// [1.5, 2.0) (0x3fc00000+), while every finite score stays < 1.5.
__aicore__ inline void FiniteWord(AscendC::LocalTensor<float> stats, AscendC::LocalTensor<float> raw,
                                  AscendC::LocalTensor<float> scratch)
{
    constexpr uint32_t count = 2048;
    auto bits = scratch.ReinterpretCast<uint32_t>();
    auto encoded = scratch[count].ReinterpretCast<uint32_t>();
    AscendC::ShiftLeft(bits, raw.ReinterpretCast<uint32_t>(), static_cast<uint32_t>(1), count);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::ShiftRight(encoded, bits, static_cast<uint32_t>(2), count);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::WholeReduceMax(scratch, encoded.ReinterpretCast<float>(), 64, 32, 1, 1, 8,
                            AscendC::ReduceOrder::ORDER_ONLY_VALUE);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::WholeReduceMax(stats, scratch, 32, 1, 1, 1, 8, AscendC::ReduceOrder::ORDER_ONLY_VALUE);
    AscendC::PipeBarrier<PIPE_V>();
}

__aicore__ inline void SortLeaves(AscendC::LocalTensor<float> raw, AscendC::LocalTensor<int32_t> relative,
                                  int32_t origin)
{
    constexpr uint32_t count = 2048;
    auto absolute = raw[count].ReinterpretCast<int32_t>();
    AscendC::Adds(absolute, relative, origin, count);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sort32(raw[count * 2], raw, absolute.ReinterpretCast<uint32_t>(), count / 32);
    AscendC::PipeBarrier<PIPE_V>();
}

__aicore__ __attribute__((always_inline)) inline bool SeedCached(
    AscendC::LocalTensor<float> raw, AscendC::LocalTensor<float> next, AscendC::LocalTensor<float> seed,
    AscendC::LocalTensor<int32_t> relative, int32_t origin, bool scoresFinite = false)
{
    constexpr uint32_t count = 2048;
    constexpr uint32_t pairWords = count * 2;
    auto leaves = raw[pairWords];
    auto stats = next[pairWords + 256];
    if (!scoresFinite) {
        FiniteWord(stats, raw, next);
    }
    SortLeaves(raw, relative, origin);
    MergeFourRuns(raw, leaves, 32, 16);
    MergeFourRuns(leaves, raw, 128, 4);
    bool finite = scoresFinite;
    if (!finite) {
        SetWaitFlag<AscendC::HardEvent::V_S>(AscendC::HardEvent::V_S);
        finite = stats.ReinterpretCast<uint32_t>().GetValue(0) < 0x3fc00000U;
        SetWaitFlag<AscendC::HardEvent::S_V>(AscendC::HardEvent::S_V);
    }
    if (finite) {
        MergeFourRuns(next, leaves, 512, 1);
    } else {
        MergeFourRuns(raw, leaves, 512, 1);
        InitSortOutBuf(seed, pairWords);
        MergeToFree(seed, count, raw, count, next, true);
    }
    return finite;
}

} // namespace QLIVecOps

#endif // QUANT_LIGHTNING_INDEXER_VECTOR_PRIMITIVES_H
