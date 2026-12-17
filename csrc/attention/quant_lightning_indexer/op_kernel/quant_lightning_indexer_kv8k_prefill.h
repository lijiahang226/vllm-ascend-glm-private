/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QUANT_LIGHTNING_INDEXER_KV8K_PREFILL_H
#define QUANT_LIGHTNING_INDEXER_KV8K_PREFILL_H

#include "quant_lightning_indexer_cube_base.h"
#include "quant_lightning_indexer_schedule_base.h"
#include "quant_lightning_indexer_vector_base.h"

namespace QLIKernel {

// Specialized B=1, pages=64 (KV=8K), Q=4096/8192 prefill helpers.
namespace Kv8kPrefix {
constexpr uint32_t LEAVES = BASE_TOPK / 32;
constexpr uint32_t GROUPS = LEAVES / 4;
constexpr uint32_t PAIR_WORDS = BASE_TOPK * 2;
constexpr uint16_t REPLAY_NONFINITE = 1;

template <uint32_t Count>
__aicore__ inline bool FiniteHalf(LocalTensor<half> source, LocalTensor<half> scratch, LocalTensor<half> stats)
{
    static_assert(Count <= 128 || (Count % 128 == 0 && Count / 128 <= 128));
    auto encoded = scratch.ReinterpretCast<uint16_t>();
    ShiftLeft(encoded, source.ReinterpretCast<uint16_t>(), static_cast<uint16_t>(1), Count);
    PipeBarrier<PIPE_V>();
    ShiftRight(encoded, encoded, static_cast<uint16_t>(2), Count);
    PipeBarrier<PIPE_V>();
    if constexpr (Count <= 128) {
        WholeReduceMax(stats, scratch, Count, 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
    } else {
        WholeReduceMax(stats, scratch, 128, Count / 128, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
        PipeBarrier<PIPE_V>();
        WholeReduceMax(stats[128], stats, Count / 128, 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
    }
    QLIVecOps::SetWaitFlag<HardEvent::V_S>(HardEvent::V_S);
    const uint32_t resultOffset = Count <= 128 ? 0U : 128U;
    const bool finite = stats.ReinterpretCast<uint16_t>().GetValue(resultOffset) < 0x3e00U;
    QLIVecOps::SetWaitFlag<HardEvent::S_V>(HardEvent::S_V);
    return finite;
}

__aicore__ inline uint16_t CompactWitness(uint32_t depth)
{
    switch (depth) {
        case 1: return 896;
        case 2: return 608;
        case 3: return 448;
        case 4: return 352;
        case 5: return 288;
        default: return 256;
    }
}

__aicore__ inline void MergeCompactRoot(
    LocalTensor<float> dest, LocalTensor<float> old, uint16_t oldCount, LocalTensor<float> current, uint16_t width,
    uint16_t runs, LocalTensor<float> tail, uint16_t tailWidth)
{
    MrgSort4Info info;
    info.elementLengths[0] = width;
    info.elementLengths[1] = runs >= 2 ? width : oldCount;
    info.elementLengths[2] = runs == 3 ? tailWidth : oldCount;
    info.elementLengths[3] = oldCount;
    info.ifExhaustedSuspension = false;
    info.validBit = static_cast<uint8_t>((1U << (runs + 1)) - 1U);
    info.repeatTimes = 1;
    MrgSortSrcList<float> streams;
    streams.src1 = current;
    streams.src2 = runs >= 2 ? current[2 * width] : old;
    streams.src3 = runs == 3 ? tail : old;
    streams.src4 = old;
    MrgSort(dest, streams, info);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void MergeThree(
    LocalTensor<float> dest, LocalTensor<float> first, uint16_t firstLen, LocalTensor<float> second, uint16_t secondLen,
    LocalTensor<float> third, uint16_t thirdLen)
{
    MrgSort4Info info;
    info.elementLengths[0] = firstLen;
    info.elementLengths[1] = secondLen;
    info.elementLengths[2] = thirdLen;
    info.elementLengths[3] = thirdLen;
    info.ifExhaustedSuspension = false;
    info.validBit = 7;
    info.repeatTimes = 1;
    MrgSortSrcList<float> streams;
    streams.src1 = first;
    streams.src2 = second;
    streams.src3 = third;
    streams.src4 = third;
    MrgSort(dest, streams, info);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline bool TryCompact(
    LocalTensor<float> raw, LocalTensor<float> previous, LocalTensor<float> next, LocalTensor<int32_t> relative,
    int32_t origin, uint32_t depth, bool scoresFinite = false, uint16_t witnessOverride = 0)
{
    const uint16_t witness = witnessOverride ? witnessOverride : CompactWitness(depth);
    const uint16_t oldCount = static_cast<uint16_t>(BASE_TOPK - witness);
    auto scratch = previous[PAIR_WORDS];
    auto stats = next[PAIR_WORDS];
    if (!scoresFinite) {
        QLIVecOps::FiniteWord(stats, raw, scratch);
    }
    QLIVecOps::SetWaitFlag<HardEvent::V_S>(HardEvent::V_S);
    const uint32_t finiteWord = scoresFinite ? 0U : stats.ReinterpretCast<uint32_t>().GetValue(0);
    const float floor = previous.GetValue(2 * (oldCount - 1));
    QLIVecOps::SetWaitFlag<HardEvent::S_V>(HardEvent::S_V);
    const uint32_t magnitude = __builtin_bit_cast(uint32_t, floor) & 0x7fffffffU;
    if (finiteWord >= 0x3fc00000U || magnitude < 0x00800000U || magnitude >= 0x7f800000U) {
        return false;
    }

    auto mask = scratch.ReinterpretCast<uint8_t>();
    Compares(mask, raw, floor, CMPMODE::GE, BASE_TOPK);
    PipeBarrier<PIPE_V>();
    const GatherMaskParams gather{1, 1, 8, 0};
    auto packedIndices = next[BASE_TOPK].ReinterpretCast<int32_t>();
    const auto maskWords = mask.ReinterpretCast<uint32_t>();
    uint64_t indexCount = 0;
    uint64_t scoreCount = 0;
    GatherMask(packedIndices, relative, maskWords, true, BASE_TOPK, gather, indexCount);
    GatherMask(next, raw, maskWords, true, BASE_TOPK, gather, scoreCount);
    QLIVecOps::SetWaitFlag<HardEvent::V_S>(HardEvent::V_S);
    const uint32_t capacity = depth == 1 ? 1536U : 1024U;
    const bool covered = scoreCount >= witness && scoreCount <= capacity && indexCount == scoreCount;
    QLIVecOps::SetWaitFlag<HardEvent::S_V>(HardEvent::S_V);
    if (!covered) {
        return false;
    }

    const uint16_t count = static_cast<uint16_t>(scoreCount);
    const uint16_t length = static_cast<uint16_t>((count + 127) / 128 * 128);
    QLIVecOps::RegularRankPad(next.ReinterpretCast<int32_t>(), count, length, QLIVecOps::NEG_INF);
    Adds(packedIndices, packedIndices, origin, count);
    QLIVecOps::RegularRankPad(packedIndices, count, length, QLIVecOps::INVALID_INDEX);
    PipeBarrier<PIPE_V>();
    auto leaves = raw[PAIR_WORDS];
    Sort32(leaves, next, packedIndices.ReinterpretCast<uint32_t>(), length / 32);
    PipeBarrier<PIPE_V>();
    const uint16_t groups = length / 128;
    QLIVecOps::MergeFourRuns(raw, leaves, 32, static_cast<uint8_t>(groups));
    if (groups > 8) {
        constexpr uint16_t runLength = 128;
        constexpr uint16_t prefixLength = 4 * runLength;
        QLIVecOps::MergeFourRuns(leaves, raw, runLength, 2);
        auto tail = raw[4 * prefixLength];
        auto mergedTail = tail;
        const uint16_t tailRuns = groups - 8;
        if (tailRuns > 1) {
            mergedTail = leaves[4 * prefixLength];
            if (tailRuns == 2) {
                QLIVecOps::MergeToFree(tail[2 * runLength], runLength, tail, runLength, mergedTail, false);
            } else if (tailRuns == 3) {
                MergeThree(mergedTail, tail, runLength, tail[2 * runLength], runLength, tail[4 * runLength], runLength);
            } else {
                QLIVecOps::MergeFourRuns(mergedTail, tail, runLength, 1);
            }
        }
        MergeCompactRoot(next, previous, oldCount, leaves, prefixLength, 3, mergedTail,
                         static_cast<uint16_t>(tailRuns * runLength));
    } else if (groups == 8) {
        QLIVecOps::MergeFourRuns(leaves, raw, 128, 2);
        MergeCompactRoot(next, previous, oldCount, leaves, 512, 2, leaves, 0);
    } else if (groups > 4) {
        constexpr uint16_t runLength = 128;
        constexpr uint16_t prefixLength = 4 * runLength;
        QLIVecOps::MergeFourRuns(leaves, raw, runLength, 1);
        auto tail = raw[2 * prefixLength];
        auto mergedTail = tail;
        if (groups >= 6) {
            mergedTail = leaves[2 * prefixLength];
            if (groups == 6) {
                QLIVecOps::MergeToFree(tail[2 * runLength], runLength, tail, runLength, mergedTail, false);
            } else {
                MergeThree(mergedTail, tail, runLength, tail[2 * runLength], runLength, tail[4 * runLength], runLength);
            }
        }
        MergeThree(next, leaves, prefixLength, mergedTail, static_cast<uint16_t>((groups - 4) * runLength), previous,
                   oldCount);
    } else if (groups == 4) {
        auto third = raw[4 * 128];
        auto fourth = raw[6 * 128];
        QLIVecOps::MergeToFree(fourth, 128, third, 128, leaves, false);
        MergeCompactRoot(next, previous, oldCount, raw, 128, 3, leaves, 256);
    } else {
        MergeCompactRoot(next, previous, oldCount, raw, 128, groups, raw[4 * 128], 128);
    }
    return true;
}

__aicore__ inline void WitnessWidths(uint32_t window, uint16_t& prefix, uint16_t& witness)
{
    if (window == 1) {
        prefix = 28;
        witness = 13;
    } else if (window == 2) {
        prefix = 24;
        witness = 7;
    } else if (window == 3) {
        prefix = 20;
        witness = 3;
    } else if (window == 5) {
        prefix = 16;
        witness = 1;
    } else {
        prefix = 16;
        witness = 2;
    }
}

__aicore__ __attribute__((always_inline)) inline uint32_t Update(
    LocalTensor<float> raw, LocalTensor<float> previous, LocalTensor<float> next, LocalTensor<int32_t> relative,
    int32_t origin, uint32_t window, bool scoresFinite = false)
{
    uint16_t prefix = 0;
    uint16_t witness = 0;
    WitnessWidths(window, prefix, witness);
    auto leaves = raw[PAIR_WORDS];
    auto stats = next[PAIR_WORDS + 256];
    if (!scoresFinite) {
        QLIVecOps::FiniteWord(stats, raw, next);
    }
    QLIVecOps::SortLeaves(raw, relative, origin);
    auto offsets = next.ReinterpretCast<uint32_t>();
    auto omitted = next[64];
    auto selected = next[128];
    ShiftLeft(offsets, relative.ReinterpretCast<uint32_t>(), static_cast<uint32_t>(8), LEAVES);
    PipeBarrier<PIPE_V>();
    Gather(omitted, leaves, offsets, static_cast<uint32_t>(8 * prefix), LEAVES);
    Gather(selected, leaves, offsets, static_cast<uint32_t>(8 * (witness - 1)), LEAVES);
    PipeBarrier<PIPE_V>();
    WholeReduceMax(stats[8], omitted, 64, 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
    WholeReduceMin(stats[16], selected, 64, 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
    QLIVecOps::SetWaitFlag<HardEvent::V_S>(HardEvent::V_S);
    const bool finite = scoresFinite || stats.ReinterpretCast<uint32_t>().GetValue(0) < 0x3fc00000U;
    const float leafFloor = stats.GetValue(16);
    const float oldFloor = previous.GetValue(2 * (BASE_TOPK - LEAVES * witness - 1));
    const float floor = leafFloor < oldFloor ? leafFloor : oldFloor;
    const uint32_t magnitude = __builtin_bit_cast(uint32_t, floor) & 0x7fffffffU;
    const bool accept =
        finite && magnitude >= 0x00800000U && magnitude < 0x7f800000U && floor > stats.GetValue(8);
    QLIVecOps::SetWaitFlag<HardEvent::S_V>(HardEvent::S_V);
    if (accept) {
        auto auxiliary = previous[PAIR_WORDS];
        DataCopyParams pack;
        pack.blockCount = LEAVES;
        pack.blockLen = prefix / 4;
        pack.srcStride = (32 - prefix) / 4;
        pack.dstStride = 0;
        DataCopy(raw, leaves, pack);
        PipeBarrier<PIPE_V>();
        QLIVecOps::MergeFourRuns(auxiliary, raw, prefix, 16);
        QLIVecOps::MergeFourRuns(raw, auxiliary, static_cast<uint16_t>(4 * prefix), 4);
        QLIVecOps::MergeFourRuns(auxiliary, raw, static_cast<uint16_t>(16 * prefix), 1);
        QLIVecOps::MergeToFree(previous, BASE_TOPK, auxiliary, static_cast<int32_t>(LEAVES * prefix), next, false);
        return 1;
    }
    QLIVecOps::MergeFourRuns(raw, leaves, 32, 16);
    QLIVecOps::MergeFourRuns(leaves, raw, 128, 4);
    QLIVecOps::MergeFourRuns(raw, leaves, 512, 1);
    QLIVecOps::MergeToFree(previous, BASE_TOPK, raw, BASE_TOPK, next, true);
    return finite ? 0U : 2U;
}

struct PairPrefixConfig {
    uint16_t leaf;
    uint16_t group;
    uint16_t witness;
    uint16_t oldCap;
};

__aicore__ inline PairPrefixConfig PairPrefixes(uint32_t depth)
{
    switch (depth) {
        case 1: return {28, 92, 56, 1184};
        case 2: return {24, 68, 30, 1572};
        case 3: return {20, 56, 22, 1700};
        case 4: return {16, 48, 14, 1828};
        case 5: return {16, 40, 8, 1924};
        default: return {12, 36, 8, 1924};
    }
}

__aicore__ inline void PackPrefixes(LocalTensor<float> dst, LocalTensor<float> src, uint16_t count, uint16_t width,
                                    uint16_t prefix)
{
    DataCopyParams pack;
    pack.blockCount = count;
    pack.blockLen = prefix / 4;
    pack.srcStride = (width - prefix) / 4;
    pack.dstStride = 0;
    DataCopy(dst, src, pack);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void StageWitness(
    LocalTensor<float> raw, LocalTensor<float> leaves, LocalTensor<float> groups, LocalTensor<float> scratch,
    LocalTensor<float> stats, LocalTensor<int32_t> relative, int32_t origin, const PairPrefixConfig& config,
    bool scoresFinite = false)
{
    if (!scoresFinite) {
        QLIVecOps::FiniteWord(stats, raw, scratch);
    }
    auto absolute = raw[BASE_TOPK].ReinterpretCast<int32_t>();
    Adds(absolute, relative, origin, BASE_TOPK);
    PipeBarrier<PIPE_V>();
    Sort32(leaves, raw, absolute.ReinterpretCast<uint32_t>(), LEAVES);
    PipeBarrier<PIPE_V>();

    PackPrefixes(raw, leaves, LEAVES, 32, config.leaf);
    QLIVecOps::MergeFourRuns(groups, raw, config.leaf, GROUPS);

    auto leafOffsets = scratch.ReinterpretCast<uint32_t>();
    auto groupOffsets = scratch[64].ReinterpretCast<uint32_t>();
    auto leafOmitted = scratch[128];
    auto groupOmitted = scratch[192];
    auto groupKept = scratch[208];
    ShiftLeft(leafOffsets, relative.ReinterpretCast<uint32_t>(), static_cast<uint32_t>(8), LEAVES);
    Muls(groupOffsets.ReinterpretCast<int32_t>(), relative, static_cast<int32_t>(32 * config.leaf), GROUPS);
    PipeBarrier<PIPE_V>();
    Gather(leafOmitted, leaves, leafOffsets, static_cast<uint32_t>(8 * config.leaf), LEAVES);
    Gather(groupOmitted, groups, groupOffsets, static_cast<uint32_t>(8 * (config.group - 1)), GROUPS);
    Gather(groupKept, groups, groupOffsets, static_cast<uint32_t>(8 * (config.witness - 1)), GROUPS);
    PipeBarrier<PIPE_V>();
    WholeReduceMax(stats[8], leafOmitted, LEAVES, 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
    WholeReduceMax(stats[16], groupOmitted, GROUPS, 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
    WholeReduceMin(stats[24], groupKept, GROUPS, 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline uint16_t WitnessDecision(LocalTensor<float> stats, LocalTensor<float> previous,
                                           const PairPrefixConfig& config, bool scoresFinite = false)
{
    if (!scoresFinite && stats.ReinterpretCast<uint32_t>().GetValue(0) >= 0x3fc00000U) {
        return REPLAY_NONFINITE;
    }
    const float groupFloor = stats.GetValue(24);
    const float oldFloor = previous.GetValue(2 * (BASE_TOPK - GROUPS * config.witness - 1));
    const float floor = groupFloor < oldFloor ? groupFloor : oldFloor;
    const uint32_t magnitude = __builtin_bit_cast(uint32_t, floor) & 0x7fffffffU;
    if (magnitude < 0x00800000U || magnitude >= 0x7f800000U || floor <= stats.GetValue(8) ||
        floor <= stats.GetValue(16)) {
        return 0;
    }
    return floor > previous.GetValue(2 * (config.oldCap - 1)) ? config.oldCap : static_cast<uint16_t>(BASE_TOPK);
}

__aicore__ inline void FinishWitness(LocalTensor<float> raw, LocalTensor<float> leaves, LocalTensor<float> groups,
                                     LocalTensor<float> previous, LocalTensor<float> next,
                                     const PairPrefixConfig& config, uint16_t oldCount)
{
    if (oldCount > REPLAY_NONFINITE) {
        auto auxiliary = previous[PAIR_WORDS];
        PackPrefixes(raw, groups, GROUPS, static_cast<uint16_t>(4 * config.leaf), config.group);
        QLIVecOps::MergeFourRuns(auxiliary, raw, config.group, 4);
        const uint16_t width = static_cast<uint16_t>(4 * config.group);
        auto tail0 = auxiliary[4 * width];
        auto tail1 = auxiliary[6 * width];
        QLIVecOps::MergeToFree(tail1, width, tail0, width, raw, false);

        MrgSort4Info root;
        root.elementLengths[0] = width;
        root.elementLengths[1] = width;
        root.elementLengths[2] = static_cast<uint16_t>(2 * width);
        root.elementLengths[3] = oldCount;
        root.ifExhaustedSuspension = true;
        root.validBit = 15;
        root.repeatTimes = 1;
        MrgSortSrcList<float> streams;
        streams.src1 = auxiliary;
        streams.src2 = auxiliary[2 * width];
        streams.src3 = raw;
        streams.src4 = previous;
        MrgSort<float>(next, streams, root);
        PipeBarrier<PIPE_V>();
    } else {
        QLIVecOps::MergeFourRuns(raw, leaves, 32, 16);
        QLIVecOps::MergeFourRuns(leaves, raw, 128, 4);
        QLIVecOps::MergeFourRuns(raw, leaves, 512, 1);
        QLIVecOps::MergeToFree(previous, BASE_TOPK, raw, BASE_TOPK, next, true);
    }
}
} // namespace Kv8kPrefix

template <typename QLIT>
class Kv8kPrefillCube : public QLICubeBase<QLIT> {
public:
    using Base = QLICubeBase<QLIT>;

    __aicore__ inline void InitParams(const ConstInfo& constInfo, bool packedPrefill, uint64_t totalQueries)
    {
        this->constInfo_ = constInfo;
        packedPrefill_ = packedPrefill;
        this->cachePackedPrefillKeys_ = packedPrefill && constInfo.batchSize == 1 && totalQueries == 4096;
    }

    __aicore__ inline void InitBuffers(TPipe* pipe)
    {
        const uint64_t keySlots =
            this->cachePackedPrefillKeys_ ? (Base::DOUBLE_BUF_NUM + Base::KV8K_CACHE_PAGES) : Base::DOUBLE_BUF_NUM;
        this->InitBuffersBase(pipe, keySlots);
    }

    __aicore__ inline bool CanPrefetchKv8kQuery(const RunInfo& runInfo) const
    {
        return packedPrefill_ && runInfo.isFirstS2InnerLoop && this->constInfo_.batchSize == 1 &&
               runInfo.actS1Size == 8192 && this->template GetCausalPanelCount<1024>(runInfo) >= 2;
    }

    __aicore__ inline void PrefetchKv8kQuery(const RunInfo& runInfo)
    {
        if (!CanPrefetchKv8kQuery(runInfo)) {
            return;
        }
        WaitFlag<HardEvent::MTE1_MTE2>(Base::QW_MTE1_MTE2_EVENT + this->qwL1Mte2BufIdx_ % Base::DOUBLE_BUF_NUM);
        this->QueryNd2Nz(runInfo.actMBaseSize, runInfo);
        const uint64_t savedL0c = this->l0cBufIdx_;
        this->l0cBufIdx_ = 1;
        this->template ProcessN128QkFourRows<true, false>(0, false, runInfo);
        this->l0cBufIdx_ = 1;
        this->template ProcessN128QkFourRows<true, false>(1, false, runInfo);
        this->l0cBufIdx_ = savedL0c;
    }

    __aicore__ inline void ComputeMm1(const RunInfo& runInfo)
    {
        if (packedPrefill_) {
            this->template ComputeMm1N128FourRows<true, false, 1024>(runInfo, true, CanPrefetchKv8kQuery(runInfo));
            return;
        }
        this->template ComputeMm1Tiles<false, 1024>(runInfo);
    }

private:
    bool packedPrefill_ = false;
};

template <typename QLIT>
class Kv8kPrefillVector : public QLIVectorBase<QLIT> {
public:
    using Base = QLIVectorBase<QLIT>;
    static constexpr int32_t PREFILL_SCALE_COUNT = 8192;
    static constexpr uint32_t PREFILL_SCALE_OFFSET = 32 * 1024 / sizeof(half);

    __aicore__ inline void InitParams(const ConstInfo& constInfo, bool packedPrefill)
    {
        this->InitParamsBase(constInfo);
        packedPrefill_ = packedPrefill;
    }

    __aicore__ inline void InitBuffers(TPipe* pipe)
    {
        if (!packedPrefill_) {
            pipe->InitBuffer(this->paramBuf_, LD_PARAM_NUM * sizeof(int64_t));
        }
        pipe->InitBuffer(this->inQueue_, 2, this->s2BaseSize_ * sizeof(float) * (packedPrefill_ ? 1 : 2));
        pipe->InitBuffer(this->outQueue_, 1, BASE_TOPK * sizeof(float));
        pipe->InitBuffer(this->indexBuf_, this->s2BaseSize_ * sizeof(int32_t));
        if (packedPrefill_) {
            pipe->InitBuffer(this->tmpBuf_, 48 * 1024);
            pipe->InitBuffer(this->sortOutBuf_, 3 * 32 * 1024);
        } else {
            pipe->InitBuffer(this->tmpBuf_, 64 * 1024);
            pipe->InitBuffer(this->sortOutBuf_, CeilDiv(this->s1BaseSize_, 2) * BASE_TOPK_VALUE_IDX_SIZE * sizeof(float));
        }

        this->globalTopkIndice_ = this->indexBuf_.template Get<int32_t>();
        this->globalTopkUb_ = this->sortOutBuf_.template Get<float>();
        ArithProgression<int32_t>(this->globalTopkIndice_, 0, 1, this->s2BaseSize_);
        ResetRolling();
        this->InitLdParamsSentinel();
    }

    __aicore__ inline void ProcessVec0(const RunInfo& info)
    {
        this->template ProcessVec0Base<true>(info, packedPrefill_);
    }

    // Both the steady-state and drain paths consume a completed tile. Share
    // one copy of the sort and merge code across those call sites.
    __aicore__ __attribute__((noinline)) void ProcessVec1(const RunInfo& info)
    {
        if (packedPrefill_) {
            ProcessPackedPrefillVec1(info);
        } else {
            this->template ProcessBaselineVec1<false>(info);
        }
    }

    __aicore__ inline void ProcessLD() { this->ProcessLDBase(); }

private:
    __aicore__ inline void ResetRolling()
    {
        if (!packedPrefill_) {
            QLIVecOps::InitSortOutBuf(this->globalTopkUb_, CeilDiv(this->s1BaseSize_, 2) * BASE_TOPK_VALUE_IDX_SIZE);
            return;
        }
        rollingOwner_[0] = 0;
        rollingOwner_[1] = 1;
        rollingFree_ = 2;
        hasRolling_[0] = false;
        hasRolling_[1] = false;
    }

    __aicore__ __attribute__((noinline)) void ProcessPackedPrefillVec1(const RunInfo& info)
    {
        const int32_t cuBaseS1Idx = static_cast<int32_t>(info.gS1Idx) * this->s1BaseSize_;
        const int32_t cuBaseS2Idx = static_cast<int32_t>(info.s2Idx) * this->s2BaseSize_;
        int64_t mmGmOffset = (info.loop % 2) * (static_cast<int64_t>(this->s1BaseSize_) * this->s2BaseSize_);

        int32_t cuS1BeginIdxPerAiv = cuBaseS1Idx;
        const int32_t cuS1ProcNum =
            cuS1BeginIdxPerAiv + this->s1BaseSize_ > static_cast<int32_t>(info.actS1Size)
                ? static_cast<int32_t>(info.actS1Size) % this->s1BaseSize_
                : this->s1BaseSize_;
        const int32_t cuS1ProcNumPerAiv =
            (this->blockId_ % 2 == 0) ? CeilDiv(cuS1ProcNum, 2) : (cuS1ProcNum / 2);
        cuS1BeginIdxPerAiv += (this->blockId_ % 2) * CeilDiv(cuS1ProcNum, 2);
        mmGmOffset += (this->blockId_ % 2) * CeilDiv(cuS1ProcNum, 2) * this->s2BaseSize_;

        if (info.isFirstS2InnerLoop) {
            if (info.loop != 0) {
                ResetRolling();
            }
            this->blockS2StartIdx_ = info.s2Idx;
        }
        int32_t cuRealAcSeq = static_cast<int32_t>(info.actS2Size);
        if (this->constInfo_.attenMaskFlag) {
            cuRealAcSeq = static_cast<int32_t>(info.actS2Size) - (static_cast<int32_t>(info.actS1Size) - cuS1BeginIdxPerAiv);
        }
        const uint32_t ldS1Offset =
            (this->blockId_ % 2 == 0) ? static_cast<uint32_t>(this->s1BaseSize_ / 2 - cuS1ProcNumPerAiv) : 0U;

        constexpr int32_t weightFinite = 1;
        constexpr int32_t scaleFinite = 2;
        constexpr int32_t stampShift = 2;
        const int32_t batch = static_cast<int32_t>(info.bIdx);
        const int32_t stamp = (batch + 1) << stampShift;
        if ((scaleStamp_ >> stampShift) != batch + 1) {
            auto scratch = this->tmpBuf_.template Get<half>();
            auto scaleCache = scratch[PREFILL_SCALE_OFFSET];
            QLIVecOps::SetWaitFlag<HardEvent::V_MTE2>(HardEvent::V_MTE2);
            this->template GetKeyScale<false>(info, scaleCache, batch, 0, PREFILL_SCALE_COUNT);
            QLIVecOps::SetWaitFlag<HardEvent::MTE2_V>(HardEvent::MTE2_V);
            auto stats = this->inQueue_.template AllocTensor<half>();
            const bool finite = Kv8kPrefix::FiniteHalf<PREFILL_SCALE_COUNT>(scaleCache, scratch, stats);
            this->inQueue_.FreeTensor(stats);
            scaleStamp_ = stamp | (finite ? scaleFinite : 0);
        }
        if (info.isFirstS2InnerLoop && (scaleStamp_ & scaleFinite) != 0) {
            constexpr uint32_t inputs = 2 * 32;
            auto weights = this->inQueue_.template AllocTensor<half>();
            auto queryScales = weights[inputs];
            const uint64_t offset = info.tensorWeightsOffset + static_cast<uint64_t>(cuS1BeginIdxPerAiv) * this->qHeadNum_;
            DataCopy(weights, this->weightsGm[offset], inputs);
            DataCopy(queryScales, this->qScaleGm[offset], inputs);
            this->inQueue_.template EnQue<half>(weights);
            weights = this->inQueue_.template DeQue<half>();
            Mul(weights, weights, queryScales, inputs);
            PipeBarrier<PIPE_V>();
            const bool finite = Kv8kPrefix::FiniteHalf<inputs>(weights, weights[2 * inputs], weights[3 * inputs]);
            scaleStamp_ = (scaleStamp_ & ~weightFinite) | (finite ? weightFinite : 0);
            this->inQueue_.FreeTensor(weights);
        }

        const bool fullPair =
            cuS1ProcNumPerAiv == 2 && cuRealAcSeq + 1 >= cuBaseS2Idx + static_cast<int32_t>(BASE_TOPK);
        for (int32_t innerS1Idx = 0; innerS1Idx < cuS1ProcNumPerAiv; ++innerS1Idx) {
            if (this->constInfo_.attenMaskFlag) {
                cuRealAcSeq += 1;
            }
            const int32_t cuS2Len =
                cuBaseS2Idx + this->s2BaseSize_ >= cuRealAcSeq ? cuRealAcSeq - cuBaseS2Idx : this->s2BaseSize_;
            const int32_t cuS1Idx = cuS1BeginIdxPerAiv + innerS1Idx;
            if (cuRealAcSeq > 0 && cuS2Len > 0) {
                const int32_t cuS2LenVecAlign = CeilDiv(cuS2Len, this->s2BaseSize_) * this->s2BaseSize_;
                int32_t sortLen = cuS2LenVecAlign;
                if (cuS2Len <= 1024) {
                    sortLen = cuS2Len <= 512 ? CeilDiv(cuS2Len, 128) * 128 : 1024;
                }
                LocalTensor<float> mmInUb = this->inQueue_.template AllocTensor<float>();
                LocalTensor<float> kScaleUb = this->tmpBuf_.template Get<float>();
                LocalTensor<half> kScaleTUb = this->tmpBuf_.template Get<half>()[PREFILL_SCALE_OFFSET + cuBaseS2Idx];
                DataCopyPadExtParams<float> padParams{false, 0, 0, 0};
                DataCopyExtParams copyInParams{1, static_cast<uint32_t>(cuS2Len * sizeof(float)), 0, 0, 0};
                DataCopyPad(mmInUb, this->mm1ResGm[mmGmOffset + innerS1Idx * this->s2BaseSize_], copyInParams, padParams);
                this->inQueue_.template EnQue<float>(mmInUb);
                mmInUb = this->inQueue_.template DeQue<float>();
                if (fullPair) {
                    const uint32_t sibling = rollingOwner_[1];
                    kScaleUb = this->globalTopkUb_[(2 * sibling + 1) * BASE_TOPK_VALUE_IDX_SIZE];
                }
                if (!fullPair || innerS1Idx == 0) {
                    Cast(kScaleUb, kScaleTUb, RoundMode::CAST_NONE, cuS2Len);
                }
                PipeBarrier<PIPE_V>();
                Mul(mmInUb, mmInUb, kScaleUb, cuS2Len);
                PipeBarrier<PIPE_V>();

                LocalTensor<float> sortBuff = this->tmpBuf_.template Get<float>();
                LocalTensor<float> sortIndiceUb = sortBuff[cuS2LenVecAlign];
                PipeBarrier<PIPE_V>();
                if (cuS2Len != static_cast<int32_t>(BASE_TOPK)) {
                    Duplicate(sortBuff.template ReinterpretCast<int32_t>(), QLIVecOps::NEG_INF, sortLen);
                    PipeBarrier<PIPE_V>();
                }
                Adds(sortBuff, mmInUb, 0.0f, cuS2Len);
                PipeBarrier<PIPE_V>();
                this->inQueue_.FreeTensor(mmInUb);

                const bool scoresFinite = (scaleStamp_ & 3) == 3;
                const uint32_t depth = static_cast<uint32_t>(info.s2Idx - this->blockS2StartIdx_);
                const bool pairedUpdate =
                    fullPair && GetBlockNum() == 24 && !info.isAllLoopEnd &&
                    cuBaseS2Idx + static_cast<int32_t>(BASE_TOPK) <
                        cuRealAcSeq - (this->constInfo_.attenMaskFlag ? innerS1Idx : 0) &&
                    hasRolling_[0] && hasRolling_[1];
                if (pairedUpdate && depth >= 2 && finiteLineage_[innerS1Idx]) {
                    const uint32_t owner = rollingOwner_[innerS1Idx];
                    auto previous = this->globalTopkUb_[owner * 2 * BASE_TOPK_VALUE_IDX_SIZE];
                    auto next = this->globalTopkUb_[rollingFree_ * 2 * BASE_TOPK_VALUE_IDX_SIZE];
                    if (Kv8kPrefix::TryCompact(sortBuff, previous, next, this->globalTopkIndice_, cuBaseS2Idx, depth,
                                               scoresFinite)) {
                        rollingOwner_[innerS1Idx] = rollingFree_;
                        rollingFree_ = owner;
                        continue;
                    }
                }
                if (depth < 2 && pairedUpdate && finiteLineage_[0] && finiteLineage_[1]) {
                    const uint32_t firstOwner = rollingOwner_[0];
                    const uint32_t secondOwner = rollingOwner_[1];
                    auto first = this->globalTopkUb_[firstOwner * 2 * BASE_TOPK_VALUE_IDX_SIZE];
                    auto second = this->globalTopkUb_[secondOwner * 2 * BASE_TOPK_VALUE_IDX_SIZE];
                    auto freeBank = this->globalTopkUb_[rollingFree_ * 2 * BASE_TOPK_VALUE_IDX_SIZE];
                    auto firstLeaves = first[BASE_TOPK_VALUE_IDX_SIZE];
                    auto secondLeaves = sortBuff[BASE_TOPK_VALUE_IDX_SIZE];
                    auto firstGroups = freeBank[BASE_TOPK_VALUE_IDX_SIZE];
                    auto secondGroups = second[BASE_TOPK_VALUE_IDX_SIZE];
                    auto firstStats = firstGroups[3840];
                    auto secondStats = firstGroups[3872];
                    const auto config = Kv8kPrefix::PairPrefixes(depth);
                    if (innerS1Idx == 0) {
                        Kv8kPrefix::StageWitness(sortBuff, firstLeaves, firstGroups, freeBank, firstStats,
                                                 this->globalTopkIndice_, cuBaseS2Idx, config, scoresFinite);
                        continue;
                    }
                    Kv8kPrefix::StageWitness(sortBuff, secondLeaves, secondGroups, freeBank, secondStats,
                                             this->globalTopkIndice_, cuBaseS2Idx, config, scoresFinite);
                    QLIVecOps::SetWaitFlag<HardEvent::V_S>(HardEvent::V_S);
                    const uint16_t firstCount = Kv8kPrefix::WitnessDecision(firstStats, first, config, scoresFinite);
                    const uint16_t secondCount = Kv8kPrefix::WitnessDecision(secondStats, second, config, scoresFinite);
                    QLIVecOps::SetWaitFlag<HardEvent::S_V>(HardEvent::S_V);
                    Kv8kPrefix::FinishWitness(sortBuff, firstLeaves, firstGroups, first, freeBank, config, firstCount);
                    Kv8kPrefix::FinishWitness(sortBuff, secondLeaves, secondGroups, second, first, config, secondCount);
                    finiteLineage_[0] = firstCount != Kv8kPrefix::REPLAY_NONFINITE;
                    finiteLineage_[1] = secondCount != Kv8kPrefix::REPLAY_NONFINITE;
                    rollingOwner_[0] = rollingFree_;
                    rollingOwner_[1] = firstOwner;
                    rollingFree_ = secondOwner;
                    continue;
                }
                if (GetBlockNum() == 24 && cuS2Len == static_cast<int32_t>(BASE_TOPK) && !info.isAllLoopEnd &&
                    cuBaseS2Idx + static_cast<int32_t>(BASE_TOPK) < cuRealAcSeq &&
                    (!hasRolling_[innerS1Idx] || finiteLineage_[innerS1Idx])) {
                    const uint32_t owner = rollingOwner_[innerS1Idx];
                    auto next = this->globalTopkUb_[rollingFree_ * 2 * BASE_TOPK_VALUE_IDX_SIZE];
                    if (!hasRolling_[innerS1Idx]) {
                        auto seed = this->globalTopkUb_[owner * 2 * BASE_TOPK_VALUE_IDX_SIZE];
                        finiteLineage_[innerS1Idx] = QLIVecOps::SeedCached(sortBuff, next, seed,
                                                                           this->globalTopkIndice_, cuBaseS2Idx,
                                                                           scoresFinite);
                    } else {
                        auto previous = this->globalTopkUb_[owner * 2 * BASE_TOPK_VALUE_IDX_SIZE];
                        const uint32_t status = Kv8kPrefix::Update(sortBuff, previous, next, this->globalTopkIndice_,
                                                                   cuBaseS2Idx, depth, scoresFinite);
                        finiteLineage_[innerS1Idx] = (status != 2U);
                    }
                    rollingOwner_[innerS1Idx] = rollingFree_;
                    rollingFree_ = owner;
                    hasRolling_[innerS1Idx] = true;
                    continue;
                }

                auto rowRolling = this->globalTopkUb_[innerS1Idx * BASE_TOPK_VALUE_IDX_SIZE];
                const bool isS2End = cuBaseS2Idx + this->s2BaseSize_ >= cuRealAcSeq;
                const bool needCopyOutGm = (this->blockS2StartIdx_ == 0) && isS2End;
                bool terminalCompact = false;
                if (info.actS1Size == 4096 && needCopyOutGm && !info.isAllLoopEnd &&
                    cuS2Len > static_cast<int32_t>(BASE_TOPK / 2) && cuS2Len < static_cast<int32_t>(BASE_TOPK) &&
                    sortLen == static_cast<int32_t>(BASE_TOPK) && scoresFinite && hasRolling_[innerS1Idx] &&
                    finiteLineage_[innerS1Idx]) {
                    const uint32_t owner = rollingOwner_[innerS1Idx];
                    auto previous = this->globalTopkUb_[owner * 2 * BASE_TOPK_VALUE_IDX_SIZE];
                    auto next = this->globalTopkUb_[rollingFree_ * 2 * BASE_TOPK_VALUE_IDX_SIZE];
                    terminalCompact = Kv8kPrefix::TryCompact(sortBuff, previous, next, this->globalTopkIndice_,
                                                             cuBaseS2Idx, depth, true, 128);
                    if (terminalCompact) {
                        rollingOwner_[innerS1Idx] = rollingFree_;
                        rollingFree_ = owner;
                        rowRolling = next;
                    }
                }
                if (!terminalCompact) {
                    constexpr int32_t threeRuns = 1536;
                    if (info.actS1Size == 8192 && sortLen == static_cast<int32_t>(BASE_TOPK) &&
                        cuS2Len <= threeRuns && scoresFinite) {
                        sortLen = threeRuns;
                    }
                    LocalTensor<int32_t> sortIndiceUbInt = sortIndiceUb.template ReinterpretCast<int32_t>();
                    if (sortLen != cuS2Len) {
                        Duplicate(sortIndiceUbInt, QLIVecOps::INVALID_INDEX, sortLen);
                        PipeBarrier<PIPE_V>();
                    }
                    Adds(sortIndiceUbInt, this->globalTopkIndice_, cuBaseS2Idx, cuS2Len);
                    PipeBarrier<PIPE_V>();
                    LocalTensor<float> tmpSortBuf = sortBuff[2 * cuS2LenVecAlign];
                    QLIVecOps::SortAll(sortBuff, tmpSortBuf, sortIndiceUbInt.template ReinterpretCast<uint32_t>(),
                                       sortLen);
                    int32_t mergeSrcLen = cuS2LenVecAlign;
                    if ((info.loop == 0 || info.s2Idx == 0) && cuS2Len < cuS2LenVecAlign) {
                        mergeSrcLen = CeilDiv(cuS2Len, 32) * 32;
                    } else if (sortLen < cuS2LenVecAlign) {
                        QLIVecOps::InitSortOutBuf(sortBuff[2 * sortLen], 2 * (cuS2LenVecAlign - sortLen));
                    }
                    PipeBarrier<PIPE_V>();
                    const uint32_t old = rollingOwner_[innerS1Idx];
                    auto previous = this->globalTopkUb_[old * 2 * BASE_TOPK_VALUE_IDX_SIZE];
                    if (!hasRolling_[innerS1Idx]) {
                        QLIVecOps::InitSortOutBuf(previous, BASE_TOPK_VALUE_IDX_SIZE);
                    }
                    auto next = this->globalTopkUb_[rollingFree_ * 2 * BASE_TOPK_VALUE_IDX_SIZE];
                    QLIVecOps::MergeToFree(previous, BASE_TOPK, sortBuff, mergeSrcLen, next, true);
                    rollingOwner_[innerS1Idx] = rollingFree_;
                    rollingFree_ = old;
                    rowRolling = next;
                    hasRolling_[innerS1Idx] = true;
                }

                const bool needCopyWsGm = info.isAllLoopEnd || isS2End;
                const uint64_t outOffset =
                    info.indiceOutOffset + static_cast<uint64_t>(cuS1Idx) * this->constInfo_.sparseCount;
                if (needCopyOutGm) {
                    this->WriteRowIndices(rowRolling, outOffset);
                    hasRolling_[innerS1Idx] = false;
                } else if (needCopyWsGm) {
                    QLIVecOps::SetWaitFlag<HardEvent::V_S>(HardEvent::V_S);
                    LocalTensor<int64_t> paramUb = this->tmpBuf_.template Get<int64_t>();
                    this->PublishLdRecord(rowRolling, paramUb, ldS1Offset, innerS1Idx, isS2End, outOffset);
                }
            } else if (cuRealAcSeq <= 0) {
                this->CleanInvalidOutput(static_cast<int64_t>(
                    info.indiceOutOffset + static_cast<uint64_t>(cuS1Idx) * this->constInfo_.sparseCount));
            }
        }
        if (info.isLastS2InnerLoop) {
            this->blockS2StartIdx_ = 0;
        }
    }

    bool packedPrefill_ = false;
    int32_t scaleStamp_ = 0;
    bool finiteLineage_[2] = {false, false};
    uint32_t rollingOwner_[2] = {0, 1};
    uint32_t rollingFree_ = 2;
    bool hasRolling_[2] = {false, false};
};

template <typename QLIT>
class Kv8kPrefillKernel : public QLIScheduleBase<QLIT, Kv8kPrefillCube<QLIT>, Kv8kPrefillVector<QLIT>> {
public:
    using Base = QLIScheduleBase<QLIT, Kv8kPrefillCube<QLIT>, Kv8kPrefillVector<QLIT>>;
    using Q_T = typename Base::Q_T;
    using K_T = typename Base::K_T;

    __aicore__ inline void Init(__gm__ uint8_t* query, __gm__ uint8_t* key, __gm__ uint8_t* weights,
                                __gm__ uint8_t* queryScale, __gm__ uint8_t* keyScale,
                                __gm__ uint8_t* actualSeqLengthsQ, __gm__ uint8_t* actualSeqLengthsK,
                                __gm__ uint8_t* blockTable, __gm__ uint8_t* sparseIndices, __gm__ uint8_t* workspace,
                                const QLITilingData* __restrict tiling, TPipe* tPipe)
    {
        this->InitCoreIds();
        this->InitTilingDataBase(tiling);
        this->InitActualSeqLen(actualSeqLengthsQ, actualSeqLengthsK);

        const bool packedPrefill = IsUniformKv8kB1(tiling);
        const bool isB1Q8192 = (this->constInfo.batchSize == 1 && tiling->tSize == 8192);
        prepackUniformKv8k_ = packedPrefill && isB1Q8192;
        this->SplitCoreBase(this->aiCoreIdx, this->usedCoreNum, this->splitCoreInfo, prepackUniformKv8k_);
        this->pipe = tPipe;

        GlobalTensor<float> mm1ResGm;
        GlobalTensor<float> vec1ResGm;
        GlobalTensor<int64_t> vec1ParamGm;
        GlobalTensor<half> weightWorkspaceGm;
        this->InitWorkspaceBase(workspace, false, mm1ResGm, vec1ResGm, vec1ParamGm, weightWorkspaceGm);

        if ASCEND_IS_AIV {
            GlobalTensor<half> qScaleGm;
            GlobalTensor<half> kScaleGm;
            this->vectorService.InitParams(this->constInfo, packedPrefill);
            this->indiceOutGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(sparseIndices));
            this->weightsGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(weights));
            qScaleGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(queryScale));
            kScaleGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(keyScale));
            this->blockTableGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(blockTable));
            this->vectorService.InitVecInputTensor(this->weightsGm, qScaleGm, kScaleGm, this->indiceOutGm,
                                                   this->blockTableGm);
            this->vectorService.InitVecWorkspaceTensor(weightWorkspaceGm, mm1ResGm, vec1ResGm, vec1ParamGm);
            this->vectorService.InitBuffers(this->pipe);
        } else {
            this->matmulService.InitParams(this->constInfo, packedPrefill, tiling->tSize);
            this->queryGm.SetGlobalBuffer(reinterpret_cast<__gm__ Q_T*>(query));
            this->blockTableGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(blockTable));
            this->keyGm.SetGlobalBuffer(reinterpret_cast<__gm__ K_T*>(key));
            this->matmulService.InitMm1GlobalTensor(this->blockTableGm, this->keyGm, this->queryGm, mm1ResGm,
                                                    weightWorkspaceGm);
            this->matmulService.InitBuffers(this->pipe);
        }
    }

    __aicore__ inline void Process()
    {
        if (this->usedCoreNum == 0) {
            this->ProcessInvalid();
            return;
        }
        ProcessMainKv8k();
        if ASCEND_IS_AIV {
            this->vectorService.InitLDBuffers(this->pipe);
            ICachePreLoad(Base::LD_PREFETCH_LEN);
            SyncAll();
            if (this->splitCoreInfo.isLD) {
                this->vectorService.ProcessLD();
            }
        }
    }

private:
    __aicore__ inline bool IsUniformKv8kB1(const QLITilingData* __restrict tiling)
    {
        if (this->constInfo.batchSize != 1 || (tiling->tSize != 4096 && tiling->tSize != 8192) ||
            this->constInfo.kSeqSize != 8192 || this->constInfo.kCacheBlockSize != 128 ||
            this->constInfo.maxBlockNumPerBatch != 64 || this->constInfo.gSize != 32 ||
            this->constInfo.kHeadNum != 1 || this->constInfo.headDim != 128 || this->constInfo.s1BaseSize != 4 ||
            this->constInfo.s2BaseSize != BASE_TOPK || !this->constInfo.attenMaskFlag ||
            this->constInfo.sparseCount != BASE_TOPK || this->constInfo.actualLenQDims != 1 ||
            this->constInfo.actualLenDims != 1 || this->usedCoreNum != 24 || GetBlockNum() != 24 ||
            this->aiCoreIdx >= 24) {
            return false;
        }
        return this->actualSeqLengthsGmQ.GetValue(0) == tiling->tSize && this->actualSeqLengthsGm.GetValue(0) == 8192;
    }

    __aicore__ inline void ProcessBaseBlockKv8k(uint32_t loop, uint32_t s2LoopIdx, RunInfo runInfo[Base::TASK_CACHE_SIZE],
                                                bool prepackNextWeights)
    {
        const uint32_t curTaskId = loop % Base::TASK_CACHE_SIZE;
        RunInfo& curRunInfo = runInfo[curTaskId];
        RunInfo& lastRunInfo = runInfo[1 - curTaskId];
        this->CalcRunInfoBase(loop, s2LoopIdx, curRunInfo);

        if (curRunInfo.isValid) {
            if ASCEND_IS_AIC {
                if (curRunInfo.isFirstS2InnerLoop) {
                    this->matmulService.PrefetchKv8kQuery(curRunInfo);
                    CrossCoreWaitFlag(this->constInfo.syncV0C1);
                }
                CrossCoreWaitFlag(this->constInfo.syncV1C1);
                this->matmulService.ComputeMm1(curRunInfo);
                CrossCoreSetFlag<ConstInfo::FIA_SYNC_MODE2, PIPE_FIX>(this->constInfo.syncC1V1);
                if (curRunInfo.isLastS2InnerLoop) {
                    CrossCoreSetFlag<ConstInfo::FIA_SYNC_MODE2, PIPE_FIX>(this->constInfo.syncC1V0);
                }
            } else {
                if (curRunInfo.isFirstS2InnerLoop) {
                    if (!prepackedWeights_) {
                        CrossCoreWaitFlag(this->constInfo.syncC1V0);
                        this->vectorService.ProcessVec0(curRunInfo);
                        CrossCoreSetFlag<ConstInfo::FIA_SYNC_MODE2, PIPE_MTE3>(this->constInfo.syncV0C1);
                    }
                    prepackedWeights_ = false;
                }
            }
        }
        if (lastRunInfo.isValid) {
            if ASCEND_IS_AIV {
                CrossCoreWaitFlag(this->constInfo.syncC1V1);
                if (prepackNextWeights && lastRunInfo.bN2Idx == curRunInfo.bN2Idx &&
                    lastRunInfo.gS1Idx == curRunInfo.gS1Idx) {
                    RunInfo next = curRunInfo;
                    next.loop += curRunInfo.isLastS2InnerLoop ? 1U : 2U;
                    ++next.gS1Idx;
                    next.s2Idx = 0;
                    next.isFirstS2InnerLoop = true;
                    next.isLastS2InnerLoop = false;
                    next.isAllLoopEnd = false;
                    next.actualSingleProcessSInnerSize = BASE_TOPK;
                    CrossCoreWaitFlag(this->constInfo.syncC1V0);
                    this->vectorService.ProcessVec0(next);
                    CrossCoreSetFlag<ConstInfo::FIA_SYNC_MODE2, PIPE_MTE3>(this->constInfo.syncV0C1);
                    prepackedWeights_ = true;
                }
                this->vectorService.ProcessVec1(lastRunInfo);
                CrossCoreSetFlag<ConstInfo::FIA_SYNC_MODE2, PIPE_MTE2>(this->constInfo.syncV1C1);
            }
            lastRunInfo.isValid = false;
        }
    }

    __aicore__ inline void ProcessMainKv8k()
    {
        if (this->aiCoreIdx >= this->usedCoreNum) {
            return;
        }
        if ASCEND_IS_AIV {
            CrossCoreSetFlag<ConstInfo::FIA_SYNC_MODE2, PIPE_MTE2>(this->constInfo.syncV1C1);
            CrossCoreSetFlag<ConstInfo::FIA_SYNC_MODE2, PIPE_MTE2>(this->constInfo.syncV1C1);
        } else {
            this->matmulService.AllocEventID();
            CrossCoreSetFlag<ConstInfo::FIA_SYNC_MODE2, PIPE_FIX>(this->constInfo.syncC1V0);
            CrossCoreSetFlag<ConstInfo::FIA_SYNC_MODE2, PIPE_FIX>(this->constInfo.syncC1V0);
        }

        RunInfo runInfo[Base::TASK_CACHE_SIZE];
        uint32_t gloop = 0;
        for (uint32_t bN2LoopIdx = this->splitCoreInfo.bN2Start; bN2LoopIdx <= this->splitCoreInfo.bN2End;
             ++bN2LoopIdx) {
            this->CalcGS1LoopParams(bN2LoopIdx);
            if (this->tempLoopInfo.curActSeqLenIsZero) {
                this->DealActSeqLenIsZero(this->tempLoopInfo.bIdx, this->tempLoopInfo.n2Idx, 0U);
                if ASCEND_IS_AIV {
                    if (bN2LoopIdx == this->splitCoreInfo.bN2End && gloop > 0) {
                        CrossCoreWaitFlag(this->constInfo.syncC1V1);
                        this->vectorService.ProcessVec1(runInfo[1 - gloop % Base::TASK_CACHE_SIZE]);
                        CrossCoreSetFlag<ConstInfo::FIA_SYNC_MODE2, PIPE_MTE2>(this->constInfo.syncV1C1);
                    }
                }
                continue;
            }
            for (uint32_t gS1LoopIdx = this->splitCoreInfo.gS1Start; gS1LoopIdx <= this->tempLoopInfo.gS1LoopEnd;
                 ++gS1LoopIdx) {
                this->CalcS2LoopParamsBase(bN2LoopIdx, gS1LoopIdx);
                const bool isEnd =
                    (bN2LoopIdx == this->splitCoreInfo.bN2End) && (gS1LoopIdx == this->splitCoreInfo.gS1End);
                const uint32_t extraLoop = isEnd ? (Base::TASK_CACHE_SIZE - 1) : 0U;
                for (uint32_t s2LoopIdx = this->splitCoreInfo.s2Start;
                     s2LoopIdx <= this->tempLoopInfo.s2LoopEnd + extraLoop; ++s2LoopIdx) {
                    const bool prepackNextWeights =
                        prepackUniformKv8k_ && gS1LoopIdx < this->tempLoopInfo.gS1LoopEnd &&
                        this->tempLoopInfo.s2LoopEnd >= 2 && s2LoopIdx + 1 == this->tempLoopInfo.s2LoopEnd;
                    ProcessBaseBlockKv8k(gloop++, s2LoopIdx, runInfo, prepackNextWeights);
                }
                this->splitCoreInfo.s2Start = 0;
            }
            this->splitCoreInfo.gS1Start = 0;
        }

        if ASCEND_IS_AIV {
            CrossCoreWaitFlag(this->constInfo.syncC1V0);
            CrossCoreWaitFlag(this->constInfo.syncC1V0);
        } else {
            this->matmulService.FreeEventID();
            CrossCoreWaitFlag(this->constInfo.syncV1C1);
            CrossCoreWaitFlag(this->constInfo.syncV1C1);
        }
    }

    bool prepackUniformKv8k_ = false;
    bool prepackedWeights_ = false;
};

} // namespace QLIKernel

#endif // QUANT_LIGHTNING_INDEXER_KV8K_PREFILL_H
