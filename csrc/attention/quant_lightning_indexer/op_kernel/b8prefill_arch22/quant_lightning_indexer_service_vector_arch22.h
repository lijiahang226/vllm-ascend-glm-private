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
 * \file quant_lightning_indexer_service_vector_arch22.h
 * \brief
 */
#ifndef B8PREFILL_quant_lightning_indexer_SERVICE_VECTOR_H
#define B8PREFILL_quant_lightning_indexer_SERVICE_VECTOR_H

#include "kernel_operator.h"
#include "kernel_operator_list_tensor_intf.h"
#include "kernel_tiling/kernel_tiling.h"
#include "lib/matmul_intf.h"
#include "lib/matrix/matmul/tiling.h"
#include "../quant_lightning_indexer_common.h"
#include "quant_lightning_indexer_vector.h"

namespace QLIB8PrefillKernel {
using namespace QLICommon;
using namespace QLIB8PrefillServiceVec;
constexpr uint32_t BASE_TOPK = 2048;
constexpr uint32_t LONG_QUERY_MIN_SIZE = 1024;
constexpr uint32_t BASE_TOPK_VALUE_IDX_SIZE = 4096;
constexpr uint32_t LD_PARAM_NUM = 16;

__aicore__ inline void B8MergeToFree(const LocalTensor<float>& mrgDst, int32_t mrgDstNum,
                                      LocalTensor<float>& mrgSrc, int32_t mrgSrcNum,
                                      LocalTensor<float>& tmpTensor, bool allowEarlyStop)
{
    AscendC::MrgSort4Info params;
    params.elementLengths[0] = mrgSrcNum;
    params.elementLengths[1] = mrgDstNum;
    // An exhausted queue of equal length has already emitted a full TopK prefix.
    params.ifExhaustedSuspension = allowEarlyStop && (mrgSrcNum == mrgDstNum);
    params.validBit = 0b0011;
    params.repeatTimes = 1;

    AscendC::MrgSortSrcList<float> srcList;
    srcList.src1 = mrgSrc;
    srcList.src2 = mrgDst;

    AscendC::MrgSort<float>(tmpTensor, srcList, params);
    AscendC::PipeBarrier<PIPE_V>();
}

#if defined(__DAV_C220_VEC__) && (!defined(__TILING_KEY__) || (__TILING_KEY__ == 1157825026ULL))
namespace B8LeafPrefix {
constexpr uint32_t LEAVES = BASE_TOPK / 32;
constexpr uint32_t PAIR_WORDS = BASE_TOPK * 2;

// For equal scores MrgSort prefers the earlier source. All three levels keep
// the four source positions of R120, and the Sort32 leaf permutation is reused.
__aicore__ inline void MergeFour(LocalTensor<float> dst, LocalTensor<float> src,
                                 uint16_t width, uint8_t repeats)
{
    AscendC::MrgSort4Info params;
    params.elementLengths[0] = width;
    params.elementLengths[1] = width;
    params.elementLengths[2] = width;
    params.elementLengths[3] = width;
    params.ifExhaustedSuspension = false;
    params.validBit = 15;
    params.repeatTimes = repeats;
    AscendC::MrgSortSrcList<float> streams;
    streams.src1 = src;
    streams.src2 = src[2 * width];
    streams.src3 = src[4 * width];
    streams.src4 = src[6 * width];
    AscendC::MrgSort<float>(dst, streams, params);
    PipeBarrier<PIPE_V>();
}

// Produce max(abs_bits >> 1) in a finite positive FP32 encoding. Raw NaN
// signs/payloads and both infinities reach [1.5,2), finite scores are <1.5.
// Denormal flushing of very small transformed values cannot cross that bound.
__aicore__ inline void FiniteWord(LocalTensor<float> stats, LocalTensor<float> raw, LocalTensor<float> scratch)
{
    auto bits = scratch.ReinterpretCast<uint32_t>();
    auto encoded = scratch[BASE_TOPK].ReinterpretCast<uint32_t>();
    ShiftLeft(bits, raw.ReinterpretCast<uint32_t>(), uint32_t(1), BASE_TOPK);
    PipeBarrier<PIPE_V>();
    ShiftRight(encoded, bits, uint32_t(2), BASE_TOPK);
    PipeBarrier<PIPE_V>();
    WholeReduceMax(scratch, encoded.ReinterpretCast<float>(), 64, 32, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
    PipeBarrier<PIPE_V>();
    WholeReduceMax(stats, scratch, 32, 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
    PipeBarrier<PIPE_V>();
}

// Shifting away the sign and one fraction bit maps NaN and Inf to
// finite half encodings >= 1.5, while every finite input maps below 1.5.
template <uint32_t Count>
__aicore__ inline bool FiniteHalf(LocalTensor<half> source, LocalTensor<half> scratch, LocalTensor<half> stats)
{
    static_assert(Count <= 128 || (Count % 128 == 0 && Count / 128 <= 128));
    auto encoded = scratch.ReinterpretCast<uint16_t>();
    ShiftLeft(encoded, source.ReinterpretCast<uint16_t>(), uint16_t(1), Count);
    PipeBarrier<PIPE_V>();
    ShiftRight(encoded, encoded, uint16_t(2), Count);
    PipeBarrier<PIPE_V>();
    if constexpr (Count <= 128) {
        WholeReduceMax(stats, scratch, Count, 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
    } else {
        WholeReduceMax(stats, scratch, 128, Count / 128, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
        PipeBarrier<PIPE_V>();
        WholeReduceMax(stats[128], stats, Count / 128, 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
    }
    SetWaitFlag<HardEvent::V_S>(HardEvent::V_S);
    const uint32_t resultOffset = Count <= 128 ? 0 : 128;
    const bool finite = stats.ReinterpretCast<uint16_t>().GetValue(resultOffset) < 0x3e00U;
    SetWaitFlag<HardEvent::S_V>(HardEvent::S_V);
    return finite;
}

__aicore__ inline void SortLeaves(LocalTensor<float> raw, LocalTensor<int32_t> relative, int32_t origin)
{
    auto absolute = raw[BASE_TOPK].ReinterpretCast<int32_t>();
    Adds(absolute, relative, origin, BASE_TOPK);
    PipeBarrier<PIPE_V>();
    AscendC::Sort32(raw[PAIR_WORDS], raw, absolute.ReinterpretCast<uint32_t>(), LEAVES);
    PipeBarrier<PIPE_V>();
}

// An old rank supplies a lower bound for the new Top2048 if enough current
// scores reach it. Keeping all current equals and the first old equals
// preserves the original current-before-old tie rule.
__aicore__ inline uint16_t CompactWitness(uint32_t depth)
{
    // Smaller old prefixes admit fewer current scores. Try leaving
    // more room at each depth while retaining the certified fallback.
    switch (depth) {
        case 2: return 608;
        case 3: return 448;
        case 4: return 352;
        case 5: return 288;
        default: return 256;
    }
}

template <typename T>
__aicore__ inline void PadCompact(LocalTensor<T> tensor, const T value, uint32_t count, uint32_t aligned)
{
    constexpr uint32_t BLOCK = 8;
    const uint32_t partial = count % BLOCK;
    if (partial != 0) {
        uint64_t mask[2] = {0xffU & (0xffU << partial), 0};
        AscendC::Duplicate(tensor[count - partial], value, mask, 1, 1, 8);
        count += BLOCK - partial;
    }
    if (count < aligned) {
        AscendC::Duplicate(tensor[count], value, aligned - count);
    }
}

__aicore__ inline void MergeCompactRoot(
    LocalTensor<float> dest, LocalTensor<float> old, uint16_t oldCount,
    LocalTensor<float> current, uint16_t width, uint16_t runs, LocalTensor<float> tail, uint16_t tailWidth)
{
    AscendC::MrgSort4Info info;
    info.elementLengths[0] = width;
    info.elementLengths[1] = runs >= 2 ? width : oldCount;
    info.elementLengths[2] = runs == 3 ? tailWidth : oldCount;
    info.elementLengths[3] = oldCount;
    info.ifExhaustedSuspension = false;
    info.validBit = (1u << (runs + 1)) - 1u;
    info.repeatTimes = 1;
    AscendC::MrgSortSrcList<float> streams;
    streams.src1 = current;
    streams.src2 = runs >= 2 ? current[2 * width] : old;
    streams.src3 = runs == 3 ? tail : old;
    streams.src4 = old;
    AscendC::MrgSort(dest, streams, info);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void MergeThree(
    LocalTensor<float> dest, LocalTensor<float> first, uint16_t firstLen,
    LocalTensor<float> second, uint16_t secondLen, LocalTensor<float> third, uint16_t thirdLen)
{
    AscendC::MrgSort4Info info;
    info.elementLengths[0] = firstLen;
    info.elementLengths[1] = secondLen;
    info.elementLengths[2] = thirdLen;
    info.elementLengths[3] = thirdLen;
    info.ifExhaustedSuspension = false;
    info.validBit = 7;
    info.repeatTimes = 1;
    AscendC::MrgSortSrcList<float> streams;
    streams.src1 = first;
    streams.src2 = second;
    streams.src3 = third;
    streams.src4 = third;
    AscendC::MrgSort(dest, streams, info);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline bool TryCompact(
    LocalTensor<float> raw, LocalTensor<float> previous, LocalTensor<float> next,
    LocalTensor<int32_t> relative, int32_t origin, uint32_t depth, bool scoresFinite = false, uint16_t witnessOverride = 0)
{
    const uint16_t witness = witnessOverride ? witnessOverride : CompactWitness(depth);
    const uint16_t oldCount = BASE_TOPK - witness;
    auto scratch = previous[PAIR_WORDS];
    auto stats = next[PAIR_WORDS];
    if (!scoresFinite) {
        FiniteWord(stats, raw, scratch);
    }
    SetWaitFlag<HardEvent::V_S>(HardEvent::V_S);
    const uint32_t finiteWord = scoresFinite ? 0U : stats.ReinterpretCast<uint32_t>().GetValue(0);
    const float floor = previous.GetValue(2 * (oldCount - 1));
    SetWaitFlag<HardEvent::S_V>(HardEvent::S_V);
    const uint32_t magnitude = __builtin_bit_cast(uint32_t, floor) & 0x7fffffffU;
    if (finiteWord >= 0x3fc00000U || magnitude < 0x00800000U || magnitude >= 0x7f800000U) {
        return false;
    }

    auto mask = scratch.ReinterpretCast<uint8_t>();
    AscendC::Compares(mask, raw, floor, AscendC::CMPMODE::GE, BASE_TOPK);
    PipeBarrier<PIPE_V>();
    const AscendC::GatherMaskParams gather{1, 1, 8, 0};
    auto packedIndices = next[BASE_TOPK].ReinterpretCast<int32_t>();
    const auto maskWords = mask.ReinterpretCast<uint32_t>();
    uint64_t indexCount = 0;
    uint64_t scoreCount = 0;
    AscendC::GatherMask(packedIndices, relative, maskWords, true, BASE_TOPK, gather, indexCount);
    AscendC::GatherMask(next, raw, maskWords, true, BASE_TOPK, gather, scoreCount);
    SetWaitFlag<HardEvent::V_S>(HardEvent::V_S);
    const bool covered = scoreCount >= witness && scoreCount <= 1024 && indexCount == scoreCount;
    SetWaitFlag<HardEvent::S_V>(HardEvent::S_V);
    if (!covered) {
        return false;
    }

    const uint16_t count = static_cast<uint16_t>(scoreCount);
    const uint16_t length = (count + 127) / 128 * 128;
    PadCompact(next.ReinterpretCast<int32_t>(), QLIB8PrefillServiceVec::NEG_INF, count, length);
    Adds(packedIndices, packedIndices, origin, count);
    PadCompact(packedIndices, QLIB8PrefillServiceVec::INVALID_INDEX, count, length);
    PipeBarrier<PIPE_V>();
    auto leaves = raw[PAIR_WORDS];
    AscendC::Sort32(leaves, next, packedIndices.ReinterpretCast<uint32_t>(), length / 32);
    PipeBarrier<PIPE_V>();
    const uint16_t groups = length / 128;
    MergeFour(raw, leaves, 32, groups);
    if (groups == 8) {
        MergeFour(leaves, raw, 128, 2);
        MergeCompactRoot(next, previous, oldCount, leaves, 512, 2, leaves, 0);
    } else if (groups > 4) {
        constexpr uint16_t runLength = 128;
        constexpr uint16_t prefixLength = 4 * runLength;
        MergeFour(leaves, raw, runLength, 1);
        auto tail = raw[2 * prefixLength];
        auto mergedTail = tail;
        if (groups >= 6) {
            mergedTail = leaves[2 * prefixLength];
            if (groups == 6) {
                B8MergeToFree(tail[2 * runLength], runLength, tail, runLength, mergedTail, false);
            } else {
                MergeThree(mergedTail, tail, runLength, tail[2 * runLength], runLength,
                           tail[4 * runLength], runLength);
            }
        }
        MergeThree(next, leaves, prefixLength, mergedTail, (groups - 4) * runLength, previous, oldCount);
    } else if (groups == 4) {
        auto third = raw[4 * 128];
        auto fourth = raw[6 * 128];
        B8MergeToFree(fourth, 128, third, 128, leaves, false);
        MergeCompactRoot(next, previous, oldCount, raw, 128, 3, leaves, 256);
    } else {
        MergeCompactRoot(next, previous, oldCount, raw, 128, groups, raw[4 * 128], 128);
    }
    return true;
}

// Directly place the full four-way root in next for a finite first local
// window: all 2048 current scores outrank all 2048 -infinity seed entries.
__aicore__ __attribute__((always_inline)) inline bool Seed(
    LocalTensor<float> raw, LocalTensor<float> next, LocalTensor<int32_t> relative, int32_t origin)
{
    auto leaves = raw[PAIR_WORDS];
    auto stats = next[PAIR_WORDS + 256];
    FiniteWord(stats, raw, next);
    SortLeaves(raw, relative, origin);
    MergeFour(raw, leaves, 32, 16);
    MergeFour(leaves, raw, 128, 4);
    SetWaitFlag<HardEvent::V_S>(HardEvent::V_S);
    const bool finite = stats.ReinterpretCast<uint32_t>().GetValue(0) < 0x3fc00000U;
    SetWaitFlag<HardEvent::S_V>(HardEvent::S_V);
    if (finite) {
        MergeFour(next, leaves, 512, 1);
    } else {
        MergeFour(raw, leaves, 512, 1);
        auto seed = raw[4 * BASE_TOPK];
        B8MergeToFree(seed, BASE_TOPK, raw, BASE_TOPK, next, true);
    }
    return finite;
}

__aicore__ __attribute__((always_inline)) inline bool SeedCached(
    LocalTensor<float> raw, LocalTensor<float> next, LocalTensor<float> seed,
    LocalTensor<int32_t> relative, int32_t origin, bool scoresFinite = false)
{
    auto leaves = raw[PAIR_WORDS];
    auto stats = next[PAIR_WORDS + 256];
    if (!scoresFinite) {
        FiniteWord(stats, raw, next);
    }
    SortLeaves(raw, relative, origin);
    MergeFour(raw, leaves, 32, 16);
    MergeFour(leaves, raw, 128, 4);
    bool finite = scoresFinite;
    if (!finite) {
        SetWaitFlag<HardEvent::V_S>(HardEvent::V_S);
        finite = stats.ReinterpretCast<uint32_t>().GetValue(0) < 0x3fc00000U;
        SetWaitFlag<HardEvent::S_V>(HardEvent::S_V);
    }
    if (finite) {
        MergeFour(next, leaves, 512, 1);
    } else {
        MergeFour(raw, leaves, 512, 1);
        InitSortOutBuf(seed, PAIR_WORDS);
        B8MergeToFree(seed, BASE_TOPK, raw, BASE_TOPK, next, true);
    }
    return finite;
}

__aicore__ inline void WitnessWidths(uint32_t window, uint16_t& prefix, uint16_t& witness)
{
    if (window == 1) {
        prefix = 28; witness = 13;
    } else if (window == 2) {
        prefix = 24; witness = 7;
    } else if (window == 3) {
        prefix = 20; witness = 3;
    } else if (window == 5) {
        prefix = 16; witness = 1;
    } else {
        prefix = 16; witness = 2;
    }
}

// Entire worst-case output fits in the 32 KiB destination bank (2048 + 64*28 pairs).
__aicore__ inline void MergeCurrentPrefix(LocalTensor<float> next, LocalTensor<float> current,
                                          LocalTensor<float> old, uint16_t prefix)
{
    B8MergeToFree(old, BASE_TOPK, current, LEAVES * prefix, next, false);
}

__aicore__ __attribute__((always_inline)) inline uint32_t Update(
    LocalTensor<float> raw, LocalTensor<float> previous, LocalTensor<float> next,
    LocalTensor<int32_t> relative, int32_t origin, uint32_t window, bool scoresFinite = false)
{
    uint16_t prefix, witness;
    WitnessWidths(window, prefix, witness);
    auto leaves = raw[PAIR_WORDS];
    auto stats = next[PAIR_WORDS + 256];
    if (!scoresFinite) {
        FiniteWord(stats, raw, next);
    }
    SortLeaves(raw, relative, origin);
    auto offsets = next.ReinterpretCast<uint32_t>();
    auto omitted = next[64];
    auto selected = next[128];
    ShiftLeft(offsets, relative.ReinterpretCast<uint32_t>(), uint32_t(8), LEAVES);
    PipeBarrier<PIPE_V>();
    Gather(omitted, leaves, offsets, static_cast<uint32_t>(8 * prefix), LEAVES);
    Gather(selected, leaves, offsets, static_cast<uint32_t>(8 * (witness - 1)), LEAVES);
    PipeBarrier<PIPE_V>();
    WholeReduceMax(stats[8], omitted, 64, 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
    WholeReduceMin(stats[16], selected, 64, 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
    SetWaitFlag<HardEvent::V_S>(HardEvent::V_S);
    const bool finite = scoresFinite || stats.ReinterpretCast<uint32_t>().GetValue(0) < 0x3fc00000U;
    const float leafFloor = stats.GetValue(16);
    const float oldFloor = previous.GetValue(2 * (BASE_TOPK - LEAVES * witness - 1));
    const float floor = leafFloor < oldFloor ? leafFloor : oldFloor;
    const uint32_t magnitude = __builtin_bit_cast(uint32_t, floor) & 0x7fffffffU;
    const bool accept = finite && magnitude >= 0x00800000U && magnitude < 0x7f800000U &&
                        floor > stats.GetValue(8);
    SetWaitFlag<HardEvent::S_V>(HardEvent::S_V);
    if (accept) {
        // 64*witness current pairs and K-64*witness old pairs all strictly
        // outrank every omitted item. Retained ties use the original tree.
        auto auxiliary = previous[PAIR_WORDS];
        AscendC::DataCopyParams pack;
        pack.blockCount = LEAVES;
        pack.blockLen = prefix / 4;
        pack.srcStride = (32 - prefix) / 4;
        pack.dstStride = 0;
        DataCopy(raw, leaves, pack);
        PipeBarrier<PIPE_V>();
        MergeFour(auxiliary, raw, prefix, 16);
        MergeFour(raw, auxiliary, 4 * prefix, 4);
        MergeFour(auxiliary, raw, 16 * prefix, 1);
        MergeCurrentPrefix(next, auxiliary, previous, prefix);
        return 1;
    }
    MergeFour(raw, leaves, 32, 16);
    MergeFour(leaves, raw, 128, 4);
    MergeFour(raw, leaves, 512, 1);
    B8MergeToFree(previous, BASE_TOPK, raw, BASE_TOPK, next, true);
    return finite ? 0 : 2;
}
constexpr uint32_t GROUPS = LEAVES / 4;
constexpr uint16_t REPLAY_NONFINITE = 1;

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

__aicore__ inline void PackPrefixes(LocalTensor<float> dst, LocalTensor<float> src,
                                    uint16_t count, uint16_t width, uint16_t prefix)
{
    AscendC::DataCopyParams pack;
    pack.blockCount = count;
    pack.blockLen = prefix / 4;
    pack.srcStride = (width - prefix) / 4;
    pack.dstStride = 0;
    DataCopy(dst, src, pack);
    PipeBarrier<PIPE_V>();
}

// Keep complete Sort32 leaves for replay. Each group has four shortened
// leaves and fits in a separate bank from the temporary packed inputs.
__aicore__ inline void StageWitness(LocalTensor<float> raw, LocalTensor<float> leaves,
                                    LocalTensor<float> groups, LocalTensor<float> scratch,
                                    LocalTensor<float> stats, LocalTensor<int32_t> relative,
                                    int32_t origin, const PairPrefixConfig& config, bool scoresFinite = false)
{
    if (!scoresFinite) {
        FiniteWord(stats, raw, scratch);
    }
    auto absolute = raw[BASE_TOPK].ReinterpretCast<int32_t>();
    Adds(absolute, relative, origin, BASE_TOPK);
    PipeBarrier<PIPE_V>();
    AscendC::Sort32(leaves, raw, absolute.ReinterpretCast<uint32_t>(), LEAVES);
    PipeBarrier<PIPE_V>();

    PackPrefixes(raw, leaves, LEAVES, 32, config.leaf);
    MergeFour(groups, raw, config.leaf, GROUPS);

    auto leafOffsets = scratch.ReinterpretCast<uint32_t>();
    auto groupOffsets = scratch[64].ReinterpretCast<uint32_t>();
    auto leafOmitted = scratch[128];
    auto groupOmitted = scratch[192];
    auto groupKept = scratch[208];
    ShiftLeft(leafOffsets, relative.ReinterpretCast<uint32_t>(), uint32_t(8), LEAVES);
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

// There are K retained pairs at or above floor. Every omitted score must be
// strictly below floor so the native merge order decides all retained ties.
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
    if (magnitude < 0x00800000U || magnitude >= 0x7f800000U ||
        floor <= stats.GetValue(8) || floor <= stats.GetValue(16)) {
        return 0;
    }
    return floor > previous.GetValue(2 * (config.oldCap - 1)) ? config.oldCap : BASE_TOPK;
}

__aicore__ inline void FinishWitness(LocalTensor<float> raw, LocalTensor<float> leaves,
                                     LocalTensor<float> groups, LocalTensor<float> previous,
                                     LocalTensor<float> next, const PairPrefixConfig& config, uint16_t oldCount)
{
    if (oldCount > REPLAY_NONFINITE) {
        auto auxiliary = previous[PAIR_WORDS];
        PackPrefixes(raw, groups, GROUPS, 4 * config.leaf, config.group);
        MergeFour(auxiliary, raw, config.group, 4);
        const uint16_t width = 4 * config.group;
        auto tail0 = auxiliary[4 * width];
        auto tail1 = auxiliary[6 * width];
        B8MergeToFree(tail1, width, tail0, width, raw, false);

        // Each current tail and any shortened old tail is below the K
        // certified pairs. Exhausting the full old row emits K old pairs.
        AscendC::MrgSort4Info root;
        root.elementLengths[0] = width;
        root.elementLengths[1] = width;
        root.elementLengths[2] = 2 * width;
        root.elementLengths[3] = oldCount;
        root.ifExhaustedSuspension = true;
        root.validBit = 15;
        root.repeatTimes = 1;
        AscendC::MrgSortSrcList<float> streams;
        streams.src1 = auxiliary;
        streams.src2 = auxiliary[2 * width];
        streams.src3 = raw;
        streams.src4 = previous;
        AscendC::MrgSort<float>(next, streams, root);
        PipeBarrier<PIPE_V>();
    } else {
        MergeFour(raw, leaves, 32, 16);
        MergeFour(leaves, raw, 128, 4);
        MergeFour(raw, leaves, 512, 1);
        B8MergeToFree(previous, BASE_TOPK, raw, BASE_TOPK, next, true);
    }
}
} // namespace B8LeafPrefix
#endif
#line 54
template <typename QLIT>
class QLIVector {
public:
    // =================================类型定义区=================================
    static constexpr LI_LAYOUT Q_LAYOUT_T = QLIT::layout;
    static constexpr LI_LAYOUT K_LAYOUT_T = QLIT::keyLayout;
    static constexpr bool PAGE_ATTENTION = QLIT::pageAttention;
    static constexpr bool B8_SCALE_CACHE = PAGE_ATTENTION && Q_LAYOUT_T == LI_LAYOUT::TND &&
                                           K_LAYOUT_T == LI_LAYOUT::PA_BSND;
    static constexpr int32_t B8_SCALE_COUNT = 16384;
    static constexpr uint32_t B8_SCALE_OFFSET = 32 * 1024 / sizeof(half);
#line 61
    // MM输出数据类型, 当前只支持float
    using MM1_OUT_T = float;

    __aicore__ inline QLIVector(){};
    __aicore__ inline void SetKnownLd(bool enabled) { knownLd_ = enabled; }
    __aicore__ inline void SetB8Rotate(bool enabled) { useB8Rotate_ = enabled; }
    __aicore__ inline void ProcessVec0(const QLICommon::RunInfo& info);
    __aicore__ inline void WaitScoreWindow(const QLICommon::RunInfo& info)
    {
        if (useB8Rotate_ && QLIB8PrefillKernel::SplitB8ScoreWindow<QLIT>(constInfo_, info)) {
            AscendC::CrossCoreWaitFlag(QLIB8PrefillKernel::B8_FIRST_HALF_READY);
            return;
        }
        AscendC::CrossCoreWaitFlag(constInfo_.syncC1V1);
    }
    __aicore__ inline void ProcessVec1(const QLICommon::RunInfo& info);
    __aicore__ inline void ProcessLD(int32_t ownerCube = -1, int32_t ownerRow = -1, int32_t knownLast = -1, int32_t knownOut = 0);
    __aicore__ inline void InitBuffers(TPipe* pipe, bool directOnly);
    __aicore__ inline void InitParams(const struct QLICommon::ConstInfo& constInfo,
                                      const QLITilingData* __restrict tilingData, bool useUniformThreeRowQk);
    __aicore__ inline void InitVecWorkspaceTensor(GlobalTensor<half> vec0OutGm, GlobalTensor<MM1_OUT_T> mm1ResGm,
                                                  GlobalTensor<float> vec1ResGm, GlobalTensor<int64_t> vec1ParamGm);
    __aicore__ inline void InitVecInputTensor(GlobalTensor<half> weightsGm, GlobalTensor<half> qScaleGm,
                                              GlobalTensor<half> kScaleGm, GlobalTensor<int32_t> indiceOutGm,
                                              GlobalTensor<int32_t> blockTableGm);
    __aicore__ inline void CleanInvalidOutput(int64_t invalidS1offset);
    __aicore__ inline void AllocEventID();
    __aicore__ inline void FreeEventID();
    __aicore__ inline void InitLDBuffers(TPipe* pipe);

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
    // =================================常量区=================================

private:
    __aicore__ inline void GetKeyScale(const QLICommon::RunInfo& runInfo, const LocalTensor<half>& resUb,
                                       int64_t batchId, int64_t startS2, int64_t getLen);
    // ================================Local Buffer区====================================
    // queue
    TQue<QuePosition::VECIN, 1> inQueue_;
    TQue<QuePosition::VECOUT, 1> outQueue_;

    // tmp buff for vector
    TBuf<TPosition::VECCALC> sortOutBuf_;
    TBuf<TPosition::VECCALC> indexBuf_;
    TBuf<TPosition::VECCALC> paramBuf_;
    TBuf<TPosition::VECCALC> tmpBuf_;

    // tmp buff for LD
    TBuf<> ldToBeMrgBuf_;
    TBuf<> ldTmpBuf_;
    TBuf<> ldOutValueBuf_;
    TBuf<> ldOutIdxBuf_;

    LocalTensor<int32_t> globalTopkIndice_;
    LocalTensor<float> globalTopkUb_;

    int32_t blockId_ = -1;
    // para for vector
    int32_t groupInner_ = 0;
    int32_t globalTopkNum_ = 0;
    int64_t blockS2StartIdx_ = 0;
    bool useDecodeEarlyStop_ = false;
    bool knownLd_ = false;
    bool useB8Rotate_ = false;
    uint32_t rollingOwner_[2] = {0, 1};
    uint32_t rollingFree_ = 2;
    bool hasRolling_[2] = {false, false};
#if defined(__DAV_C220_VEC__) && (!defined(__TILING_KEY__) || (__TILING_KEY__ == 1157825026ULL))
    bool finiteLineage_[2];
#endif
#line 129
    __aicore__ inline void ResetRolling()
    {
        if (!useB8Rotate_) {
            InitSortOutBuf(globalTopkUb_, CeilDiv(s1BaseSize_, 2) * BASE_TOPK_VALUE_IDX_SIZE);
            return;
        }
        rollingOwner_[0] = 0;
        rollingOwner_[1] = 1;
        rollingFree_ = 2;
        hasRolling_[0] = false;
        hasRolling_[1] = false;
    }
    int32_t gSize_ = 0;
    int32_t kSeqSize_ = 0;
    int32_t kHeadNum_ = 0;
    int32_t qHeadNum_ = 0;
    int32_t s1BaseSize_ = 0;
    int32_t s2BaseSize_ = 0;
    int32_t kCacheBlockSize_ = 0;
    int32_t maxBlockNumPerBatch_ = 0;

    // para for LD
    uint32_t mrgListNum_ = 4;
    uint32_t paramNum_ = 16;

    struct QLICommon::ConstInfo constInfo_;
};

template <typename QLIT>
__aicore__ inline void QLIVector<QLIT>::GetKeyScale(const QLICommon::RunInfo& runInfo, const LocalTensor<half>& resUb,
                                                    int64_t batchId, int64_t startS2, int64_t getLen)
{
    // startS2一定能整除kCacheBlockSize_
    AscendC::DataCopyPadExtParams<half> padParams{false, 0, 0, 0};
    AscendC::DataCopyExtParams copyInParams;
    if constexpr (PAGE_ATTENTION) {
        int32_t startBlockTableIdx = startS2 / kCacheBlockSize_;
        int32_t startBlockTableOffset = startS2 % kCacheBlockSize_;
        int32_t blockTableBatchOffset = batchId * maxBlockNumPerBatch_;
        copyInParams.srcStride = 0;
        copyInParams.dstStride = 0;
        copyInParams.blockCount = 1;
        copyInParams.rsv = 0;
        int32_t resUbBaseOffset = 0;
        if (startBlockTableOffset > 0) {
            int32_t firstPartLen =
                kCacheBlockSize_ - startBlockTableOffset > getLen ? getLen : kCacheBlockSize_ - startBlockTableOffset;
            copyInParams.blockLen = firstPartLen * sizeof(half);
            int32_t blockId = blockTableGm.GetValue(blockTableBatchOffset + startBlockTableIdx);
            SetWaitFlag<HardEvent::S_MTE2>(HardEvent::S_MTE2);
            AscendC::DataCopyPad(resUb, kScaleGm[blockId * constInfo_.keyDequantScaleStride0 + startBlockTableOffset],
                                 copyInParams, padParams);
            startBlockTableIdx++;
            getLen = getLen - firstPartLen;
            resUbBaseOffset = firstPartLen;
        }
        int32_t getLoopNum = CeilDiv(getLen, kCacheBlockSize_);
        copyInParams.blockLen = kCacheBlockSize_ * sizeof(half);
        for (int32_t i = 0; i < getLoopNum; i++) {
            if (i == getLoopNum - 1) {
                copyInParams.blockLen = (getLen - i * kCacheBlockSize_) * sizeof(half);
            }
            int32_t blockId = blockTableGm.GetValue(blockTableBatchOffset + startBlockTableIdx + i);
            SetWaitFlag<HardEvent::S_MTE2>(HardEvent::S_MTE2);
            uint64_t kScaleOffset = blockId * constInfo_.keyDequantScaleStride0;
            AscendC::DataCopyPad(resUb[resUbBaseOffset + i * kCacheBlockSize_], kScaleGm[kScaleOffset], copyInParams,
                                 padParams);
        }
    } else {
        copyInParams.blockCount = 1;
        copyInParams.blockLen = getLen * sizeof(half);
        copyInParams.srcStride = 0;
        copyInParams.dstStride = 0;
        copyInParams.rsv = 0;
        AscendC::DataCopyPad(resUb, kScaleGm[runInfo.tensorKeyScaleOffset], copyInParams, padParams);
    }
}

template <typename QLIT>
__aicore__ inline void QLIVector<QLIT>::InitBuffers(TPipe* pipe, bool directOnly)
{
    if constexpr (B8_SCALE_CACHE) {
        if (!useB8Rotate_) {
            pipe->InitBuffer(paramBuf_, LD_PARAM_NUM * sizeof(int64_t));
        }
        const bool cachedScales = B8_SCALE_CACHE && useB8Rotate_;
        pipe->InitBuffer(inQueue_, 2, s2BaseSize_ * sizeof(float) * (cachedScales ? 1 : 2));                                    // 32KB
        pipe->InitBuffer(outQueue_, 1, BASE_TOPK * sizeof(float));                                         // 8 KB
        pipe->InitBuffer(indexBuf_, s2BaseSize_ * sizeof(int32_t));                                        // 8 KB
        if (useB8Rotate_) {
            // SortAll uses at most two 16-KiB regions. Only the destination of the
            // two-source, up-to-4096-pair merge needs 32 KiB, including its tail.
            pipe->InitBuffer(tmpBuf_, 64 * 1024);  // 32 KiB sort scratch and 32 KiB scale cache.
            pipe->InitBuffer(sortOutBuf_, 3 * 32 * 1024);
        } else {
            pipe->InitBuffer(tmpBuf_, 64 * 1024);
            pipe->InitBuffer(sortOutBuf_, CeilDiv(s1BaseSize_, 2) * BASE_TOPK_VALUE_IDX_SIZE * sizeof(float));
        }

        globalTopkIndice_ = indexBuf_.Get<int32_t>();
        globalTopkUb_ = sortOutBuf_.Get<float>();
        globalTopkNum_ = 0;

        // 基本块执行前初始化UB和GM
        // step1. 初始化一个有序索引 0 - s2BaseSize_
        ArithProgression<int32_t>(globalTopkIndice_, 0, 1, s2BaseSize_);
        // step2. globalTopkUb_ [CeilDiv(s1BaseSize_, 2), BASE_TOPK, 2]   -inf,-1
        ResetRolling();

        if (directOnly) {
            // ProcessVec1 takes needCopyOutGm for every valid row in this launch.
            return;
        }

        // step3. 初始化vec1ParamGm，是否进行LD的标志位设为-1(needFd=-1)
        // vec1ResIn32Gm = [aic, 2, s1BaseSize_, 16] int32
        // ws清零 [needFd, s2AcSeq, s2Start, s2End, isS2End, bn2idx, s1Idx, ......]
        LocalTensor<float> tmpBuff = outQueue_.AllocTensor<float>();
        Duplicate(tmpBuff.template ReinterpretCast<int32_t>(), -1, 2 * (s1BaseSize_ / 2) * paramNum_ * 2);
        outQueue_.EnQue<float>(tmpBuff);
        tmpBuff = outQueue_.DeQue<float>();
        int64_t wsInfoOffset = (blockId_ / 2) * s1BaseSize_ * 2 * paramNum_ +      // 2个AIV共同地址偏移
                               (blockId_ % 2) * (s1BaseSize_ / 2) * 2 * paramNum_; // 每个AIV的地址偏移，S1方向
        DataCopyPad(vec1ParamGm[wsInfoOffset], tmpBuff.template ReinterpretCast<int64_t>(),
                    {1, static_cast<uint16_t>((s1BaseSize_ / 2) * 2 * paramNum_ * sizeof(int64_t)), 0, 0});
        outQueue_.FreeTensor(tmpBuff);
    } else {
#line 210
        if (!useB8Rotate_) {
            pipe->InitBuffer(paramBuf_, LD_PARAM_NUM * sizeof(int64_t));
        }
        pipe->InitBuffer(inQueue_, 2, s2BaseSize_ * sizeof(float) * 2);                                    // 32KB
        pipe->InitBuffer(outQueue_, 1, BASE_TOPK * sizeof(float));                                         // 8 KB
        pipe->InitBuffer(indexBuf_, s2BaseSize_ * sizeof(int32_t));                                        // 8 KB
        if (useB8Rotate_) {
            // SortAll uses at most two 16-KiB regions. Only the destination of the
            // two-source, up-to-4096-pair merge needs 32 KiB, including its tail.
            pipe->InitBuffer(tmpBuf_, 48 * 1024);
            pipe->InitBuffer(sortOutBuf_, 3 * 32 * 1024);
        } else {
            pipe->InitBuffer(tmpBuf_, 64 * 1024);
            pipe->InitBuffer(sortOutBuf_, CeilDiv(s1BaseSize_, 2) * BASE_TOPK_VALUE_IDX_SIZE * sizeof(float));
        }

        globalTopkIndice_ = indexBuf_.Get<int32_t>();
        globalTopkUb_ = sortOutBuf_.Get<float>();
        globalTopkNum_ = 0;

        // 基本块执行前初始化UB和GM
        // step1. 初始化一个有序索引 0 - s2BaseSize_
        ArithProgression<int32_t>(globalTopkIndice_, 0, 1, s2BaseSize_);
        // step2. globalTopkUb_ [CeilDiv(s1BaseSize_, 2), BASE_TOPK, 2]   -inf,-1
        ResetRolling();
        if (useB8Rotate_) {
            InitSortOutBuf(tmpBuf_.Get<float>()[4 * BASE_TOPK], BASE_TOPK_VALUE_IDX_SIZE);
        }

        if (directOnly) {
            // ProcessVec1 takes needCopyOutGm for every valid row in this launch.
            return;
        }

        // step3. 初始化vec1ParamGm，是否进行LD的标志位设为-1(needFd=-1)
        // vec1ResIn32Gm = [aic, 2, s1BaseSize_, 16] int32
        // ws清零 [needFd, s2AcSeq, s2Start, s2End, isS2End, bn2idx, s1Idx, ......]
        LocalTensor<float> tmpBuff = outQueue_.AllocTensor<float>();
        Duplicate(tmpBuff.template ReinterpretCast<int32_t>(), -1, 2 * (s1BaseSize_ / 2) * paramNum_ * 2);
        outQueue_.EnQue<float>(tmpBuff);
        tmpBuff = outQueue_.DeQue<float>();
        int64_t wsInfoOffset = (blockId_ / 2) * s1BaseSize_ * 2 * paramNum_ +      // 2个AIV共同地址偏移
                               (blockId_ % 2) * (s1BaseSize_ / 2) * 2 * paramNum_; // 每个AIV的地址偏移，S1方向
        DataCopyPad(vec1ParamGm[wsInfoOffset], tmpBuff.template ReinterpretCast<int64_t>(),
                    {1, static_cast<uint16_t>((s1BaseSize_ / 2) * 2 * paramNum_ * sizeof(int64_t)), 0, 0});
        outQueue_.FreeTensor(tmpBuff);
    }
#line 256

}

template <typename QLIT>
__aicore__ inline void QLIVector<QLIT>::InitLDBuffers(TPipe* pipe)
{
    pipe->Reset();
    pipe->InitBuffer(ldToBeMrgBuf_, BASE_TOPK_VALUE_IDX_SIZE * mrgListNum_ * sizeof(float));
    pipe->InitBuffer(ldTmpBuf_, BASE_TOPK_VALUE_IDX_SIZE * mrgListNum_ * sizeof(float));
    pipe->InitBuffer(ldOutValueBuf_, BASE_TOPK * sizeof(float));
    pipe->InitBuffer(ldOutIdxBuf_, BASE_TOPK * sizeof(int32_t));
}

template <typename QLIT>
__aicore__ inline void QLIVector<QLIT>::InitParams(const struct QLICommon::ConstInfo& constInfo,
                                                   const QLITilingData* __restrict tilingData,
                                                   bool useUniformThreeRowQk)
{
    this->constInfo_ = constInfo;
    useDecodeEarlyStop_ = useUniformThreeRowQk && constInfo.kSeqSize >= 262144 &&
        constInfo.s1BaseSize == 6 && constInfo.s2BaseSize == BASE_TOPK;
    blockS2StartIdx_ = 0;
    gSize_ = constInfo.gSize;
    kSeqSize_ = constInfo.kSeqSize;
    // define N2 para
    qHeadNum_ = constInfo.qHeadNum;
    kHeadNum_ = constInfo.kHeadNum;
    // define MMBase para
    s1BaseSize_ = constInfo.s1BaseSize; // 4
    s2BaseSize_ = constInfo.s2BaseSize; // 2048
    kCacheBlockSize_ = constInfo.kCacheBlockSize;
    maxBlockNumPerBatch_ = constInfo.maxBlockNumPerBatch;
    blockId_ = GetBlockIdx();
}

template <typename QLIT>
__aicore__ inline void QLIVector<QLIT>::InitVecInputTensor(GlobalTensor<half> weightsGm, GlobalTensor<half> qScaleGm,
                                                           GlobalTensor<half> kScaleGm,
                                                           GlobalTensor<int32_t> indiceOutGm,
                                                           GlobalTensor<int32_t> blockTableGm)
{
    this->weightsGm = weightsGm;
    this->qScaleGm = qScaleGm;
    this->kScaleGm = kScaleGm;
    this->indiceOutGm = indiceOutGm;
    this->blockTableGm = blockTableGm;
}

template <typename QLIT>
__aicore__ inline void QLIVector<QLIT>::InitVecWorkspaceTensor(GlobalTensor<half> vec0OutGm,
                                                               GlobalTensor<MM1_OUT_T> mm1ResGm,
                                                               GlobalTensor<float> vec1ResGm,
                                                               GlobalTensor<int64_t> vec1ParamGm)
{
    this->mm1ResGm = mm1ResGm;
    this->vec1ResGm = vec1ResGm;
    this->vec0OutGm = vec0OutGm;
    this->vec1ParamGm = vec1ParamGm;
}

template <typename QLIT>
__aicore__ inline void QLIVector<QLIT>::AllocEventID()
{}

template <typename QLIT>
__aicore__ inline void QLIVector<QLIT>::FreeEventID()
{}

template <typename QLIT>
__aicore__ inline void QLIVector<QLIT>::CleanInvalidOutput(int64_t invalidS1offset)
{
    // init -1 and copy to output
    LocalTensor<float> valueULocal = outQueue_.AllocTensor<float>();
    LocalTensor<int32_t> idxULocal1 = valueULocal.template ReinterpretCast<int32_t>();
    Duplicate(idxULocal1, constInfo_.INVALID_IDX, constInfo_.sparseCount);
    outQueue_.EnQue<float>(valueULocal);
    valueULocal = outQueue_.DeQue<float>();
    QLIB8PrefillServiceVec::CopyOut(indiceOutGm[invalidS1offset], idxULocal1, constInfo_.sparseCount);
    outQueue_.FreeTensor(valueULocal);
}

template <typename QLIT>
__aicore__ inline void QLIVector<QLIT>::ProcessVec0(const QLICommon::RunInfo& info)
{
    // 只需要一个v核做
    if (blockId_ % 2 != 0) {
        return;
    }
    int32_t cuBaseS1Idx = info.gS1Idx * s1BaseSize_;
    // 计算输出w基地址偏移 偶数循环 -> 0 + aic_offset  奇数循环 -> 4*64 + aic_offset
    int64_t vec0OutGmOffset = (info.loop % 2) * ((s1BaseSize_ * gSize_ * BLOCK_CUBE));
    const bool packedLayout = QLIB8PrefillKernel::PairedWsEnabled<QLIT>(constInfo_);
    if (packedLayout) {
        vec0OutGmOffset *= 2;
    }
    // 计算输入weight的地址偏移，qScale的地址偏移与weight相同
    int64_t weightGmOffset = info.tensorWeightsOffset + cuBaseS1Idx * qHeadNum_;
    // 当前需要计算的S1行数，处理尾块场景
    int32_t cuS1ProcNum = cuBaseS1Idx + s1BaseSize_ > info.actS1Size ? info.actS1Size % s1BaseSize_ : s1BaseSize_;
    int32_t cuProcEleNum = CeilAlign(cuS1ProcNum * gSize_, 32); // 32: UB对齐

    LocalTensor<half> inWeightsUb = inQueue_.AllocTensor<half>();
    LocalTensor<half> inQScaleUb = inWeightsUb[cuProcEleNum];
    AscendC::DataCopyPadExtParams<half> padParams{false, 0, 0, 0};
    AscendC::DataCopyExtParams copyInParams;
    copyInParams.blockCount = 1;
    copyInParams.blockLen = cuS1ProcNum * gSize_ * sizeof(half);
    copyInParams.srcStride = 0;
    copyInParams.dstStride = 0;
    copyInParams.rsv = 0;
    AscendC::DataCopyPad(inWeightsUb, weightsGm[weightGmOffset], copyInParams, padParams);
    AscendC::DataCopyPad(inQScaleUb, qScaleGm[weightGmOffset], copyInParams, padParams);

    inQueue_.EnQue<half>(inWeightsUb);
    inWeightsUb = inQueue_.DeQue<half>();
    AscendC::Mul(inWeightsUb, inWeightsUb, inQScaleUb, cuProcEleNum);
    PipeBarrier<PIPE_V>();
    LocalTensor<half> resUb = outQueue_.AllocTensor<half>();
    constexpr uint32_t packedBegin = 4 * 32 * 16;
    const bool packedOnly = useB8Rotate_ && QLIB8PrefillKernel::UseFourRowN128<QLIT>(constInfo_, info);
    if (!packedOnly) {
        AscendC::Brcb(resUb, inWeightsUb, static_cast<uint8_t>(cuProcEleNum / 8), {1, 8});
    }
    if (packedLayout && cuS1ProcNum == 4) {
        constexpr uint32_t rowElements = 32 * 16;
        constexpr uint64_t laneZero = 0xFFFEFFFEFFFEFFFEULL;
        constexpr uint64_t laneOne = 0xFFFDFFFDFFFDFFFDULL;
        uint64_t clearOther0[2] = {laneZero, laneZero};
        uint64_t clearOther1[2] = {laneOne, laneOne};
        constexpr uint64_t laneTwo = 0xFFFBFFFBFFFBFFFBULL;
        constexpr uint64_t laneThree = 0xFFF7FFF7FFF7FFF7ULL;
        const bool fourRows = QLIB8PrefillKernel::UseFourRowN128<QLIT>(constInfo_, info);
        const uint64_t keepThird = fourRows ? laneTwo : laneZero;
        const uint64_t keepFourth = fourRows ? laneThree : laneOne;
        uint64_t clearThird[2] = {keepThird, keepThird};
        uint64_t clearFourth[2] = {keepFourth, keepFourth};
        auto packed = resUb[4 * rowElements];
        AscendC::Brcb(packed, inWeightsUb, 16, {1, 8});
        PipeBarrier<PIPE_V>();
        AscendC::Duplicate(packed, static_cast<half>(0), clearOther0, 4, 1, 8);
        AscendC::Duplicate(packed[rowElements], static_cast<half>(0), clearOther1, 4, 1, 8);
        AscendC::Duplicate(packed[2 * rowElements], static_cast<half>(0), clearThird, 4, 1, 8);
        AscendC::Duplicate(packed[3 * rowElements], static_cast<half>(0), clearFourth, 4, 1, 8);
    }
    inQueue_.FreeTensor(inWeightsUb);

    outQueue_.EnQue<half>(resUb);
    resUb = outQueue_.DeQue<half>();
    AscendC::DataCopyParams copyOutParams;
    copyOutParams.blockCount = 1;
    copyOutParams.blockLen = cuS1ProcNum * gSize_ * BLOCK_CUBE * sizeof(half);
    if (!packedOnly && packedLayout && cuS1ProcNum == 4) {
        copyOutParams.blockLen *= 2;
    }
    copyOutParams.srcStride = 0;
    copyOutParams.dstStride = 0;
    const uint32_t packedOffset = packedOnly ? packedBegin : 0;
    AscendC::DataCopyPad(vec0OutGm[vec0OutGmOffset + packedOffset], resUb[packedOffset], copyOutParams);
    outQueue_.FreeTensor(resUb);
}

template <typename QLIT>
__aicore__ inline void QLIVector<QLIT>::ProcessVec1(const QLICommon::RunInfo& info)
{
    if constexpr (B8_SCALE_CACHE) {
        int32_t cuBaseS1Idx = info.gS1Idx * s1BaseSize_;
        int32_t cuBaseS2Idx = info.s2Idx * s2BaseSize_;

        // 计算基本块基地址偏移 偶数循环 -> 0 + aic_offset  奇数循环 -> 4*2048 + aic_offset
        int64_t mmGmOffset = (info.loop % 2) * (s1BaseSize_ * s2BaseSize_);
    if constexpr (QLIB8PrefillKernel::FOUR_SCORE_SLOT_LAYOUT<QLIT>) {
        if (QLIB8PrefillKernel::ScoreSlotCount<QLIT>(constInfo_) == 4) {
            mmGmOffset = (info.loop & 3U) * (s1BaseSize_ * s2BaseSize_);
        }
    }

        // cuS1BeginIdxPerAiv: 每个AIV的S1起始偏移
        int32_t cuS1BeginIdxPerAiv = cuBaseS1Idx;
        int32_t cuS1ProcNum =
            cuS1BeginIdxPerAiv + s1BaseSize_ > info.actS1Size ? info.actS1Size % s1BaseSize_ : s1BaseSize_;
        // cuS1ProcNumPerAiv: 每个AIv的S1计算量
        int32_t cuS1ProcNumPerAiv = blockId_ % 2 == 0 ? CeilDiv(cuS1ProcNum, 2) : (cuS1ProcNum / 2);
        cuS1BeginIdxPerAiv += (blockId_ % 2) * CeilDiv(cuS1ProcNum, 2);
        // 基本块基地址偏移奇数核加一个S1地址偏移
        mmGmOffset += (blockId_ % 2) * CeilDiv(cuS1ProcNum, 2) * s2BaseSize_;
        // 非首个基本块, M(S1)轴发生切换需要初始化
        if (info.loop != 0 && info.s2Idx == 0) {
            // globalTopkUb_ value,index=-inf,-1
            ResetRolling();
            blockS2StartIdx_ = 0;
        } else if (info.loop == 0) {
            blockS2StartIdx_ = info.s2Idx;
        }
        // cuRealAcSeq: 当前基本块S1对应的AcSeq
        int32_t cuRealAcSeq = info.actS2Size;
        if (constInfo_.attenMaskFlag) {
            // attenMask true场景
            cuRealAcSeq = info.actS2Size - (info.actS1Size - cuS1BeginIdxPerAiv);
        }

        // LD输出S1方向偏移，保证2个Vector输出的内容连续
        uint32_t ldS1Offset = (blockId_ % 2 == 0) ? s1BaseSize_ / 2 - cuS1ProcNumPerAiv : 0;
        const bool optimizeLongQuery = constInfo_.attenMaskFlag && info.actS1Size >= LONG_QUERY_MIN_SIZE;
        const bool decodeFullWindow = useDecodeEarlyStop_ && info.actS1Size == 6 && info.actS2Size == constInfo_.kSeqSize &&
            info.gS1Idx == 0 && info.actMBaseSize == 192 && info.actualSingleProcessSInnerSize == BASE_TOPK &&
            cuS1ProcNum == 6 && cuS1ProcNumPerAiv == 3 &&
            static_cast<uint64_t>(cuBaseS2Idx) + BASE_TOPK + 5 <= info.actS2Size;
        const bool cachedScales = B8_SCALE_CACHE && useB8Rotate_;
        if constexpr (B8_SCALE_CACHE) {
            const int32_t batch = static_cast<int32_t>(info.bIdx);
#if defined(__DAV_C220_VEC__) && (!defined(__TILING_KEY__) || (__TILING_KEY__ == 1157825026ULL))
            constexpr int32_t weightFinite = 1;
            constexpr int32_t scaleFinite = 2;
            constexpr int32_t stampShift = 2;
            const int32_t stamp = (batch + 1) << stampShift;
            if (cachedScales && (globalTopkNum_ >> stampShift) != batch + 1) {
                auto scratch = tmpBuf_.Get<half>();
                auto scaleCache = scratch[B8_SCALE_OFFSET];
                SetWaitFlag<HardEvent::V_MTE2>(HardEvent::V_MTE2);
                GetKeyScale(info, scaleCache, batch, 0, B8_SCALE_COUNT);
                SetWaitFlag<HardEvent::MTE2_V>(HardEvent::MTE2_V);
                auto stats = inQueue_.AllocTensor<half>();
                const bool finite = B8LeafPrefix::FiniteHalf<B8_SCALE_COUNT>(scaleCache, scratch, stats);
                inQueue_.FreeTensor(stats);
                globalTopkNum_ = stamp | (finite ? scaleFinite : 0);
            }
            if (cachedScales && info.isFirstS2InnerLoop && (globalTopkNum_ & scaleFinite) != 0) {
                // INT8 QK/1024 <= 2048, so 32 finite half weights and
                // a finite half key scale cannot overflow the FP32 score.
                constexpr uint32_t inputs = 2 * 32;
                auto weights = inQueue_.AllocTensor<half>();
                auto queryScales = weights[inputs];
                const uint64_t offset = info.tensorWeightsOffset + cuS1BeginIdxPerAiv * qHeadNum_;
                DataCopy(weights, weightsGm[offset], inputs);
                DataCopy(queryScales, qScaleGm[offset], inputs);
                inQueue_.EnQue<half>(weights);
                weights = inQueue_.DeQue<half>();
                Mul(weights, weights, queryScales, inputs);
                PipeBarrier<PIPE_V>();
                const bool finite = B8LeafPrefix::FiniteHalf<inputs>(weights, weights[2 * inputs], weights[3 * inputs]);
                globalTopkNum_ = (globalTopkNum_ & ~weightFinite) | (finite ? weightFinite : 0);
                inQueue_.FreeTensor(weights);
            }
#else
            if (cachedScales && globalTopkNum_ != batch + 1) {
                // The cache follows the logical page order and is shared by all rows of this request.
                SetWaitFlag<HardEvent::V_MTE2>(HardEvent::V_MTE2);
                GetKeyScale(info, tmpBuf_.Get<half>()[B8_SCALE_OFFSET], batch, 0, B8_SCALE_COUNT);
                SetWaitFlag<HardEvent::MTE2_V>(HardEvent::MTE2_V);
                globalTopkNum_ = batch + 1;
            }
#endif
        }
        const bool fullPair = useB8Rotate_ && cuS1ProcNumPerAiv == 2 &&
            cuRealAcSeq + 1 >= cuBaseS2Idx + static_cast<int32_t>(BASE_TOPK);
        constexpr int32_t halfWindow = BASE_TOPK / 2;
        const bool early = useB8Rotate_ && QLIB8PrefillKernel::SplitB8ScoreWindow<QLIT>(constInfo_, info);
        LocalTensor<float> earlyScores[2];
        LocalTensor<float> earlyScale;
        if (early) {
            // The first FIX flag has already been consumed. The score
            // credit remains owned by this window until both rows finish.
            for (int32_t row = 0; row < 2; ++row) {
                auto score = inQueue_.AllocTensor<float>();
                AscendC::DataCopy(score, mm1ResGm[mmGmOffset + row * s2BaseSize_], halfWindow);
                inQueue_.EnQue<float>(score);
                // Keep each physical tile after dequeue. The logical queue has depth one.
                earlyScores[row] = inQueue_.DeQue<float>();
            }
            const uint32_t sibling = rollingOwner_[1];
            earlyScale = globalTopkUb_[(2 * sibling + 1) * BASE_TOPK_VALUE_IDX_SIZE];
            auto halfScale = tmpBuf_.Get<half>()[B8_SCALE_OFFSET + cuBaseS2Idx];
            AscendC::Cast(earlyScale, halfScale, RoundMode::CAST_NONE, BASE_TOPK);
            PipeBarrier<PIPE_V>();
            for (int32_t row = 0; row < 2; ++row) {
                AscendC::Mul(earlyScores[row], earlyScores[row], earlyScale, halfWindow);
            }
            AscendC::CrossCoreWaitFlag(constInfo_.syncC1V1);
            for (int32_t row = 0; row < 2; ++row) {
                AscendC::DataCopy(earlyScores[row][halfWindow],
                                  mm1ResGm[mmGmOffset + row * s2BaseSize_ + halfWindow], halfWindow);
            }
            SetWaitFlag<HardEvent::MTE2_V>(HardEvent::MTE2_V);
        }
        for (int innerS1Idx = 0; innerS1Idx < cuS1ProcNumPerAiv; innerS1Idx++) {
            if (constInfo_.attenMaskFlag) {
                cuRealAcSeq += 1;
            }
            int32_t cuS2Len = cuBaseS2Idx + s2BaseSize_ >= cuRealAcSeq ? cuRealAcSeq - cuBaseS2Idx : s2BaseSize_;
            int32_t cuS1Idx = cuS1BeginIdxPerAiv + innerS1Idx;
            if (cuRealAcSeq > 0 && cuS2Len > 0) {
                int32_t cuS2LenVecAlign = CeilDiv(cuS2Len, s2BaseSize_) * s2BaseSize_;
                int32_t sortLen = cuS2LenVecAlign;
                if (optimizeLongQuery && cuS2Len <= 1024) {
                    // SortAll supports 128, 256, 384, 512, 1024 and the full 2048.
                    sortLen = cuS2Len <= 512 ? CeilDiv(cuS2Len, 128) * 128 : 1024;
                }
                LocalTensor<float> mmInUb;
                if (early) {
                    mmInUb = earlyScores[innerS1Idx];
                    AscendC::Mul(mmInUb[halfWindow], mmInUb[halfWindow], earlyScale[halfWindow], halfWindow);
                    PipeBarrier<PIPE_V>();
                } else {
                    mmInUb = inQueue_.AllocTensor<float>();
                    LocalTensor<float> kScaleUb = cachedScales ? tmpBuf_.Get<float>() : mmInUb[cuS2LenVecAlign];
                    LocalTensor<half> kScaleTUb = cachedScales ? tmpBuf_.Get<half>()[B8_SCALE_OFFSET + cuBaseS2Idx] :
                        kScaleUb.template ReinterpretCast<half>()[cuS2LenVecAlign];
                    AscendC::DataCopyPadExtParams<float> padParams{false, 0, 0, 0};
                    AscendC::DataCopyPadExtParams<half> padTParams{false, 0, 0, 0};
                    AscendC::DataCopyExtParams copyInParams;
                    copyInParams.blockCount = 1;
                    copyInParams.blockLen = cuS2Len * sizeof(float);
                    copyInParams.srcStride = 0;
                    copyInParams.dstStride = 0;
                    copyInParams.rsv = 0;
                    AscendC::DataCopyPad(mmInUb, mm1ResGm[mmGmOffset + innerS1Idx * s2BaseSize_], copyInParams, padParams);
                    if (!cachedScales && (!fullPair || innerS1Idx == 0)) {
                        GetKeyScale(info, kScaleTUb, info.bIdx, cuBaseS2Idx, cuS2Len);
                    }
                    inQueue_.EnQue<float>(mmInUb);
                    mmInUb = inQueue_.DeQue<float>();
                    if (fullPair) {
                        // Row 1's previous Top2048 occupies the first 16 KiB of its 32-KiB bank.
                        // Row 0 merges into a different bank. Both Mul instructions consume this scale.
                        const uint32_t sibling = rollingOwner_[1];
                        kScaleUb = globalTopkUb_[(2 * sibling + 1) * BASE_TOPK_VALUE_IDX_SIZE];
                    }
                    if (!fullPair || innerS1Idx == 0) {
                        AscendC::Cast(kScaleUb, kScaleTUb, RoundMode::CAST_NONE, cuS2Len);
                    }
                    PipeBarrier<PIPE_V>();
                    AscendC::Mul(mmInUb, mmInUb, kScaleUb, cuS2Len);
                    PipeBarrier<PIPE_V>();
                }
                LocalTensor<float> sortBuff = tmpBuf_.Get<float>();
                LocalTensor<float> sortScoreUb = sortBuff;
                LocalTensor<float> sortIndiceUb = sortBuff[cuS2LenVecAlign];
#if defined(__DAV_C220_VEC__) && (!defined(__TILING_KEY__) || (__TILING_KEY__ == 1157825026ULL))
                PipeBarrier<PIPE_V>();
                if (!(PAGE_ATTENTION && Q_LAYOUT_T == LI_LAYOUT::TND && K_LAYOUT_T == LI_LAYOUT::PA_BSND &&
                      cuS2Len == BASE_TOPK)) {
                    Duplicate(sortScoreUb.template ReinterpretCast<int32_t>(), QLIB8PrefillServiceVec::NEG_INF, sortLen);
                    PipeBarrier<PIPE_V>();
                }
                Adds(sortScoreUb, mmInUb, 0.0f, cuS2Len);
#else
#line 470
                PipeBarrier<PIPE_V>();
                Duplicate(sortScoreUb.template ReinterpretCast<int32_t>(), QLIB8PrefillServiceVec::NEG_INF, sortLen);
                PipeBarrier<PIPE_V>();
                Adds(sortScoreUb, mmInUb, 0.0f, cuS2Len);
#endif
#line 474
                PipeBarrier<PIPE_V>();
                inQueue_.FreeTensor(mmInUb);
#if defined(__DAV_C220_VEC__) && (!defined(__TILING_KEY__) || (__TILING_KEY__ == 1157825026ULL))
                if constexpr (PAGE_ATTENTION && Q_LAYOUT_T == LI_LAYOUT::TND && K_LAYOUT_T == LI_LAYOUT::PA_BSND) {
                    // The first row must be strictly nonterminal. Its sibling
                    // has at least as many visible keys and shares this fence.
                    const bool scoresFinite = cachedScales && (globalTopkNum_ & 3) == 3;
                    const uint32_t depth = info.s2Idx - blockS2StartIdx_;
                    const bool pairedUpdate = fullPair && AscendC::GetBlockNum() == 24 && !info.isAllLoopEnd &&
                        cuBaseS2Idx + static_cast<int32_t>(BASE_TOPK) <
                            cuRealAcSeq - (constInfo_.attenMaskFlag ? innerS1Idx : 0) &&
                        hasRolling_[0] && hasRolling_[1];
                    if (pairedUpdate && depth >= 2 && finiteLineage_[innerS1Idx]) {
                        const uint32_t owner = rollingOwner_[innerS1Idx];
                        auto previous = globalTopkUb_[owner * 2 * BASE_TOPK_VALUE_IDX_SIZE];
                        auto next = globalTopkUb_[rollingFree_ * 2 * BASE_TOPK_VALUE_IDX_SIZE];
                        if (B8LeafPrefix::TryCompact(sortBuff, previous, next, globalTopkIndice_, cuBaseS2Idx, depth,
                                                      scoresFinite)) {
                            rollingOwner_[innerS1Idx] = rollingFree_;
                            rollingFree_ = owner;
                            continue;
                        }
                    }
                    if (depth < 2 && pairedUpdate && finiteLineage_[0] && finiteLineage_[1]) {
                        const uint32_t firstOwner = rollingOwner_[0];
                        const uint32_t secondOwner = rollingOwner_[1];
                        auto first = globalTopkUb_[firstOwner * 2 * BASE_TOPK_VALUE_IDX_SIZE];
                        auto second = globalTopkUb_[secondOwner * 2 * BASE_TOPK_VALUE_IDX_SIZE];
                        auto free = globalTopkUb_[rollingFree_ * 2 * BASE_TOPK_VALUE_IDX_SIZE];
                        auto firstLeaves = first[BASE_TOPK_VALUE_IDX_SIZE];
                        auto secondLeaves = sortBuff[BASE_TOPK_VALUE_IDX_SIZE];
                        auto firstGroups = free[BASE_TOPK_VALUE_IDX_SIZE];
                        auto secondGroups = second[BASE_TOPK_VALUE_IDX_SIZE];
                        // At most 3584 float words of firstGroups precede these two stats blocks.
                        auto firstStats = firstGroups[3840];
                        auto secondStats = firstGroups[3872];
                        const auto config = B8LeafPrefix::PairPrefixes(info.s2Idx - blockS2StartIdx_);
                        if (innerS1Idx == 0) {
                            B8LeafPrefix::StageWitness(sortBuff, firstLeaves, firstGroups, free, firstStats,
                                                       globalTopkIndice_, cuBaseS2Idx, config, scoresFinite);
                            continue;
                        }
                        B8LeafPrefix::StageWitness(sortBuff, secondLeaves, secondGroups, free, secondStats,
                                                   globalTopkIndice_, cuBaseS2Idx, config, scoresFinite);
                        SetWaitFlag<HardEvent::V_S>(HardEvent::V_S);
                        const uint16_t firstCount = B8LeafPrefix::WitnessDecision(firstStats, first, config, scoresFinite);
                        const uint16_t secondCount = B8LeafPrefix::WitnessDecision(secondStats, second, config, scoresFinite);
                        SetWaitFlag<HardEvent::S_V>(HardEvent::S_V);
                        B8LeafPrefix::FinishWitness(sortBuff, firstLeaves, firstGroups, first, free, config, firstCount);
                        B8LeafPrefix::FinishWitness(sortBuff, secondLeaves, secondGroups, second, first, config, secondCount);
                        finiteLineage_[0] = firstCount != B8LeafPrefix::REPLAY_NONFINITE;
                        finiteLineage_[1] = secondCount != B8LeafPrefix::REPLAY_NONFINITE;
                        rollingOwner_[0] = rollingFree_;
                        rollingOwner_[1] = firstOwner;
                        rollingFree_ = secondOwner;
                        continue;
                    }
                    if (useB8Rotate_ && AscendC::GetBlockNum() == 24 && cuS2Len == BASE_TOPK &&
                        !info.isAllLoopEnd && cuBaseS2Idx + static_cast<int32_t>(BASE_TOPK) < cuRealAcSeq &&
                        (!hasRolling_[innerS1Idx] || finiteLineage_[innerS1Idx])) {
                        const uint32_t owner = rollingOwner_[innerS1Idx];
                        auto next = globalTopkUb_[rollingFree_ * 2 * BASE_TOPK_VALUE_IDX_SIZE];
                        if (!hasRolling_[innerS1Idx]) {
                            auto seed = globalTopkUb_[owner * 2 * BASE_TOPK_VALUE_IDX_SIZE];
                            finiteLineage_[innerS1Idx] = B8LeafPrefix::SeedCached(sortBuff, next, seed,
                                                                           globalTopkIndice_, cuBaseS2Idx, scoresFinite);
                        } else {
                            auto previous = globalTopkUb_[owner * 2 * BASE_TOPK_VALUE_IDX_SIZE];
                            const uint32_t status = B8LeafPrefix::Update(sortBuff, previous, next, globalTopkIndice_,
                                                                        cuBaseS2Idx, info.s2Idx - blockS2StartIdx_, scoresFinite);
                            finiteLineage_[innerS1Idx] = status != 2;
                        }
                        rollingOwner_[innerS1Idx] = rollingFree_;
                        rollingFree_ = owner;
                        hasRolling_[innerS1Idx] = true;
                        continue;
                    }
                }
#endif
#line 476
                bool terminalCompact = false;
                const bool isS2End = cuBaseS2Idx + s2BaseSize_ >= cuRealAcSeq;
                const bool needCopyOutGm = blockS2StartIdx_ == 0 && isS2End;
                auto rowRolling = globalTopkUb_[innerS1Idx * BASE_TOPK_VALUE_IDX_SIZE];
#if defined(__DAV_C220_VEC__) && (!defined(__TILING_KEY__) || (__TILING_KEY__ == 1157825026ULL))
                if (useB8Rotate_ && needCopyOutGm && !info.isAllLoopEnd &&
                    cuS2Len > BASE_TOPK / 2 && cuS2Len < BASE_TOPK &&
                    sortLen == BASE_TOPK && cachedScales && (globalTopkNum_ & 3) == 3 &&
                    hasRolling_[innerS1Idx] && finiteLineage_[innerS1Idx]) {
                    // The old K are finite. Padding in the current source is
                    // -infinity, so it cannot meet the compact cutoff.
                    const uint32_t owner = rollingOwner_[innerS1Idx];
                    auto previous = globalTopkUb_[owner * 2 * BASE_TOPK_VALUE_IDX_SIZE];
                    auto next = globalTopkUb_[rollingFree_ * 2 * BASE_TOPK_VALUE_IDX_SIZE];
                    constexpr uint16_t witness = 128;
                    terminalCompact = B8LeafPrefix::TryCompact(sortBuff, previous, next, globalTopkIndice_,
                        cuBaseS2Idx, info.s2Idx - blockS2StartIdx_, true, witness);
                    if (terminalCompact) {
                        rollingOwner_[innerS1Idx] = rollingFree_;
                        rollingFree_ = owner;
                        rowRolling = next;
                    }
                }
#endif
                if (!terminalCompact) {
                    LocalTensor<int32_t> sortIndiceUbInt = sortIndiceUb.template ReinterpretCast<int32_t>();
                    // 无效数据索引填充为-1
                    if (sortLen != cuS2Len) {
                        Duplicate(sortIndiceUbInt, QLIB8PrefillServiceVec::INVALID_INDEX, sortLen);
                        PipeBarrier<PIPE_V>();
                    }
                    Adds(sortIndiceUbInt, globalTopkIndice_, static_cast<int32_t>(cuBaseS2Idx), cuS2Len);
                    PipeBarrier<PIPE_V>();
                    LocalTensor<float> tmpSortBuf = sortBuff[2 * cuS2LenVecAlign];
                    QLIB8PrefillServiceVec::SortAll(sortBuff, tmpSortBuf, sortIndiceUbInt.template ReinterpretCast<uint32_t>(),
                                            sortLen);
                    int32_t mergeSrcLen = cuS2LenVecAlign;
                    if (optimizeLongQuery && (info.loop == 0 || info.s2Idx == 0) && cuS2Len < cuS2LenVecAlign) {
                        // The rolling queue still contains only padding. Omitted padding pairs are interchangeable.
                        constexpr int32_t MERGE_SRC_ALIGN = 32;
                        mergeSrcLen = CeilDiv(cuS2Len, MERGE_SRC_ALIGN) * MERGE_SRC_ALIGN;
                    } else if (sortLen < cuS2LenVecAlign) {
                        // Keep source padding ahead of equal-score rolling entries on later tiles.
                        InitSortOutBuf(sortBuff[2 * sortLen], 2 * (cuS2LenVecAlign - sortLen));
                    }
                    PipeBarrier<PIPE_V>();
                    const bool allowStop = optimizeLongQuery || (decodeFullWindow && cuS2Len == BASE_TOPK);
                    if (useB8Rotate_) {
                        const uint32_t old = rollingOwner_[innerS1Idx];
                        auto previous = globalTopkUb_[old * 2 * BASE_TOPK_VALUE_IDX_SIZE];
                        if (!hasRolling_[innerS1Idx]) {
                            InitSortOutBuf(previous, BASE_TOPK_VALUE_IDX_SIZE);
                        }
                        auto next = globalTopkUb_[rollingFree_ * 2 * BASE_TOPK_VALUE_IDX_SIZE];
                        B8MergeToFree(previous, BASE_TOPK, sortBuff, mergeSrcLen, next, allowStop);
                        rollingOwner_[innerS1Idx] = rollingFree_;
                        rollingFree_ = old;
                        rowRolling = next;
                        hasRolling_[innerS1Idx] = true;
                    } else {
                        QLIB8PrefillServiceVec::MergeSort(rowRolling, BASE_TOPK, sortBuff, mergeSrcLen, tmpSortBuf, allowStop);
                    }
                    PipeBarrier<PIPE_V>();
                }
                // 中间结果保存
                bool needCopyWsGm = info.isAllLoopEnd || isS2End;
                if (needCopyOutGm) {
                    LocalTensor<uint32_t> idxULocal = outQueue_.AllocTensor<uint32_t>();
                    ExtractIndex(idxULocal,
                                 rowRolling.template ReinterpretCast<uint32_t>(),
                                 BASE_TOPK);
                    PipeBarrier<PIPE_V>();
                    if (useB8Rotate_) {
                        hasRolling_[innerS1Idx] = false;
                    } else {
                        InitSortOutBuf(rowRolling, BASE_TOPK_VALUE_IDX_SIZE);
                    }
                    outQueue_.EnQue<uint32_t>(idxULocal);
                    idxULocal = outQueue_.DeQue<uint32_t>();
                    QLIB8PrefillServiceVec::CopyOut(indiceOutGm[info.indiceOutOffset + cuS1Idx * constInfo_.sparseCount],
                                           idxULocal.template ReinterpretCast<int32_t>(), constInfo_.sparseCount);
                    outQueue_.FreeTensor(idxULocal);
                } else if (needCopyWsGm) {
                    // vec1Res Gm = [aic, s1BaseSize_, 2, 2, topkOut_] float32
                    // vec1Param Gm = [aic, s1BaseSize_, 2, 16] int64
                    //     16 = [needFd, s2AcSeq, s2Start, s2End, isS2End, bn2idx, s1Idx, S1ProcNum, ......]

                    int64_t wsOffset =
                        (blockId_ / 2) * s1BaseSize_ * 2 * BASE_TOPK_VALUE_IDX_SIZE +       // 2个AIV共同地址偏移
                        (blockId_ % 2) * (s1BaseSize_ / 2) * 2 * BASE_TOPK_VALUE_IDX_SIZE + // 每个AIV的地址偏移，S1方向
                        (ldS1Offset + innerS1Idx) * 2 * BASE_TOPK_VALUE_IDX_SIZE;
                    int64_t wsInfoOffset = (blockId_ / 2) * s1BaseSize_ * 2 * paramNum_ + // 2个AIV共同地址偏移
                                           (blockId_ % 2) * (s1BaseSize_ / 2) * 2 * paramNum_ + // 每个AIV的地址偏移，S1方向
                                           (ldS1Offset + innerS1Idx) * 2 * paramNum_;

                    if (knownLd_) {
                        if (blockS2StartIdx_ == 0) {
                            wsOffset += BASE_TOPK_VALUE_IDX_SIZE;
                        }
                        SetWaitFlag<HardEvent::V_MTE3>(HardEvent::V_MTE3);
                        QLIB8PrefillServiceVec::CopyOut(vec1ResGm[wsOffset], rowRolling, BASE_TOPK_VALUE_IDX_SIZE);
                        SetWaitFlag<HardEvent::MTE3_V>(HardEvent::MTE3_V);
                        continue;
                    }
                    LocalTensor<int64_t> tmpiBuff;
                    if (useB8Rotate_) {
                        // The completed rolling merge was the last vector reader of sort input.
                        SetWaitFlag<HardEvent::V_S>(HardEvent::V_S);
                        tmpiBuff = tmpBuf_.Get<int64_t>();
                    } else {
                        tmpiBuff = paramBuf_.Get<int64_t>();
                    }
                    SetWaitFlag<HardEvent::MTE3_S>(HardEvent::MTE3_S);
                    tmpiBuff.SetValue(0, static_cast<int64_t>(1));
                    tmpiBuff.SetValue(1, static_cast<int64_t>(cuRealAcSeq));
                    tmpiBuff.SetValue(2, static_cast<int64_t>(blockS2StartIdx_));
                    tmpiBuff.SetValue(3, static_cast<int64_t>(cuBaseS2Idx + cuS2Len));
                    tmpiBuff.SetValue(4, static_cast<int64_t>(isS2End));
                    tmpiBuff.SetValue(5, static_cast<int64_t>(info.bN2Idx));
                    tmpiBuff.SetValue(6, static_cast<int64_t>(cuS1Idx));
                    tmpiBuff.SetValue(7, static_cast<int64_t>(cuS1ProcNum));
                    tmpiBuff.SetValue(8, static_cast<int64_t>(info.indiceOutOffset + cuS1Idx * constInfo_.sparseCount));
                    // 写入头尾判断
                    // [head, tail]
                    // head: 与前面规约，与前后规约
                    // tail: 与后面规约
                    bool isTailReduce = blockS2StartIdx_ == 0; // 一定是isLastTile
                    // WS偏移规则 blockS2StartIdx_ != 0
                    // 跟前面块做规约 写到0偏移 不用做计算 blockS2StartIdx_ == 0 and !isS2End
                    // 跟后面块做规约 写到1偏移  需要 + s1BaseSize_, BASE_TOPK*2
                    if (isTailReduce) { // S2不是最后结束的数据就需要往后做规约，放入第二块ws
                        wsInfoOffset += paramNum_;
                        wsOffset += BASE_TOPK_VALUE_IDX_SIZE;
                    }
                    SetWaitFlag<HardEvent::S_MTE3>(HardEvent::S_MTE3);
                    QLIB8PrefillServiceVec::CopyOut(vec1ParamGm[wsInfoOffset], tmpiBuff, 16);
                    SetWaitFlag<HardEvent::V_MTE3>(HardEvent::V_MTE3);
                    QLIB8PrefillServiceVec::CopyOut(vec1ResGm[wsOffset], rowRolling,
                                           BASE_TOPK_VALUE_IDX_SIZE);
                    SetWaitFlag<HardEvent::MTE3_V>(HardEvent::MTE3_V);
                }
            } else if (cuRealAcSeq <= 0) {
                CleanInvalidOutput(info.indiceOutOffset + cuS1Idx * constInfo_.sparseCount);
            }
        }

        // BNSD场景无效S1 输出-1
        if (Q_LAYOUT_T == LI_LAYOUT::BSND) {
            // 最后一个S1的基本块, 需要 >= info.actS1Size
            bool isS1LoopEnd = (cuBaseS1Idx + s1BaseSize_) >= info.actS1Size;
            int32_t invalidS1Num = constInfo_.qSeqSize - info.actS1Size;
            // blockS2StartIdx_ == 0 控制S2从开始的核去做冗余清理
            if (invalidS1Num > 0 && isS1LoopEnd && blockS2StartIdx_ == 0) {
                int32_t s1NumPerAiv = blockId_ % 2 == 0 ? CeilDiv(invalidS1Num, 2) : (invalidS1Num / 2);
                int32_t s1OffsetPerAiv = info.actS1Size + (blockId_ % 2) * CeilDiv(invalidS1Num, 2);
                for (int innerS1Idx = 0; innerS1Idx < s1NumPerAiv; innerS1Idx++) {
                    CleanInvalidOutput(info.indiceOutOffset + (s1OffsetPerAiv + innerS1Idx) * constInfo_.sparseCount);
                }
            }

            int32_t invalidS1Num2 = info.actS1Size - info.actS2Size;
            if (invalidS1Num2 > 0 && isS1LoopEnd && blockS2StartIdx_ == 0 && constInfo_.attenMaskFlag) {
                int32_t s1NumPerAiv = blockId_ % 2 == 0 ? CeilDiv(invalidS1Num2, 2) : (invalidS1Num2 / 2);
                int32_t s1OffsetPerAiv = (blockId_ % 2) * CeilDiv(invalidS1Num2, 2);
                for (int innerS1Idx = 0; innerS1Idx < s1NumPerAiv; innerS1Idx++) {
                    CleanInvalidOutput((info.bN2Idx * constInfo_.qSeqSize + s1OffsetPerAiv + innerS1Idx) *
                                       constInfo_.sparseCount);
                }
            }
        }

        if (info.isLastS2InnerLoop) {
            // S2最后一个Loop后, 下一个基本块初始从0开始
            blockS2StartIdx_ = 0;
        }
    } else {
#line 386
        int32_t cuBaseS1Idx = info.gS1Idx * s1BaseSize_;
        int32_t cuBaseS2Idx = info.s2Idx * s2BaseSize_;

        // 计算基本块基地址偏移 偶数循环 -> 0 + aic_offset  奇数循环 -> 4*2048 + aic_offset
        int64_t mmGmOffset = (info.loop % 2) * (s1BaseSize_ * s2BaseSize_);
    if constexpr (QLIB8PrefillKernel::FOUR_SCORE_SLOT_LAYOUT<QLIT>) {
        if (QLIB8PrefillKernel::ScoreSlotCount<QLIT>(constInfo_) == 4) {
            mmGmOffset = (info.loop & 3U) * (s1BaseSize_ * s2BaseSize_);
        }
    }

        // cuS1BeginIdxPerAiv: 每个AIV的S1起始偏移
        int32_t cuS1BeginIdxPerAiv = cuBaseS1Idx;
        int32_t cuS1ProcNum =
            cuS1BeginIdxPerAiv + s1BaseSize_ > info.actS1Size ? info.actS1Size % s1BaseSize_ : s1BaseSize_;
        // cuS1ProcNumPerAiv: 每个AIv的S1计算量
        int32_t cuS1ProcNumPerAiv = blockId_ % 2 == 0 ? CeilDiv(cuS1ProcNum, 2) : (cuS1ProcNum / 2);
        cuS1BeginIdxPerAiv += (blockId_ % 2) * CeilDiv(cuS1ProcNum, 2);
        // 基本块基地址偏移奇数核加一个S1地址偏移
        mmGmOffset += (blockId_ % 2) * CeilDiv(cuS1ProcNum, 2) * s2BaseSize_;
        // 非首个基本块, M(S1)轴发生切换需要初始化
        if (info.loop != 0 && info.s2Idx == 0) {
            // globalTopkUb_ value,index=-inf,-1
            ResetRolling();
            blockS2StartIdx_ = 0;
        } else if (info.loop == 0) {
            blockS2StartIdx_ = info.s2Idx;
        }
        // cuRealAcSeq: 当前基本块S1对应的AcSeq
        int32_t cuRealAcSeq = info.actS2Size;
        if (constInfo_.attenMaskFlag) {
            // attenMask true场景
            cuRealAcSeq = info.actS2Size - (info.actS1Size - cuS1BeginIdxPerAiv);
        }

        // LD输出S1方向偏移，保证2个Vector输出的内容连续
        uint32_t ldS1Offset = (blockId_ % 2 == 0) ? s1BaseSize_ / 2 - cuS1ProcNumPerAiv : 0;
        const bool optimizeLongQuery = constInfo_.attenMaskFlag && info.actS1Size >= LONG_QUERY_MIN_SIZE;
        const bool decodeFullWindow = useDecodeEarlyStop_ && info.actS1Size == 6 && info.actS2Size == constInfo_.kSeqSize &&
            info.gS1Idx == 0 && info.actMBaseSize == 192 && info.actualSingleProcessSInnerSize == BASE_TOPK &&
            cuS1ProcNum == 6 && cuS1ProcNumPerAiv == 3 &&
            static_cast<uint64_t>(cuBaseS2Idx) + BASE_TOPK + 5 <= info.actS2Size;
        const bool fullPair = useB8Rotate_ && cuS1ProcNumPerAiv == 2 &&
            cuRealAcSeq + 1 >= cuBaseS2Idx + static_cast<int32_t>(BASE_TOPK);
        for (int innerS1Idx = 0; innerS1Idx < cuS1ProcNumPerAiv; innerS1Idx++) {
            if (constInfo_.attenMaskFlag) {
                cuRealAcSeq += 1;
            }
            int32_t cuS2Len = cuBaseS2Idx + s2BaseSize_ >= cuRealAcSeq ? cuRealAcSeq - cuBaseS2Idx : s2BaseSize_;
            int32_t cuS1Idx = cuS1BeginIdxPerAiv + innerS1Idx;
            if (cuRealAcSeq > 0 && cuS2Len > 0) {
                int32_t cuS2LenVecAlign = CeilDiv(cuS2Len, s2BaseSize_) * s2BaseSize_;
                int32_t sortLen = cuS2LenVecAlign;
                if (optimizeLongQuery && cuS2Len <= 1024) {
                    // SortAll supports 128, 256, 384, 512, 1024 and the full 2048.
                    sortLen = cuS2Len <= 512 ? CeilDiv(cuS2Len, 128) * 128 : 1024;
                }
                LocalTensor<float> mmInUb = inQueue_.AllocTensor<float>();
                LocalTensor<float> kScaleUb = mmInUb[cuS2LenVecAlign];
                LocalTensor<half> kScaleTUb = kScaleUb.template ReinterpretCast<half>()[cuS2LenVecAlign];
                AscendC::DataCopyPadExtParams<float> padParams{false, 0, 0, 0};
                AscendC::DataCopyPadExtParams<half> padTParams{false, 0, 0, 0};
                AscendC::DataCopyExtParams copyInParams;
                copyInParams.blockCount = 1;
                copyInParams.blockLen = cuS2Len * sizeof(float);
                copyInParams.srcStride = 0;
                copyInParams.dstStride = 0;
                copyInParams.rsv = 0;
                AscendC::DataCopyPad(mmInUb, mm1ResGm[mmGmOffset + innerS1Idx * s2BaseSize_], copyInParams, padParams);
                if (!fullPair || innerS1Idx == 0) {
                    GetKeyScale(info, kScaleTUb, info.bIdx, cuBaseS2Idx, cuS2Len);
                }
                inQueue_.EnQue<float>(mmInUb);
                mmInUb = inQueue_.DeQue<float>();
                if (fullPair) {
                    // Row 1's previous Top2048 occupies the first 16 KiB of its 32-KiB bank.
                    // Row 0 merges into a different bank. Both Mul instructions consume this scale.
                    const uint32_t sibling = rollingOwner_[1];
                    kScaleUb = globalTopkUb_[(2 * sibling + 1) * BASE_TOPK_VALUE_IDX_SIZE];
                }
                if (!fullPair || innerS1Idx == 0) {
                    AscendC::Cast(kScaleUb, kScaleTUb, RoundMode::CAST_NONE, cuS2Len);
                }
                PipeBarrier<PIPE_V>();
                AscendC::Mul(mmInUb, mmInUb, kScaleUb, cuS2Len);
                PipeBarrier<PIPE_V>();
                LocalTensor<float> sortBuff = tmpBuf_.Get<float>();
                LocalTensor<float> sortScoreUb = sortBuff;
                LocalTensor<float> sortIndiceUb = sortBuff[cuS2LenVecAlign];
#if defined(__DAV_C220_VEC__) && (!defined(__TILING_KEY__) || (__TILING_KEY__ == 1157825026ULL))
                PipeBarrier<PIPE_V>();
                if (!(PAGE_ATTENTION && Q_LAYOUT_T == LI_LAYOUT::TND && K_LAYOUT_T == LI_LAYOUT::PA_BSND &&
                      cuS2Len == BASE_TOPK)) {
                    Duplicate(sortScoreUb.template ReinterpretCast<int32_t>(), QLIB8PrefillServiceVec::NEG_INF, sortLen);
                    PipeBarrier<PIPE_V>();
                }
                Adds(sortScoreUb, mmInUb, 0.0f, cuS2Len);
#else
#line 470
                PipeBarrier<PIPE_V>();
                Duplicate(sortScoreUb.template ReinterpretCast<int32_t>(), QLIB8PrefillServiceVec::NEG_INF, sortLen);
                PipeBarrier<PIPE_V>();
                Adds(sortScoreUb, mmInUb, 0.0f, cuS2Len);
#endif
#line 474
                PipeBarrier<PIPE_V>();
                inQueue_.FreeTensor(mmInUb);
#if defined(__DAV_C220_VEC__) && (!defined(__TILING_KEY__) || (__TILING_KEY__ == 1157825026ULL))
                if constexpr (PAGE_ATTENTION && Q_LAYOUT_T == LI_LAYOUT::TND && K_LAYOUT_T == LI_LAYOUT::PA_BSND) {
                    // The first row must be strictly nonterminal. Its sibling
                    // has at least as many visible keys and shares this fence.
                    const uint32_t depth = info.s2Idx - blockS2StartIdx_;
                    const bool pairedUpdate = fullPair && AscendC::GetBlockNum() == 24 && !info.isAllLoopEnd &&
                        cuBaseS2Idx + static_cast<int32_t>(BASE_TOPK) <
                            cuRealAcSeq - (constInfo_.attenMaskFlag ? innerS1Idx : 0) &&
                        hasRolling_[0] && hasRolling_[1];
                    if (pairedUpdate && depth >= 2 && finiteLineage_[innerS1Idx]) {
                        const uint32_t owner = rollingOwner_[innerS1Idx];
                        auto previous = globalTopkUb_[owner * 2 * BASE_TOPK_VALUE_IDX_SIZE];
                        auto next = globalTopkUb_[rollingFree_ * 2 * BASE_TOPK_VALUE_IDX_SIZE];
                        if (B8LeafPrefix::TryCompact(sortBuff, previous, next, globalTopkIndice_, cuBaseS2Idx, depth)) {
                            rollingOwner_[innerS1Idx] = rollingFree_;
                            rollingFree_ = owner;
                            continue;
                        }
                    }
                    if (depth < 2 && pairedUpdate && finiteLineage_[0] && finiteLineage_[1]) {
                        const uint32_t firstOwner = rollingOwner_[0];
                        const uint32_t secondOwner = rollingOwner_[1];
                        auto first = globalTopkUb_[firstOwner * 2 * BASE_TOPK_VALUE_IDX_SIZE];
                        auto second = globalTopkUb_[secondOwner * 2 * BASE_TOPK_VALUE_IDX_SIZE];
                        auto free = globalTopkUb_[rollingFree_ * 2 * BASE_TOPK_VALUE_IDX_SIZE];
                        auto firstLeaves = first[BASE_TOPK_VALUE_IDX_SIZE];
                        auto secondLeaves = sortBuff[BASE_TOPK_VALUE_IDX_SIZE];
                        auto firstGroups = free[BASE_TOPK_VALUE_IDX_SIZE];
                        auto secondGroups = second[BASE_TOPK_VALUE_IDX_SIZE];
                        // At most 3584 float words of firstGroups precede these two stats blocks.
                        auto firstStats = firstGroups[3840];
                        auto secondStats = firstGroups[3872];
                        const auto config = B8LeafPrefix::PairPrefixes(info.s2Idx - blockS2StartIdx_);
                        if (innerS1Idx == 0) {
                            B8LeafPrefix::StageWitness(sortBuff, firstLeaves, firstGroups, free, firstStats,
                                                       globalTopkIndice_, cuBaseS2Idx, config);
                            continue;
                        }
                        B8LeafPrefix::StageWitness(sortBuff, secondLeaves, secondGroups, free, secondStats,
                                                   globalTopkIndice_, cuBaseS2Idx, config);
                        SetWaitFlag<HardEvent::V_S>(HardEvent::V_S);
                        const uint16_t firstCount = B8LeafPrefix::WitnessDecision(firstStats, first, config);
                        const uint16_t secondCount = B8LeafPrefix::WitnessDecision(secondStats, second, config);
                        SetWaitFlag<HardEvent::S_V>(HardEvent::S_V);
                        B8LeafPrefix::FinishWitness(sortBuff, firstLeaves, firstGroups, first, free, config, firstCount);
                        B8LeafPrefix::FinishWitness(sortBuff, secondLeaves, secondGroups, second, first, config, secondCount);
                        finiteLineage_[0] = firstCount != B8LeafPrefix::REPLAY_NONFINITE;
                        finiteLineage_[1] = secondCount != B8LeafPrefix::REPLAY_NONFINITE;
                        rollingOwner_[0] = rollingFree_;
                        rollingOwner_[1] = firstOwner;
                        rollingFree_ = secondOwner;
                        continue;
                    }
                    if (useB8Rotate_ && AscendC::GetBlockNum() == 24 && cuS2Len == BASE_TOPK &&
                        !info.isAllLoopEnd && cuBaseS2Idx + static_cast<int32_t>(BASE_TOPK) < cuRealAcSeq &&
                        (!hasRolling_[innerS1Idx] || finiteLineage_[innerS1Idx])) {
                        const uint32_t owner = rollingOwner_[innerS1Idx];
                        auto next = globalTopkUb_[rollingFree_ * 2 * BASE_TOPK_VALUE_IDX_SIZE];
                        if (!hasRolling_[innerS1Idx]) {
                            finiteLineage_[innerS1Idx] = B8LeafPrefix::Seed(sortBuff, next, globalTopkIndice_, cuBaseS2Idx);
                        } else {
                            auto previous = globalTopkUb_[owner * 2 * BASE_TOPK_VALUE_IDX_SIZE];
                            const uint32_t status = B8LeafPrefix::Update(sortBuff, previous, next, globalTopkIndice_,
                                                                        cuBaseS2Idx, info.s2Idx - blockS2StartIdx_);
                            finiteLineage_[innerS1Idx] = status != 2;
                        }
                        rollingOwner_[innerS1Idx] = rollingFree_;
                        rollingFree_ = owner;
                        hasRolling_[innerS1Idx] = true;
                        continue;
                    }
                }
#endif
#line 476
                LocalTensor<int32_t> sortIndiceUbInt = sortIndiceUb.template ReinterpretCast<int32_t>();
                // 无效数据索引填充为-1
                if (sortLen != cuS2Len) {
                    Duplicate(sortIndiceUbInt, QLIB8PrefillServiceVec::INVALID_INDEX, sortLen);
                    PipeBarrier<PIPE_V>();
                }
                Adds(sortIndiceUbInt, globalTopkIndice_, static_cast<int32_t>(cuBaseS2Idx), cuS2Len);
                PipeBarrier<PIPE_V>();
                LocalTensor<float> tmpSortBuf = sortBuff[2 * cuS2LenVecAlign];
                QLIB8PrefillServiceVec::SortAll(sortBuff, tmpSortBuf, sortIndiceUbInt.template ReinterpretCast<uint32_t>(),
                                        sortLen);
                int32_t mergeSrcLen = cuS2LenVecAlign;
                if (optimizeLongQuery && (info.loop == 0 || info.s2Idx == 0) && cuS2Len < cuS2LenVecAlign) {
                    // The rolling queue still contains only padding. Omitted padding pairs are interchangeable.
                    constexpr int32_t MERGE_SRC_ALIGN = 32;
                    mergeSrcLen = CeilDiv(cuS2Len, MERGE_SRC_ALIGN) * MERGE_SRC_ALIGN;
                } else if (sortLen < cuS2LenVecAlign) {
                    // Keep source padding ahead of equal-score rolling entries on later tiles.
                    InitSortOutBuf(sortBuff[2 * sortLen], 2 * (cuS2LenVecAlign - sortLen));
                }
                PipeBarrier<PIPE_V>();
                auto rowRolling = globalTopkUb_[innerS1Idx * BASE_TOPK_VALUE_IDX_SIZE];
                const bool allowStop = optimizeLongQuery || (decodeFullWindow && cuS2Len == BASE_TOPK);
                if (useB8Rotate_) {
                    const uint32_t old = rollingOwner_[innerS1Idx];
                    auto previous = hasRolling_[innerS1Idx] ? globalTopkUb_[old * 2 * BASE_TOPK_VALUE_IDX_SIZE]
                                                            : sortBuff[4 * BASE_TOPK];
                    auto next = globalTopkUb_[rollingFree_ * 2 * BASE_TOPK_VALUE_IDX_SIZE];
                    B8MergeToFree(previous, BASE_TOPK, sortBuff, mergeSrcLen, next, allowStop);
                    rollingOwner_[innerS1Idx] = rollingFree_;
                    rollingFree_ = old;
                    rowRolling = next;
                    hasRolling_[innerS1Idx] = true;
                } else {
                    QLIB8PrefillServiceVec::MergeSort(rowRolling, BASE_TOPK, sortBuff, mergeSrcLen, tmpSortBuf, allowStop);
                }
                PipeBarrier<PIPE_V>();
                bool isS2End = cuBaseS2Idx + s2BaseSize_ >= cuRealAcSeq;
                bool needCopyOutGm = blockS2StartIdx_ == 0 && isS2End;
                // 中间结果保存
                bool needCopyWsGm = info.isAllLoopEnd || isS2End;
                if (needCopyOutGm) {
                    LocalTensor<uint32_t> idxULocal = outQueue_.AllocTensor<uint32_t>();
                    ExtractIndex(idxULocal,
                                 rowRolling.template ReinterpretCast<uint32_t>(),
                                 BASE_TOPK);
                    PipeBarrier<PIPE_V>();
                    if (useB8Rotate_) {
                        hasRolling_[innerS1Idx] = false;
                    } else {
                        InitSortOutBuf(rowRolling, BASE_TOPK_VALUE_IDX_SIZE);
                    }
                    outQueue_.EnQue<uint32_t>(idxULocal);
                    idxULocal = outQueue_.DeQue<uint32_t>();
                    QLIB8PrefillServiceVec::CopyOut(indiceOutGm[info.indiceOutOffset + cuS1Idx * constInfo_.sparseCount],
                                           idxULocal.template ReinterpretCast<int32_t>(), constInfo_.sparseCount);
                    outQueue_.FreeTensor(idxULocal);
                } else if (needCopyWsGm) {
                    // vec1Res Gm = [aic, s1BaseSize_, 2, 2, topkOut_] float32
                    // vec1Param Gm = [aic, s1BaseSize_, 2, 16] int64
                    //     16 = [needFd, s2AcSeq, s2Start, s2End, isS2End, bn2idx, s1Idx, S1ProcNum, ......]

                    int64_t wsOffset =
                        (blockId_ / 2) * s1BaseSize_ * 2 * BASE_TOPK_VALUE_IDX_SIZE +       // 2个AIV共同地址偏移
                        (blockId_ % 2) * (s1BaseSize_ / 2) * 2 * BASE_TOPK_VALUE_IDX_SIZE + // 每个AIV的地址偏移，S1方向
                        (ldS1Offset + innerS1Idx) * 2 * BASE_TOPK_VALUE_IDX_SIZE;
                    int64_t wsInfoOffset = (blockId_ / 2) * s1BaseSize_ * 2 * paramNum_ + // 2个AIV共同地址偏移
                                           (blockId_ % 2) * (s1BaseSize_ / 2) * 2 * paramNum_ + // 每个AIV的地址偏移，S1方向
                                           (ldS1Offset + innerS1Idx) * 2 * paramNum_;

                    if (knownLd_) {
                        if (blockS2StartIdx_ == 0) {
                            wsOffset += BASE_TOPK_VALUE_IDX_SIZE;
                        }
                        SetWaitFlag<HardEvent::V_MTE3>(HardEvent::V_MTE3);
                        QLIB8PrefillServiceVec::CopyOut(vec1ResGm[wsOffset], rowRolling, BASE_TOPK_VALUE_IDX_SIZE);
                        SetWaitFlag<HardEvent::MTE3_V>(HardEvent::MTE3_V);
                        continue;
                    }
                    LocalTensor<int64_t> tmpiBuff;
                    if (useB8Rotate_) {
                        // The completed rolling merge was the last vector reader of sort input.
                        SetWaitFlag<HardEvent::V_S>(HardEvent::V_S);
                        tmpiBuff = tmpBuf_.Get<int64_t>();
                    } else {
                        tmpiBuff = paramBuf_.Get<int64_t>();
                    }
                    SetWaitFlag<HardEvent::MTE3_S>(HardEvent::MTE3_S);
                    tmpiBuff.SetValue(0, static_cast<int64_t>(1));
                    tmpiBuff.SetValue(1, static_cast<int64_t>(cuRealAcSeq));
                    tmpiBuff.SetValue(2, static_cast<int64_t>(blockS2StartIdx_));
                    tmpiBuff.SetValue(3, static_cast<int64_t>(cuBaseS2Idx + cuS2Len));
                    tmpiBuff.SetValue(4, static_cast<int64_t>(isS2End));
                    tmpiBuff.SetValue(5, static_cast<int64_t>(info.bN2Idx));
                    tmpiBuff.SetValue(6, static_cast<int64_t>(cuS1Idx));
                    tmpiBuff.SetValue(7, static_cast<int64_t>(cuS1ProcNum));
                    tmpiBuff.SetValue(8, static_cast<int64_t>(info.indiceOutOffset + cuS1Idx * constInfo_.sparseCount));
                    // 写入头尾判断
                    // [head, tail]
                    // head: 与前面规约，与前后规约
                    // tail: 与后面规约
                    bool isTailReduce = blockS2StartIdx_ == 0; // 一定是isLastTile
                    // WS偏移规则 blockS2StartIdx_ != 0
                    // 跟前面块做规约 写到0偏移 不用做计算 blockS2StartIdx_ == 0 and !isS2End
                    // 跟后面块做规约 写到1偏移  需要 + s1BaseSize_, BASE_TOPK*2
                    if (isTailReduce) { // S2不是最后结束的数据就需要往后做规约，放入第二块ws
                        wsInfoOffset += paramNum_;
                        wsOffset += BASE_TOPK_VALUE_IDX_SIZE;
                    }
                    SetWaitFlag<HardEvent::S_MTE3>(HardEvent::S_MTE3);
                    QLIB8PrefillServiceVec::CopyOut(vec1ParamGm[wsInfoOffset], tmpiBuff, 16);
                    SetWaitFlag<HardEvent::V_MTE3>(HardEvent::V_MTE3);
                    QLIB8PrefillServiceVec::CopyOut(vec1ResGm[wsOffset], rowRolling,
                                           BASE_TOPK_VALUE_IDX_SIZE);
                    SetWaitFlag<HardEvent::MTE3_V>(HardEvent::MTE3_V);
                }
            } else if (cuRealAcSeq <= 0) {
                CleanInvalidOutput(info.indiceOutOffset + cuS1Idx * constInfo_.sparseCount);
            }
        }

        // BNSD场景无效S1 输出-1
        if (Q_LAYOUT_T == LI_LAYOUT::BSND) {
            // 最后一个S1的基本块, 需要 >= info.actS1Size
            bool isS1LoopEnd = (cuBaseS1Idx + s1BaseSize_) >= info.actS1Size;
            int32_t invalidS1Num = constInfo_.qSeqSize - info.actS1Size;
            // blockS2StartIdx_ == 0 控制S2从开始的核去做冗余清理
            if (invalidS1Num > 0 && isS1LoopEnd && blockS2StartIdx_ == 0) {
                int32_t s1NumPerAiv = blockId_ % 2 == 0 ? CeilDiv(invalidS1Num, 2) : (invalidS1Num / 2);
                int32_t s1OffsetPerAiv = info.actS1Size + (blockId_ % 2) * CeilDiv(invalidS1Num, 2);
                for (int innerS1Idx = 0; innerS1Idx < s1NumPerAiv; innerS1Idx++) {
                    CleanInvalidOutput(info.indiceOutOffset + (s1OffsetPerAiv + innerS1Idx) * constInfo_.sparseCount);
                }
            }

            int32_t invalidS1Num2 = info.actS1Size - info.actS2Size;
            if (invalidS1Num2 > 0 && isS1LoopEnd && blockS2StartIdx_ == 0 && constInfo_.attenMaskFlag) {
                int32_t s1NumPerAiv = blockId_ % 2 == 0 ? CeilDiv(invalidS1Num2, 2) : (invalidS1Num2 / 2);
                int32_t s1OffsetPerAiv = (blockId_ % 2) * CeilDiv(invalidS1Num2, 2);
                for (int innerS1Idx = 0; innerS1Idx < s1NumPerAiv; innerS1Idx++) {
                    CleanInvalidOutput((info.bN2Idx * constInfo_.qSeqSize + s1OffsetPerAiv + innerS1Idx) *
                                       constInfo_.sparseCount);
                }
            }
        }

        if (info.isLastS2InnerLoop) {
            // S2最后一个Loop后, 下一个基本块初始从0开始
            blockS2StartIdx_ = 0;
        }
    }
#line 626

}

template <typename QLIT>
__aicore__ inline void QLIVector<QLIT>::ProcessLD(int32_t ownerCube, int32_t ownerRow, int32_t knownLast, int32_t knownOut)
{
    const int32_t curCubeId = ownerCube >= 0 ? ownerCube : blockId_ / 2;
    int32_t tmpCubeId = curCubeId;

    int64_t s2ActSeq;
    int64_t s2Start;
    int64_t s2End;
    int64_t isS2End;
    int64_t bn2Idx;
    int64_t s1Idx;
    uint32_t acc_list_num = 0;
    int64_t bIdx = 0;
    int64_t needFd;
    int64_t wsOffset;
    int64_t wsInfoOffset = 0;
    int64_t nextneedFd;
    int64_t valueOffset = 0;
    int64_t outOffset = 0;

    LocalTensor<float> curValueIdxUb = ldToBeMrgBuf_.Get<float>();
    LocalTensor<float> tmpUb = ldTmpBuf_.Get<float>();

    uint32_t s1LdStartIdx = 0;
    uint32_t s1VecNum = 1;
    if (ownerRow >= 0) {
        // The single-request six-row launch has one published tail per row at ownerCube.
        s1LdStartIdx = ownerRow;
    } else {
        // Find the contiguous tail records owned by this cube and split them between its AIVs.
        uint32_t s1ProcNum = 0;
        uint64_t paramGmCoreOffset = tmpCubeId * s1BaseSize_ * 2 * paramNum_;
        for (uint32_t innerS1Idx = 0; innerS1Idx < s1BaseSize_; innerS1Idx++) {
            needFd = vec1ParamGm.GetValue(paramGmCoreOffset + innerS1Idx * 2 * paramNum_ + paramNum_);
            if (needFd == 1) {
                s1LdStartIdx = (s1ProcNum == 0) ? innerS1Idx : s1LdStartIdx;
                s1ProcNum++;
            }
        }
        if (s1ProcNum == 0) {
            return;
        }
        s1VecNum = CeilDiv(s1ProcNum, 2);
        if (blockId_ % 2 == 1) {
            s1LdStartIdx = s1LdStartIdx + s1VecNum;
            s1VecNum = s1ProcNum - s1VecNum;
        }
    }
    for (uint32_t innerS1Idx = s1LdStartIdx; innerS1Idx < s1LdStartIdx + s1VecNum; innerS1Idx++) {
        // 重置偏移
        tmpCubeId = curCubeId;
        acc_list_num = 0;
        valueOffset = 0;

        // 搬入数据
        wsOffset = tmpCubeId * s1BaseSize_ * 2 * BASE_TOPK_VALUE_IDX_SIZE + // 2个AIV共同地址偏移
                   innerS1Idx * 2 * BASE_TOPK_VALUE_IDX_SIZE + BASE_TOPK_VALUE_IDX_SIZE;
        SetWaitFlag<HardEvent::V_MTE2>(HardEvent::V_MTE2);
        SetWaitFlag<HardEvent::S_MTE2>(HardEvent::S_MTE2);
        DataCopyPad(curValueIdxUb, vec1ResGm[wsOffset],
                    {1, static_cast<uint16_t>(BASE_TOPK_VALUE_IDX_SIZE * sizeof(int32_t)), 0, 0}, {true, 0, 0, 0});
        acc_list_num++;
        valueOffset += BASE_TOPK_VALUE_IDX_SIZE;

        // 获取下一个核规约信息
        tmpCubeId++;
        wsInfoOffset = tmpCubeId * s1BaseSize_ * 2 * paramNum_ + innerS1Idx * 2 * paramNum_;
        if (knownLast >= 0) {
            needFd = 1;
            isS2End = tmpCubeId == knownLast;
            outOffset = knownOut;
        } else {
            needFd = vec1ParamGm.GetValue(wsInfoOffset);
            isS2End = vec1ParamGm.GetValue(wsInfoOffset + 4);
            s1Idx = vec1ParamGm.GetValue(wsInfoOffset + 6);
            outOffset = vec1ParamGm.GetValue(wsInfoOffset + 8);
        }

        while (needFd == 1) {
            // 搬入头规约数据
            wsOffset = tmpCubeId * s1BaseSize_ * 2 * BASE_TOPK_VALUE_IDX_SIZE + // 2个AIV共同地址偏移
                       innerS1Idx * 2 * BASE_TOPK_VALUE_IDX_SIZE;
            SetWaitFlag<HardEvent::V_MTE2>(HardEvent::V_MTE2);
            SetWaitFlag<HardEvent::S_MTE2>(HardEvent::S_MTE2);
            DataCopyPad(curValueIdxUb[valueOffset], vec1ResGm[wsOffset],
                        {1, static_cast<uint16_t>(BASE_TOPK_VALUE_IDX_SIZE * sizeof(int32_t)), 0, 0}, {true, 0, 0, 0});
            valueOffset += BASE_TOPK_VALUE_IDX_SIZE;
            acc_list_num++;

            // 每满4个list，聚合  前2K为mrg结果
            if (acc_list_num == mrgListNum_) {
                // MrgSort 四条2048的队列，Mrg成一条
                AscendC::MrgSort4Info params;
                params.elementLengths[0] = BASE_TOPK;
                params.elementLengths[1] = BASE_TOPK;
                params.elementLengths[2] = BASE_TOPK;
                params.elementLengths[3] = BASE_TOPK;
                params.ifExhaustedSuspension = true;
                params.validBit = 0b1111;
                params.repeatTimes = 1;

                AscendC::MrgSortSrcList<float> srcList;
                srcList.src1 = curValueIdxUb[0];
                srcList.src2 = curValueIdxUb[BASE_TOPK_VALUE_IDX_SIZE];
                srcList.src3 = curValueIdxUb[2 * BASE_TOPK_VALUE_IDX_SIZE];
                srcList.src4 = curValueIdxUb[3 * BASE_TOPK_VALUE_IDX_SIZE];
                SetWaitFlag<HardEvent::MTE2_V>(HardEvent::MTE2_V);
                MrgSort(tmpUb, srcList, params);
                PipeBarrier<PIPE_V>();
                DataCopy(curValueIdxUb, tmpUb, BASE_TOPK_VALUE_IDX_SIZE);
                PipeBarrier<PIPE_V>();
                acc_list_num = 1;
                valueOffset = BASE_TOPK_VALUE_IDX_SIZE;
            }

            // reduce到S2末尾，则跳出
            if (isS2End == 1) {
                break;
            }

            tmpCubeId++;
            wsInfoOffset = tmpCubeId * s1BaseSize_ * 2 * paramNum_ + innerS1Idx * 2 * paramNum_;
            if (knownLast >= 0) {
                isS2End = tmpCubeId == knownLast;
            } else {
                needFd = vec1ParamGm.GetValue(wsInfoOffset);
                isS2End = vec1ParamGm.GetValue(wsInfoOffset + 4);
            }
        }

        // mrg不足4个list的数据
        if (acc_list_num != 1) {
            AscendC::MrgSort4Info params;
            params.elementLengths[0] = BASE_TOPK;
            params.elementLengths[1] = BASE_TOPK;
            params.elementLengths[2] = BASE_TOPK;
            params.elementLengths[3] = BASE_TOPK;
            params.ifExhaustedSuspension = true;
            if (acc_list_num == 2) {
                params.validBit = 0b0011;
            } else if (acc_list_num == 3) {
                params.validBit = 0b0111;
            }
            params.repeatTimes = 1;

            AscendC::MrgSortSrcList<float> srcList;
            srcList.src1 = curValueIdxUb[0];
            srcList.src2 = curValueIdxUb[BASE_TOPK_VALUE_IDX_SIZE];
            srcList.src3 = curValueIdxUb[2 * BASE_TOPK_VALUE_IDX_SIZE];
            srcList.src4 = curValueIdxUb[3 * BASE_TOPK_VALUE_IDX_SIZE];
            SetWaitFlag<HardEvent::MTE2_V>(HardEvent::MTE2_V);
            MrgSort(tmpUb, srcList, params);
            PipeBarrier<PIPE_V>();
            DataCopy(curValueIdxUb, tmpUb, BASE_TOPK_VALUE_IDX_SIZE);
            PipeBarrier<PIPE_V>();
        }

        // 搬出
        LocalTensor<float> outValueUb = ldOutValueBuf_.Get<float>();
        LocalTensor<uint32_t> outIdxUb = ldOutIdxBuf_.Get<uint32_t>();
        Extract(outValueUb, outIdxUb, curValueIdxUb, (BASE_TOPK / 32));
        LocalTensor<int32_t> idxULocal1 = outIdxUb.template ReinterpretCast<int32_t>();
        SetWaitFlag<HardEvent::V_MTE3>(HardEvent::V_MTE3);
        SetWaitFlag<HardEvent::S_MTE3>(HardEvent::S_MTE3);
        DataCopyPad(indiceOutGm[outOffset], idxULocal1,
                    {1, static_cast<uint16_t>(constInfo_.sparseCount * sizeof(int32_t)), 0, 0});
        SetWaitFlag<HardEvent::MTE3_V>(HardEvent::MTE3_V);
    }
}
} // namespace QLIB8PrefillKernel
#endif
