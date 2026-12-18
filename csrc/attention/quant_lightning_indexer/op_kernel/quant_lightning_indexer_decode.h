/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QUANT_LIGHTNING_INDEXER_DECODE_H
#define QUANT_LIGHTNING_INDEXER_DECODE_H

#include "quant_lightning_indexer_cube_base.h"
#include "quant_lightning_indexer_schedule_base.h"
#include "quant_lightning_indexer_vector_base.h"

namespace QLIKernel {

// R58 fixed-512 pruning shared by b1long (>=131K) and seed_b8_mid (six-row) decode.
namespace B32Fixed512 {
constexpr uint32_t WIDTH = 512;
constexpr uint32_t MIN_PRIOR_WINDOWS = 4;
constexpr uint32_t EXTRA_BYTES = 8 * 1024;
constexpr uint32_t RANK_OFFSETS_WORD = 4 * 1024 / sizeof(uint32_t);
constexpr uint32_t KEEP_MASK_BYTE = 6 * 1024;
constexpr uint32_t PERSISTENT_WORD = 36 * 1024 / sizeof(float);
constexpr uint32_t QUALIFY_WORD = 24 * 1024 / sizeof(float);
constexpr uint32_t WORK_BYTES = 40 * 1024;
constexpr int16_t RANK_EXPONENT_MASK = 0x7F80;

static_assert(BASE_TOPK * sizeof(int16_t) == RANK_OFFSETS_WORD * sizeof(uint32_t));
static_assert((RANK_OFFSETS_WORD + WIDTH) * sizeof(uint32_t) == KEEP_MASK_BYTE);
static_assert(KEEP_MASK_BYTE + BASE_TOPK / 8 <= EXTRA_BYTES);
static_assert((PERSISTENT_WORD + 2 * WIDTH) * sizeof(float) == WORK_BYTES);

__aicore__ inline bool RegularRankEligible(const LocalTensor<float>& raw, const LocalTensor<float>& scratch,
                                           const LocalTensor<int16_t>& rankExponentMask, uint32_t bits)
{
    constexpr uint32_t EXPONENT_COUNT = BASE_TOPK;
    constexpr int32_t HALF_PER_REPEAT = QLIVecOps::VEC_REPEAT_BYTES / sizeof(half);
    constexpr uint16_t TILE_REPEATS = BASE_TOPK * sizeof(float) / QLIVecOps::VEC_REPEAT_BYTES;
    constexpr uint16_t NONFINITE_EXPONENT = 0x77F8;
    const uint32_t exponent = bits & 0x7F800000U;
    if (exponent == 0 || exponent == 0x7F800000U) {
        return false;
    }

    auto upperWords = scratch.ReinterpretCast<int16_t>();
    auto exponentBits = upperWords[2 * EXPONENT_COUNT];
    auto exponentValues = upperWords[EXPONENT_COUNT].ReinterpretCast<half>();
    auto maxResult = upperWords[3 * EXPONENT_COUNT].ReinterpretCast<half>();
    auto minResult = maxResult[16];
    auto reduceWork = maxResult[HALF_PER_REPEAT];
    uint64_t retained = 0;
    GatherMask(upperWords, raw.ReinterpretCast<int16_t>(), static_cast<uint8_t>(2), false, 0,
               {1, TILE_REPEATS, QLIVecOps::B32_VEC_REPEAT_STRIDE, 0}, retained);
    PipeBarrier<PIPE_V>();
    And(exponentBits, upperWords, rankExponentMask, EXPONENT_COUNT);
    PipeBarrier<PIPE_V>();
    Cast(exponentValues, exponentBits, RoundMode::CAST_NONE, EXPONENT_COUNT);
    PipeBarrier<PIPE_V>();
    ReduceMax(maxResult, exponentValues, reduceWork, HALF_PER_REPEAT, EXPONENT_COUNT / HALF_PER_REPEAT,
              QLIVecOps::B32_VEC_REPEAT_STRIDE);
    PipeBarrier<PIPE_V>();
    const bool negative = (bits & 0x80000000U) != 0;
    if (negative) {
        ReduceMin(minResult, exponentValues, reduceWork, HALF_PER_REPEAT, EXPONENT_COUNT / HALF_PER_REPEAT,
                  QLIVecOps::B32_VEC_REPEAT_STRIDE);
        PipeBarrier<PIPE_V>();
    }
    QLIVecOps::SetWaitFlag<HardEvent::V_S>(HardEvent::V_S);
    const bool eligible = maxResult.ReinterpretCast<uint16_t>().GetValue(0) < NONFINITE_EXPONENT &&
                          (!negative || minResult.ReinterpretCast<uint16_t>().GetValue(0) != 0);
    QLIVecOps::SetWaitFlag<HardEvent::S_V>(HardEvent::S_V);
    return eligible;
}

template <typename = void>
__aicore__ __attribute__((noinline)) bool Prepare(LocalTensor<float> work, LocalTensor<float> rolling,
                                                  LocalTensor<int32_t> relative, LocalTensor<uint8_t> extra,
                                                  uint32_t origin, bool& checked, bool& disabled)
{
    auto packed = work[BASE_TOPK];
    auto selected = work[2 * BASE_TOPK].ReinterpretCast<uint32_t>();
    auto scratch = work[QUALIFY_WORD];
    auto persistent = work[PERSISTENT_WORD];
    auto keep = extra[KEEP_MASK_BYTE];
    auto exponent = extra.ReinterpretCast<int16_t>();
    auto offsets = extra.ReinterpretCast<uint32_t>()[RANK_OFFSETS_WORD];

    QLIVecOps::SetWaitFlag<HardEvent::V_S>(HardEvent::V_S);
    constexpr uint32_t CUTOFF_WORD = 2 * (BASE_TOPK - 1);
    const uint32_t bits = rolling.ReinterpretCast<uint32_t>().GetValue(CUTOFF_WORD);
    const float threshold = rolling.GetValue(CUTOFF_WORD);
    QLIVecOps::SetWaitFlag<HardEvent::S_V>(HardEvent::S_V);
    const uint32_t expBits = bits & 0x7f800000U;
    if (expBits == 0 || expBits == 0x7f800000U || bits == 0xff7fffffU) {
        return false;
    }

    CompareScalar(keep, work, threshold, CMPMODE::GE, BASE_TOPK);
    PipeBarrier<PIPE_V>();
    const GatherMaskParams scan{1, 1, 0, 0};
    uint64_t count = 0;
    GatherMask(packed.ReinterpretCast<uint32_t>(), work.ReinterpretCast<uint32_t>(), keep.ReinterpretCast<uint32_t>(),
               true, BASE_TOPK, scan, count);
    PipeBarrier<PIPE_V>();
    if (count == 0 || count > WIDTH) {
        return false;
    }

    if (!checked) {
        uint64_t rollingCount = 0;
        GatherMask(selected, rolling.ReinterpretCast<uint32_t>(), static_cast<uint8_t>(1), false,
                   static_cast<uint32_t>(0), {1, 64, 8, 0}, rollingCount);
        PipeBarrier<PIPE_V>();
        if (rollingCount != BASE_TOPK ||
            !RegularRankEligible(selected.ReinterpretCast<float>(), scratch, exponent, bits)) {
            disabled = true;
            return false;
        }
    }
    if (!RegularRankEligible(work, scratch, exponent, bits)) {
        disabled = true;
        return false;
    }

    uint64_t indexCount = 0;
    GatherMask(selected, relative.ReinterpretCast<uint32_t>(), keep.ReinterpretCast<uint32_t>(), true, BASE_TOPK, scan,
               indexCount);
    PipeBarrier<PIPE_V>();
    if (indexCount != count) {
        return false;
    }
    Adds(selected.ReinterpretCast<int32_t>(), selected.ReinterpretCast<int32_t>(), static_cast<int32_t>(origin),
         static_cast<int32_t>(count));
    PipeBarrier<PIPE_V>();
    QLIVecOps::RegularRankPad(packed.ReinterpretCast<int32_t>(), static_cast<uint32_t>(count), WIDTH,
                              QLIVecOps::NEG_INF);
    QLIVecOps::RegularRankPad(selected.ReinterpretCast<int32_t>(), static_cast<uint32_t>(count), WIDTH,
                              QLIVecOps::INVALID_INDEX);
    PipeBarrier<PIPE_V>();

    Sort32(persistent, packed, selected, WIDTH / 32);
    PipeBarrier<PIPE_V>();
    QLIVecOps::MergeFourRuns(packed, persistent, 32, 4);
    QLIVecOps::MergeFourRuns(persistent, packed, 128, 1);
    if (QLIVecOps::SurvivingTie(persistent, scratch, offsets, static_cast<uint32_t>(count))) {
        return false;
    }
    checked = true;
    return true;
}
} // namespace B32Fixed512

struct B1LongPolicy {
    static constexpr bool ENABLE_SIX_ROW = true;
    static constexpr bool ALWAYS_SIX_ROW = false;
    static constexpr bool ENABLE_KNOWN_LD = true;
    static constexpr bool ENABLE_R58_PRUNING = true;
    static constexpr bool CHECK_PREPARE_CUTOFF = true;
    static constexpr bool ENABLE_FALLBACK_LD = true;
    static constexpr bool USE_SHARED_SCALE = true;
    static constexpr bool EARLY_STOP_MERGE = true;
    static constexpr bool USE_LOCAL_TAIL_MASK = false;
};

struct SeedFourPolicy {
    static constexpr bool ENABLE_SIX_ROW = false;
    static constexpr bool ALWAYS_SIX_ROW = false;
    static constexpr bool ENABLE_KNOWN_LD = false;
    static constexpr bool ENABLE_R58_PRUNING = false;
    static constexpr bool CHECK_PREPARE_CUTOFF = false;
    static constexpr bool ENABLE_FALLBACK_LD = true;
    static constexpr bool USE_SHARED_SCALE = true;
    static constexpr bool EARLY_STOP_MERGE = true;
    static constexpr bool USE_LOCAL_TAIL_MASK = true;
};

// Four-row groups with known producer ranges can merge in parallel without
// writing per-tile metadata. The generic policy handles irregular lengths.
struct UniformFourPolicy : SeedFourPolicy {
    static constexpr bool ENABLE_KNOWN_LD = true;
    static constexpr bool USE_LOCAL_TAIL_MASK = false;
};

struct SeedSixPolicy {
    static constexpr bool ENABLE_SIX_ROW = true;
    static constexpr bool ALWAYS_SIX_ROW = true;
    static constexpr bool ENABLE_KNOWN_LD = false;
    static constexpr bool ENABLE_R58_PRUNING = true;
    static constexpr bool CHECK_PREPARE_CUTOFF = false;
    static constexpr bool ENABLE_FALLBACK_LD = false;
    static constexpr bool USE_SHARED_SCALE = true;
    static constexpr bool EARLY_STOP_MERGE = true;
    static constexpr bool USE_LOCAL_TAIL_MASK = false;
};

template <typename QLIT, typename Policy>
class DecodeCube : public QLICubeBase<QLIT> {
public:
    using Base = QLICubeBase<QLIT>;

    __aicore__ inline void InitParams(const ConstInfo& constInfo, bool useSixRow)
    {
        this->constInfo_ = constInfo;
        if constexpr (Policy::ENABLE_SIX_ROW) {
            useSixRow_ = Policy::ALWAYS_SIX_ROW ? true : useSixRow;
            this->scoreRingMask_ = 3U;
        } else {
            (void)useSixRow;
            useLongQPair_ =
                constInfo.kCacheBlockSize == Base::S2_BASIC_BLOCK_L0 &&
                static_cast<uint64_t>(constInfo.maxBlockNumPerBatch) * Base::S2_BASIC_BLOCK_L0 == constInfo.kSeqSize &&
                constInfo.headDim == Base::D_BASIC_BLOCK && constInfo.gSize == Base::RESIDENT_ROW_M &&
                constInfo.kHeadNum == 1 && constInfo.attenMaskFlag && constInfo.sparseCount == Base::LONGQ_PAIR_WINDOW &&
                constInfo.s1BaseSize == Base::LONGQ_PAIR_ROWS && constInfo.s2BaseSize == Base::LONGQ_PAIR_WINDOW &&
                constInfo.actualLenQDims != 0 && constInfo.actualLenDims != 0;
        }
    }

    __aicore__ inline void InitBuffers(TPipe* pipe)
    {
        if constexpr (Policy::ENABLE_SIX_ROW) {
            this->InitBuffersBase(pipe, 2 * Base::DOUBLE_BUF_NUM);
        } else {
            this->InitBuffersBase(pipe);
        }
    }

    __aicore__ inline void ComputeMm1(const RunInfo& runInfo)
    {
        if constexpr (!Policy::ENABLE_SIX_ROW) {
            if (useLongQPair_) {
                const uint64_t tileEnd = (static_cast<uint64_t>(runInfo.s2Idx) + 1) * Base::LONGQ_PAIR_WINDOW;
                const bool pair = runInfo.actS1Size == Base::RESIDENT_ROWS && runInfo.gS1Idx == 0 &&
                                  runInfo.actMBaseSize == Base::LONGQ_PAIR_ROWS * Base::RESIDENT_ROW_M &&
                                  runInfo.actualSingleProcessSInnerSize == Base::LONGQ_PAIR_WINDOW &&
                                  runInfo.actS2Size <= this->constInfo_.kSeqSize &&
                                  tileEnd + Base::RESIDENT_ROWS - 1 <= runInfo.actS2Size;
                if (previousResidentL0A_ != pair) {
                    SetFlag<HardEvent::M_MTE1>(Base::L0A_DRAIN_M_MTE1_EVENT);
                    WaitFlag<HardEvent::M_MTE1>(Base::L0A_DRAIN_M_MTE1_EVENT);
                }
                previousResidentL0A_ = pair;
                if (pair) {
                    this->ComputeMm1N256(runInfo);
                    return;
                }
            }
            this->template ComputeMm1Tiles<false>(runInfo);
        } else {
            const uint64_t end = (static_cast<uint64_t>(runInfo.s2Idx) + 1) * Base::LONGQ_PAIR_WINDOW;
            const bool six = Policy::ALWAYS_SIX_ROW ? true : useSixRow_;
            const bool full = runInfo.actS1Size == 6 && runInfo.gS1Idx == 0 &&
                              runInfo.actualSingleProcessSInnerSize == Base::LONGQ_PAIR_WINDOW &&
                              runInfo.actS2Size <= this->constInfo_.kSeqSize &&
                              end + (six ? 0ULL : 5ULL) <= runInfo.actS2Size;
            if (runInfo.loop != 0 && (runInfo.isFirstS2InnerLoop || full != previousResidentL0A_)) {
                for (uint32_t i = 0; i < 4; ++i) {
                    WaitFlag<HardEvent::M_MTE1>(Base::M_MTE1_EVENT + i);
                }
                if (!full || !six || !previousResidentL0A_) {
                    PipeBarrier<PIPE_ALL>();
                }
                for (uint32_t i = 0; i < 4; ++i) {
                    SetFlag<HardEvent::M_MTE1>(Base::M_MTE1_EVENT + i);
                }
            }
            previousResidentL0A_ = full;
            if (full && six) {
                this->ComputeMm1DecodeN256(runInfo, runInfo.isFirstS2InnerLoop);
            } else if constexpr (!Policy::ALWAYS_SIX_ROW) {
                if (full) {
                    this->ComputeMm1N256(runInfo);
                } else {
                    this->template ComputeMm1Tiles<true>(runInfo, six);
                }
            } else {
                this->template ComputeMm1Tiles<true>(runInfo, true);
            }
        }
    }

private:
    bool previousResidentL0A_ = false;
    [[maybe_unused]] bool useSixRow_ = Policy::ALWAYS_SIX_ROW;
    [[maybe_unused]] bool useLongQPair_ = false;
};

template <typename QLIT, typename Policy>
class DecodeVector : public QLIVectorBase<QLIT> {
public:
    using Base = QLIVectorBase<QLIT>;

    struct Grid {
        uint32_t size = 0;
        uint32_t extra = 0;
        uint32_t end = 0;
        __aicore__ inline void setup(uint32_t n)
        {
            size = n / GetBlockNum();
            extra = n % GetBlockNum();
            end = extra * (size + 1);
        }
        __aicore__ inline uint32_t id(uint32_t x) const
        {
            return x < end ? x / (size + 1) : extra + (x - end) / size;
        }
        __aicore__ inline uint32_t start(uint32_t c) const { return size * c + (c < extra ? c : extra); }
    };

    static constexpr bool UNIFORM_FOUR = !Policy::ENABLE_SIX_ROW && Policy::USE_SHARED_SCALE && Policy::ENABLE_KNOWN_LD;
    bool prepareCutoff = true;
    Grid six;
    Grid native;
    uint32_t start6[33] = {};
    uint32_t start4[33] = {};
    uint32_t length[32] = {};

    __aicore__ inline void InitParams(const ConstInfo& constInfo, bool knownLd)
    {
        this->InitParamsBase(constInfo);
        knownLd_ = knownLd;
        localTailMask_ = 0;
    }

    __aicore__ inline void InitBuffers(TPipe* pipe)
    {
        pipe->InitBuffer(this->paramBuf_, LD_PARAM_NUM * sizeof(int64_t));
        if constexpr (Policy::ENABLE_SIX_ROW) {
            pipe->InitBuffer(this->inQueue_, 2, this->s2BaseSize_ * sizeof(float));
        } else {
            pipe->InitBuffer(this->inQueue_, 2, this->s2BaseSize_ * sizeof(float) * 2);
        }
        pipe->InitBuffer(this->outQueue_, 1, BASE_TOPK * sizeof(float));
        pipe->InitBuffer(this->indexBuf_, this->s2BaseSize_ * sizeof(int32_t));
        if constexpr (Policy::ENABLE_SIX_ROW) {
            pipe->InitBuffer(this->tmpBuf_, B32Fixed512::WORK_BYTES);
        } else {
            pipe->InitBuffer(this->tmpBuf_, 64 * 1024);
        }
        if constexpr (Policy::USE_SHARED_SCALE) {
            pipe->InitBuffer(sharedScale_, 8192);
        }
        if constexpr (Policy::ENABLE_R58_PRUNING) {
            pipe->InitBuffer(cutoffScratch_, B32Fixed512::EXTRA_BYTES);
            if (!Policy::CHECK_PREPARE_CUTOFF || prepareCutoff) {
                auto extra = cutoffScratch_.Get<uint8_t>();
                Duplicate(extra.ReinterpretCast<int16_t>(), B32Fixed512::RANK_EXPONENT_MASK, BASE_TOPK);
                ArithProgression<int32_t>(extra.ReinterpretCast<int32_t>()[B32Fixed512::RANK_OFFSETS_WORD], 0, 8,
                                          B32Fixed512::WIDTH);
                PipeBarrier<PIPE_V>();
            }
        }
        if constexpr (Policy::ENABLE_SIX_ROW) {
            // 6 x 16 KiB = 96 KiB: 5-mod ring + 1 overflow tail for 3 rows (6-row) or 3 x 32 KiB banks (4-row).
            pipe->InitBuffer(this->sortOutBuf_, 6 * BASE_TOPK_VALUE_IDX_SIZE * sizeof(float));
            if (Policy::ALWAYS_SIX_ROW || this->s1BaseSize_ == 6) {
                ringOwner_[0] = 0U;
                ringOwner_[1] = 1U;
                ringOwner_[2] = 2U;
                ringCursor_ = 3U;
            } else {
                ringOwner_[0] = 0U;
                ringOwner_[1] = 2U;
                ringOwner_[2] = 4U;
                ringCursor_ = 4U;
            }
        } else {
            pipe->InitBuffer(this->sortOutBuf_, CeilDiv(this->s1BaseSize_, 2) * BASE_TOPK_VALUE_IDX_SIZE * sizeof(float));
        }

        this->globalTopkIndice_ = this->indexBuf_.template Get<int32_t>();
        this->globalTopkUb_ = this->sortOutBuf_.template Get<float>();
        ArithProgression<int32_t>(this->globalTopkIndice_, 0, 1, this->s2BaseSize_);
        if constexpr (Policy::ENABLE_SIX_ROW) {
            PipeBarrier<PIPE_V>();
        }

        if constexpr (Policy::ENABLE_FALLBACK_LD) {
            if ((!Policy::ENABLE_KNOWN_LD || !knownLd_) && (!Policy::ENABLE_SIX_ROW || this->s1BaseSize_ != 6)) {
                this->InitLdParamsSentinel();
            }
        }
    }

    __aicore__ inline void ProcessVec0(const RunInfo& info)
    {
        if constexpr (Policy::ENABLE_SIX_ROW) {
            this->template ProcessVec0Base<false, true>(info, false, Policy::ALWAYS_SIX_ROW || this->s1BaseSize_ == 6);
        } else {
            this->template ProcessVec0Base<false>(info);
        }
    }

    __aicore__ inline void ProcessVec1(const RunInfo& info)
    {
        if constexpr (UNIFORM_FOUR) {
            ConsumeTile(info);
        } else {
            ConsumeLongTile(info);
        }
    }

    __aicore__ __attribute__((noinline)) void ConsumeLongTile(const RunInfo& info) { ConsumeTile(info); }

    __aicore__ __attribute__((always_inline)) inline void ConsumeTile(const RunInfo& info)
    {
        const int32_t cuBaseS1Idx = static_cast<int32_t>(info.gS1Idx) * this->s1BaseSize_;
        const int32_t cuBaseS2Idx = static_cast<int32_t>(info.s2Idx) * this->s2BaseSize_;
        constexpr uint32_t mmRingDepth = Policy::ENABLE_SIX_ROW ? 4U : 2U;
        int64_t mmGmOffset = (info.loop % mmRingDepth) * (static_cast<int64_t>(this->s1BaseSize_) * this->s2BaseSize_);

        int32_t cuS1BeginIdxPerAiv = cuBaseS1Idx;
        const int32_t cuS1ProcNum =
            cuS1BeginIdxPerAiv + this->s1BaseSize_ > static_cast<int32_t>(info.actS1Size)
                ? static_cast<int32_t>(info.actS1Size) % this->s1BaseSize_
                : this->s1BaseSize_;
        const int32_t cuS1ProcNumPerAiv = UNIFORM_FOUR ? (info.gS1Idx == 0 ? 2 : 1) :
            ((this->blockId_ % 2 == 0) ? CeilDiv(cuS1ProcNum, 2) : (cuS1ProcNum / 2));
        const int32_t firstHalf = UNIFORM_FOUR ? cuS1ProcNumPerAiv : CeilDiv(cuS1ProcNum, 2);
        cuS1BeginIdxPerAiv += (this->blockId_ % 2) * firstHalf;
        mmGmOffset += (this->blockId_ % 2) * firstHalf * this->s2BaseSize_;

        if (info.loop != 0 && info.s2Idx == 0) {
            this->blockS2StartIdx_ = 0;
        } else if (info.loop == 0) {
            this->blockS2StartIdx_ = info.s2Idx;
        }
        int32_t cuRealAcSeq = static_cast<int32_t>(info.actS2Size);
        if (this->constInfo_.attenMaskFlag) {
            cuRealAcSeq = static_cast<int32_t>(info.actS2Size) - (static_cast<int32_t>(info.actS1Size) - cuS1BeginIdxPerAiv);
        }
        [[maybe_unused]] const uint32_t ldS1Offset =
            (this->blockId_ % 2 == 0) ? static_cast<uint32_t>(this->s1BaseSize_ / 2 - cuS1ProcNumPerAiv) : 0U;

        #pragma clang loop unroll(disable)
        for (int32_t innerS1Idx = 0; innerS1Idx < cuS1ProcNumPerAiv; ++innerS1Idx) {
            if (this->constInfo_.attenMaskFlag) {
                cuRealAcSeq += 1;
            }
            const int32_t cuS2Len =
                cuBaseS2Idx + this->s2BaseSize_ >= cuRealAcSeq ? cuRealAcSeq - cuBaseS2Idx : this->s2BaseSize_;
            const int32_t cuS1Idx = cuS1BeginIdxPerAiv + innerS1Idx;
            if (cuRealAcSeq > 0 && cuS2Len > 0) {
                const int32_t cuS2LenVecAlign = UNIFORM_FOUR ? static_cast<int32_t>(BASE_TOPK) :
                    CeilDiv(cuS2Len, this->s2BaseSize_) * this->s2BaseSize_;
                LocalTensor<float> mmInUb = this->inQueue_.template AllocTensor<float>();
                LocalTensor<float> kScaleUb;
                DataCopyPadExtParams<float> padParams{false, 0, 0, 0};
                DataCopyExtParams copyInParams{1, static_cast<uint32_t>(cuS2Len * sizeof(float)), 0, 0, 0};
                DataCopyPad(mmInUb, this->mm1ResGm[mmGmOffset + innerS1Idx * this->s2BaseSize_], copyInParams, padParams);
                if constexpr (Policy::USE_SHARED_SCALE && Policy::ENABLE_SIX_ROW) {
                    kScaleUb = sharedScale_.Get<float>();
                    LocalTensor<half> kScaleTUb = kScaleUb.template ReinterpretCast<half>()[cuS2LenVecAlign];
                    const bool load = innerS1Idx == 0 || cuS2Len < static_cast<int32_t>(BASE_TOPK) ||
                                      cuRealAcSeq - cuBaseS2Idx == static_cast<int32_t>(BASE_TOPK);
                    if (load) {
                        QLIVecOps::SetWaitFlag<HardEvent::V_MTE2>(HardEvent::V_MTE2);
                        this->template GetKeyScale<false>(info, kScaleTUb, info.bIdx, cuBaseS2Idx, cuS2Len);
                    }
                    this->inQueue_.template EnQue<float>(mmInUb);
                    mmInUb = this->inQueue_.template DeQue<float>();
                    if (load) {
                        Cast(kScaleUb, kScaleTUb, RoundMode::CAST_NONE, cuS2Len);
                        PipeBarrier<PIPE_V>();
                    }
                } else if constexpr (Policy::USE_SHARED_SCALE) {
                    kScaleUb = sharedScale_.Get<float>();
                    LocalTensor<half> kScaleTUb = mmInUb[cuS2LenVecAlign].template ReinterpretCast<half>();
                    const bool load = innerS1Idx == 0 || cuS2Len < static_cast<int32_t>(BASE_TOPK) ||
                                      cuRealAcSeq - cuBaseS2Idx == static_cast<int32_t>(BASE_TOPK);
                    if (load) {
                        this->template GetKeyScale<false>(info, kScaleTUb, info.bIdx, cuBaseS2Idx, cuS2Len);
                    }
                    this->inQueue_.template EnQue<float>(mmInUb);
                    mmInUb = this->inQueue_.template DeQue<float>();
                    if (load) {
                        Cast(kScaleUb, kScaleTUb, RoundMode::CAST_NONE, cuS2Len);
                        PipeBarrier<PIPE_V>();
                    }
                } else {
                    kScaleUb = mmInUb[cuS2LenVecAlign];
                    LocalTensor<half> kScaleTUb = kScaleUb.template ReinterpretCast<half>()[cuS2LenVecAlign];
                    this->template GetKeyScale<false>(info, kScaleTUb, info.bIdx, cuBaseS2Idx, cuS2Len);
                    this->inQueue_.template EnQue<float>(mmInUb);
                    mmInUb = this->inQueue_.template DeQue<float>();
                    Cast(kScaleUb, kScaleTUb, RoundMode::CAST_NONE, cuS2Len);
                    PipeBarrier<PIPE_V>();
                }

                [[maybe_unused]] uint32_t nc = 0;
                bool newSegment = false;
                [[maybe_unused]] bool lastSegment = false;
                [[maybe_unused]] const bool sixRowActive =
                    Policy::ENABLE_SIX_ROW && (Policy::ALWAYS_SIX_ROW || this->s1BaseSize_ == 6);
                if constexpr (Policy::ENABLE_SIX_ROW) {
                    if (sixRowActive) {
                        const uint32_t origin = start4[info.bIdx] + (cuS1Idx < 4 ? 0U : (info.actS2Size + 2045U) / 2048U);
                        nc = native.id(origin + info.s2Idx);
                        newSegment = (native.start(nc) == origin + info.s2Idx);
                        lastSegment = (native.start(nc + 1) == origin + info.s2Idx + 1);
                    }
                }

                const bool firstTile =
                    (info.isFirstS2InnerLoop || newSegment) && cuS2LenVecAlign == static_cast<int32_t>(BASE_TOPK);
                [[maybe_unused]] uint32_t oldSlot = static_cast<uint32_t>(innerS1Idx);
                [[maybe_unused]] uint32_t newSlot = static_cast<uint32_t>(innerS1Idx);
                if constexpr (Policy::ENABLE_SIX_ROW) {
                    oldSlot = ringOwner_[innerS1Idx];
                    newSlot = ringCursor_;
                }
                LocalTensor<float> rolling = this->globalTopkUb_[oldSlot * BASE_TOPK_VALUE_IDX_SIZE];
                LocalTensor<float> nextRolling = this->globalTopkUb_[newSlot * BASE_TOPK_VALUE_IDX_SIZE];
                LocalTensor<float> work = this->tmpBuf_.template Get<float>();
                LocalTensor<float> sortBuff = firstTile ? nextRolling : work;
                LocalTensor<float> sortIndiceUb = sortBuff[cuS2LenVecAlign];
                if constexpr (!Policy::ENABLE_SIX_ROW) {
                    PipeBarrier<PIPE_V>();
                }
                if (cuS2Len != cuS2LenVecAlign) {
                    Duplicate(sortBuff.template ReinterpretCast<int32_t>(), QLIVecOps::NEG_INF, cuS2LenVecAlign);
                    PipeBarrier<PIPE_V>();
                }
                Mul(sortBuff, mmInUb, kScaleUb, cuS2Len);
                if constexpr (!Policy::ENABLE_SIX_ROW) {
                    PipeBarrier<PIPE_V>();
                }
                this->inQueue_.FreeTensor(mmInUb);

                bool compact = false;
                if constexpr (Policy::ENABLE_R58_PRUNING) {
                    if (firstTile) {
                        rejected_[innerS1Idx] = 0;
                        checked_[innerS1Idx] = false;
                        disabled_[innerS1Idx] = false;
                        segmentStart_[innerS1Idx] = info.s2Idx;
                    }
                    const bool attempt =
                        (!Policy::CHECK_PREPARE_CUTOFF || prepareCutoff) && info.actS2Size >= 65536 && !firstTile &&
                        !disabled_[innerS1Idx] && info.s2Idx >= segmentStart_[innerS1Idx] + B32Fixed512::MIN_PRIOR_WINDOWS &&
                        cuS2Len == static_cast<int32_t>(BASE_TOPK) && !info.isLastS2InnerLoop && !info.isAllLoopEnd &&
                        static_cast<uint64_t>(cuBaseS2Idx) + BASE_TOPK + 5 <= info.actS2Size;
                    if (attempt) {
                        PipeBarrier<PIPE_V>();
                    }
                    compact = attempt &&
                              B32Fixed512::Prepare(work, rolling, this->globalTopkIndice_,
                                                   cutoffScratch_.Get<uint8_t>(), static_cast<uint32_t>(cuBaseS2Idx),
                                                   checked_[innerS1Idx], disabled_[innerS1Idx]);
                    if (attempt) {
                        if (compact) {
                            rejected_[innerS1Idx] = 0;
                        } else if (++rejected_[innerS1Idx] >= 2) {
                            disabled_[innerS1Idx] = true;
                        }
                    }
                }

                if (compact) {
                    if constexpr (Policy::ENABLE_R58_PRUNING) {
                        auto persistent = work[B32Fixed512::PERSISTENT_WORD];
                        if constexpr (Policy::ENABLE_SIX_ROW) {
                            QLIVecOps::MergeToFree(rolling, BASE_TOPK, persistent, B32Fixed512::WIDTH, nextRolling,
                                                   false);
                        } else {
                            auto tmp = work[2 * BASE_TOPK];
                            QLIVecOps::MergeSort(rolling, BASE_TOPK, persistent, B32Fixed512::WIDTH, tmp, false);
                            PipeBarrier<PIPE_V>();
                        }
                    }
                } else {
                    if constexpr (Policy::ENABLE_R58_PRUNING) {
                        checked_[innerS1Idx] = false;
                    }
                    LocalTensor<int32_t> sortIndiceUbInt = sortIndiceUb.template ReinterpretCast<int32_t>();
                    if (cuS2LenVecAlign != cuS2Len) {
                        Duplicate(sortIndiceUbInt, QLIVecOps::INVALID_INDEX, cuS2LenVecAlign);
                        PipeBarrier<PIPE_V>();
                    }
                    Adds(sortIndiceUbInt, this->globalTopkIndice_, cuBaseS2Idx, cuS2Len);
                    PipeBarrier<PIPE_V>();
                    LocalTensor<float> tmpSortBuf = firstTile ? work : sortBuff[2 * cuS2LenVecAlign];
                    QLIVecOps::SortAll(sortBuff, tmpSortBuf, sortIndiceUbInt.template ReinterpretCast<uint32_t>(),
                                       cuS2LenVecAlign);
                    if (!firstTile) {
                        if constexpr (Policy::ENABLE_SIX_ROW) {
                            QLIVecOps::MergeToFree(rolling, BASE_TOPK, sortBuff, cuS2LenVecAlign, nextRolling,
                                                   Policy::EARLY_STOP_MERGE);
                        } else {
                            PipeBarrier<PIPE_V>();
                            QLIVecOps::MergeSort(rolling, BASE_TOPK, sortBuff, cuS2LenVecAlign, tmpSortBuf,
                                                 Policy::EARLY_STOP_MERGE);
                            PipeBarrier<PIPE_V>();
                        }
                    } else if constexpr (!Policy::ENABLE_SIX_ROW) {
                        PipeBarrier<PIPE_V>();
                    }
                }

                if constexpr (Policy::ENABLE_SIX_ROW) {
                    ringOwner_[innerS1Idx] = newSlot;
                    if (sixRowActive) {
                        ringCursor_ = (newSlot + 1U == 5U) ? 0U : (newSlot + 1U);
                    } else {
                        ringCursor_ = oldSlot;
                    }
                }
                LocalTensor<float> outRolling = Policy::ENABLE_SIX_ROW ? nextRolling : rolling;

                const bool isS2End = cuBaseS2Idx + this->s2BaseSize_ >= cuRealAcSeq;
                [[maybe_unused]] const bool needCopyOutGm = (this->blockS2StartIdx_ == 0) && isS2End;
                const bool needCopyWsGm = info.isAllLoopEnd || isS2End;
                if constexpr (Policy::ENABLE_SIX_ROW) {
                    if (sixRowActive) {
                        if (needCopyWsGm || lastSegment) {
                            const uint32_t slot = (info.bIdx + nc + static_cast<uint32_t>(this->blockId_ / 2)) * 6 +
                                                  static_cast<uint32_t>(cuS1Idx);
                            QLIVecOps::SetWaitFlag<HardEvent::V_MTE3>(HardEvent::V_MTE3);
                            QLIVecOps::CopyOut(this->vec1ResGm[static_cast<uint64_t>(slot) * BASE_TOPK_VALUE_IDX_SIZE],
                                               outRolling, BASE_TOPK_VALUE_IDX_SIZE);
                            QLIVecOps::SetWaitFlag<HardEvent::MTE3_V>(HardEvent::MTE3_V);
                        }
                        continue;
                    }
                }
                if constexpr (Policy::ENABLE_FALLBACK_LD) {
                    const uint64_t outOffset =
                        info.indiceOutOffset + static_cast<uint64_t>(cuS1Idx) * this->constInfo_.sparseCount;
                    if (needCopyOutGm) {
                        this->WriteRowIndices(outRolling, outOffset);
                    } else if (needCopyWsGm) {
                        if constexpr (Policy::ENABLE_KNOWN_LD) {
                            if (UNIFORM_FOUR || knownLd_) {
                                int64_t wsOffset =
                                    (this->blockId_ / 2) * static_cast<int64_t>(this->s1BaseSize_) * 2 *
                                        BASE_TOPK_VALUE_IDX_SIZE +
                                    (this->blockId_ % 2) * static_cast<int64_t>(this->s1BaseSize_ / 2) * 2 *
                                        BASE_TOPK_VALUE_IDX_SIZE +
                                    static_cast<int64_t>(ldS1Offset + innerS1Idx) * 2 * BASE_TOPK_VALUE_IDX_SIZE;
                                if (this->blockS2StartIdx_ == 0) {
                                    wsOffset += BASE_TOPK_VALUE_IDX_SIZE;
                                }
                                QLIVecOps::SetWaitFlag<HardEvent::V_MTE3>(HardEvent::V_MTE3);
                                QLIVecOps::CopyOut(this->vec1ResGm[wsOffset], outRolling, BASE_TOPK_VALUE_IDX_SIZE);
                                QLIVecOps::SetWaitFlag<HardEvent::MTE3_V>(HardEvent::MTE3_V);
                                continue;
                            }
                        }
                        if constexpr (Policy::USE_LOCAL_TAIL_MASK) {
                            if (this->blockS2StartIdx_ == 0) {
                                localTailMask_ |= 1U << ((this->blockId_ % 2) * (this->s1BaseSize_ / 2) + ldS1Offset +
                                                         innerS1Idx);
                            }
                        }
                        LocalTensor<int64_t> paramUb = this->paramBuf_.template Get<int64_t>();
                        this->PublishLdRecord(outRolling, paramUb, ldS1Offset, innerS1Idx, isS2End, outOffset);
                    }
                }
            } else {
                if constexpr (Policy::ENABLE_SIX_ROW) {
                    if (Policy::ALWAYS_SIX_ROW || this->s1BaseSize_ == 6) {
                        ringOwner_[innerS1Idx] = ringCursor_;
                        ringCursor_ = (ringCursor_ + 1U == 5U) ? 0U : (ringCursor_ + 1U);
                    }
                }
                if (!UNIFORM_FOUR && cuRealAcSeq <= 0) {
                    this->CleanInvalidOutput(static_cast<int64_t>(
                        info.indiceOutOffset + static_cast<uint64_t>(cuS1Idx) * this->constInfo_.sparseCount));
                }
            }
        }
        if (info.isLastS2InnerLoop) {
            this->blockS2StartIdx_ = 0;
        }
    }

    __aicore__ inline void InitLDBuffers(TPipe* pipe)
    {
        if constexpr (Policy::ENABLE_SIX_ROW) {
            pipe->Reset();
            pipe->InitBuffer(this->ldToBeMrgBuf_, BASE_TOPK_VALUE_IDX_SIZE * this->mrgListNum_ * sizeof(float));
            pipe->InitBuffer(this->ldTmpBuf_, BASE_TOPK_VALUE_IDX_SIZE * this->mrgListNum_ * sizeof(float));
            pipe->InitBuffer(ldPrefetchBuf_, BASE_TOPK_VALUE_IDX_SIZE * (this->mrgListNum_ - 1) * sizeof(float));
            pipe->InitBuffer(this->ldOutIdxBuf_, BASE_TOPK * sizeof(int32_t));
        } else {
            Base::InitLDBuffers(pipe);
        }
    }

    __aicore__ inline void ProcessKnownLD(int32_t cube, int32_t row, int32_t last, int32_t out)
    {
        if constexpr (UNIFORM_FOUR) {
            MergeKnownRange(cube, row, last, out);
        } else {
            MergeLongRange(cube, row, last, out);
        }
    }

    // Keep the B1 entry small enough for the long-context pruning path.
    __aicore__ __attribute__((noinline)) void MergeLongRange(int32_t cube, int32_t row, int32_t last, int32_t out)
    {
        MergeKnownRange(cube, row, last, out);
    }

    __aicore__ __attribute__((always_inline)) inline void MergeKnownRange(int32_t cube, int32_t row, int32_t last,
                                                                        int32_t out)
    {
        if constexpr (!Policy::ENABLE_KNOWN_LD) {
            (void)cube;
            (void)row;
            (void)last;
            (void)out;
        } else {
            constexpr uint32_t list = BASE_TOPK_VALUE_IDX_SIZE;
            constexpr uint32_t bytes = list * sizeof(float);
            const uint32_t producerStride = static_cast<uint32_t>(this->s1BaseSize_) * 2 * list;
            const uint64_t rowOffset = static_cast<uint64_t>(row) * 2 * list;
            const uint64_t firstOffset = static_cast<uint64_t>(cube) * producerStride + rowOffset;
            LocalTensor<float> lists = this->ldToBeMrgBuf_.template Get<float>();
            LocalTensor<float> merged = this->ldTmpBuf_.template Get<float>();

            if constexpr (UNIFORM_FOUR || !Policy::ENABLE_SIX_ROW) {
                QLIVecOps::SetWaitFlag<HardEvent::V_MTE2>(HardEvent::V_MTE2);
                QLIVecOps::SetWaitFlag<HardEvent::S_MTE2>(HardEvent::S_MTE2);
                DataCopyPad(lists, this->vec1ResGm[firstOffset + list], {1, static_cast<uint16_t>(bytes), 0, 0},
                            {true, 0, 0, 0});

                for (int32_t next = cube + 1; next <= last;) {
                    const int32_t remaining = last - next + 1;
                    const uint16_t heads = static_cast<uint16_t>(remaining < 3 ? remaining : 3);
                    const uint64_t headOffset = static_cast<uint64_t>(next) * producerStride + rowOffset;
                    const DataCopyExtParams copy{
                        heads, bytes, (producerStride - list) * static_cast<uint32_t>(sizeof(float)), 0, 0};
                    const DataCopyPadExtParams<float> pad{false, 0, 0, 0};
                    QLIVecOps::SetWaitFlag<HardEvent::V_MTE2>(HardEvent::V_MTE2);
                    QLIVecOps::SetWaitFlag<HardEvent::S_MTE2>(HardEvent::S_MTE2);
                    DataCopyPad(lists[list], this->vec1ResGm[headOffset], copy, pad);

                    MrgSort4Info params;
                    params.elementLengths[0] = BASE_TOPK;
                    params.elementLengths[1] = BASE_TOPK;
                    params.elementLengths[2] = BASE_TOPK;
                    params.elementLengths[3] = BASE_TOPK;
                    params.ifExhaustedSuspension = true;
                    params.validBit = static_cast<uint8_t>((1U << (heads + 1)) - 1U);
                    params.repeatTimes = 1;

                    MrgSortSrcList<float> inputs;
                    inputs.src1 = lists[0];
                    inputs.src2 = lists[list];
                    inputs.src3 = lists[2 * list];
                    inputs.src4 = lists[3 * list];
                    QLIVecOps::SetWaitFlag<HardEvent::MTE2_V>(HardEvent::MTE2_V);
                    MrgSort(merged, inputs, params);
                    PipeBarrier<PIPE_V>();
                    next += heads;
                    if (!UNIFORM_FOUR || next <= last) {
                        DataCopy(lists, merged, list);
                        PipeBarrier<PIPE_V>();
                    }
                }

                if (cube == last) {
                    QLIVecOps::SetWaitFlag<HardEvent::MTE2_V>(HardEvent::MTE2_V);
                }
                LocalTensor<float> outValues = this->ldOutValueBuf_.template Get<float>();
                LocalTensor<uint32_t> outIndices = this->ldOutIdxBuf_.template Get<uint32_t>();
                Extract(outValues, outIndices, !UNIFORM_FOUR || cube == last ? lists : merged, BASE_TOPK / 32);
                QLIVecOps::SetWaitFlag<HardEvent::V_MTE3>(HardEvent::V_MTE3);
                QLIVecOps::SetWaitFlag<HardEvent::S_MTE3>(HardEvent::S_MTE3);
                DataCopyPad(this->indiceOutGm[out], outIndices.template ReinterpretCast<int32_t>(),
                            {1, static_cast<uint16_t>(this->constInfo_.sparseCount * sizeof(int32_t)), 0, 0});
                QLIVecOps::SetWaitFlag<HardEvent::MTE3_V>(HardEvent::MTE3_V);
            } else {
                LocalTensor<float> prefetch = ldPrefetchBuf_.Get<float>();
                LocalTensor<uint32_t> outIndices = this->ldOutIdxBuf_.template Get<uint32_t>();
                const DataCopyPadExtParams<float> pad{false, 0, 0, 0};
                QLIVecOps::SetWaitFlag<HardEvent::V_MTE2>(HardEvent::V_MTE2);
                QLIVecOps::SetWaitFlag<HardEvent::S_MTE2>(HardEvent::S_MTE2);
                DataCopyPad(lists, this->vec1ResGm[firstOffset + list], {1, static_cast<uint16_t>(bytes), 0, 0},
                            {true, 0, 0, 0});
                if (cube == last) {
                    QLIVecOps::SetWaitFlag<HardEvent::MTE2_V>(HardEvent::MTE2_V);
                    QLIVecOps::ExtractIndex(outIndices, lists.template ReinterpretCast<uint32_t>(), BASE_TOPK);
                    QLIVecOps::SetWaitFlag<HardEvent::V_MTE3>(HardEvent::V_MTE3);
                    QLIVecOps::SetWaitFlag<HardEvent::S_MTE3>(HardEvent::S_MTE3);
                    DataCopyPad(this->indiceOutGm[out], outIndices.template ReinterpretCast<int32_t>(),
                                {1, static_cast<uint16_t>(this->constInfo_.sparseCount * sizeof(int32_t)), 0, 0});
                    QLIVecOps::SetWaitFlag<HardEvent::MTE3_V>(HardEvent::MTE3_V);
                    return;
                }

                const event_t m2vEvt[2] = {EVENT_ID6, EVENT_ID7};
                const event_t v2mEvt[2] = {EVENT_ID6, EVENT_ID7};
                int32_t cur = cube + 1;
                uint16_t heads = static_cast<uint16_t>(last - cur + 1 < 3 ? last - cur + 1 : 3);
                const uint64_t initOffset = static_cast<uint64_t>(cur) * producerStride + rowOffset;
                const DataCopyExtParams initCopy{
                    heads, bytes, (producerStride - list) * static_cast<uint32_t>(sizeof(float)), 0, 0};
                DataCopyPad(lists[list], this->vec1ResGm[initOffset], initCopy, pad);
                SetFlag<HardEvent::MTE2_V>(m2vEvt[0]);
                SetFlag<HardEvent::V_MTE2>(v2mEvt[1]);

                uint32_t bank = 0U;
                while (true) {
                    const int32_t nextPos = cur + static_cast<int32_t>(heads);
                    const bool hasNext = nextPos <= last;
                    uint16_t nextHeads = 0U;
                    const uint32_t nextBank = bank ^ 1U;
                    if (hasNext) {
                        nextHeads = static_cast<uint16_t>(last - nextPos + 1 < 3 ? last - nextPos + 1 : 3);
                        LocalTensor<float> nextStage = nextBank == 0U ? lists[list] : prefetch;
                        const uint64_t nextOffset = static_cast<uint64_t>(nextPos) * producerStride + rowOffset;
                        const DataCopyExtParams nextCopy{
                            nextHeads, bytes, (producerStride - list) * static_cast<uint32_t>(sizeof(float)), 0, 0};
                        WaitFlag<HardEvent::V_MTE2>(v2mEvt[nextBank]);
                        QLIVecOps::SetWaitFlag<HardEvent::S_MTE2>(HardEvent::S_MTE2);
                        DataCopyPad(nextStage, this->vec1ResGm[nextOffset], nextCopy, pad);
                        SetFlag<HardEvent::MTE2_V>(m2vEvt[nextBank]);
                    }

                    LocalTensor<float> curStage = bank == 0U ? lists[list] : prefetch;
                    MrgSort4Info params;
                    params.elementLengths[0] = BASE_TOPK;
                    params.elementLengths[1] = BASE_TOPK;
                    params.elementLengths[2] = BASE_TOPK;
                    params.elementLengths[3] = BASE_TOPK;
                    params.ifExhaustedSuspension = true;
                    params.validBit = static_cast<uint8_t>((1U << (heads + 1)) - 1U);
                    params.repeatTimes = 1;

                    MrgSortSrcList<float> inputs;
                    inputs.src1 = lists[0];
                    inputs.src2 = curStage[0];
                    inputs.src3 = curStage[list];
                    inputs.src4 = curStage[2 * list];
                    WaitFlag<HardEvent::MTE2_V>(m2vEvt[bank]);
                    MrgSort(merged, inputs, params);
                    PipeBarrier<PIPE_V>();
                    SetFlag<HardEvent::V_MTE2>(v2mEvt[bank]);

                    if (!hasNext) {
                        WaitFlag<HardEvent::V_MTE2>(v2mEvt[0]);
                        WaitFlag<HardEvent::V_MTE2>(v2mEvt[1]);
                        break;
                    }
                    DataCopy(lists, merged, list);
                    PipeBarrier<PIPE_V>();
                    cur = nextPos;
                    heads = nextHeads;
                    bank = nextBank;
                }

                QLIVecOps::ExtractIndex(outIndices, merged.template ReinterpretCast<uint32_t>(), BASE_TOPK);
                QLIVecOps::SetWaitFlag<HardEvent::V_MTE3>(HardEvent::V_MTE3);
                QLIVecOps::SetWaitFlag<HardEvent::S_MTE3>(HardEvent::S_MTE3);
                DataCopyPad(this->indiceOutGm[out], outIndices.template ReinterpretCast<int32_t>(),
                            {1, static_cast<uint16_t>(this->constInfo_.sparseCount * sizeof(int32_t)), 0, 0});
                QLIVecOps::SetWaitFlag<HardEvent::MTE3_V>(HardEvent::MTE3_V);
            }
        }
    }

    __aicore__ inline void OrderedLD()
    {
        if constexpr (Policy::ENABLE_SIX_ROW) {
            constexpr uint32_t list = BASE_TOPK_VALUE_IDX_SIZE;
            auto src = this->ldToBeMrgBuf_.template Get<float>();
            auto tmp = this->ldTmpBuf_.template Get<float>();
            auto prefetch = ldPrefetchBuf_.Get<float>();
            auto idx = this->ldOutIdxBuf_.template Get<uint32_t>();
            const event_t m2vEvt[2] = {EVENT_ID6, EVENT_ID7};
            const event_t v2mEvt[2] = {EVENT_ID6, EVENT_ID7};
            #pragma clang loop unroll(disable)
            for (uint32_t t = static_cast<uint32_t>(this->blockId_); t < 6 * this->constInfo_.batchSize;
                 t += 2 * GetBlockNum()) {
                const uint32_t b = t / 6;
                const uint32_t row = t % 6;
                const uint32_t base6 = start6[b];
                const uint32_t base4 = start4[b] + (row < 4 ? 0U : start4[b + 1] - start4[b] - (start6[b + 1] - base6));
                const uint32_t count = (length[b] + row - 5 + 2047) / 2048;
                uint32_t slots[64];
                uint32_t total = 0U;
                uint32_t nc = native.id(base4);
                uint32_t pos = 0U;
                while (pos < count) {
                    const uint32_t limit = native.start(nc + 1) - base4;
                    const uint32_t next = limit < count ? limit : count;
                    const int32_t first = static_cast<int32_t>(six.id(base6 + pos));
                    for (int32_t sc = static_cast<int32_t>(six.id(base6 + next - 1)); sc >= first; --sc) {
                        slots[total++] = (b + nc + static_cast<uint32_t>(sc)) * 6 + row;
                    }
                    ++nc;
                    pos = next;
                }
                if (total == 0U) {
                    continue;
                }
                QLIVecOps::SetWaitFlag<HardEvent::V_MTE2>(HardEvent::V_MTE2);
                DataCopy(src, this->vec1ResGm[static_cast<uint64_t>(slots[0]) * list], list);
                if (total == 1U) {
                    QLIVecOps::SetWaitFlag<HardEvent::MTE2_V>(HardEvent::MTE2_V);
                    QLIVecOps::ExtractIndex(idx, src.template ReinterpretCast<uint32_t>(), BASE_TOPK);
                    QLIVecOps::SetWaitFlag<HardEvent::V_MTE3>(HardEvent::V_MTE3);
                    DataCopy(this->indiceOutGm[static_cast<uint64_t>(t) * BASE_TOPK],
                             idx.template ReinterpretCast<int32_t>(), BASE_TOPK);
                    QLIVecOps::SetWaitFlag<HardEvent::MTE3_V>(HardEvent::MTE3_V);
                    continue;
                }

                uint32_t cur = 1U;
                uint32_t heads = total - cur < 3U ? total - cur : 3U;
                for (uint32_t i = 0U; i < heads; ++i) {
                    DataCopy(src[(i + 1U) * list], this->vec1ResGm[static_cast<uint64_t>(slots[cur + i]) * list], list);
                }
                SetFlag<HardEvent::MTE2_V>(m2vEvt[0]);
                SetFlag<HardEvent::V_MTE2>(v2mEvt[1]);

                uint32_t bank = 0U;
                while (true) {
                    const uint32_t nextPos = cur + heads;
                    const bool hasNext = nextPos < total;
                    uint32_t nextHeads = 0U;
                    const uint32_t nextBank = bank ^ 1U;
                    if (hasNext) {
                        nextHeads = total - nextPos < 3U ? total - nextPos : 3U;
                        LocalTensor<float> nextStage = nextBank == 0U ? src[list] : prefetch;
                        WaitFlag<HardEvent::V_MTE2>(v2mEvt[nextBank]);
                        for (uint32_t i = 0U; i < nextHeads; ++i) {
                            DataCopy(nextStage[i * list],
                                     this->vec1ResGm[static_cast<uint64_t>(slots[nextPos + i]) * list], list);
                        }
                        SetFlag<HardEvent::MTE2_V>(m2vEvt[nextBank]);
                    }

                    LocalTensor<float> curStage = bank == 0U ? src[list] : prefetch;
                    MrgSort4Info p;
                    p.elementLengths[0] = p.elementLengths[1] = p.elementLengths[2] = p.elementLengths[3] = BASE_TOPK;
                    p.ifExhaustedSuspension = true;
                    p.validBit = static_cast<uint8_t>((1U << (heads + 1U)) - 1U);
                    p.repeatTimes = 1;
                    MrgSortSrcList<float> lst;
                    lst.src1 = src;
                    lst.src2 = curStage[0];
                    lst.src3 = curStage[list];
                    lst.src4 = curStage[2 * list];
                    WaitFlag<HardEvent::MTE2_V>(m2vEvt[bank]);
                    MrgSort(tmp, lst, p);
                    PipeBarrier<PIPE_V>();
                    SetFlag<HardEvent::V_MTE2>(v2mEvt[bank]);

                    if (!hasNext) {
                        WaitFlag<HardEvent::V_MTE2>(v2mEvt[0]);
                        WaitFlag<HardEvent::V_MTE2>(v2mEvt[1]);
                        break;
                    }
                    DataCopy(src, tmp, list);
                    PipeBarrier<PIPE_V>();
                    cur = nextPos;
                    heads = nextHeads;
                    bank = nextBank;
                }

                QLIVecOps::ExtractIndex(idx, tmp.template ReinterpretCast<uint32_t>(), BASE_TOPK);
                QLIVecOps::SetWaitFlag<HardEvent::V_MTE3>(HardEvent::V_MTE3);
                DataCopy(this->indiceOutGm[static_cast<uint64_t>(t) * BASE_TOPK], idx.template ReinterpretCast<int32_t>(),
                         BASE_TOPK);
                QLIVecOps::SetWaitFlag<HardEvent::MTE3_V>(HardEvent::MTE3_V);
            }
        }
    }

    __aicore__ inline void ProcessLocalTailLD()
    {
        if constexpr (Policy::USE_LOCAL_TAIL_MASK) {
            if (localTailMask_ == 0) {
                return;
            }
            const int32_t curCubeId = this->blockId_ / 2;
            for (uint32_t innerS1Idx = 0; innerS1Idx < static_cast<uint32_t>(this->s1BaseSize_); ++innerS1Idx) {
                if ((localTailMask_ & (1U << innerS1Idx)) != 0U) {
                    this->MergeLdRow(curCubeId, innerS1Idx);
                }
            }
        }
    }

    __aicore__ __attribute__((noinline)) void ProcessLD()
    {
        if constexpr (Policy::USE_LOCAL_TAIL_MASK) {
            ProcessLocalTailLD();
        } else if constexpr (Policy::ENABLE_FALLBACK_LD) {
            this->ProcessLDBase();
        }
    }

private:
    [[maybe_unused]] TBuf<TPosition::VECCALC> sharedScale_;
    [[maybe_unused]] TBuf<> ldPrefetchBuf_;
    [[maybe_unused]] TBuf<TPosition::VECCALC> cutoffScratch_;
    [[maybe_unused]] uint32_t segmentStart_[3] = {};
    [[maybe_unused]] uint32_t rejected_[3] = {};
    [[maybe_unused]] bool checked_[3] = {};
    [[maybe_unused]] bool disabled_[3] = {};
    [[maybe_unused]] bool knownLd_ = false;
    [[maybe_unused]] uint32_t localTailMask_ = 0;
    [[maybe_unused]] uint32_t ringOwner_[3] = {0U, 1U, 2U};
    [[maybe_unused]] uint32_t ringCursor_ = 3U;
};

template <typename QLIT, typename Policy>
class DecodeKernel : public QLIScheduleBase<QLIT, DecodeCube<QLIT, Policy>, DecodeVector<QLIT, Policy>> {
public:
    using Base = QLIScheduleBase<QLIT, DecodeCube<QLIT, Policy>, DecodeVector<QLIT, Policy>>;
    using Q_T = typename Base::Q_T;
    using K_T = typename Base::K_T;

    __aicore__ inline void Init(__gm__ uint8_t* query, __gm__ uint8_t* key, __gm__ uint8_t* weights,
                                __gm__ uint8_t* queryScale, __gm__ uint8_t* keyScale,
                                __gm__ uint8_t* actualSeqLengthsQ, __gm__ uint8_t* actualSeqLengthsK,
                                __gm__ uint8_t* blockTable, __gm__ uint8_t* sparseIndices, __gm__ uint8_t* workspace,
                                const QLITilingData* __restrict tiling, TPipe* tPipe,
                                const uint32_t* offsets = nullptr)
    {
        this->InitCoreIds();
        this->InitTilingDataBase(tiling);
        this->InitActualSeqLen(actualSeqLengthsQ, actualSeqLengthsK);

        bool useSixRow = Policy::ALWAYS_SIX_ROW;
        if constexpr (Policy::ENABLE_SIX_ROW && !Policy::ALWAYS_SIX_ROW) {
            uint32_t rows = 0;
            uint32_t keys = 0;
            this->GetS1S2ActualSeqLen(0, rows, keys);
            if (rows == 6 && keys <= this->constInfo.kSeqSize) {
                if (keys > 2048 && keys < 131072 && (keys % 2048 == 0 || keys % 2048 >= 6)) {
                    knownLdWindows_ = (keys + 2047U) / 2048U;
                }
                useSixRow = (keys >= 131072);
                if (useSixRow) {
                    // Use the clamped length even when the caller exceeds the page table.
                    grid_.setup(CeilDiv(keys, BASE_TOPK));
                }
            }
        }
        if constexpr (Policy::ENABLE_SIX_ROW) {
            if (useSixRow) {
                this->constInfo.s1BaseSize = Base::DECODE_S1_BASE_SIZE;
                this->constInfo.mBaseSize = this->constInfo.s1BaseSize * static_cast<uint32_t>(this->constInfo.gSize);
            }
        }

        if constexpr (DecodeVector<QLIT, Policy>::UNIFORM_FOUR) {
            offsets_ = offsets;
            SplitKnown();
        } else if (knownLdWindows_ != 0) {
            SplitUniform();
        } else if constexpr (Policy::ENABLE_KNOWN_LD) {
            if (useSixRow) {
                // B1 long decode has exactly one group and at least 64 windows.
                this->splitCoreInfo.s2Start = grid_.start(this->aiCoreIdx);
                this->splitCoreInfo.s2End = grid_.start(this->aiCoreIdx + 1) - 1;
            } else {
                if ASCEND_IS_AIV {
                    SplitIrregular();
                } else {
                    this->SplitCoreBase(this->aiCoreIdx, this->usedCoreNum, this->splitCoreInfo);
                }
            }
        } else {
            this->SplitCoreBase(this->aiCoreIdx, this->usedCoreNum, this->splitCoreInfo);
        }
        this->pipe = tPipe;

        GlobalTensor<float> mm1ResGm;
        GlobalTensor<float> vec1ResGm;
        GlobalTensor<int64_t> vec1ParamGm;
        GlobalTensor<half> weightWorkspaceGm;
        constexpr uint32_t mmRingDepth = Policy::ENABLE_SIX_ROW ? 4U : Base::WS_DOUBLE;
        this->InitWorkspaceBase(workspace, Policy::ENABLE_SIX_ROW && useSixRow, mm1ResGm, vec1ResGm, vec1ParamGm,
                                weightWorkspaceGm, mmRingDepth);

        if ASCEND_IS_AIV {
            GlobalTensor<half> qScaleGm;
            GlobalTensor<half> kScaleGm;
            const bool knownLd = DecodeVector<QLIT, Policy>::UNIFORM_FOUR ||
                                 (Policy::ENABLE_KNOWN_LD && knownLdWindows_ != 0);
            this->vectorService.InitParams(this->constInfo, knownLd);
            if constexpr (Policy::CHECK_PREPARE_CUTOFF) {
                this->vectorService.prepareCutoff =
                    this->ClampSeqVal(this->actualSeqLengthsGm.GetValue(0),
                                      static_cast<uint32_t>(this->constInfo.kSeqSize)) > 24 * 4 * BASE_TOPK;
            }
            this->indiceOutGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(sparseIndices));
            this->weightsGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(weights));
            qScaleGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(queryScale));
            kScaleGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(keyScale));
            this->blockTableGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(blockTable));
            if constexpr (Policy::ENABLE_SIX_ROW) {
                if (useSixRow) {
                    uint32_t x = 0;
                    uint32_t y = 0;
                    for (uint32_t b = 0; b < this->constInfo.batchSize; ++b) {
                        uint32_t rows = 0;
                        uint32_t n = 0;
                        this->GetS1S2ActualSeqLen(b, rows, n);
                        this->vectorService.length[b] = n;
                        this->vectorService.start6[b] = x;
                        this->vectorService.start4[b] = y;
                        x += (n + 2047U) / 2048U;
                        y += (n + 2045U) / 2048U + (n + 2047U) / 2048U;
                    }
                    this->vectorService.start6[this->constInfo.batchSize] = x;
                    this->vectorService.start4[this->constInfo.batchSize] = y;
                    this->vectorService.six.setup(x);
                    this->vectorService.native.setup(y);
                }
            }
            this->vectorService.InitVecInputTensor(this->weightsGm, qScaleGm, kScaleGm, this->indiceOutGm,
                                                   this->blockTableGm);
            this->vectorService.InitVecWorkspaceTensor(weightWorkspaceGm, mm1ResGm, vec1ResGm, vec1ParamGm);
            this->vectorService.InitBuffers(this->pipe);
        } else {
            this->matmulService.InitParams(this->constInfo, useSixRow);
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
        if constexpr (!DecodeVector<QLIT, Policy>::UNIFORM_FOUR) {
            if (this->usedCoreNum == 0) {
                this->ProcessInvalid();
                return;
            }
        }
        constexpr uint32_t mmRingDepth = Policy::ENABLE_SIX_ROW ? 4U : Base::WS_DOUBLE;
        this->template ProcessMainBase<DecodeVector<QLIT, Policy>::UNIFORM_FOUR, mmRingDepth>();
        if ASCEND_IS_AIV {
            if constexpr (DecodeVector<QLIT, Policy>::UNIFORM_FOUR) {
                for (uint32_t t = this->tmpBlockIdx; t < this->constInfo.tSize; t += 2 * GetBlockNum()) {
                    if (offsets_[2 * (t / 6)] == offsets_[2 * (t / 6) + 2]) {
                        this->vectorService.CleanInvalidOutput(t * BASE_TOPK);
                    }
                }
            }
            this->vectorService.InitLDBuffers(this->pipe);
            ICachePreLoad(Base::LD_PREFETCH_LEN);
            SyncAll();
            if constexpr (Policy::ENABLE_KNOWN_LD) {
                if (DecodeVector<QLIT, Policy>::UNIFORM_FOUR || knownLdWindows_ != 0) {
                    for (uint32_t t = this->tmpBlockIdx; t < this->constInfo.tSize; t += 2 * GetBlockNum()) {
                        const uint32_t row = t % 6;
                        const uint32_t group = 2 * (t / 6) + (row >= 4);
                        uint32_t begin = group * knownLdWindows_;
                        uint32_t count = knownLdWindows_;
                        if constexpr (DecodeVector<QLIT, Policy>::UNIFORM_FOUR) {
                            const uint32_t batch = t / 6;
                            const uint32_t n = this->actualSeqLengthsGm.GetValue(batch);
                            if (n <= BASE_TOPK) {
                                continue;
                            }
                            // The last causal window can differ even within a four-row group.
                            begin = offsets_[group];
                            count = CeilDiv(n + row - 5, BASE_TOPK);
                        }
                        const uint32_t first = grid_.id(begin);
                        const uint32_t last = grid_.id(begin + count - 1);
                        if (first == last) {
                            continue; // The producer wrote the complete row directly.
                        }
                        const uint32_t slot = row < 4 ? row : row - 3;
                        this->vectorService.ProcessKnownLD(static_cast<int32_t>(first), static_cast<int32_t>(slot),
                                                           static_cast<int32_t>(last),
                                                           static_cast<int32_t>(t * BASE_TOPK));
                    }
                    return;
                }
            }
            if constexpr (Policy::ALWAYS_SIX_ROW) {
                this->vectorService.OrderedLD();
            } else if constexpr (Policy::ENABLE_SIX_ROW) {
                if (this->constInfo.s1BaseSize == 6) {
                    this->vectorService.OrderedLD();
                } else if (this->splitCoreInfo.isLD) {
                    this->vectorService.ProcessLD();
                }
            } else {
                if (this->splitCoreInfo.isLD) {
                    this->vectorService.ProcessLD();
                }
            }
        }
    }

private:
    __aicore__ __attribute__((noinline)) void SplitIrregular()
    {
        this->SplitCoreBase(this->aiCoreIdx, this->usedCoreNum, this->splitCoreInfo);
    }

    const uint32_t* offsets_ = nullptr;

    __aicore__ inline void SplitKnown()
    {
        const uint32_t tiles = offsets_[2 * this->constInfo.batchSize];
        grid_.setup(tiles);
        this->usedCoreNum = Min(this->usedCoreNum, tiles);
        if (this->aiCoreIdx >= this->usedCoreNum) {
            return;
        }
        auto& split = this->splitCoreInfo;
        const uint32_t first = grid_.start(this->aiCoreIdx);
        const uint32_t last = grid_.start(this->aiCoreIdx + 1) - 1;
        uint32_t group = 0;
        while (offsets_[group + 1] <= first) {
            ++group;
        }
        split.bN2Start = group / 2;
        split.gS1Start = group % 2;
        split.s2Start = first - offsets_[group];
        while (offsets_[group + 1] <= last) {
            ++group;
        }
        split.bN2End = group / 2;
        split.gS1End = group % 2;
        split.s2End = last - offsets_[group];
    }

    __aicore__ inline void SplitUniform()
    {
        // Preserve native tile boundaries and therefore cutoff-tie ordering.
        const uint32_t tiles = 2 * this->constInfo.batchSize * knownLdWindows_;
        grid_.setup(tiles);
        this->usedCoreNum = Min(this->usedCoreNum, tiles);
        if (this->aiCoreIdx >= this->usedCoreNum) {
            return;
        }
        const uint32_t begin = grid_.start(this->aiCoreIdx);
        const uint32_t end = grid_.start(this->aiCoreIdx + 1) - 1;
        auto& split = this->splitCoreInfo;
        if constexpr (Policy::ENABLE_SIX_ROW) {
            split.gS1Start = begin >= knownLdWindows_;
            split.s2Start = begin - split.gS1Start * knownLdWindows_;
            split.gS1End = end >= knownLdWindows_;
            split.s2End = end - split.gS1End * knownLdWindows_;
            return;
        }
        split.bN2Start = begin / knownLdWindows_ / 2;
        split.gS1Start = begin / knownLdWindows_ % 2;
        split.s2Start = begin % knownLdWindows_;
        split.bN2End = end / knownLdWindows_ / 2;
        split.gS1End = end / knownLdWindows_ % 2;
        split.s2End = end % knownLdWindows_;
    }

    typename DecodeVector<QLIT, Policy>::Grid grid_;
    [[maybe_unused]] uint32_t knownLdWindows_ = 0;
};

} // namespace QLIKernel

#endif // QUANT_LIGHTNING_INDEXER_DECODE_H
