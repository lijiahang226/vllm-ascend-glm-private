/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QUANT_LIGHTNING_INDEXER_PREFILL_H
#define QUANT_LIGHTNING_INDEXER_PREFILL_H

#include "quant_lightning_indexer_cube_base.h"
#include "quant_lightning_indexer_schedule_base.h"
#include "quant_lightning_indexer_vector_base.h"

namespace QLIKernel {

__aicore__ inline bool UsePrefillFourRowN128(const ConstInfo& c, const RunInfo& r)
{
    const uint64_t tableCap = static_cast<uint64_t>(c.maxBlockNumPerBatch) * c.kCacheBlockSize;
    const uint64_t maxK = c.kSeqSize < tableCap ? c.kSeqSize : tableCap;
    return r.actS1Size >= 512 && (r.actS1Size >= 1024 || r.actS2Size > 8192) && r.actS2Size >= r.actS1Size &&
           static_cast<uint64_t>(r.actS2Size) <= maxK && r.actMBaseSize == 128 && c.s1BaseSize == 4 &&
           c.s2BaseSize == 2048 && c.kCacheBlockSize == 128 && c.gSize == 32 && c.headDim == 128;
}

namespace PrefillAdvance {
constexpr uint32_t PAIR_WORDS = BASE_TOPK * 2;

// Advance rolling Top-2048 using 4 fixed 16 KiB rolling slots + a dedicated
// 32 KiB merge/scratch buffer, SeedCached on first full window, and exact
// rolling[4094] GE threshold pruning on subsequent full windows.
template <auto CoreType = g_coreType>
__aicore__ __attribute__((noinline)) bool Advance(
    LocalTensor<float> raw, LocalTensor<float> rolling, LocalTensor<float> mergeBuf,
    LocalTensor<int32_t> relative, int32_t origin, int32_t len, bool first, bool skipCopyBack, bool& finite)
{
    if (first && len == static_cast<int32_t>(BASE_TOPK)) {
        auto leaves = raw[PAIR_WORDS];
        auto stats = mergeBuf[PAIR_WORDS];
        QLIVecOps::FiniteWord(stats, raw, mergeBuf);
        QLIVecOps::SortLeaves(raw, relative, origin);
        QLIVecOps::MergeFourRuns(raw, leaves, 32, 16);
        QLIVecOps::MergeFourRuns(leaves, raw, 128, 4);
        QLIVecOps::SetWaitFlag<HardEvent::V_S>(HardEvent::V_S);
        finite = stats.ReinterpretCast<uint32_t>().GetValue(0) < 0x3fc00000U;
        QLIVecOps::SetWaitFlag<HardEvent::S_V>(HardEvent::S_V);
        if (finite) {
            QLIVecOps::MergeFourRuns(rolling, leaves, 512, 1);
            return false;
        }
        QLIVecOps::MergeFourRuns(raw, leaves, 512, 1);
        QLIVecOps::InitSortOutBuf(rolling, PAIR_WORDS);
        QLIVecOps::MergeToFree(rolling, BASE_TOPK, raw, BASE_TOPK, mergeBuf, true);
        if (skipCopyBack) {
            return true;
        }
        DataCopy(rolling, mergeBuf, PAIR_WORDS);
        PipeBarrier<PIPE_V>();
        return false;
    }
    auto tmp = raw[4096];
    auto indices = raw[2048].ReinterpretCast<int32_t>();
    if (finite && !first && len == static_cast<int32_t>(BASE_TOPK)) {
        auto stats = mergeBuf[PAIR_WORDS];
        QLIVecOps::FiniteWord(stats, raw, mergeBuf);
        QLIVecOps::SetWaitFlag<HardEvent::V_S>(HardEvent::V_S);
        const uint32_t bits = rolling.ReinterpretCast<uint32_t>().GetValue(4094);
        const float cutoff = rolling.GetValue(4094);
        finite = stats.ReinterpretCast<uint32_t>().GetValue(0) < 0x3fc00000U;
        QLIVecOps::SetWaitFlag<HardEvent::S_V>(HardEvent::S_V);
        const uint32_t exponent = bits & 0x7f800000U;
        if (finite && exponent != 0 && exponent != 0x7f800000U && (bits & 0x80000000U) == 0) {
            auto mask = raw[6144].ReinterpretCast<uint8_t>();
            auto packed = raw[2048];
            auto ids = raw[3072].ReinterpretCast<int32_t>();
            uint64_t count = 0;
            uint64_t nids = 0;
            CompareScalar(mask, raw, cutoff, CMPMODE::GE, BASE_TOPK);
            PipeBarrier<PIPE_V>();
            const GatherMaskParams scan{1, 1, 0, 0};
            GatherMask(packed.ReinterpretCast<uint32_t>(), raw.ReinterpretCast<uint32_t>(),
                       mask.ReinterpretCast<uint32_t>(), true, BASE_TOPK, scan, count);
            PipeBarrier<PIPE_V>();
            if (count == 0) {
                return false;
            }
            if (count <= 1024) {
                GatherMask(ids.ReinterpretCast<uint32_t>(), relative.ReinterpretCast<uint32_t>(),
                           mask.ReinterpretCast<uint32_t>(), true, BASE_TOPK, scan, nids);
                PipeBarrier<PIPE_V>();
                if (nids == count) {
                    const uint32_t bucket = count > 512 ? 1024U : static_cast<uint32_t>((count + 127) / 128 * 128);
                    Adds(ids, ids, origin, static_cast<int32_t>(count));
                    PipeBarrier<PIPE_V>();
                    QLIVecOps::RegularRankPad(packed.ReinterpretCast<int32_t>(), static_cast<uint32_t>(count), bucket,
                                              QLIVecOps::NEG_INF);
                    QLIVecOps::RegularRankPad(ids, static_cast<uint32_t>(count), bucket, QLIVecOps::INVALID_INDEX);
                    PipeBarrier<PIPE_V>();
                    QLIVecOps::SortAll(packed, tmp, ids.ReinterpretCast<uint32_t>(), bucket);
                    PipeBarrier<PIPE_V>();
                    auto offsets = mergeBuf[PAIR_WORDS].ReinterpretCast<int32_t>();
                    ArithProgression<int32_t>(offsets, 0, 8, static_cast<int32_t>(bucket));
                    PipeBarrier<PIPE_V>();
                    if (!QLIVecOps::SurvivingTie(packed, mergeBuf, offsets.ReinterpretCast<uint32_t>(),
                                                 static_cast<uint32_t>(count))) {
                        QLIVecOps::MergeToFree(rolling, BASE_TOPK, packed, static_cast<int32_t>(bucket), mergeBuf,
                                               false);
                        if (skipCopyBack) {
                            return true;
                        }
                        DataCopy(rolling, mergeBuf, PAIR_WORDS);
                        PipeBarrier<PIPE_V>();
                        return false;
                    }
                }
            }
        }
    }
    if (len < static_cast<int32_t>(BASE_TOPK)) {
        Duplicate(indices, QLIVecOps::INVALID_INDEX, BASE_TOPK);
        PipeBarrier<PIPE_V>();
        finite = false;
    }
    Adds(indices, relative, origin, len);
    PipeBarrier<PIPE_V>();
    QLIVecOps::SortAll(raw, tmp, indices.ReinterpretCast<uint32_t>(), BASE_TOPK);
    PipeBarrier<PIPE_V>();
    if (first) {
        QLIVecOps::InitSortOutBuf(rolling, PAIR_WORDS);
    }
    QLIVecOps::MergeToFree(rolling, BASE_TOPK, raw, BASE_TOPK, mergeBuf, false);
    if (skipCopyBack) {
        return true;
    }
    DataCopy(rolling, mergeBuf, PAIR_WORDS);
    PipeBarrier<PIPE_V>();
    return false;
}
} // namespace PrefillAdvance

template <typename QLIT>
class PrefillCube : public QLICubeBase<QLIT> {
public:
    using Base = QLICubeBase<QLIT>;

    static constexpr uint32_t MM1_RING_DEPTH = 8U;

    __aicore__ inline void InitParams(const ConstInfo& constInfo)
    {
        this->constInfo_ = constInfo;
        this->scoreSlotRows_ = 2 * constInfo.s1BaseSize;
        this->scoreRingMask_ = MM1_RING_DEPTH - 1;
        this->weightSlotM_ = 2 * constInfo.mBaseSize;
    }
    __aicore__ inline void InitBuffers(TPipe* pipe) { this->InitBuffersBase(pipe); }

    __aicore__ __attribute__((noinline)) void ComputeMm1ColdFallback(const RunInfo& runInfo)
    {
        const uint64_t end = (static_cast<uint64_t>(runInfo.s2Idx) + 1) * Base::LONGQ_PAIR_WINDOW;
        const uint64_t first = static_cast<uint64_t>(runInfo.gS1Idx) * 4 + 1;
        const bool pair = runInfo.actS1Size >= 512 && runInfo.actS2Size >= runInfo.actS1Size &&
                          runInfo.actS2Size <= this->constInfo_.kSeqSize && runInfo.actMBaseSize == 128 &&
                          runInfo.actualSingleProcessSInnerSize == Base::LONGQ_PAIR_WINDOW &&
                          first + 3 <= runInfo.actS1Size &&
                          end <= static_cast<uint64_t>(runInfo.actS2Size) - runInfo.actS1Size + first;
        if (runInfo.isFirstS2InnerLoop || pair != n256Resident_) {
            SetFlag<HardEvent::M_MTE1>(Base::L0A_DRAIN_M_MTE1_EVENT);
            WaitFlag<HardEvent::M_MTE1>(Base::L0A_DRAIN_M_MTE1_EVENT);
        }
        n256Resident_ = pair;
        if (pair) {
            this->ComputeMm1N256(runInfo);
        } else {
            this->template ComputeMm1Tiles<false>(runInfo);
        }
    }

    __aicore__ inline void ComputeMm1(const RunInfo& runInfo)
    {
        if (runInfo.actMBaseSize == 2 * this->constInfo_.mBaseSize) {
            n256Resident_ = false;
            this->template ComputeMm1N128EightRows<512>(runInfo, !runInfo.isFirstS2InnerLoop);
            return;
        }
        if (UsePrefillFourRowN128(this->constInfo_, runInfo)) {
            n256Resident_ = false;
            this->template ComputeMm1N128FourRows<false, true, 512>(runInfo, !runInfo.isFirstS2InnerLoop, false);
            return;
        }
        ComputeMm1ColdFallback(runInfo);
    }

private:
    bool n256Resident_ = false;
};

template <typename QLIT>
class PrefillVector : public QLIVectorBase<QLIT> {
public:
    using Base = QLIVectorBase<QLIT>;
    bool wholeGroups = false;

    __aicore__ inline void InitParams(const ConstInfo& constInfo) { this->InitParamsBase(constInfo); }

    __aicore__ inline void InitBuffers(TPipe* pipe)
    {
        pipe->InitBuffer(this->inQueue_, 2, 8192);
        pipe->InitBuffer(this->outQueue_, 1, 8192);
        pipe->InitBuffer(this->indexBuf_, 8192);
        pipe->InitBuffer(this->tmpBuf_, 32768);
        pipe->InitBuffer(scales_, 2, 4096);
        pipe->InitBuffer(fp32_, 8192);
        pipe->InitBuffer(this->sortOutBuf_, 4 * 16384);
        pipe->InitBuffer(mergeBuf_, 32768);
        pipe->InitBuffer(this->paramBuf_, 128);

        this->globalTopkIndice_ = this->indexBuf_.template Get<int32_t>();
        this->globalTopkUb_ = this->sortOutBuf_.template Get<float>();
        ArithProgression<int32_t>(this->globalTopkIndice_, 0, 1, this->s2BaseSize_);
        this->InitLdParamsSentinel();
    }

    __aicore__ __attribute__((noinline)) void DirectBatch(uint64_t qBase, uint32_t rows, uint32_t prefix,
                                                          uint32_t rowPhase)
    {
        const uint32_t stride = GetBlockNum() * 2;
        const uint32_t start = (static_cast<uint32_t>(this->blockId_) + stride - rowPhase % stride) % stride;
        for (uint32_t row = start; row < rows; row += stride) {
            auto dst = this->outQueue_.template AllocTensor<int32_t>();
            const uint32_t visible = prefix + row + 1;
            Duplicate(dst, QLIVecOps::INVALID_INDEX, BASE_TOPK);
            PipeBarrier<PIPE_V>();
            Adds(dst, this->globalTopkIndice_, static_cast<int32_t>(0), static_cast<int32_t>(visible));
            PipeBarrier<PIPE_V>();
            this->outQueue_.template EnQue<int32_t>(dst);
            dst = this->outQueue_.template DeQue<int32_t>();
            DataCopy(this->indiceOutGm[(qBase + row) * BASE_TOPK], dst, BASE_TOPK);
            this->outQueue_.FreeTensor(dst);
        }
    }

    __aicore__ inline void ProcessVec0(const RunInfo& info)
    {
        if (this->blockId_ % 2 != 0) {
            return;
        }
        const bool paired = (info.actMBaseSize == 2 * this->constInfo_.mBaseSize);
        const bool packFourRows = paired || UsePrefillFourRowN128(this->constInfo_, info);
        const int32_t cuBaseS1Idx = static_cast<int32_t>(info.gS1Idx) * this->s1BaseSize_;
        const int64_t vec0OutGmOffset =
            (info.loop % 2) * (static_cast<int64_t>(2 * this->s1BaseSize_) * this->gSize_ * BLOCK_CUBE);
        const int64_t weightGmOffset =
            static_cast<int64_t>(info.tensorWeightsOffset) + static_cast<int64_t>(cuBaseS1Idx) * this->qHeadNum_;
        const int32_t cuS1ProcNum =
            paired ? (2 * this->s1BaseSize_)
                   : (cuBaseS1Idx + this->s1BaseSize_ > static_cast<int32_t>(info.actS1Size)
                          ? static_cast<int32_t>(info.actS1Size) % this->s1BaseSize_
                          : this->s1BaseSize_);
        const int32_t cuProcEleNum =
            static_cast<int32_t>(QLICommon::Align(static_cast<uint32_t>(cuS1ProcNum * this->gSize_), 32U));

        LocalTensor<half> inWeightsUb = this->inQueue_.template AllocTensor<half>();
        LocalTensor<half> inQScaleUb = inWeightsUb[cuProcEleNum];
        DataCopyPadExtParams<half> padParams{false, 0, 0, 0};
        DataCopyExtParams copyInParams;
        copyInParams.blockCount = 1;
        copyInParams.blockLen = static_cast<uint32_t>(cuS1ProcNum * this->gSize_ * sizeof(half));
        copyInParams.srcStride = 0;
        copyInParams.dstStride = 0;
        copyInParams.rsv = 0;
        DataCopyPad(inWeightsUb, this->weightsGm[weightGmOffset], copyInParams, padParams);
        DataCopyPad(inQScaleUb, this->qScaleGm[weightGmOffset], copyInParams, padParams);

        this->inQueue_.template EnQue<half>(inWeightsUb);
        inWeightsUb = this->inQueue_.template DeQue<half>();
        Mul(inWeightsUb, inWeightsUb, inQScaleUb, cuProcEleNum);
        PipeBarrier<PIPE_V>();

        LocalTensor<half> resUb = this->outQueue_.template AllocTensor<half>();
        if (packFourRows) {
            constexpr uint32_t rowElements = 32 * 16;
            constexpr uint64_t masks[4] = {0xFFFEFFFEFFFEFFFEULL, 0xFFFDFFFDFFFDFFFDULL,
                                           0xFFFBFFFBFFFBFFFBULL, 0xFFF7FFF7FFF7FFF7ULL};
            Brcb(resUb, inWeightsUb, static_cast<uint8_t>(paired ? 32 : 16), {1, 8});
            PipeBarrier<PIPE_V>();
            for (uint32_t row = 0; row < 4; ++row) {
                uint64_t mask[2] = {masks[row], masks[row]};
                Duplicate(resUb[row * rowElements], static_cast<half>(0), mask, 4, 1, 8);
                if (paired) {
                    Duplicate(resUb[(4 + row) * rowElements], static_cast<half>(0), mask, 4, 1, 8);
                }
            }
        } else {
            Brcb(resUb, inWeightsUb, static_cast<uint8_t>(cuProcEleNum / 8), {1, 8});
        }
        this->inQueue_.FreeTensor(inWeightsUb);

        this->outQueue_.template EnQue<half>(resUb);
        resUb = this->outQueue_.template DeQue<half>();
        DataCopyParams copyOutParams;
        copyOutParams.blockCount = 1;
        copyOutParams.blockLen = static_cast<uint16_t>(cuS1ProcNum * this->gSize_ * BLOCK_CUBE * sizeof(half));
        copyOutParams.srcStride = 0;
        copyOutParams.dstStride = 0;
        DataCopyPad(this->vec0OutGm[vec0OutGmOffset], resUb, copyOutParams);
        this->outQueue_.FreeTensor(resUb);
    }

    __aicore__ __attribute__((noinline)) void LoadKeyScaleTail(const RunInfo& info, LocalTensor<half> h,
                                                               int32_t cuBaseS2Idx, int32_t scaleLen)
    {
        this->template GetKeyScale<false>(info, h, info.bIdx, cuBaseS2Idx, scaleLen);
    }

    __aicore__ inline void ProcessVec1(const RunInfo& info)
    {
        const bool paired = (info.actMBaseSize == 2 * this->constInfo_.mBaseSize);
        const int32_t cuBaseS1Idx = static_cast<int32_t>(info.gS1Idx) * this->s1BaseSize_;
        const int32_t cuBaseS2Idx = static_cast<int32_t>(info.s2Idx) * this->s2BaseSize_;
        int64_t mmGmOffset = (info.loop & 7U) * (static_cast<int64_t>(2 * this->s1BaseSize_) * this->s2BaseSize_);

        int32_t cuS1BeginIdxPerAiv = cuBaseS1Idx;
        const int32_t cuS1ProcNum =
            paired ? (2 * this->s1BaseSize_)
                   : (cuS1BeginIdxPerAiv + this->s1BaseSize_ > static_cast<int32_t>(info.actS1Size)
                          ? static_cast<int32_t>(info.actS1Size) % this->s1BaseSize_
                          : this->s1BaseSize_);
        const int32_t cuS1ProcNumPerAiv =
            (this->blockId_ % 2 == 0) ? CeilDiv(cuS1ProcNum, 2) : (cuS1ProcNum / 2);
        cuS1BeginIdxPerAiv += (this->blockId_ % 2) * CeilDiv(cuS1ProcNum, 2);
        mmGmOffset += (this->blockId_ % 2) * CeilDiv(cuS1ProcNum, 2) * this->s2BaseSize_;

        if (info.isFirstS2InnerLoop) {
            finite_[0] = finite_[1] = finite_[2] = finite_[3] = false;
            this->blockS2StartIdx_ = info.s2Idx;
        }
        int32_t cuRealAcSeq = static_cast<int32_t>(info.actS2Size);
        if (this->constInfo_.attenMaskFlag) {
            cuRealAcSeq = static_cast<int32_t>(info.actS2Size) - (static_cast<int32_t>(info.actS1Size) - cuS1BeginIdxPerAiv);
        }
        const uint32_t ldS1Offset =
            (!paired && this->blockId_ % 2 == 0) ? static_cast<uint32_t>(this->s1BaseSize_ / 2 - cuS1ProcNumPerAiv) : 0U;

        auto scale = fp32_.Get<float>();
        const int32_t visible = cuRealAcSeq + cuS1ProcNumPerAiv - cuBaseS2Idx;
        const int32_t scaleLen = visible < 2048 ? visible : 2048;
        if (cuS1ProcNumPerAiv > 0 && scaleLen > 0) {
            auto h = scales_.AllocTensor<half>();
            if (scaleLen == static_cast<int32_t>(BASE_TOPK) && (cuBaseS2Idx & 127) == 0 &&
                this->kCacheBlockSize_ == 128) {
                const int64_t btBase =
                    static_cast<int64_t>(info.bIdx) * this->maxBlockNumPerBatch_ + (cuBaseS2Idx >> 7);
                const uint64_t ksStride = this->constInfo_.keyDequantScaleStride0;
                const event_t sMte2Evt = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_MTE2));
                const DataCopyPadExtParams<half> padH{false, 0, 0, 0};
                const DataCopyExtParams cpH{1, 128U * sizeof(half), 0, 0, 0};
                for (int32_t p = 0; p < 16; ++p) {
                    const uint64_t blockId = static_cast<uint64_t>(this->blockTableGm.GetValue(btBase + p));
                    SetFlag<HardEvent::S_MTE2>(sMte2Evt);
                    WaitFlag<HardEvent::S_MTE2>(sMte2Evt);
                    DataCopyPad(h[p * 128], this->kScaleGm[blockId * ksStride], cpH, padH);
                }
            } else {
                LoadKeyScaleTail(info, h, cuBaseS2Idx, scaleLen);
            }
            scales_.EnQue<half>(h);
            h = scales_.DeQue<half>();
            PipeBarrier<PIPE_V>();
            Cast(scale, h, RoundMode::CAST_NONE, scaleLen);
            PipeBarrier<PIPE_V>();
            scales_.FreeTensor(h);
        }

        auto mergeBuf = mergeBuf_.Get<float>();
        const int32_t s2Base = this->s2BaseSize_;
        const bool attenMask = this->constInfo_.attenMaskFlag;
        const bool isFirst = info.isFirstS2InnerLoop;
        const bool isLast = info.isLastS2InnerLoop;
        const bool isAllEnd = info.isAllLoopEnd;
        const bool blockStartsAtZero = (this->blockS2StartIdx_ == 0);
        const uint64_t outStride = this->constInfo_.sparseCount;
        uint64_t outOffset = info.indiceOutOffset + static_cast<uint64_t>(cuS1BeginIdxPerAiv) * outStride;
        int64_t mmOffset = mmGmOffset;
        const DataCopyPadExtParams<float> padF{false, 0, 0, 0};
        #pragma clang loop unroll(disable)
        for (int32_t innerS1Idx = 0; innerS1Idx < cuS1ProcNumPerAiv; ++innerS1Idx) {
            if (attenMask) {
                cuRealAcSeq += 1;
            }
            const int32_t cuS2Len = cuBaseS2Idx + s2Base >= cuRealAcSeq ? cuRealAcSeq - cuBaseS2Idx : s2Base;
            if (cuRealAcSeq > 0 && cuS2Len > 0) {
                auto mm = this->inQueue_.template AllocTensor<float>();
                const DataCopyExtParams cpF{1, static_cast<uint32_t>(cuS2Len * sizeof(float)), 0, 0, 0};
                DataCopyPad(mm, this->mm1ResGm[mmOffset], cpF, padF);
                this->inQueue_.template EnQue<float>(mm);
                mm = this->inQueue_.template DeQue<float>();

                auto raw = this->tmpBuf_.template Get<float>();
                auto rolling = this->globalTopkUb_[4096 * innerS1Idx];
                PipeBarrier<PIPE_V>();
                if (cuS2Len < 2048) {
                    Duplicate(raw.template ReinterpretCast<int32_t>(), QLIVecOps::NEG_INF, 2048);
                    PipeBarrier<PIPE_V>();
                }
                Mul(raw, mm, scale, cuS2Len);
                PipeBarrier<PIPE_V>();
                this->inQueue_.FreeTensor(mm);

                const bool isS2End = cuBaseS2Idx + s2Base >= cuRealAcSeq;
                // A rotated first window can be invisible to the shorter rows of a group.
                const bool rowFirst =
                    isFirst || (wholeGroups && cuBaseS2Idx == 0 &&
                                static_cast<int32_t>(this->blockS2StartIdx_) * s2Base >= cuRealAcSeq);
                const bool needCopyOutGm = (blockStartsAtZero && isS2End) || (wholeGroups && isLast);
                const bool inMerge = PrefillAdvance::Advance(
                    raw, rolling, mergeBuf, this->globalTopkIndice_, cuBaseS2Idx, cuS2Len, rowFirst, needCopyOutGm,
                    finite_[innerS1Idx]);
                const bool needCopyWsGm = !wholeGroups && !paired && (isAllEnd || isS2End);
                if (needCopyOutGm) {
                    this->WriteRowIndices(inMerge ? mergeBuf : rolling, outOffset);
                } else if (needCopyWsGm) {
                    LocalTensor<int64_t> paramUb = this->paramBuf_.template Get<int64_t>();
                    this->PublishLdRecord(rolling, paramUb, ldS1Offset, innerS1Idx, isS2End, outOffset);
                }
            } else if (cuRealAcSeq <= 0) {
                this->CleanInvalidOutput(static_cast<int64_t>(outOffset));
            }
            mmOffset += s2Base;
            outOffset += outStride;
        }
        if (isLast) {
            this->blockS2StartIdx_ = 0;
        }
    }

    __aicore__ __attribute__((noinline)) void ProcessLD() { this->ProcessLDBase(); }

private:
    TQue<QuePosition::VECIN, 1> scales_;
    TBuf<TPosition::VECCALC> fp32_;
    TBuf<TPosition::VECCALC> mergeBuf_;
    bool finite_[4] = {};
};

template <typename QLIT>
class PrefillKernel : public QLIScheduleBase<QLIT, PrefillCube<QLIT>, PrefillVector<QLIT>> {
public:
    using Base = QLIScheduleBase<QLIT, PrefillCube<QLIT>, PrefillVector<QLIT>>;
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
        SplitCorePrefill();
        this->pipe = tPipe;

        GlobalTensor<float> mm1ResGm;
        GlobalTensor<float> vec1ResGm;
        GlobalTensor<int64_t> vec1ParamGm;
        GlobalTensor<half> weightWorkspaceGm;
        uint64_t wsOffset = 0;
        const uint64_t singleCoreMm1ResSize =
            static_cast<uint64_t>(PrefillCube<QLIT>::MM1_RING_DEPTH) * (2ULL * this->constInfo.s1BaseSize) *
            this->constInfo.s2BaseSize * sizeof(float);
        mm1ResGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspace + this->aiCoreIdx * singleCoreMm1ResSize));
        wsOffset += GetBlockNum() * singleCoreMm1ResSize;

        vec1ResGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspace + wsOffset));
        wsOffset += GetBlockNum() * this->constInfo.s1BaseSize * Base::WS_DOUBLE * Base::WS_DOUBLE * BASE_TOPK *
                    sizeof(float);

        vec1ParamGm.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(workspace + wsOffset));
        wsOffset += GetBlockNum() * this->constInfo.s1BaseSize * Base::WS_DOUBLE * LD_PARAM_NUM * sizeof(int64_t);

        const uint64_t weightMemSize =
            BLOCK_CUBE * (2ULL * this->constInfo.mBaseSize) * Base::WS_DOUBLE * sizeof(half);
        weightWorkspaceGm.SetGlobalBuffer(
            reinterpret_cast<__gm__ half*>(workspace + wsOffset + this->aiCoreIdx * weightMemSize));

        if ASCEND_IS_AIV {
            GlobalTensor<half> qScaleGm;
            GlobalTensor<half> kScaleGm;
            this->vectorService.InitParams(this->constInfo);
            this->vectorService.wholeGroups = wholeGroups_;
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
            this->matmulService.InitParams(this->constInfo);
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
        if ASCEND_IS_AIV {
            if (wholeGroups_) {
                uint32_t rowPhase = 0;
                for (uint32_t b = 0; b < directBatchCount_; ++b) {
                    if (batchDirectRows_[b] != 0) {
                        this->vectorService.DirectBatch(this->GetQPrefix(b), batchDirectRows_[b], batchPrefix_[b],
                                                        rowPhase);
                        rowPhase += batchDirectRows_[b];
                    }
                }
            }
        }
        ProcessMainPrefill();
        if ASCEND_IS_AIV {
            if (wholeGroups_) {
                return;
            }
            this->vectorService.InitLDBuffers(this->pipe);
            ICachePreLoad(Base::LD_PREFETCH_LEN);
            SyncAll();
            if (this->splitCoreInfo.isLD) {
                this->vectorService.ProcessLD();
            }
        }
    }

private:
    static constexpr uint32_t MAX_DIRECT_BATCH = 32;

    __aicore__ inline uint64_t BatchTiles(uint64_t g, uint32_t prefix) const
    {
        const uint64_t t = g + (prefix + 3) / 4;
        const uint64_t d = t / 512;
        return 256 * d * (d + 1) + (d + 1) * (t % 512);
    }

    __aicore__ inline uint64_t BatchCost(uint64_t g, uint32_t prefix) const
    {
        return g + BatchTiles(g, prefix);
    }

    __aicore__ inline void MultiBatchBoundary(
        uint32_t id, uint32_t cores, uint32_t batchCount, const uint32_t* gStart, const uint32_t* gEnd,
        const uint64_t* cumCost, uint32_t& outB, uint32_t& outG) const
    {
        if (id == 0) {
            for (uint32_t b = 0; b < batchCount; ++b) {
                if (gEnd[b] > gStart[b]) {
                    outB = b;
                    outG = gStart[b];
                    return;
                }
            }
        }
        if (id == cores) {
            for (uint32_t b = batchCount; b > 0; --b) {
                if (gEnd[b - 1] > gStart[b - 1]) {
                    outB = b - 1;
                    outG = gEnd[b - 1];
                    return;
                }
            }
        }
        const uint64_t goal = cumCost[batchCount] * id / cores;
        uint32_t b = 0;
        while (b + 1 < batchCount && cumCost[b + 1] < goal) {
            ++b;
        }
        uint32_t lo = gStart[b];
        uint32_t hi = gEnd[b];
        const uint64_t baseCost = BatchCost(lo, batchPrefix_[b]);
        while (lo < hi) {
            const uint32_t mid = (lo + hi) >> 1;
            if (cumCost[b] + BatchCost(mid, batchPrefix_[b]) - baseCost < goal) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        outB = b;
        outG = lo;
    }

    template <auto CoreType = g_coreType>
    __aicore__ __attribute__((noinline)) void SplitCorePrefill()
    {
        const uint64_t tableCap =
            static_cast<uint64_t>(this->constInfo.maxBlockNumPerBatch) * this->constInfo.kCacheBlockSize;
        const uint32_t maxK = static_cast<uint32_t>(
            this->constInfo.kSeqSize < tableCap ? this->constInfo.kSeqSize : tableCap);
        if (this->constInfo.batchSize >= 1 && this->constInfo.batchSize <= MAX_DIRECT_BATCH &&
            this->constInfo.kHeadNum == 1 && this->constInfo.attenMaskFlag && this->usedCoreNum == 24 &&
            this->constInfo.sparseCount == BASE_TOPK && this->constInfo.s1BaseSize == 4 && maxK > 0) {
            const uint32_t batchCount = static_cast<uint32_t>(this->constInfo.batchSize);
            uint32_t batchQ[MAX_DIRECT_BATCH];
            uint32_t batchN[MAX_DIRECT_BATCH];
            uint32_t gStart[MAX_DIRECT_BATCH];
            uint32_t gEnd[MAX_DIRECT_BATCH];
            uint64_t cumCost[MAX_DIRECT_BATCH + 1];
            cumCost[0] = 0;

            bool eligible = true;
            bool hasAnyDirect = false;
            uint64_t totalTiles = 0;
            uint64_t totalRemGroups = 0;
            uint32_t maxS2BlockNum = 0;

            for (uint32_t b = 0; b < batchCount; ++b) {
                uint32_t q = 0;
                uint32_t n = 0;
                this->GetS1S2ActualSeqLen(b, q, n);
                n = Min(n, maxK);
                if (q == 0 || n == 0 || n < q || n > maxK) {
                    eligible = false;
                    break;
                }
                batchQ[b] = q;
                batchN[b] = n;
                const uint32_t prefix = n - q;
                batchPrefix_[b] = prefix;
                const uint32_t directRows =
                    n <= BASE_TOPK ? q : (prefix < BASE_TOPK ? ((BASE_TOPK - prefix) / 4 * 4) : 0U);
                batchDirectRows_[b] = directRows;
                hasAnyDirect |= (directRows > 0);
                gStart[b] = CeilDiv(directRows, 4U);
                gEnd[b] = CeilDiv(q, 4U);
                batchTileBase_[b] = totalTiles;
                const uint64_t endTiles = BatchTiles(gEnd[b] - 1, prefix) + CeilDiv(n, BASE_TOPK);
                totalTiles += endTiles - BatchTiles(0, prefix);
                if (gEnd[b] > gStart[b]) {
                    totalRemGroups += gEnd[b] - gStart[b];
                    cumCost[b + 1] = cumCost[b] + (gEnd[b] - gStart[b]) + endTiles - BatchTiles(gStart[b], prefix);
                    const uint32_t s2Max = this->GetS2BaseBlockNumOnMask(gEnd[b] - 1, q, n);
                    if (s2Max > maxS2BlockNum) {
                        maxS2BlockNum = s2Max;
                    }
                } else {
                    cumCost[b + 1] = cumCost[b];
                }
            }

            if (eligible && hasAnyDirect && totalRemGroups >= this->usedCoreNum &&
                cumCost[batchCount] >= static_cast<uint64_t>(this->usedCoreNum) * (maxS2BlockNum + 2) &&
                totalTiles / this->usedCoreNum >= maxS2BlockNum) {
                wholeGroups_ = true;
                directBatchCount_ = batchCount;
                nativeBase_ = totalTiles / this->usedCoreNum;
                nativeExtra_ = static_cast<uint32_t>(totalTiles % this->usedCoreNum);

                uint32_t startB = 0;
                uint32_t startG = 0;
                uint32_t endB = 0;
                uint32_t endG = 0;
                MultiBatchBoundary(this->aiCoreIdx, this->usedCoreNum, batchCount, gStart, gEnd, cumCost, startB,
                                   startG);
                MultiBatchBoundary(this->aiCoreIdx + 1, this->usedCoreNum, batchCount, gStart, gEnd, cumCost, endB,
                                   endG);

                if (startG == gEnd[startB]) {
                    ++startB;
                    while (startB < batchCount && gEnd[startB] <= gStart[startB]) {
                        ++startB;
                    }
                    startG = gStart[startB];
                }
                if (endG > gStart[endB]) {
                    --endG;
                } else {
                    --endB;
                    while (endB > 0 && gEnd[endB] <= gStart[endB]) {
                        --endB;
                    }
                    endG = gEnd[endB] - 1;
                }

                this->splitCoreInfo.bN2Start = startB;
                this->splitCoreInfo.gS1Start = startG;
                this->splitCoreInfo.s2Start = 0;
                this->splitCoreInfo.bN2End = endB;
                this->splitCoreInfo.gS1End = endG;
                this->splitCoreInfo.s2End = this->GetS2BaseBlockNumOnMask(endG, batchQ[endB], batchN[endB]) - 1;
                this->splitCoreInfo.isLD = false;
                return;
            }
        }
        this->SplitCoreBase(this->aiCoreIdx, this->usedCoreNum, this->splitCoreInfo);
    }

    __aicore__ inline uint32_t CalcWholeGroupJump(uint32_t bN2Idx, uint32_t gS1Idx, uint32_t s2BlockNum) const
    {
        if (!wholeGroups_) {
            return 0U;
        }
        const uint64_t offset =
            batchTileBase_[bN2Idx] + BatchTiles(gS1Idx, batchPrefix_[bN2Idx]) - BatchTiles(0, batchPrefix_[bN2Idx]);
        const uint64_t limit = static_cast<uint64_t>(nativeExtra_) * (nativeBase_ + 1);
        const uint64_t span = offset < limit ? (nativeBase_ + 1) : nativeBase_;
        const uint64_t remain = span - (offset < limit ? offset : offset - limit) % span;
        return remain < s2BlockNum ? static_cast<uint32_t>(remain) : 0U;
    }

    __aicore__ inline bool IsBatchPairEligible(uint32_t q, uint32_t n) const
    {
        const uint64_t tableCap =
            static_cast<uint64_t>(this->constInfo.maxBlockNumPerBatch) * this->constInfo.kCacheBlockSize;
        const uint64_t maxK = this->constInfo.kSeqSize < tableCap ? this->constInfo.kSeqSize : tableCap;
        // Gate 8-row K-reuse on actual KV > 8192 so KV=8K stays on exp3b's fast 4-row direct-prefix path.
        return this->constInfo.s1BaseSize == 4 && this->constInfo.s2BaseSize == 2048 && this->constInfo.gSize == 32 &&
               this->constInfo.kCacheBlockSize == 128 && this->constInfo.headDim == 128 && q >= 512 &&
               n > 8192 && n >= q && static_cast<uint64_t>(n) <= maxK;
    }

    __aicore__ inline bool CanPairNextGroup(bool batchEligible, uint32_t bN2LoopIdx, uint32_t gS1LoopIdx,
                                            uint32_t jump) const
    {
        if (!batchEligible || this->splitCoreInfo.s2Start != 0 || jump != 0 ||
            gS1LoopIdx + 1 > this->tempLoopInfo.gS1LoopEnd) {
            return false;
        }
        const uint32_t q = this->tempLoopInfo.actS1Size;
        const uint32_t n = Min(this->tempLoopInfo.actS2Size, static_cast<uint32_t>(this->constInfo.kSeqSize));
        if ((gS1LoopIdx + 2) * 4 > q) {
            return false;
        }
        const uint32_t s2BlockNum = this->tempLoopInfo.s2LoopEnd + 1;
        const uint32_t s2BlockNumNext =
            this->constInfo.attenMaskFlag ? this->GetS2BaseBlockNumOnMask(gS1LoopIdx + 1, q, n)
                                          : CeilDiv(n, this->constInfo.s2BaseSize);
        if (s2BlockNumNext != s2BlockNum) {
            return false;
        }
        if (bN2LoopIdx == this->splitCoreInfo.bN2End && gS1LoopIdx + 1 == this->splitCoreInfo.gS1End &&
            this->splitCoreInfo.s2End + 1 < s2BlockNumNext) {
            return false;
        }
        if (wholeGroups_ && CalcWholeGroupJump(bN2LoopIdx, gS1LoopIdx + 1, s2BlockNumNext) != 0U) {
            return false;
        }
        return true;
    }

    __aicore__ inline void ProcessMainPrefill()
    {
        if (this->aiCoreIdx >= this->usedCoreNum) {
            return;
        }
        if ASCEND_IS_AIV {
            for (uint32_t i = 0; i < PrefillCube<QLIT>::MM1_RING_DEPTH; ++i) {
                CrossCoreSetFlag<ConstInfo::FIA_SYNC_MODE2, PIPE_MTE2>(this->constInfo.syncV1C1);
            }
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
                        this->DrainBeforeEmpty(runInfo[1 - gloop % Base::TASK_CACHE_SIZE]);
                    }
                }
                continue;
            }
            const bool batchPairEligible =
                IsBatchPairEligible(this->tempLoopInfo.actS1Size, this->tempLoopInfo.actS2Size);
            const uint32_t gLoopStart = (bN2LoopIdx == this->splitCoreInfo.bN2Start)
                                            ? this->splitCoreInfo.gS1Start
                                            : (wholeGroups_ ? CeilDiv(batchDirectRows_[bN2LoopIdx], 4U) : 0U);
            for (uint32_t gS1LoopIdx = gLoopStart; gS1LoopIdx <= this->tempLoopInfo.gS1LoopEnd;
                 ++gS1LoopIdx) {
                this->CalcS2LoopParamsBase(bN2LoopIdx, gS1LoopIdx);
                const uint32_t jump = CalcWholeGroupJump(bN2LoopIdx, gS1LoopIdx, this->tempLoopInfo.s2LoopEnd + 1);
                const bool paired = CanPairNextGroup(batchPairEligible, bN2LoopIdx, gS1LoopIdx, jump);
                if (paired) {
                    this->tempLoopInfo.actMBaseSize = 2 * this->constInfo.mBaseSize;
                }
                const uint32_t lastG = paired ? (gS1LoopIdx + 1) : gS1LoopIdx;
                const bool isEnd =
                    (bN2LoopIdx == this->splitCoreInfo.bN2End) && (lastG == this->splitCoreInfo.gS1End);
                const uint32_t extraLoop = isEnd ? (Base::TASK_CACHE_SIZE - 1) : 0U;
                for (uint32_t s2LoopIdx = this->splitCoreInfo.s2Start;
                     s2LoopIdx <= this->tempLoopInfo.s2LoopEnd + extraLoop; ++s2LoopIdx) {
                    this->ProcessBaseBlockBase(gloop++, s2LoopIdx, runInfo, jump);
                }
                this->splitCoreInfo.s2Start = 0;
                if (paired) {
                    ++gS1LoopIdx;
                }
            }
            this->splitCoreInfo.gS1Start = 0;
        }

        if ASCEND_IS_AIV {
            CrossCoreWaitFlag(this->constInfo.syncC1V0);
            CrossCoreWaitFlag(this->constInfo.syncC1V0);
        } else {
            this->matmulService.FreeEventID();
            for (uint32_t i = 0; i < PrefillCube<QLIT>::MM1_RING_DEPTH; ++i) {
                CrossCoreWaitFlag(this->constInfo.syncV1C1);
            }
        }
    }

    uint64_t nativeBase_ = 0;
    uint32_t nativeExtra_ = 0;
    bool wholeGroups_ = false;
    uint32_t directBatchCount_ = 0;
    uint32_t batchDirectRows_[MAX_DIRECT_BATCH] = {};
    uint32_t batchPrefix_[MAX_DIRECT_BATCH] = {};
    uint64_t batchTileBase_[MAX_DIRECT_BATCH] = {};
};

} // namespace QLIKernel

#endif // QUANT_LIGHTNING_INDEXER_PREFILL_H
