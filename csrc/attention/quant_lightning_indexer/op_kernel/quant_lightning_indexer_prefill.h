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
    return r.actS1Size >= 608 && (r.actS1Size >= 1024 || r.actS2Size > 8192) && r.actS2Size >= r.actS1Size &&
           r.actS2Size <= c.kSeqSize && r.actMBaseSize == 128 && (r.actS2Size % 2048) == 0 && c.s1BaseSize == 4 &&
           c.s2BaseSize == 2048;
}

namespace PrefillAdvance {
constexpr uint32_t PAIR_WORDS = BASE_TOPK * 2;

// Advance rolling Top-2048 using 3-bank B8Rotate, SeedCached on first full
// window, and exact rolling[4094] GE threshold pruning on subsequent full windows.
template <typename = void>
__aicore__ __attribute__((noinline)) bool Advance(
    LocalTensor<float> raw, LocalTensor<float> previous, LocalTensor<float> next,
    LocalTensor<int32_t> relative, int32_t origin, int32_t len, bool first, bool& finite)
{
    if (first && len == static_cast<int32_t>(BASE_TOPK)) {
        finite = QLIVecOps::SeedCached(raw, next, previous, relative, origin);
        return true;
    }
    auto tmp = raw[4096];
    auto indices = raw[2048].ReinterpretCast<int32_t>();
    if (finite && !first && len == static_cast<int32_t>(BASE_TOPK)) {
        auto stats = next[4096];
        QLIVecOps::FiniteWord(stats, raw, next);
        QLIVecOps::SetWaitFlag<HardEvent::V_S>(HardEvent::V_S);
        const uint32_t bits = previous.ReinterpretCast<uint32_t>().GetValue(4094);
        const float cutoff = previous.GetValue(4094);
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
                    auto offsets = next[4096].ReinterpretCast<int32_t>();
                    ArithProgression<int32_t>(offsets, 0, 8, static_cast<int32_t>(bucket));
                    PipeBarrier<PIPE_V>();
                    if (!QLIVecOps::SurvivingTie(packed, next, offsets.ReinterpretCast<uint32_t>(),
                                                 static_cast<uint32_t>(count))) {
                        QLIVecOps::MergeToFree(previous, BASE_TOPK, packed, static_cast<int32_t>(bucket), next, false);
                        return true;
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
        QLIVecOps::InitSortOutBuf(previous, PAIR_WORDS);
    }
    QLIVecOps::MergeToFree(previous, BASE_TOPK, raw, BASE_TOPK, next, false);
    return true;
}
} // namespace PrefillAdvance

template <typename QLIT>
class PrefillCube : public QLICubeBase<QLIT> {
public:
    using Base = QLICubeBase<QLIT>;

    __aicore__ inline void InitParams(const ConstInfo& constInfo) { this->constInfo_ = constInfo; }
    __aicore__ inline void InitBuffers(TPipe* pipe) { this->InitBuffersBase(pipe); }

    __aicore__ inline void ComputeMm1(const RunInfo& runInfo)
    {
        if (UsePrefillFourRowN128(this->constInfo_, runInfo)) {
            this->template ComputeMm1N128FourRows<false, true, 608>(runInfo, !runInfo.isFirstS2InnerLoop, false);
            return;
        }
        const uint64_t end = (static_cast<uint64_t>(runInfo.s2Idx) + 1) * Base::LONGQ_PAIR_WINDOW;
        const uint64_t first = static_cast<uint64_t>(runInfo.gS1Idx) * 4 + 1;
        const bool pair = runInfo.actS1Size >= 608 && runInfo.actS2Size >= runInfo.actS1Size &&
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
        pipe->InitBuffer(this->sortOutBuf_, 3 * 32768);
        pipe->InitBuffer(this->paramBuf_, 128);

        this->globalTopkIndice_ = this->indexBuf_.template Get<int32_t>();
        this->globalTopkUb_ = this->sortOutBuf_.template Get<float>();
        ArithProgression<int32_t>(this->globalTopkIndice_, 0, 1, this->s2BaseSize_);
        this->InitLdParamsSentinel();
    }

    __aicore__ inline void Direct(uint32_t rows, uint32_t prefix)
    {
        for (uint32_t row = static_cast<uint32_t>(this->blockId_); row < rows; row += GetBlockNum() * 2) {
            auto dst = this->outQueue_.template AllocTensor<int32_t>();
            const uint32_t visible = prefix + row + 1;
            Duplicate(dst, QLIVecOps::INVALID_INDEX, BASE_TOPK);
            PipeBarrier<PIPE_V>();
            Adds(dst, this->globalTopkIndice_, static_cast<int32_t>(0), static_cast<int32_t>(visible));
            PipeBarrier<PIPE_V>();
            this->outQueue_.template EnQue<int32_t>(dst);
            dst = this->outQueue_.template DeQue<int32_t>();
            DataCopy(this->indiceOutGm[static_cast<uint64_t>(row) * BASE_TOPK], dst, BASE_TOPK);
            this->outQueue_.FreeTensor(dst);
        }
    }

    __aicore__ inline void ProcessVec0(const RunInfo& info)
    {
        this->template ProcessVec0Base<true>(info, UsePrefillFourRowN128(this->constInfo_, info));
    }

    __aicore__ inline void ProcessVec1(const RunInfo& info)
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
            owner_[0] = 0;
            owner_[1] = 1;
            free_ = 2;
            finite_[0] = finite_[1] = false;
            this->blockS2StartIdx_ = info.s2Idx;
        }
        int32_t cuRealAcSeq = static_cast<int32_t>(info.actS2Size);
        if (this->constInfo_.attenMaskFlag) {
            cuRealAcSeq = static_cast<int32_t>(info.actS2Size) - (static_cast<int32_t>(info.actS1Size) - cuS1BeginIdxPerAiv);
        }
        const uint32_t ldS1Offset =
            (this->blockId_ % 2 == 0) ? static_cast<uint32_t>(this->s1BaseSize_ / 2 - cuS1ProcNumPerAiv) : 0U;

        auto scale = fp32_.Get<float>();
        const int32_t visible = cuRealAcSeq + cuS1ProcNumPerAiv - cuBaseS2Idx;
        const int32_t scaleLen = visible < 2048 ? visible : 2048;
        if (cuS1ProcNumPerAiv > 0 && scaleLen > 0) {
            auto h = scales_.AllocTensor<half>();
            this->template GetKeyScale<false>(info, h, info.bIdx, cuBaseS2Idx, scaleLen);
            scales_.EnQue<half>(h);
            h = scales_.DeQue<half>();
            PipeBarrier<PIPE_V>();
            Cast(scale, h, RoundMode::CAST_NONE, scaleLen);
            PipeBarrier<PIPE_V>();
            scales_.FreeTensor(h);
        }

        #pragma clang loop unroll(disable)
        for (int32_t innerS1Idx = 0; innerS1Idx < cuS1ProcNumPerAiv; ++innerS1Idx) {
            if (this->constInfo_.attenMaskFlag) {
                cuRealAcSeq += 1;
            }
            const int32_t cuS2Len =
                cuBaseS2Idx + this->s2BaseSize_ >= cuRealAcSeq ? cuRealAcSeq - cuBaseS2Idx : this->s2BaseSize_;
            const int32_t cuS1Idx = cuS1BeginIdxPerAiv + innerS1Idx;
            if (cuRealAcSeq > 0 && cuS2Len > 0) {
                auto mm = this->inQueue_.template AllocTensor<float>();
                DataCopyPadExtParams<float> pad{false, 0, 0, 0};
                DataCopyExtParams cp{1, static_cast<uint32_t>(cuS2Len * sizeof(float)), 0, 0, 0};
                DataCopyPad(mm, this->mm1ResGm[mmGmOffset + innerS1Idx * this->s2BaseSize_], cp, pad);
                this->inQueue_.template EnQue<float>(mm);
                mm = this->inQueue_.template DeQue<float>();

                auto raw = this->tmpBuf_.template Get<float>();
                auto previous = this->globalTopkUb_[8192 * owner_[innerS1Idx]];
                auto next = this->globalTopkUb_[8192 * free_];
                PipeBarrier<PIPE_V>();
                if (cuS2Len < 2048) {
                    Duplicate(raw.template ReinterpretCast<int32_t>(), QLIVecOps::NEG_INF, 2048);
                    PipeBarrier<PIPE_V>();
                }
                Mul(raw, mm, scale, cuS2Len);
                PipeBarrier<PIPE_V>();
                this->inQueue_.FreeTensor(mm);

                if (PrefillAdvance::Advance(raw, previous, next, this->globalTopkIndice_, cuBaseS2Idx, cuS2Len,
                                            info.isFirstS2InnerLoop, finite_[innerS1Idx])) {
                    const uint32_t old = owner_[innerS1Idx];
                    owner_[innerS1Idx] = free_;
                    free_ = old;
                }
                auto result = this->globalTopkUb_[8192 * owner_[innerS1Idx]];
                const bool isS2End = cuBaseS2Idx + this->s2BaseSize_ >= cuRealAcSeq;
                const bool needCopyOutGm = wholeGroups ? info.isLastS2InnerLoop : (this->blockS2StartIdx_ == 0 && isS2End);
                const bool needCopyWsGm = !wholeGroups && (info.isAllLoopEnd || isS2End);
                const uint64_t outOffset =
                    info.indiceOutOffset + static_cast<uint64_t>(cuS1Idx) * this->constInfo_.sparseCount;
                if (needCopyOutGm) {
                    this->WriteRowIndices(result, outOffset);
                } else if (needCopyWsGm) {
                    LocalTensor<int64_t> paramUb = this->paramBuf_.template Get<int64_t>();
                    this->PublishLdRecord(result, paramUb, ldS1Offset, innerS1Idx, isS2End, outOffset);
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

    __aicore__ inline void ProcessLD() { this->ProcessLDBase(); }

private:
    TQue<QuePosition::VECIN, 1> scales_;
    TBuf<TPosition::VECCALC> fp32_;
    uint32_t owner_[2] = {0, 1};
    uint32_t free_ = 2;
    bool finite_[2] = {};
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
        this->InitWorkspaceBase(workspace, false, mm1ResGm, vec1ResGm, vec1ParamGm, weightWorkspaceGm);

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
            if (directRows_ != 0) {
                this->vectorService.Direct(directRows_, prefix_);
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
    __aicore__ inline uint64_t Cost(uint64_t g) const
    {
        const uint64_t t = g + (prefix_ + 3) / 4;
        const uint64_t d = t / 512;
        return g + 256 * d * (d + 1) + (d + 1) * (t % 512);
    }

    __aicore__ inline uint32_t Boundary(uint32_t id, uint32_t cores, uint32_t lo, uint32_t hi) const
    {
        if (id == 0) {
            return lo;
        }
        if (id == cores) {
            return hi;
        }
        const uint64_t goal = Cost(lo) + (Cost(hi) - Cost(lo)) * id / cores;
        while (lo < hi) {
            const uint32_t mid = (lo + hi) >> 1;
            if (Cost(mid) < goal) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        return lo;
    }

    __aicore__ inline void SplitCorePrefill()
    {
        if (this->constInfo.batchSize == 1 && this->constInfo.attenMaskFlag && this->usedCoreNum == 24) {
            uint32_t q = 0;
            uint32_t n = 0;
            this->GetS1S2ActualSeqLen(0, q, n);
            if (q >= 4096 && (q % 4) == 0 && (n % 4) == 0 && n >= q && n - q < 2048 && n <= this->constInfo.kSeqSize) {
                wholeGroups_ = true;
                prefix_ = n - q;
                directRows_ = (2048 - prefix_) / 4 * 4;
                const uint32_t total = static_cast<uint32_t>(Cost(q / 4) - Cost(0) - q / 4);
                nativeBase_ = total / this->usedCoreNum;
                nativeExtra_ = total % this->usedCoreNum;
                this->splitCoreInfo.bN2Start = 0;
                this->splitCoreInfo.bN2End = 0;
                this->splitCoreInfo.s2Start = 0;
                this->splitCoreInfo.gS1Start = Boundary(this->aiCoreIdx, this->usedCoreNum, directRows_ / 4, q / 4);
                this->splitCoreInfo.gS1End = Boundary(this->aiCoreIdx + 1, this->usedCoreNum, directRows_ / 4, q / 4) - 1;
                this->splitCoreInfo.s2End = this->GetS2BaseBlockNumOnMask(this->splitCoreInfo.gS1End, q, n) - 1;
                this->splitCoreInfo.isLD = false;
                return;
            }
        }
        this->SplitCoreBase(this->aiCoreIdx, this->usedCoreNum, this->splitCoreInfo);
    }

    __aicore__ inline void ProcessMainPrefill()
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
                uint32_t jump = 0;
                if (wholeGroups_) {
                    const uint32_t s2BlockNum = this->tempLoopInfo.s2LoopEnd + 1;
                    const uint32_t offset = static_cast<uint32_t>(Cost(gS1LoopIdx) - Cost(0) - gS1LoopIdx);
                    const uint32_t limit = nativeExtra_ * (nativeBase_ + 1);
                    const uint32_t span = offset < limit ? nativeBase_ + 1 : nativeBase_;
                    const uint32_t remain = span - (offset < limit ? offset : offset - limit) % span;
                    jump = remain < s2BlockNum ? remain : 0U;
                }
                const bool isEnd =
                    (bN2LoopIdx == this->splitCoreInfo.bN2End) && (gS1LoopIdx == this->splitCoreInfo.gS1End);
                const uint32_t extraLoop = isEnd ? (Base::TASK_CACHE_SIZE - 1) : 0U;
                for (uint32_t s2LoopIdx = this->splitCoreInfo.s2Start;
                     s2LoopIdx <= this->tempLoopInfo.s2LoopEnd + extraLoop; ++s2LoopIdx) {
                    this->ProcessBaseBlockBase(gloop++, s2LoopIdx, runInfo, jump);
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

    uint32_t nativeBase_ = 0;
    uint32_t nativeExtra_ = 0;
    bool wholeGroups_ = false;
    uint32_t directRows_ = 0;
    uint32_t prefix_ = 0;
};

} // namespace QLIKernel

#endif // QUANT_LIGHTNING_INDEXER_PREFILL_H
