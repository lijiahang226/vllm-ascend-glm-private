/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file mixed_quant_sparse_flash_mla_glm_qm2_softmax.h
 * \brief Vec1 (SoftmaxFlashV2) and Vec2 (online accumulator) for the QM2 CSA kernel.
 *
 * Both stages process 16 heads per call, so a 64-head block costs two
 * iterations per AIV lane and a full 512-token tile costs only two Vec2 passes.
 * The online state (running sum, running max, rescale factor) lives purely in
 * UB; the running output accumulator stays in the L2-resident vec2ResGm slot.
 * Arena regions alias across Vec0/Vec1/Vec2 because the three stages run
 * sequentially on the AIV; only the online softmax state is persistent.
 */

#ifndef MIXED_QUANT_SPARSE_FLASH_MLA_QM2_SOFTMAX_H
#define MIXED_QUANT_SPARSE_FLASH_MLA_QM2_SOFTMAX_H

#include "kernel_operator.h"
#include "adv_api/activation/softmaxflashv2.h"
#include "adv_api/math/log.h"
#include "lib/matrix/matmul/tiling.h"
#include "mixed_quant_sparse_flash_mla_glm_tiling_data_arch22.h"

namespace MqsmlaQm2 {
using namespace AscendC;

// Device-safe FP32 infinity built from its IEEE-754 bit pattern.
__aicore__ inline float Qm2Inf()
{
    union InfBits {
        uint32_t u;
        float f;
    } bits;
    bits.u = 0x7f800000U;
    return bits.f;
}

class Vector {
public:
    static constexpr uint32_t ROWS_PER_CALL = 32U;
    static constexpr uint32_t ROWS_PER_CALL_PRE = 32U;
    static constexpr uint32_t VALUE_DIM = 512U;
    static constexpr uint32_t HALF_DIM = 256U;
    static constexpr uint32_t MAX_SLOT_HEADS = 64U;
    static constexpr float SOFTMAX_MIN_NUM = -2e38f;
    static constexpr float DEFAULT_SUM = 1.0f;
    static constexpr uint32_t FP32_BLOCK = 8U;
    static constexpr uint32_t FP32_REPEAT = 64U;
    static constexpr uint32_t REPEATE_STRIDE_UP_BOUND = 256U;
    static constexpr SoftmaxConfig SOFTMAX_CFG = {false, 0, 0, SoftmaxMode::SOFTMAX_OUTPUT_WITHOUT_BRC};

    // Arena byte offsets shared with Vec0.
    // Decode Vec1: scoreA_ [0..64K), tmpUb_ [64K..136K) (72 KiB), probA_ [64K..96K).
    // Pre-dequant Vec1 (ROWS_PER_CALL_PRE=32): scoreA_ [0..64K), tmpUb_ [64K..76K) (12 KiB),
    // in-place probA_ [0..32K), keeping persistent accUb_ [76K..140K) untouched!
    static constexpr uint32_t OFF_SCORE_A = 0U;
    static constexpr uint32_t OFF_SCORE_B = 32768U;
    static constexpr uint32_t OFF_TMP = 65536U;
    static constexpr uint32_t OFF_PROB_A = 65536U;
    static constexpr uint32_t OFF_PROB_B = 98304U;
    static constexpr uint32_t OFF_TMP_PRE = 65536U;
    static constexpr uint32_t OFF_PROB_A_PRE = 0U;
    static constexpr uint32_t OFF_OUT_HALF_PRE = 32768U;
    static constexpr uint32_t OFF_ACC_UB_0 = 77824U;
    static constexpr uint32_t OFF_ACC_UB_1 = 110592U;
    static constexpr uint32_t OFF_STATE = 143360U;
    static constexpr uint32_t TMP_BYTES = 73728U;
    static constexpr uint32_t TMP_BYTES_PRE = 12288U;
    static constexpr uint32_t TILING_CACHE_SLOTS = 8U;

    // V5 TrackC C1 (Decode cross-stage MTE2 // Vec1+Vec2 overlap): the Decode
    // progression keeps the Vec0 PA_BSND record staging (bsndRaw_[0/1]) pinned
    // in [0 .. 43008). Everything ProcessVec1 / ProcessVec2 touch is relocated
    // to [45056 .. 143360), so an in-flight DecodeTile gather (writing
    // bsndRaw_) can stream concurrently with the ProcessVec1/ProcessVec2
    // PIPE_V work without aliasing. Layout (Vec1 and Vec2 are sequential, so
    // their extents may alias):
    //   Vec1: scoreA_ [45056,110592) 64 KiB, tmpUb_/probA_ [110592,143360) 32 KiB
    //   Vec2: acc/scoreA_ [45056,77824), prev/scoreB_ [77824,110592),
    //         probA_ [110592,126976)
    static constexpr uint32_t OFF_DEC_SCORE_A = 45056U;  // 64 KiB (Vec1) / 32 KiB (Vec2 acc)
    static constexpr uint32_t OFF_DEC_SCORE_B = 77824U;  // 32 KiB (Vec2 prev)
    static constexpr uint32_t OFF_DEC_TMP = 110592U;     // 32768 B softmax tmp (Vec1)
    static constexpr uint32_t OFF_DEC_PROB_A = 110592U;  // bf16 prob (aliases dead tmp / Vec2 prev+)
    static constexpr uint32_t TMP_BYTES_DEC = 32768U;
    static_assert(OFF_DEC_SCORE_A + 65536U == OFF_DEC_TMP, "Vec1 scoreA/tmp must be contiguous");
    static_assert(OFF_DEC_TMP + TMP_BYTES_DEC == OFF_STATE, "Vec1 tmp must end exactly at STATE");
    static_assert(OFF_DEC_SCORE_B + 32768U == OFF_DEC_TMP, "Vec2 prev must abut tmp");
    static_assert(OFF_DEC_SCORE_A >= 45056U, "Decode Vec scratch must not alias bsndRaw_");

    // Native small N1 (mTile == 16, 8 rows per lane). All of [43008, 120320) is
    // free of both the Vec0 PA_BSND staging (bsndRaw_ [0,43008), out_ [45568,
    // 78336), dequant scratch [82432, 120320)) and the in-flight
    // DecodeTilePrefetchNext MTE2 (bsndRaw_ only), so Vec1/Vec2 scratch lives
    // there. The two-slot running accumulator then fits the Vec0-free hole
    // [120320, 136704) just below STATE and never touches GM.
    //   Vec1: scoreA_ [43008,59392) 16 KiB, tmp [59392,71680) 12 KiB,
    //         probA_ [71680,79872) 8 KiB
    //   Vec2: acc/scoreA_ [43008,59392), prev/scoreB_ [79872,96256),
    //         persistent accUb_[0/1] [120320,128512) [128512,136704)
    static constexpr uint32_t OFF_SM_SCORE_A = 43008U;
    static constexpr uint32_t OFF_SM_TMP = 59392U;
    static constexpr uint32_t OFF_SM_PROB_A = 71680U;
    static constexpr uint32_t OFF_SM_SCORE_B = 79872U;
    static constexpr uint32_t OFF_SM_ACC_0 = 120320U;
    static constexpr uint32_t OFF_SM_ACC_1 = 128512U;
    static_assert(OFF_SM_ACC_1 + 8192U <= OFF_STATE, "small-N1 accumulator must end below STATE");
    static_assert(OFF_SM_SCORE_B + 16384U <= OFF_SM_ACC_0, "small-N1 Vec scratch must end below accUb_");

    // `realHeads` is the operator's N1 (4 / 8 / 16 / 64). The Cube tile keeps
    // running mTile rows (16 for the native small-N1 path, 64 otherwise), so a
    // lane still processes laneHeads_ = mTile / 2 rows, but only the rows that
    // fall inside the real N1 are ever written back to attn_out / softmax_lse.
    __aicore__ inline void Init(TPipe &pipe, LocalTensor<uint8_t> arena, uint32_t mTile, float softmaxScale,
                                uint32_t lane, bool useInUbAcc = false, uint32_t realHeads = 64U,
                                bool scoreFp16 = false, bool fp16Prob = false)
    {
        mTile_ = mTile;
        laneHeads_ = mTile / 2U;
        lane_ = lane & 1U;
        useInUbAcc_ = useInUbAcc;
        realHeads_ = realHeads > 0U ? realHeads : mTile;
        scoreFp16_ = scoreFp16;
        fp16Prob_ = fp16Prob;
        // Native small N1 (N1 <= 16, mTile == 16) online Decode: an 8-row lane
        // needs only 16 KiB of Vec1/Vec2 scratch, so the two-slot running
        // accumulator fits permanently in UB (2 x 8 KiB) and the GM vec2Res ring
        // disappears. N1 == 64 keeps every V6.1 offset.
        const bool smallN = (mTile_ == 16U) && (realHeads_ <= 16U) && !useInUbAcc_;
        if (smallN) {
            useInUbAcc_ = true;
        }
        // V6.2 score-FP16 (prefill only): FP16 score staging aliases
        // [32K,64K); keep the FP32 score block at 16 rows (32 KiB) so the cast
        // source and destination never overlap.
        rowsPerCall_ = useInUbAcc_ ? (scoreFp16_ ? 16U : ROWS_PER_CALL_PRE) : ROWS_PER_CALL;
        tmpBytes_ = useInUbAcc_ ? TMP_BYTES_PRE : TMP_BYTES_DEC;
        scale_ = softmaxScale;
        laneRow_ = lane_ * laneHeads_;
        writeRows_ = (realHeads_ > laneRow_)
                         ? ((realHeads_ - laneRow_ < laneHeads_) ? (realHeads_ - laneRow_) : laneHeads_)
                         : 0U;
        if (smallN) {
            // [43008, 120320) is untouched by Vec0 (PA_BSND staging, dequant
            // scratch) and by the in-flight DecodeTilePrefetchNext MTE2, so the
            // Vec1 scratch lives there while the persistent accumulator sits in
            // the Vec0-free hole just below STATE.
            scoreA_ = arena[OFF_SM_SCORE_A].ReinterpretCast<float>();
            scoreB_ = arena[OFF_SM_SCORE_B].ReinterpretCast<float>();
            tmpUb_ = arena[OFF_SM_TMP].ReinterpretCast<uint8_t>();
            probA_ = arena[OFF_SM_PROB_A].ReinterpretCast<bfloat16_t>();
            accUb_[0] = arena[OFF_SM_ACC_0].ReinterpretCast<float>();
            accUb_[1] = arena[OFF_SM_ACC_1].ReinterpretCast<float>();
        } else if (useInUbAcc_) {
            scoreA_ = arena[OFF_SCORE_A].ReinterpretCast<float>();
            scoreB_ = arena[OFF_SCORE_B].ReinterpretCast<float>();
            tmpUb_ = arena[OFF_TMP_PRE].ReinterpretCast<uint8_t>();
            probA_ = arena[OFF_PROB_A_PRE].ReinterpretCast<bfloat16_t>();
            accUb_[0] = arena[OFF_ACC_UB_0].ReinterpretCast<float>();
            accUb_[1] = arena[OFF_ACC_UB_1].ReinterpretCast<float>();
        } else {
            // Decode: relocate all Vec1/Vec2 scratch above the Vec0 record
            // staging so it is disjoint from bsndRaw_[0/1].
            scoreA_ = arena[OFF_DEC_SCORE_A].ReinterpretCast<float>();
            scoreB_ = arena[OFF_DEC_SCORE_B].ReinterpretCast<float>();
            tmpUb_ = arena[OFF_DEC_TMP].ReinterpretCast<uint8_t>();
            probA_ = arena[OFF_DEC_PROB_A].ReinterpretCast<bfloat16_t>();
            accUb_[0] = arena[OFF_ACC_UB_0].ReinterpretCast<float>();
            accUb_[1] = arena[OFF_ACC_UB_1].ReinterpretCast<float>();
        }
        probB_ = probA_;
        probHalfA_ = probA_.ReinterpretCast<half>();
        outHalf_ = probA_;
        scoreHalf_ = arena[OFF_OUT_HALF_PRE].ReinterpretCast<half>();

        auto state = arena[OFF_STATE].ReinterpretCast<float>();
        sumUb_ = state;                                 // [2][64]
        maxUb_ = state[2U * MAX_SLOT_HEADS];            // [2][64]
        expUb_ = state[4U * MAX_SLOT_HEADS];            // [2][64]
        sumDefault_ = state[6U * MAX_SLOT_HEADS];       // [64]
        maxDefault_ = state[6U * MAX_SLOT_HEADS + 64U]; // [64]
        bcastUb_ = state[512U];                         // [64 * 8] broadcast scratch
        lseUb_ = state[1024U];                          // [64] after bcastUb_
        maxNoSinkDefault_ = state[1088U];               // [64] SOFTMAX_MIN_NUM for Split-KV Phase 1

        mte2ToV_ = pipe.AllocEventID<HardEvent::MTE2_V>();
        vToMte3_ = pipe.AllocEventID<HardEvent::V_MTE3>();
        mte3ToV_ = pipe.AllocEventID<HardEvent::MTE3_V>();
        sToV_ = pipe.AllocEventID<HardEvent::S_V>();
        sToMte3_ = pipe.AllocEventID<HardEvent::S_MTE3>();
        mte3ToS_ = pipe.AllocEventID<HardEvent::MTE3_S>();
        mte3ToMte2_ = pipe.AllocEventID<HardEvent::MTE3_MTE2>();
        vToMte2_ = pipe.AllocEventID<HardEvent::V_MTE2>();
        vToS_ = pipe.AllocEventID<HardEvent::V_S>();
        mte2ToS_ = pipe.AllocEventID<HardEvent::MTE2_S>();

        // Vec1 ping-pong events are allocated lazily by the ping-pong variant;
        // the serial path below only needs the scalar event ids.
        CacheSoftmaxTiling();
        InitStateDefaults();
    }

    __aicore__ inline void FreeEvents()
    {
    }

    // No sinks on the V6.0 model contract: the first-tile running max starts at
    // SOFTMAX_MIN_NUM and empty rows emit lse = -inf.
    __aicore__ inline void InitStateDefaults()
    {
        for (uint32_t i = 0U; i < MAX_SLOT_HEADS; ++i) {
            maxDefault_.SetValue(i, SOFTMAX_MIN_NUM);
            maxNoSinkDefault_.SetValue(i, SOFTMAX_MIN_NUM);
            sumDefault_.SetValue(i, DEFAULT_SUM);
            sinkVal_[i] = -Qm2Inf();
        }
        SetFlag<HardEvent::S_V>(sToV_);
        WaitFlag<HardEvent::S_V>(sToV_);
    }

    // ---- Vec1: score -> probability (BF16) ---------------------------------
    struct Vec1Task {
        __gm__ uint8_t *scoreGm; // FP32 [mTile, nAlign]
        __gm__ uint8_t *probGm;  // BF16 [mTile, nAlign]
        uint32_t nActual;
        uint32_t nAlign;
        uint32_t slot; // pipeline slot (loop % 2)
        uint32_t firstHead;
        bool isFirstTile;
    };

    __aicore__ inline void ProcessVec1(const Vec1Task &t)
    {
        for (uint32_t base = 0U; base < laneHeads_; base += rowsPerCall_) {
            const uint32_t n = (laneHeads_ - base < rowsPerCall_) ? (laneHeads_ - base) : rowsPerCall_;
            const uint32_t elem = n * t.nAlign;
            if (scoreFp16_) {
                GlobalTensor<half> scoreGm;
                scoreGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(t.scoreGm));
                DataCopy(scoreHalf_, scoreGm[static_cast<uint64_t>(laneRow_ + base) * t.nAlign], elem);
            } else {
                GlobalTensor<float> scoreGm;
                scoreGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(t.scoreGm));
                DataCopy(scoreA_, scoreGm[static_cast<uint64_t>(laneRow_ + base) * t.nAlign], elem);
            }
            SetFlag<HardEvent::MTE2_V>(mte2ToV_);
            WaitFlag<HardEvent::MTE2_V>(mte2ToV_);
            if (scoreFp16_) {
                Cast(scoreA_, scoreHalf_, RoundMode::CAST_NONE, elem);
                PipeBarrier<PIPE_V>();
            }
            Muls(scoreA_, scoreA_, scale_, elem);
            if (t.isFirstTile) {
                // SoftmaxFlashV2 basic-block mode mutates inExpSumTensor in place;
                // reset sumDefault_ before every first-tile call without an extra barrier.
                Duplicate(sumDefault_, DEFAULT_SUM, n);
            }
            PipeBarrier<PIPE_V>();
            if (t.nActual < t.nAlign) {
                SetInfInBlk(scoreA_, n, t.nAlign, static_cast<int64_t>(t.nActual), static_cast<int64_t>(t.nAlign) - 1);
                PipeBarrier<PIPE_V>();
            }

            const uint32_t stateBase = t.slot * MAX_SLOT_HEADS + base;
            LocalTensor<float> inSum;
            LocalTensor<float> inMax;
            if (t.isFirstTile) {
                inSum = sumDefault_;
                inMax = maxNoSinkDefault_;
            } else {
                const uint32_t prevBase = (t.slot ^ 1U) * MAX_SLOT_HEADS + base;
                inSum = sumUb_[prevBase];
                inMax = maxUb_[prevBase];
            }
            // The aligned tail holds SOFTMAX_MIN_NUM, so consuming the whole
            // nAlign makes SoftmaxFlashV2 emit exactly 0.0 for those columns.
            SoftMaxShapeInfo shape{n, t.nAlign, n, t.nAlign};
            if ((n & 7U) == 0U && (t.nAlign & 63U) == 0U) {
                const SoftMaxTiling tiling = GetSoftmaxTiling(n, t.nAlign, true);
                SoftmaxFlashV2<float, true, true, true, false, SOFTMAX_CFG>(
                    scoreA_, sumUb_[stateBase], maxUb_[stateBase], scoreA_, expUb_[stateBase], inSum, inMax, tmpUb_,
                    tiling, shape);
            } else {
                const SoftMaxTiling tiling = GetSoftmaxTiling(n, t.nAlign, false);
                SoftmaxFlashV2<float, true, true, false, false, SOFTMAX_CFG>(
                    scoreA_, sumUb_[stateBase], maxUb_[stateBase], scoreA_, expUb_[stateBase], inSum, inMax, tmpUb_,
                    tiling, shape);
            }
            PipeBarrier<PIPE_V>();

            EmitProbAndSyncStart(t, base, elem);
            EmitProbSyncFinish();
        }
    }

    // V5 TrackC C1: split Vec1 around the score MTE2 load so a DecodeTile
    // gather (2 x 32-token HBM batches into bsndRaw_) can be issued between
    // the load and the PIPE_V softmax, overlapping HBM MTE2 with Vec1 V work.
    // The Decode layout guarantees laneHeads_ <= rowsPerCall_ (single block).
    __aicore__ inline void ProcessVec1Load(const Vec1Task &t)
    {
        const uint32_t n = (laneHeads_ < rowsPerCall_) ? laneHeads_ : rowsPerCall_;
        const uint32_t elem = n * t.nAlign;
        if (scoreFp16_) {
            GlobalTensor<half> scoreGm;
            scoreGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(t.scoreGm));
            DataCopy(scoreHalf_, scoreGm[static_cast<uint64_t>(laneRow_) * t.nAlign], elem);
        } else {
            GlobalTensor<float> scoreGm;
            scoreGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(t.scoreGm));
            DataCopy(scoreA_, scoreGm[static_cast<uint64_t>(laneRow_) * t.nAlign], elem);
        }
        SetFlag<HardEvent::MTE2_V>(mte2ToV_);
        vec1F16_ = scoreFp16_;
        vec1N_ = n;
        vec1Elem_ = elem;
    }

    __aicore__ inline void ProcessVec1Compute(const Vec1Task &t)
    {
        const uint32_t n = vec1N_;
        const uint32_t elem = vec1Elem_;
        WaitFlag<HardEvent::MTE2_V>(mte2ToV_);
        if (vec1F16_) {
            Cast(scoreA_, scoreHalf_, RoundMode::CAST_NONE, elem);
            PipeBarrier<PIPE_V>();
        }

        Muls(scoreA_, scoreA_, scale_, elem);
        if (t.isFirstTile) {
            Duplicate(sumDefault_, DEFAULT_SUM, n);
        }
        PipeBarrier<PIPE_V>();
        if (t.nActual < t.nAlign) {
            SetInfInBlk(scoreA_, n, t.nAlign, static_cast<int64_t>(t.nActual), static_cast<int64_t>(t.nAlign) - 1);
            PipeBarrier<PIPE_V>();
        }

        const uint32_t stateBase = t.slot * MAX_SLOT_HEADS;
        LocalTensor<float> inSum;
        LocalTensor<float> inMax;
        if (t.isFirstTile) {
            inSum = sumDefault_;
            inMax = maxNoSinkDefault_;
        } else {
            const uint32_t prevBase = (t.slot ^ 1U) * MAX_SLOT_HEADS;
            inSum = sumUb_[prevBase];
            inMax = maxUb_[prevBase];
        }
        SoftMaxShapeInfo shape{n, t.nAlign, n, t.nAlign};
        if ((n & 7U) == 0U && (t.nAlign & 63U) == 0U) {
            const SoftMaxTiling tiling = GetSoftmaxTiling(n, t.nAlign, true);
            SoftmaxFlashV2<float, true, true, true, false, SOFTMAX_CFG>(
                scoreA_, sumUb_[stateBase], maxUb_[stateBase], scoreA_, expUb_[stateBase], inSum, inMax, tmpUb_,
                tiling, shape);
        } else {
            const SoftMaxTiling tiling = GetSoftmaxTiling(n, t.nAlign, false);
            SoftmaxFlashV2<float, true, true, false, false, SOFTMAX_CFG>(
                scoreA_, sumUb_[stateBase], maxUb_[stateBase], scoreA_, expUb_[stateBase], inSum, inMax, tmpUb_,
                tiling, shape);
        }
        PipeBarrier<PIPE_V>();

        EmitProbAndSyncStart(t, 0U, elem);
        EmitProbSyncFinish();
    }

    // ---- Vec2: partial -> running accumulator -> attention out -------------
    struct Vec2Task {
        __gm__ uint8_t *partialGm; // FP32 [mTile, 512]
        __gm__ uint8_t *accGm;     // FP32 [mTile, 512] running accumulator slot
        __gm__ uint8_t *prevAccGm; // FP32 [mTile, 512] previous slot (unused on first tile)
        __gm__ uint8_t *outGm;     // BF16 [mTile, 512] full-mTile row base
        __gm__ float *lseGm;       // optional [mTile] row base
        __gm__ float *splitSlotGm; // non-null in Split-KV Phase 1: [2][64][256] O + [64] max + [64] sum
        uint32_t slot;
        bool isFirstTile;
        bool isLastTile;
    };

    __aicore__ inline void ProcessVec2(const Vec2Task &t)
    {
        if (useInUbAcc_) {
            ProcessVec2InUb(t);
            return;
        }
        // MM2 writes partial/acc as [2][mTile][256]; each 256-wide half is
        // consumed in ONE shot for all of this lane's heads (<= 32 x 256 fp32
        // = 32 KiB), so there is no inner row-block loop at all.
        const uint32_t rows = laneHeads_;
        const uint32_t laneOff = static_cast<uint32_t>(laneRow_) * HALF_DIM;
        const uint8_t brcRep = static_cast<uint8_t>((rows + 7U) / 8U);
        const bool needDivBrc = t.isLastTile && (t.splitSlotGm == nullptr);
        if (!t.isFirstTile) {
            Brcb(bcastUb_, expUb_[t.slot * MAX_SLOT_HEADS], brcRep, {1, FP32_BLOCK});
        }
        if (needDivBrc) {
            Brcb(bcastUb_[256U], sumUb_[t.slot * MAX_SLOT_HEADS], brcRep, {1, FP32_BLOCK});
        }
        if (!t.isFirstTile || needDivBrc) {
            PipeBarrier<PIPE_V>();
        }
        for (uint32_t vHalf = 0U; vHalf < 2U; ++vHalf) {
            const uint64_t gmOff = static_cast<uint64_t>(vHalf) * mTile_ * HALF_DIM + laneOff;
            LocalTensor<float> acc = scoreA_;
            LocalTensor<float> prev = scoreB_;
            GlobalTensor<float> partialGm;
            partialGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(t.partialGm));
            DataCopy(acc, partialGm[gmOff], rows * HALF_DIM);
            if (!t.isFirstTile) {
                GlobalTensor<float> prevGm;
                prevGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(t.prevAccGm));
                DataCopy(prev, prevGm[gmOff], rows * HALF_DIM);
            }
            SetFlag<HardEvent::MTE2_V>(mte2ToV_);
            WaitFlag<HardEvent::MTE2_V>(mte2ToV_);

            if (!t.isFirstTile) {
                RowMuls(prev, prev, bcastUb_, rows, HALF_DIM, HALF_DIM);
                PipeBarrier<PIPE_V>();
                Add(acc, acc, prev, rows * HALF_DIM);
                PipeBarrier<PIPE_V>();
            }

            if (t.isLastTile) {
                if (t.splitSlotGm != nullptr) {
                    // Split-KV Phase 1: write unnormalized FP32 O_s plus max_s/sum_s.
                    SetFlag<HardEvent::V_MTE3>(vToMte3_);
                    WaitFlag<HardEvent::V_MTE3>(vToMte3_);
                    GlobalTensor<float> splitGm;
                    splitGm.SetGlobalBuffer(t.splitSlotGm);
                    DataCopy(splitGm[gmOff], acc, rows * HALF_DIM);
                    if (vHalf == 1U) {
                        const uint64_t metaOff = 2ULL * mTile_ * HALF_DIM;
                        DataCopy(splitGm[metaOff + laneRow_], maxUb_[t.slot * MAX_SLOT_HEADS], rows);
                        DataCopy(splitGm[metaOff + mTile_ + laneRow_], sumUb_[t.slot * MAX_SLOT_HEADS], rows);
                    }
                    SetFlag<HardEvent::MTE3_V>(mte3ToV_);
                    WaitFlag<HardEvent::MTE3_V>(mte3ToV_);
                } else {
                    RowDivs(acc, acc, bcastUb_[256U], rows, HALF_DIM, HALF_DIM);
                    PipeBarrier<PIPE_V>();
                    Cast(probA_, acc, RoundMode::CAST_RINT, rows * HALF_DIM);
                    SetFlag<HardEvent::V_MTE3>(vToMte3_);
                    WaitFlag<HardEvent::V_MTE3>(vToMte3_);
                    GlobalTensor<bfloat16_t> outGm;
                    outGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(t.outGm));
                    // Source rows are contiguous (256 BF16 = 16 blocks, gap 0);
                    // the destination skips the other 256 columns of each 512 row.
                    // Native small N1: only the rows inside the real N1 are written.
                    if (writeRows_ > 0U) {
                        DataCopyParams op{static_cast<uint16_t>(writeRows_), 16U, 0U, 16U};
                        DataCopy(outGm[static_cast<uint64_t>(laneRow_) * VALUE_DIM + vHalf * HALF_DIM], probA_, op);
                    }
                    SetFlag<HardEvent::MTE3_V>(mte3ToV_);
                    WaitFlag<HardEvent::MTE3_V>(mte3ToV_);
                    if (vHalf == 1U && t.lseGm != nullptr && writeRows_ > 0U) {
                        ProcessLse(t, t.slot * MAX_SLOT_HEADS, 0U, writeRows_);
                    }
                }
            } else {
                SetFlag<HardEvent::V_MTE3>(vToMte3_);
                WaitFlag<HardEvent::V_MTE3>(vToMte3_);
                GlobalTensor<float> accGm;
                accGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(t.accGm));
                DataCopy(accGm[gmOff], acc, rows * HALF_DIM);
                SetFlag<HardEvent::MTE3_V>(mte3ToV_);
                SetFlag<HardEvent::V_MTE2>(vToMte2_);
                SetFlag<HardEvent::MTE3_MTE2>(mte3ToMte2_);
                WaitFlag<HardEvent::MTE3_V>(mte3ToV_);
                WaitFlag<HardEvent::V_MTE2>(vToMte2_);
                WaitFlag<HardEvent::MTE3_MTE2>(mte3ToMte2_);
                continue;
            }
            SetFlag<HardEvent::V_MTE2>(vToMte2_);
            SetFlag<HardEvent::MTE3_MTE2>(mte3ToMte2_);
            WaitFlag<HardEvent::V_MTE2>(vToMte2_);
            WaitFlag<HardEvent::MTE3_MTE2>(mte3ToMte2_);
        }
    }

    // Batched 2-half persistent in-UB accumulator: loads both vHalf=0 (scoreA_)
    // and vHalf=1 (scoreB_) in ONE MTE2 burst, computes both halves together, and
    // on isLastTile casts into dead accUb_[0/1] for one combined MTE3 burst!
    __aicore__ inline void ProcessVec2InUb(const Vec2Task &t)
    {
        const uint32_t rows = laneHeads_;
        const uint32_t halfElems = rows * HALF_DIM;
        const uint32_t laneOff = static_cast<uint32_t>(laneRow_) * HALF_DIM;
        const uint64_t gmOff0 = laneOff;
        const uint64_t gmOff1 = static_cast<uint64_t>(mTile_) * HALF_DIM + laneOff;
        GlobalTensor<float> partialGm;
        partialGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(t.partialGm));

        if (t.isFirstTile && !t.isLastTile) {
            DataCopy(accUb_[0], partialGm[gmOff0], halfElems);
            DataCopy(accUb_[1], partialGm[gmOff1], halfElems);
            SetFlag<HardEvent::MTE2_V>(mte2ToV_);
            WaitFlag<HardEvent::MTE2_V>(mte2ToV_);
            return;
        }

        const uint8_t brcRep = static_cast<uint8_t>((rows + 7U) / 8U);
        DataCopy(scoreA_, partialGm[gmOff0], halfElems);
        DataCopy(scoreB_, partialGm[gmOff1], halfElems);
        SetFlag<HardEvent::MTE2_V>(mte2ToV_);
        if (!t.isFirstTile) {
            Brcb(bcastUb_, expUb_[t.slot * MAX_SLOT_HEADS], brcRep, {1, FP32_BLOCK});
        }
        if (t.isLastTile) {
            Brcb(bcastUb_[256U], sumUb_[t.slot * MAX_SLOT_HEADS], brcRep, {1, FP32_BLOCK});
        }
        if (!t.isFirstTile) {
            PipeBarrier<PIPE_V>();
            RowMuls(accUb_[0], accUb_[0], bcastUb_, rows, HALF_DIM, HALF_DIM);
            RowMuls(accUb_[1], accUb_[1], bcastUb_, rows, HALF_DIM, HALF_DIM);
        }
        WaitFlag<HardEvent::MTE2_V>(mte2ToV_);
        PipeBarrier<PIPE_V>();

        if (!t.isFirstTile) {
            if (t.isLastTile) {
                Add(scoreA_, accUb_[0], scoreA_, halfElems);
                Add(scoreB_, accUb_[1], scoreB_, halfElems);
            } else {
                Add(accUb_[0], accUb_[0], scoreA_, halfElems);
                Add(accUb_[1], accUb_[1], scoreB_, halfElems);
            }
            PipeBarrier<PIPE_V>();
        }

        if (t.isLastTile) {
            if (t.splitSlotGm != nullptr) {
                // Split-KV Phase 1 (native small N1): publish unnormalized O_s
                // plus max_s / sum_s exactly like ProcessVec2's GM path.
                SetFlag<HardEvent::V_MTE3>(vToMte3_);
                WaitFlag<HardEvent::V_MTE3>(vToMte3_);
                GlobalTensor<float> splitGm;
                splitGm.SetGlobalBuffer(t.splitSlotGm);
                DataCopy(splitGm[gmOff0], scoreA_, halfElems);
                DataCopy(splitGm[gmOff1], scoreB_, halfElems);
                const uint64_t metaOff = 2ULL * mTile_ * HALF_DIM;
                DataCopy(splitGm[metaOff + laneRow_], maxUb_[t.slot * MAX_SLOT_HEADS], rows);
                DataCopy(splitGm[metaOff + mTile_ + laneRow_], sumUb_[t.slot * MAX_SLOT_HEADS], rows);
                SetFlag<HardEvent::MTE3_V>(mte3ToV_);
                SetFlag<HardEvent::MTE3_MTE2>(mte3ToMte2_);
                WaitFlag<HardEvent::MTE3_V>(mte3ToV_);
                WaitFlag<HardEvent::MTE3_MTE2>(mte3ToMte2_);
                SetFlag<HardEvent::V_MTE2>(vToMte2_);
                WaitFlag<HardEvent::V_MTE2>(vToMte2_);
                return;
            }
            RowDivs(scoreA_, scoreA_, bcastUb_[256U], rows, HALF_DIM, HALF_DIM);
            RowDivs(scoreB_, scoreB_, bcastUb_[256U], rows, HALF_DIM, HALF_DIM);
            PipeBarrier<PIPE_V>();
            // accUb_[0/1] are dead on isLastTile, giving non-aliasing BF16 output slots!
            LocalTensor<bfloat16_t> out0 = accUb_[0].ReinterpretCast<bfloat16_t>();
            LocalTensor<bfloat16_t> out1 = accUb_[1].ReinterpretCast<bfloat16_t>();
            Cast(out0, scoreA_, RoundMode::CAST_RINT, halfElems);
            Cast(out1, scoreB_, RoundMode::CAST_RINT, halfElems);
            SetFlag<HardEvent::V_MTE3>(vToMte3_);
            WaitFlag<HardEvent::V_MTE3>(vToMte3_);
            GlobalTensor<bfloat16_t> outGm;
            outGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(t.outGm));
            if (writeRows_ > 0U) {
                DataCopyParams op{static_cast<uint16_t>(writeRows_), 16U, 0U, 16U};
                DataCopy(outGm[static_cast<uint64_t>(laneRow_) * VALUE_DIM], out0, op);
                DataCopy(outGm[static_cast<uint64_t>(laneRow_) * VALUE_DIM + HALF_DIM], out1, op);
            }
            SetFlag<HardEvent::MTE3_V>(mte3ToV_);
            SetFlag<HardEvent::MTE3_MTE2>(mte3ToMte2_);
            WaitFlag<HardEvent::MTE3_V>(mte3ToV_);
            WaitFlag<HardEvent::MTE3_MTE2>(mte3ToMte2_);
            if (t.lseGm != nullptr && writeRows_ > 0U) {
                ProcessLse(t, t.slot * MAX_SLOT_HEADS, 0U, writeRows_);
            }
        }
        SetFlag<HardEvent::V_MTE2>(vToMte2_);
        WaitFlag<HardEvent::V_MTE2>(vToMte2_);
    }

    // Empty / inactive row: exact zero output, lse = sink (or -inf).
    __aicore__ inline void ProcessEmptyRow(__gm__ uint8_t *outGm, __gm__ float *lseGm, uint32_t firstHead)
    {
        LocalTensor<bfloat16_t> zeroOut = scoreA_.ReinterpretCast<bfloat16_t>();
        Duplicate(zeroOut, static_cast<bfloat16_t>(0.0f), laneHeads_ * VALUE_DIM);
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE3>(vToMte3_);
        WaitFlag<HardEvent::V_MTE3>(vToMte3_);
        GlobalTensor<bfloat16_t> out;
        out.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(outGm));
        for (uint32_t base = 0U; base < writeRows_; base += ROWS_PER_CALL) {
            const uint32_t n = (writeRows_ - base < ROWS_PER_CALL) ? (writeRows_ - base) : ROWS_PER_CALL;
            DataCopy(out[static_cast<uint64_t>(laneRow_ + base) * VALUE_DIM], zeroOut, n * VALUE_DIM);
        }
        SetFlag<HardEvent::MTE3_V>(mte3ToV_);
        WaitFlag<HardEvent::MTE3_V>(mte3ToV_);
        if (lseGm != nullptr && writeRows_ > 0U) {
            for (uint32_t h = 0U; h < writeRows_; ++h) {
                lseUb_.SetValue(h, sinkVal_[firstHead + laneRow_ + h]);
            }
            SetFlag<HardEvent::S_MTE3>(sToMte3_);
            WaitFlag<HardEvent::S_MTE3>(sToMte3_);
            GlobalTensor<float> lse;
            lse.SetGlobalBuffer(lseGm);
            DataCopyExtParams lp{1U, writeRows_ * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U};
            DataCopyPad(lse[static_cast<uint64_t>(laneRow_)], lseUb_, lp);
            SetFlag<HardEvent::MTE3_S>(mte3ToS_);
            WaitFlag<HardEvent::MTE3_S>(mte3ToS_);
        }
        SetFlag<HardEvent::MTE3_MTE2>(mte3ToMte2_);
        WaitFlag<HardEvent::MTE3_MTE2>(mte3ToMte2_);
        SetFlag<HardEvent::V_S>(vToS_);
        WaitFlag<HardEvent::V_S>(vToS_);
        SetFlag<HardEvent::MTE2_S>(mte2ToS_);
        WaitFlag<HardEvent::MTE2_S>(mte2ToS_);
    }

    // Empty / inactive Split-KV slice: write O_s=0, max_s=SOFTMAX_MIN_NUM, sum_s=0.
    __aicore__ inline void EmitEmptySplit(__gm__ float *splitSlotGm)
    {
        const uint32_t rows = laneHeads_;
        const uint32_t laneOff = static_cast<uint32_t>(laneRow_) * HALF_DIM;
        Duplicate(scoreA_, 0.0f, rows * HALF_DIM);
        Duplicate(lseUb_, SOFTMAX_MIN_NUM, rows);
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE3>(vToMte3_);
        WaitFlag<HardEvent::V_MTE3>(vToMte3_);
        GlobalTensor<float> splitGm;
        splitGm.SetGlobalBuffer(splitSlotGm);
        DataCopy(splitGm[laneOff], scoreA_, rows * HALF_DIM);
        DataCopy(splitGm[static_cast<uint64_t>(mTile_) * HALF_DIM + laneOff], scoreA_, rows * HALF_DIM);
        const uint64_t metaOff = 2ULL * mTile_ * HALF_DIM;
        DataCopy(splitGm[metaOff + laneRow_], lseUb_, rows);
        DataCopy(splitGm[metaOff + mTile_ + laneRow_], scoreA_, rows);
        SetFlag<HardEvent::MTE3_V>(mte3ToV_);
        WaitFlag<HardEvent::MTE3_V>(mte3ToV_);
        SetFlag<HardEvent::MTE3_MTE2>(mte3ToMte2_);
        WaitFlag<HardEvent::MTE3_MTE2>(mte3ToMte2_);
        SetFlag<HardEvent::V_S>(vToS_);
        WaitFlag<HardEvent::V_S>(vToS_);
        SetFlag<HardEvent::MTE2_S>(mte2ToS_);
        WaitFlag<HardEvent::MTE2_S>(mte2ToS_);
    }

    // Split-KV Phase 2 (all 40 AIVs): merge splitK partial outputs for 8 heads
    // [headStart, headStart + 8) with exact online-LSE reduction and optional sinks.
    __aicore__ inline void MergeSplitHeads8(uint32_t splitK, uint32_t splitSlotFloats, __gm__ float *rowSplitsBase,
                                            __gm__ uint8_t *outGm, __gm__ float *lseGm, uint32_t headStart,
                                            uint32_t activeHeads = 64U)
    {
        constexpr uint32_t H = 8U;
        // Native small N1: headStart is always 8-aligned, so only the first
        // block can be short (4 or 8 real heads of a 16-row Cube tile).
        const uint32_t wrows = (activeHeads > headStart)
                                   ? ((activeHeads - headStart < H) ? (activeHeads - headStart) : H)
                                   : 0U;
        const uint64_t metaOff = 2ULL * mTile_ * HALF_DIM;
        GlobalTensor<float> baseGm;
        baseGm.SetGlobalBuffer(rowSplitsBase);

        LocalTensor<float> mGlob = scoreB_[192U];
        LocalTensor<float> gSum = scoreB_[200U];
        LocalTensor<float> invG = scoreB_[208U];
        LocalTensor<float> tmp8 = scoreB_[216U];
        LocalTensor<float> currentOutput = scoreB_[1024U];
        LocalTensor<float> oAcc = scoreA_;

        for (uint32_t s = 0U; s < splitK; ++s) {
            const uint64_t sBase = static_cast<uint64_t>(s) * splitSlotFloats;
            DataCopy(scoreB_[s * H], baseGm[sBase + metaOff + headStart], H);
            DataCopy(scoreB_[(8U + s) * H], baseGm[sBase + metaOff + mTile_ + headStart], H);
        }
        SetFlag<HardEvent::MTE2_V>(mte2ToV_);
        WaitFlag<HardEvent::MTE2_V>(mte2ToV_);

        Duplicate(mGlob, SOFTMAX_MIN_NUM, H);
        PipeBarrier<PIPE_V>();
        for (uint32_t s = 0U; s < splitK; ++s) {
            Max(mGlob, mGlob, scoreB_[s * H], H);
            PipeBarrier<PIPE_V>();
        }

        Duplicate(gSum, 0.0f, H);
        PipeBarrier<PIPE_V>();
        for (uint32_t s = 0U; s < splitK; ++s) {
            LocalTensor<float> alphaS = scoreB_[(16U + s) * H];
            Sub(alphaS, scoreB_[s * H], mGlob, H);
            PipeBarrier<PIPE_V>();
            Exp(alphaS, alphaS, H);
            PipeBarrier<PIPE_V>();
            Mul(tmp8, alphaS, scoreB_[(8U + s) * H], H);
            PipeBarrier<PIPE_V>();
            Add(gSum, gSum, tmp8, H);
            PipeBarrier<PIPE_V>();
        }

        SetFlag<HardEvent::V_S>(vToS_);
        WaitFlag<HardEvent::V_S>(vToS_);
        bool anyEmpty = false;
        for (uint32_t h = 0U; h < H; ++h) {
            const float g = gSum.GetValue(h);
            if (g > 0.0f) {
                invG.SetValue(h, 1.0f / g);
            } else {
                invG.SetValue(h, 0.0f);
                anyEmpty = true;
            }
        }
        SetFlag<HardEvent::S_V>(sToV_);
        WaitFlag<HardEvent::S_V>(sToV_);

        if (lseGm != nullptr) {
            Log(lseUb_, gSum, H);
            PipeBarrier<PIPE_V>();
            Add(lseUb_, lseUb_, mGlob, H);
            if (anyEmpty) {
                SetFlag<HardEvent::V_S>(vToS_);
                WaitFlag<HardEvent::V_S>(vToS_);
                for (uint32_t h = 0U; h < H; ++h) {
                    if (gSum.GetValue(h) <= 0.0f) {
                        lseUb_.SetValue(h, sinkVal_[headStart + h]);
                    }
                }
                SetFlag<HardEvent::S_MTE3>(sToMte3_);
                WaitFlag<HardEvent::S_MTE3>(sToMte3_);
            } else {
                SetFlag<HardEvent::V_MTE3>(vToMte3_);
                WaitFlag<HardEvent::V_MTE3>(vToMte3_);
            }
            GlobalTensor<float> lseOut;
            lseOut.SetGlobalBuffer(lseGm);
            if (wrows == H) {
                DataCopy(lseOut[headStart], lseUb_, H);
            } else if (wrows > 0U) {
                DataCopyExtParams lp{1U, wrows * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U};
                DataCopyPad(lseOut[headStart], lseUb_, lp);
            }
            SetFlag<HardEvent::MTE3_V>(mte3ToV_);
            WaitFlag<HardEvent::MTE3_V>(mte3ToV_);
            SetFlag<HardEvent::MTE3_S>(mte3ToS_);
            WaitFlag<HardEvent::MTE3_S>(mte3ToS_);
        }

        for (uint32_t vHalf = 0U; vHalf < 2U; ++vHalf) {
            Duplicate(oAcc, 0.0f, H * HALF_DIM);
            PipeBarrier<PIPE_V>();
            const uint64_t halfOff =
                static_cast<uint64_t>(vHalf) * mTile_ * HALF_DIM + static_cast<uint64_t>(headStart) * HALF_DIM;
            for (uint32_t s = 0U; s < splitK; ++s) {
                DataCopy(currentOutput, baseGm[static_cast<uint64_t>(s) * splitSlotFloats + halfOff], H * HALF_DIM);
                SetFlag<HardEvent::MTE2_V>(mte2ToV_);
                WaitFlag<HardEvent::MTE2_V>(mte2ToV_);
                Brcb(bcastUb_, scoreB_[(16U + s) * H], 1U, {1, FP32_BLOCK});
                PipeBarrier<PIPE_V>();
                RowMuls(currentOutput, currentOutput, bcastUb_, H, HALF_DIM, HALF_DIM);
                PipeBarrier<PIPE_V>();
                Add(oAcc, oAcc, currentOutput, H * HALF_DIM);
                PipeBarrier<PIPE_V>();
                SetFlag<HardEvent::V_MTE2>(vToMte2_);
                WaitFlag<HardEvent::V_MTE2>(vToMte2_);
            }
            Brcb(bcastUb_, invG, 1U, {1, FP32_BLOCK});
            PipeBarrier<PIPE_V>();
            RowMuls(oAcc, oAcc, bcastUb_, H, HALF_DIM, HALF_DIM);
            PipeBarrier<PIPE_V>();
            Cast(probA_, oAcc, RoundMode::CAST_RINT, H * HALF_DIM);
            SetFlag<HardEvent::V_MTE3>(vToMte3_);
            WaitFlag<HardEvent::V_MTE3>(vToMte3_);
            GlobalTensor<bfloat16_t> out;
            out.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(outGm));
            if (wrows > 0U) {
                DataCopyParams op{static_cast<uint16_t>(wrows), 16U, 0U, 16U};
                DataCopy(out[static_cast<uint64_t>(headStart) * VALUE_DIM + vHalf * HALF_DIM], probA_, op);
            }
            SetFlag<HardEvent::MTE3_V>(mte3ToV_);
            WaitFlag<HardEvent::MTE3_V>(mte3ToV_);
            SetFlag<HardEvent::V_MTE2>(vToMte2_);
            WaitFlag<HardEvent::V_MTE2>(vToMte2_);
            SetFlag<HardEvent::MTE3_MTE2>(mte3ToMte2_);
            WaitFlag<HardEvent::MTE3_MTE2>(mte3ToMte2_);
        }
    }

private:
    struct SoftmaxTilingEntry {
        uint32_t n = 0U;
        uint32_t nAlign = 0U;
        bool basicBlock = false;
        SoftMaxTiling tiling{};
    };

    __aicore__ inline void CacheSoftmaxTiling()
    {
        tilingCount_ = 0U;
        const uint32_t n = laneHeads_ < rowsPerCall_ ? laneHeads_ : rowsPerCall_;
        const bool bb = ((n & 7U) == 0U);
        AddSoftmaxTiling(n, VALUE_DIM, bb);
        AddSoftmaxTiling(n, 384U, bb);
        AddSoftmaxTiling(n, 256U, bb);
        AddSoftmaxTiling(n, 128U, bb);
    }

    __aicore__ inline uint32_t AddSoftmaxTiling(uint32_t n, uint32_t nAlign, bool basicBlock)
    {
        if (n == 0U) {
            return TILING_CACHE_SLOTS;
        }
        for (uint32_t i = 0U; i < tilingCount_; ++i) {
            if (tilingCache_[i].n == n && tilingCache_[i].nAlign == nAlign &&
                tilingCache_[i].basicBlock == basicBlock) {
                return i;
            }
        }
        if (tilingCount_ >= TILING_CACHE_SLOTS) {
            return TILING_CACHE_SLOTS;
        }
        SoftMaxShapeInfo shape{n, nAlign, n, nAlign};
        tilingCache_[tilingCount_].n = n;
        tilingCache_[tilingCount_].nAlign = nAlign;
        tilingCache_[tilingCount_].basicBlock = basicBlock;
        tilingCache_[tilingCount_].tiling =
            SoftMaxFlashV2TilingFunc(shape, sizeof(float), sizeof(float), tmpBytes_, true, basicBlock);
        return tilingCount_++;
    }

    __aicore__ inline SoftMaxTiling GetSoftmaxTiling(uint32_t n, uint32_t nAlign, bool basicBlock)
    {
        for (uint32_t i = 0U; i < tilingCount_; ++i) {
            if (tilingCache_[i].n == n && tilingCache_[i].nAlign == nAlign &&
                tilingCache_[i].basicBlock == basicBlock) {
                return tilingCache_[i].tiling;
            }
        }
        const uint32_t idx = AddSoftmaxTiling(n, nAlign, basicBlock);
        if (idx < TILING_CACHE_SLOTS) {
            return tilingCache_[idx].tiling;
        }
        SoftMaxShapeInfo shape{n, nAlign, n, nAlign};
        return SoftMaxFlashV2TilingFunc(shape, sizeof(float), sizeof(float), tmpBytes_, true, basicBlock);
    }

    __aicore__ inline void EmitProbAndSyncStart(const Vec1Task &t, uint32_t base, uint32_t elem)
    {
#if MQSMLA_FP16_DECODE
        if (fp16Prob_) {
            Cast(probHalfA_, scoreA_, RoundMode::CAST_RINT, elem);
            SetFlag<HardEvent::V_MTE3>(vToMte3_);
            WaitFlag<HardEvent::V_MTE3>(vToMte3_);
            GlobalTensor<half> probGm;
            probGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(t.probGm));
            DataCopy(probGm[static_cast<uint64_t>(laneRow_ + base) * t.nAlign], probHalfA_, elem);
            return;
        }
#endif
        Cast(probA_, scoreA_, RoundMode::CAST_RINT, elem);
        SetFlag<HardEvent::V_MTE3>(vToMte3_);
        WaitFlag<HardEvent::V_MTE3>(vToMte3_);
        GlobalTensor<bfloat16_t> probGm;
        probGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(t.probGm));
        DataCopy(probGm[static_cast<uint64_t>(laneRow_ + base) * t.nAlign], probA_, elem);
    }

    __aicore__ inline void EmitProbSyncFinish()
    {
        SetFlag<HardEvent::MTE3_V>(mte3ToV_);
        SetFlag<HardEvent::V_MTE2>(vToMte2_);
        SetFlag<HardEvent::MTE3_MTE2>(mte3ToMte2_);
        WaitFlag<HardEvent::MTE3_V>(mte3ToV_);
        WaitFlag<HardEvent::V_MTE2>(vToMte2_);
        WaitFlag<HardEvent::MTE3_MTE2>(mte3ToMte2_);
    }

    __aicore__ inline void SetInfInBlk(const LocalTensor<float> &ub, uint32_t rows, uint32_t cols, int64_t startId,
                                       int64_t endId)
    {
        if (startId > endId) {
            return;
        }
        const int64_t firstBlock = startId / FP32_BLOCK;
        const int64_t lastBlock = endId / FP32_BLOCK;
        for (int64_t block = firstBlock; block <= lastBlock; ++block) {
            const int64_t blockStart = block * FP32_BLOCK;
            const int64_t begin = startId > blockStart ? startId - blockStart : 0;
            const int64_t finish = endId < blockStart + FP32_BLOCK - 1 ? endId - blockStart : FP32_BLOCK - 1;
            uint64_t maskValue = 0ULL;
            for (int64_t bit = begin; bit <= finish; ++bit) {
                maskValue |= (1ULL << static_cast<uint64_t>(bit));
            }
            uint64_t mask[2] = {maskValue, 0ULL};
            Duplicate(ub[blockStart], SOFTMAX_MIN_NUM, mask, rows, 1, cols / FP32_BLOCK);
        }
    }

    __aicore__ inline void ProcessLse(const Vec2Task &t, uint32_t stateBase, uint32_t base, uint32_t n)
    {
        Log(lseUb_, sumUb_[stateBase], n);
        PipeBarrier<PIPE_V>();
        Add(lseUb_, lseUb_, maxUb_[stateBase], n);
        SetFlag<HardEvent::V_MTE3>(vToMte3_);
        WaitFlag<HardEvent::V_MTE3>(vToMte3_);
        GlobalTensor<float> lse;
        lse.SetGlobalBuffer(t.lseGm);
        DataCopyExtParams p;
        p.blockCount = 1U;
        p.blockLen = n * sizeof(float);
        p.srcStride = 0U;
        p.dstStride = 0U;
        DataCopyPad(lse[static_cast<uint64_t>(laneRow_ + base)], lseUb_, p);
        SetFlag<HardEvent::MTE3_V>(mte3ToV_);
        WaitFlag<HardEvent::MTE3_V>(mte3ToV_);
    }

    __aicore__ inline void RowMuls(LocalTensor<float> dstUb, LocalTensor<float> src0Ub, LocalTensor<float> src1Ub,
                                   uint32_t dealRows, uint32_t cols, uint32_t actualCols)
    {
        const uint32_t repeatElementNum = FP32_REPEAT;
        const uint32_t blockElementNum = FP32_BLOCK;
        const uint32_t dLoop = actualCols / repeatElementNum;
        const uint32_t dRemain = actualCols % repeatElementNum;
        if (cols < REPEATE_STRIDE_UP_BOUND * blockElementNum) {
            BinaryRepeatParams rp;
            rp.src0BlkStride = 1;
            rp.src1BlkStride = 0;
            rp.dstBlkStride = 1;
            rp.src0RepStride = cols / blockElementNum;
            rp.src1RepStride = 1;
            rp.dstRepStride = cols / blockElementNum;
            if (dLoop <= dealRows) {
                uint32_t offset = 0U;
                for (uint32_t i = 0U; i < dLoop; ++i) {
                    Mul(dstUb[offset], src0Ub[offset], src1Ub, repeatElementNum, dealRows, rp);
                    offset += repeatElementNum;
                }
            } else {
                BinaryRepeatParams cp;
                cp.src0BlkStride = 1;
                cp.src1BlkStride = 0;
                cp.dstBlkStride = 1;
                cp.src0RepStride = 8;
                cp.src1RepStride = 0;
                cp.dstRepStride = 8;
                for (uint32_t i = 0U; i < dealRows; ++i) {
                    Mul(dstUb[i * cols], src0Ub[i * cols], src1Ub[i * blockElementNum], repeatElementNum, dLoop, cp);
                }
            }
            if (dRemain > 0U) {
                Mul(dstUb[dLoop * repeatElementNum], src0Ub[dLoop * repeatElementNum], src1Ub, dRemain, dealRows, rp);
            }
        } else {
            BinaryRepeatParams rp;
            rp.src0RepStride = 8;
            rp.src0BlkStride = 1;
            rp.src1RepStride = 0;
            rp.src1BlkStride = 0;
            rp.dstRepStride = 8;
            rp.dstBlkStride = 1;
            for (uint32_t i = 0U; i < dealRows; ++i) {
                Mul(dstUb[i * cols], src0Ub[i * cols], src1Ub[i * blockElementNum], repeatElementNum, dLoop, rp);
                if (dRemain > 0U) {
                    Mul(dstUb[i * cols + dLoop * repeatElementNum], src0Ub[i * cols + dLoop * repeatElementNum],
                        src1Ub[i * blockElementNum], dRemain, 1, rp);
                }
            }
        }
    }

    __aicore__ inline void RowDivs(LocalTensor<float> dstUb, LocalTensor<float> src0Ub, LocalTensor<float> src1Ub,
                                   uint32_t dealRows, uint32_t cols, uint32_t actualCols)
    {
        const uint32_t dtypeMask = FP32_REPEAT;
        const uint32_t dLoop = actualCols / dtypeMask;
        const uint32_t dRemain = actualCols % dtypeMask;
        BinaryRepeatParams rp;
        rp.src0BlkStride = 1;
        rp.src1BlkStride = 0;
        rp.dstBlkStride = 1;
        rp.src0RepStride = cols / FP32_BLOCK;
        rp.src1RepStride = 1;
        rp.dstRepStride = cols / FP32_BLOCK;
        if (dLoop <= dealRows) {
            uint32_t offset = 0U;
            for (uint32_t i = 0U; i < dLoop; ++i) {
                Div(dstUb[offset], src0Ub[offset], src1Ub, dtypeMask, dealRows, rp);
                offset += dtypeMask;
            }
        } else {
            BinaryRepeatParams cp;
            cp.src0BlkStride = 1;
            cp.src1BlkStride = 0;
            cp.dstBlkStride = 1;
            cp.src0RepStride = 8;
            cp.src1RepStride = 0;
            cp.dstRepStride = 8;
            uint32_t offset = 0U;
            for (uint32_t i = 0U; i < dealRows; ++i) {
                Div(dstUb[offset], src0Ub[offset], src1Ub[i * FP32_BLOCK], dtypeMask, dLoop, cp);
                offset += cols;
            }
        }
        if (dRemain > 0U) {
            Div(dstUb[dLoop * dtypeMask], src0Ub[dLoop * dtypeMask], src1Ub, dRemain, dealRows, rp);
        }
    }

    uint32_t mTile_ = 64U;
    uint32_t laneHeads_ = 32U;
    uint32_t realHeads_ = 64U;
    uint32_t writeRows_ = 32U;
    uint32_t rowsPerCall_ = ROWS_PER_CALL;
    uint32_t laneRow_ = 0U;
    uint32_t lane_ = 0U;
    uint32_t tmpBytes_ = TMP_BYTES;
    uint32_t vec1N_ = 0U;
    uint32_t vec1Elem_ = 0U;
    bool useInUbAcc_ = false;
    float scale_ = 0.0f;

    TEventID mte2ToV_ = 0;
    TEventID vToMte3_ = 0;
    TEventID mte3ToV_ = 0;
    TEventID sToV_ = 0;
    TEventID sToMte3_ = 0;
    TEventID mte3ToS_ = 0;
    TEventID mte3ToMte2_ = 0;
    TEventID vToMte2_ = 0;
    TEventID vToS_ = 0;
    TEventID mte2ToS_ = 0;
    TEventID v1Mte2ToV_[2] = {0, 0};
    TEventID v1VToMte2_[2] = {0, 0};
    TEventID v1VToMte3_[2] = {0, 0};
    TEventID v1Mte3ToV_[2] = {0, 0};

    LocalTensor<float> scoreA_, scoreB_;
    LocalTensor<uint8_t> tmpUb_;
    LocalTensor<bfloat16_t> probA_, probB_, outHalf_;
    LocalTensor<half> scoreHalf_, probHalfA_;
    bool fp16Prob_ = false;
    bool scoreFp16_ = false;
    bool vec1F16_ = false;
    LocalTensor<float> accUb_[2];
    LocalTensor<float> sumUb_, maxUb_, expUb_, sumDefault_, maxDefault_, maxNoSinkDefault_, bcastUb_, lseUb_;
    SoftmaxTilingEntry tilingCache_[TILING_CACHE_SLOTS]{};
    uint32_t tilingCount_ = 0U;
    float sinkVal_[MAX_SLOT_HEADS] = {0.0f};
};

} // namespace MqsmlaQm2

#endif // MIXED_QUANT_SPARSE_FLASH_MLA_QM2_SOFTMAX_H
