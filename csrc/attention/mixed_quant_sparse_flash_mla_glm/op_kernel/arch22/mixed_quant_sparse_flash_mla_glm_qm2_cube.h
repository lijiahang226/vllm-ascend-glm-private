/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under
 * the terms of CANN Open Software License Agreement Version 2.0 (the "License").
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#ifndef MIXED_QUANT_SPARSE_FLASH_MLA_QM2_CUBE_H
#define MIXED_QUANT_SPARSE_FLASH_MLA_QM2_CUBE_H

#include "kernel_operator.h"

namespace MqsmlaQm2 {

// AIC math for the QM2 CSA kernel (V4 zero-bubble split-half + 2-slot l1Hold).
//
// Decoded KV ring layout (SPLIT-HALF PLANAR, identical 576 KiB/slot footprint):
//   kvNopeL: BF16 [kvTile, 256] (cols 0..255, contiguous stride = 256)
//   kvNopeR: BF16 [kvTile, 256] (cols 256..511, contiguous stride = 256)
//   kvRope:  BF16 [kvTile,  64] (cols 512..575, contiguous stride = 64)
// Every 128x256 V/hold CopyNdToNz runs with srcDValue == dValue == 256 (100%
// contiguous 64 KiB linear L2 burst, zero row-stride gaps).
//
//   L1 (488 KiB <= 512 KiB):
//     - l1Q_:    1 x (mTile x 320 x 2B) =  40 KiB  (Q[:, 0:256] pinned in L0A)
//     - l1P_:    1 x (mTile x 512 x 2B) =  64 KiB
//     - l1Kv_:   2 x (256 x 128 x 2B)   = 128 KiB  (2-slot streaming ping-pong)
//     - l1Hold_: 2 x (128 x 512 x 2B)   = 256 KiB  (2-slot ping-pong hold!)
//
// In the zero-bubble V3 pipeline (Mm1(t) -> Mm2(t-1)), slot = (tile & 1):
//   - Mm1(t) keeps the last <=128-row panel of tile t in l1Hold_[slot] (100% of
//     every ORI tile, 25% of every 512-token CMP tile).
//   - Mm2(t-1) reads l1Hold_[slot ^ 1] with ZERO GM V reload and ZERO bubble.
class Cube {
public:
    static constexpr uint32_t KV_TILE = 512;
    static constexpr uint32_t ORI_TILE = 128;
    static constexpr uint32_t QK_DIM = 576;
    static constexpr uint32_t NOPE_DIM = 512;
    static constexpr uint32_t HALF_DIM = 256;
    static constexpr uint32_t ROPE_DIM = 64;
    static constexpr uint32_t V_DIM = 512;
    static constexpr uint32_t N_TILE = 256;
    static constexpr uint32_t K_L0 = 64;
    static constexpr uint32_t V_PANEL_ROWS = 128;
    static constexpr uint32_t KV_STREAM = 2;
    static constexpr uint32_t HOLD_SLOTS = 2;
    static constexpr uint32_t L1_KV_ELEMS = N_TILE * 128U; // 32768 elems (64 KiB)
    static constexpr uint32_t L1_HOLD_SLOT_ELEMS = 2U * L1_KV_ELEMS; // 128 x 512 (128 KiB)
    static constexpr uint32_t L0B_ELEMS = K_L0 * N_TILE;
    static constexpr uint32_t L1_Q_COLS = 320U;
    static constexpr uint32_t L0A_Q_PIN_SLICES = 4U;
    static constexpr uint32_t L0A_PING_OFF = L0A_Q_PIN_SLICES * K_L0;

    struct MmTask {
        __gm__ uint8_t *query;
        __gm__ uint8_t *kvTile; // split-half [kvTile,256] L ++ [kvTile,256] R ++ [kvTile,64] rope
        __gm__ uint8_t *score;
        uint32_t nActual;
        uint32_t nAlign;
        uint32_t kvSlot;
        uint32_t holdSlot; // pipeline slot (loop & 1): Mm1 writes slot, Mm2 reads slot^1
        uint32_t rowId;
        // Sliding ORI ring window start (rows). 0 for every non-ORI tile and
        // for a full 128-row ORI decode; >0 while the non-overwriting ring
        // chain advances one entering token per draft row.
        uint32_t kvRowOffset;
    };

    __aicore__ inline void Init(TPipe &pipe, uint32_t mTile, uint32_t kvTile = KV_TILE, uint32_t realHeads = 64U,
                                __gm__ bfloat16_t *zeroSentinel = nullptr, bool scoreFp16 = false)
    {
        mTile_ = mTile;
        qRows_ = realHeads > 0U && realHeads < mTile ? realHeads : mTile;
        zeroSentinel_ = zeroSentinel;
        kvTileRows_ = kvTile > 0U ? kvTile : KV_TILE;
        scoreFp16_ = scoreFp16;
        qRowValid_ = false;
        qPtr_ = nullptr;
        l0cIter_ = 0U;
        abIter_ = 0U;
        kvRing_ = 0U;

        // Total MTE2_MTE1 = 4 (<= 6), total MTE1_MTE2 = 6 (<= 6).
        for (uint32_t i = 0U; i < KV_STREAM; ++i) {
            kvMte2ToMte1Event_[i] = pipe.AllocEventID<HardEvent::MTE2_MTE1>();
            kvMte1ToMte2Event_[i] = pipe.AllocEventID<HardEvent::MTE1_MTE2>();
            holdMte2ToMte1Event_[i] = pipe.AllocEventID<HardEvent::MTE2_MTE1>();
            holdMte1ToMte2Event_[i] = pipe.AllocEventID<HardEvent::MTE1_MTE2>();
        }
        qMte1ToMte2Event_ = pipe.AllocEventID<HardEvent::MTE1_MTE2>();
        pMte1ToMte2Event_ = pipe.AllocEventID<HardEvent::MTE1_MTE2>();
        // LoadQuery and Mm2(l1P) are synchronous and disjoint from l1Hold_ fills.
        qMte2ToMte1Event_ = holdMte2ToMte1Event_[0];
        pMte2ToMte1Event_ = holdMte2ToMte1Event_[0];

        for (uint32_t i = 0U; i < 2U; ++i) {
            l0Mte1ToMEvent_[i] = pipe.AllocEventID<HardEvent::MTE1_M>();
            l0MToMte1Event_[i] = pipe.AllocEventID<HardEvent::M_MTE1>();
            l0FixToMEvent_[i] = pipe.AllocEventID<HardEvent::FIX_M>();
        }
        qPinMte1ToMEvent_ = pipe.AllocEventID<HardEvent::MTE1_M>();
        qPinMToMte1Event_ = pipe.AllocEventID<HardEvent::M_MTE1>();

        pipe.InitBuffer(l1Q_, mTile_ * L1_Q_COLS * sizeof(bfloat16_t));
        pipe.InitBuffer(l1P_, mTile_ * V_DIM * sizeof(bfloat16_t));
        pipe.InitBuffer(l1Kv_, KV_STREAM * L1_KV_ELEMS * sizeof(bfloat16_t));
        pipe.InitBuffer(l1Hold_, HOLD_SLOTS * L1_HOLD_SLOT_ELEMS * sizeof(bfloat16_t));
        pipe.InitBuffer(l0A_, (L0A_Q_PIN_SLICES + 2U) * mTile_ * K_L0 * sizeof(bfloat16_t));
        pipe.InitBuffer(l0B_, 2U * L0B_ELEMS * sizeof(bfloat16_t));
        pipe.InitBuffer(l0C_, 2U * mTile_ * N_TILE * sizeof(float));

        l1QTensor_ = l1Q_.Get<bfloat16_t>();
        l1PTensor_ = l1P_.Get<bfloat16_t>();
        l1KvTensor_ = l1Kv_.Get<bfloat16_t>();
        l1HoldTensor_ = l1Hold_.Get<bfloat16_t>();
        l0ATensor_ = l0A_.Get<bfloat16_t>();
        l0BTensor_ = l0B_.Get<bfloat16_t>();
        l0CTensor_ = l0C_.Get<float>();

        for (uint32_t i = 0U; i < KV_STREAM; ++i) {
            SetFlag<HardEvent::MTE1_MTE2>(kvMte1ToMte2Event_[i]);
            SetFlag<HardEvent::MTE1_MTE2>(holdMte1ToMte2Event_[i]);
        }
        SetFlag<HardEvent::MTE1_MTE2>(qMte1ToMte2Event_);
        SetFlag<HardEvent::MTE1_MTE2>(pMte1ToMte2Event_);
        for (uint32_t i = 0U; i < 2U; ++i) {
            SetFlag<HardEvent::M_MTE1>(l0MToMte1Event_[i]);
            SetFlag<HardEvent::FIX_M>(l0FixToMEvent_[i]);
        }
    }

    __aicore__ inline void FreeEvents()
    {
        if (qRowValid_) {
            SetFlag<HardEvent::MTE1_MTE2>(qMte1ToMte2Event_);
            qRowValid_ = false;
        }
        for (uint32_t i = 0U; i < KV_STREAM; ++i) {
            WaitFlag<HardEvent::MTE1_MTE2>(kvMte1ToMte2Event_[i]);
            WaitFlag<HardEvent::MTE1_MTE2>(holdMte1ToMte2Event_[i]);
        }
        WaitFlag<HardEvent::MTE1_MTE2>(qMte1ToMte2Event_);
        WaitFlag<HardEvent::MTE1_MTE2>(pMte1ToMte2Event_);
        for (uint32_t i = 0U; i < 2U; ++i) {
            WaitFlag<HardEvent::M_MTE1>(l0MToMte1Event_[i]);
            WaitFlag<HardEvent::FIX_M>(l0FixToMEvent_[i]);
        }
    }

    // Q[mTile,576] @ K[nActual,576]^T -> FP32 score [mTile, nAlign].
    // Keeps the final panel [holdStart .. nActual) (<= 128 rows) resident in
    // l1Hold_[task.holdSlot] for zero-GM-reload reuse in paired Mm2.
    template <typename ElementType = bfloat16_t>
    __aicore__ inline void Mm1(const MmTask &task)
    {
        EnsureQueryLoaded<ElementType>(reinterpret_cast<__gm__ ElementType *>(task.query));
        __gm__ ElementType *kvBase = reinterpret_cast<__gm__ ElementType *>(task.kvTile);
        const uint64_t rowOff = task.kvRowOffset;
        __gm__ ElementType *kvNopeL = kvBase + rowOff * HALF_DIM;
        __gm__ ElementType *kvNopeR = kvBase + static_cast<uint64_t>(kvTileRows_) * HALF_DIM + rowOff * HALF_DIM;
        __gm__ ElementType *kvRope = kvBase + static_cast<uint64_t>(kvTileRows_) * NOPE_DIM + rowOff * ROPE_DIM;

        const uint32_t kPanels = (task.nActual + V_PANEL_ROWS - 1U) / V_PANEL_ROWS;
        const uint32_t holdStart = (kPanels - 1U) * V_PANEL_ROWS;
        const uint32_t holdRows = task.nActual - holdStart;
        const uint32_t holdAlign = AlignUp16(holdRows);
        const uint32_t hs = task.holdSlot & 1U;

        uint32_t rowCur = 0U;
        if (holdStart >= N_TILE) {
            // Stream first 256 tokens [0..255] via 2-slot l1Kv_ ping-pong (stride=256).
            const uint32_t l0cSlot = l0cIter_ & 1U;
            WaitFlag<HardEvent::FIX_M>(l0FixToMEvent_[l0cSlot]);
            IssueMm1Panel256<ElementType>(0U, kvNopeL, kvNopeR, kvRope, N_TILE, kvRing_ & 1U);
            for (uint32_t p = 0U; p < 5U; ++p) {
                const uint32_t curSlot = (kvRing_ + p) & 1U;
                if (p + 1U < 5U) {
                    IssueMm1Panel256<ElementType>(p + 1U, kvNopeL, kvNopeR, kvRope, N_TILE, (kvRing_ + p + 1U) & 1U);
                }
                const uint32_t qPanelOff = (p < 4U) ? (p * 128U) : NOPE_DIM;
                const uint32_t panelK = (p < 4U) ? 128U : ROPE_DIM;
                ConsumeMm1Panel<ElementType>(curSlot, qPanelOff, panelK, N_TILE, l0cSlot);
            }
            kvRing_ += 5U;

            EmitScore(task.score, 0U, N_TILE, task.nAlign, l0CTensor_[l0cSlot * mTile_ * N_TILE]);
            SetFlag<HardEvent::FIX_M>(l0FixToMEvent_[l0cSlot]);
            l0cIter_++;
            rowCur = N_TILE;
        }

        // Wait for l1Hold_[hs] before the pre-hold 128-row stream (if any) so we
        // can prefetch l1Hold_[hs] in parallel with the pre-hold 128-row Mmad!
        WaitFlag<HardEvent::MTE1_MTE2>(holdMte1ToMte2Event_[hs]);
        LocalTensor<ElementType> l1H0 = l1HoldTensor_.ReinterpretCast<ElementType>()[hs * L1_HOLD_SLOT_ELEMS];
        LocalTensor<ElementType> l1H1 = l1HoldTensor_.ReinterpretCast<ElementType>()[hs * L1_HOLD_SLOT_ELEMS + L1_KV_ELEMS];
        LocalTensor<ElementType> l1KvBase = l1KvTensor_.ReinterpretCast<ElementType>();
        LocalTensor<ElementType> l1Q = l1QTensor_.ReinterpretCast<ElementType>();
        LocalTensor<ElementType> l0A = l0ATensor_.ReinterpretCast<ElementType>();
        LocalTensor<ElementType> l0B = l0BTensor_.ReinterpretCast<ElementType>();

        __gm__ ElementType *hNopeL = kvNopeL + static_cast<uint64_t>(holdStart) * HALF_DIM;
        __gm__ ElementType *hNopeR = kvNopeR + static_cast<uint64_t>(holdStart) * HALF_DIM;
        __gm__ ElementType *hRope = kvRope + static_cast<uint64_t>(holdStart) * ROPE_DIM;

        if (rowCur < holdStart) {
            // One intermediate 128-row chunk ([0..128) when nActual in 129..256,
            // or [256..384) when nActual in 385..512) streamed as contiguous 64 KiB bursts.
            const uint32_t s0 = kvRing_ & 1U;
            const uint32_t s1 = (kvRing_ + 1U) & 1U;
            __gm__ ElementType *mNopeL = kvNopeL + static_cast<uint64_t>(rowCur) * HALF_DIM;
            __gm__ ElementType *mNopeR = kvNopeR + static_cast<uint64_t>(rowCur) * HALF_DIM;
            __gm__ ElementType *mRope = kvRope + static_cast<uint64_t>(rowCur) * ROPE_DIM;

            WaitFlag<HardEvent::MTE1_MTE2>(kvMte1ToMte2Event_[s0]);
            CopyNdToNz<ElementType>(l1KvBase[s0 * L1_KV_ELEMS], mNopeL, V_PANEL_ROWS, HALF_DIM, HALF_DIM, V_PANEL_ROWS);
            SetFlag<HardEvent::MTE2_MTE1>(kvMte2ToMte1Event_[s0]);
            WaitFlag<HardEvent::MTE1_MTE2>(kvMte1ToMte2Event_[s1]);
            CopyNdToNz<ElementType>(l1KvBase[s1 * L1_KV_ELEMS], mNopeR, V_PANEL_ROWS, HALF_DIM, HALF_DIM, V_PANEL_ROWS);
            SetFlag<HardEvent::MTE2_MTE1>(kvMte2ToMte1Event_[s1]);

            // Prefetch l1Hold_[hs] panels RIGHT NOW so they overlap the mid-chunk Mmad!
            CopyNdToNz<ElementType>(l1H0, hNopeL, holdAlign, HALF_DIM, HALF_DIM, holdAlign);
            SetFlag<HardEvent::MTE2_MTE1>(holdMte2ToMte1Event_[0]);
            CopyNdToNz<ElementType>(l1H1, hNopeR, holdAlign, HALF_DIM, HALF_DIM, holdAlign);
            SetFlag<HardEvent::MTE2_MTE1>(holdMte2ToMte1Event_[1]);

            const uint32_t l0cSlot = l0cIter_ & 1U;
            WaitFlag<HardEvent::FIX_M>(l0FixToMEvent_[l0cSlot]);
            WaitFlag<HardEvent::MTE2_MTE1>(kvMte2ToMte1Event_[s0]);
            ConsumeHoldPanel0<ElementType>(l1KvBase[s0 * L1_KV_ELEMS], l0A, l0B, V_PANEL_ROWS, l0cSlot);
            SetFlag<HardEvent::MTE1_MTE2>(kvMte1ToMte2Event_[s0]);

            // Reuse s0 immediately for mid-chunk RoPE.
            WaitFlag<HardEvent::MTE1_MTE2>(kvMte1ToMte2Event_[s0]);
            CopyNdToNz<ElementType>(l1KvBase[s0 * L1_KV_ELEMS], mRope, V_PANEL_ROWS, ROPE_DIM, ROPE_DIM, V_PANEL_ROWS);
            SetFlag<HardEvent::MTE2_MTE1>(kvMte2ToMte1Event_[s0]);

            WaitFlag<HardEvent::MTE2_MTE1>(kvMte2ToMte1Event_[s1]);
            ConsumeHoldPanel1<ElementType>(l1KvBase[s1 * L1_KV_ELEMS], l1Q, l0A, l0B, V_PANEL_ROWS, l0cSlot);
            SetFlag<HardEvent::MTE1_MTE2>(kvMte1ToMte2Event_[s1]);

            // Prefetch hold-chunk RoPE into s1 while consuming mid-chunk RoPE from s0.
            WaitFlag<HardEvent::MTE1_MTE2>(kvMte1ToMte2Event_[s1]);
            CopyNdToNz<ElementType>(l1KvBase[s1 * L1_KV_ELEMS], hRope, holdAlign, ROPE_DIM, ROPE_DIM, holdAlign);
            SetFlag<HardEvent::MTE2_MTE1>(kvMte2ToMte1Event_[s1]);

            WaitFlag<HardEvent::MTE2_MTE1>(kvMte2ToMte1Event_[s0]);
            ConsumeHoldRope<ElementType>(l1KvBase[s0 * L1_KV_ELEMS], l1Q, l0A, l0B, V_PANEL_ROWS, l0cSlot);
            SetFlag<HardEvent::MTE1_MTE2>(kvMte1ToMte2Event_[s0]);

            EmitScore(task.score, rowCur, V_PANEL_ROWS, task.nAlign, l0CTensor_[l0cSlot * mTile_ * N_TILE]);
            SetFlag<HardEvent::FIX_M>(l0FixToMEvent_[l0cSlot]);
            l0cIter_++;

            // Now compute the final hold-chunk (l1H0, l1H1, and s1 RoPE are already loaded!).
            const uint32_t l0cHold = l0cIter_ & 1U;
            WaitFlag<HardEvent::FIX_M>(l0FixToMEvent_[l0cHold]);
            WaitFlag<HardEvent::MTE2_MTE1>(holdMte2ToMte1Event_[0]);
            ConsumeHoldPanel0<ElementType>(l1H0, l0A, l0B, holdAlign, l0cHold);
            WaitFlag<HardEvent::MTE2_MTE1>(holdMte2ToMte1Event_[1]);
            ConsumeHoldPanel1<ElementType>(l1H1, l1Q, l0A, l0B, holdAlign, l0cHold);
            WaitFlag<HardEvent::MTE2_MTE1>(kvMte2ToMte1Event_[s1]);
            ConsumeHoldRope<ElementType>(l1KvBase[s1 * L1_KV_ELEMS], l1Q, l0A, l0B, holdAlign, l0cHold);
            SetFlag<HardEvent::MTE1_MTE2>(kvMte1ToMte2Event_[s1]);

            EmitScore(task.score, holdStart, holdAlign, task.nAlign, l0CTensor_[l0cHold * mTile_ * N_TILE]);
            SetFlag<HardEvent::FIX_M>(l0FixToMEvent_[l0cHold]);
            l0cIter_++;
            kvRing_ += 2U;
            return;
        }

        // Direct hold-chunk only (nActual <= 128 or 257..384).
        const uint32_t rSlot = kvRing_ & 1U;
        CopyNdToNz<ElementType>(l1H0, hNopeL, holdAlign, HALF_DIM, HALF_DIM, holdAlign);
        SetFlag<HardEvent::MTE2_MTE1>(holdMte2ToMte1Event_[0]);
        CopyNdToNz<ElementType>(l1H1, hNopeR, holdAlign, HALF_DIM, HALF_DIM, holdAlign);
        SetFlag<HardEvent::MTE2_MTE1>(holdMte2ToMte1Event_[1]);
        WaitFlag<HardEvent::MTE1_MTE2>(kvMte1ToMte2Event_[rSlot]);
        CopyNdToNz<ElementType>(l1KvBase[rSlot * L1_KV_ELEMS], hRope, holdAlign, ROPE_DIM, ROPE_DIM, holdAlign);
        SetFlag<HardEvent::MTE2_MTE1>(kvMte2ToMte1Event_[rSlot]);

        const uint32_t l0cSlot = l0cIter_ & 1U;
        WaitFlag<HardEvent::FIX_M>(l0FixToMEvent_[l0cSlot]);
        WaitFlag<HardEvent::MTE2_MTE1>(holdMte2ToMte1Event_[0]);
        ConsumeHoldPanel0<ElementType>(l1H0, l0A, l0B, holdAlign, l0cSlot);
        WaitFlag<HardEvent::MTE2_MTE1>(holdMte2ToMte1Event_[1]);
        ConsumeHoldPanel1<ElementType>(l1H1, l1Q, l0A, l0B, holdAlign, l0cSlot);
        WaitFlag<HardEvent::MTE2_MTE1>(kvMte2ToMte1Event_[rSlot]);
        ConsumeHoldRope<ElementType>(l1KvBase[rSlot * L1_KV_ELEMS], l1Q, l0A, l0B, holdAlign, l0cSlot);
        SetFlag<HardEvent::MTE1_MTE2>(kvMte1ToMte2Event_[rSlot]);
        kvRing_ += 1U;

        EmitScore(task.score, holdStart, holdAlign, task.nAlign, l0CTensor_[l0cSlot * mTile_ * N_TILE]);
        SetFlag<HardEvent::FIX_M>(l0FixToMEvent_[l0cSlot]);
        l0cIter_++;
    }

    // Direct-AIC ORI MM1: reads <= 128 tokens directly from Phase-1 interleaved
    // [P, 128, 576] workspace into l1Hold_[task.holdSlot] + l1Kv_[rSlot].
    // Works unconditionally (cmpTotal == 0 OR cmpTotal > 0) thanks to 2-slot l1Hold_.
    __aicore__ inline void Mm1OriDirectL1Kv(const MmTask &task, __gm__ bfloat16_t *preOri,
                                            __gm__ bfloat16_t *zeroSentinel, uint32_t p0, uint32_t off0, uint32_t len0,
                                            uint32_t p1, uint32_t len1)
    {
        EnsureQueryLoaded<bfloat16_t>(reinterpret_cast<__gm__ bfloat16_t *>(task.query));
        const uint32_t nSzAlign = task.nAlign;
        const uint32_t l0cSlot = l0cIter_ & 1U;
        const uint32_t hs = task.holdSlot & 1U;
        const uint32_t rSlot = kvRing_ & 1U;
        WaitFlag<HardEvent::FIX_M>(l0FixToMEvent_[l0cSlot]);
        WaitFlag<HardEvent::MTE1_MTE2>(holdMte1ToMte2Event_[hs]);

        LocalTensor<bfloat16_t> l1P0 = l1HoldTensor_[hs * L1_HOLD_SLOT_ELEMS];
        LocalTensor<bfloat16_t> l1P1 = l1HoldTensor_[hs * L1_HOLD_SLOT_ELEMS + L1_KV_ELEMS];
        LocalTensor<bfloat16_t> l1R = l1KvTensor_[rSlot * L1_KV_ELEMS];

        CopyOriSegsToL1(l1P0, preOri, zeroSentinel, p0, off0, len0, p1, len1, task.nActual, nSzAlign, 0U, HALF_DIM);
        SetFlag<HardEvent::MTE2_MTE1>(holdMte2ToMte1Event_[0]);
        CopyOriSegsToL1(l1P1, preOri, zeroSentinel, p0, off0, len0, p1, len1, task.nActual, nSzAlign, HALF_DIM,
                        HALF_DIM);
        SetFlag<HardEvent::MTE2_MTE1>(holdMte2ToMte1Event_[1]);
        WaitFlag<HardEvent::MTE1_MTE2>(kvMte1ToMte2Event_[rSlot]);
        CopyOriSegsToL1(l1R, preOri, zeroSentinel, p0, off0, len0, p1, len1, task.nActual, nSzAlign, NOPE_DIM,
                        ROPE_DIM);
        SetFlag<HardEvent::MTE2_MTE1>(kvMte2ToMte1Event_[rSlot]);

        WaitFlag<HardEvent::MTE2_MTE1>(holdMte2ToMte1Event_[0]);
        ConsumeHoldPanel0<bfloat16_t>(l1P0, l0ATensor_, l0BTensor_, nSzAlign, l0cSlot);
        WaitFlag<HardEvent::MTE2_MTE1>(holdMte2ToMte1Event_[1]);
        ConsumeHoldPanel1<bfloat16_t>(l1P1, l1QTensor_, l0ATensor_, l0BTensor_, nSzAlign, l0cSlot);
        WaitFlag<HardEvent::MTE2_MTE1>(kvMte2ToMte1Event_[rSlot]);
        ConsumeHoldRope<bfloat16_t>(l1R, l1QTensor_, l0ATensor_, l0BTensor_, nSzAlign, l0cSlot);
        SetFlag<HardEvent::MTE1_MTE2>(kvMte1ToMte2Event_[rSlot]);
        kvRing_ += 1U;

        EmitScore(task.score, 0U, nSzAlign, nSzAlign, l0CTensor_[l0cSlot * mTile_ * N_TILE]);
        SetFlag<HardEvent::FIX_M>(l0FixToMEvent_[l0cSlot]);
        l0cIter_++;
    }

    // Direct-AIC ORI MM2: consumes 100% of V directly from l1Hold_[task.holdSlot].
    __aicore__ inline void Mm2OriDirectL1Kv(const MmTask &task, __gm__ uint8_t *probGm, __gm__ uint8_t *partialGm)
    {
        const uint32_t pRows = task.nActual;
        const uint32_t pRowsAlign = task.nAlign;
        const uint32_t hs = task.holdSlot & 1U;
        WaitFlag<HardEvent::MTE1_MTE2>(pMte1ToMte2Event_);
        CopyNdToNz(l1PTensor_, reinterpret_cast<__gm__ bfloat16_t *>(probGm), mTile_, pRowsAlign, pRowsAlign, mTile_);
        SetFlag<HardEvent::MTE2_MTE1>(pMte2ToMte1Event_);
        WaitFlag<HardEvent::MTE2_MTE1>(pMte2ToMte1Event_);

        for (uint32_t vCol = 0U; vCol < 2U; ++vCol) {
            const uint32_t l0cSlot = l0cIter_ & 1U;
            WaitFlag<HardEvent::FIX_M>(l0FixToMEvent_[l0cSlot]);
            LocalTensor<bfloat16_t> l1V = l1HoldTensor_[hs * L1_HOLD_SLOT_ELEMS + vCol * L1_KV_ELEMS];
            ConsumeMm2Panel<bfloat16_t>(l1V, l1PTensor_, l0ATensor_, l0BTensor_, 0U, pRows, pRowsAlign, true, true,
                                        l0cSlot);
            EmitMm2Partial(partialGm, vCol, l0cSlot);
        }
        SetFlag<HardEvent::MTE1_MTE2>(holdMte1ToMte2Event_[hs]);
        SetFlag<HardEvent::MTE1_MTE2>(pMte1ToMte2Event_);
    }

    // P[mTile, nActual] @ V[nActual, 512] -> FP32 partial [2][mTile, 256].
    // Streams panels 0..kPanels-2 via contiguous 64 KiB linear bursts (stride=256)
    // and reads the final panel (kPanels-1) directly from l1Hold_[task.holdSlot]!
    template <typename ElementType = bfloat16_t>
    __aicore__ inline void Mm2(const MmTask &task, __gm__ uint8_t *probGm, __gm__ uint8_t *partialGm)
    {
        const uint32_t kPanels = (task.nActual + V_PANEL_ROWS - 1U) / V_PANEL_ROWS;
        const uint32_t streamPanels = kPanels - 1U;
        const uint32_t hs = task.holdSlot & 1U;
        __gm__ ElementType *kvBase = reinterpret_cast<__gm__ ElementType *>(task.kvTile);
        const uint64_t rowOff = task.kvRowOffset;
        __gm__ ElementType *kvNopeL = kvBase + rowOff * HALF_DIM;
        __gm__ ElementType *kvNopeR = kvBase + static_cast<uint64_t>(kvTileRows_) * HALF_DIM + rowOff * HALF_DIM;
        LocalTensor<ElementType> l1P = l1PTensor_.ReinterpretCast<ElementType>();
        LocalTensor<ElementType> l1KvBase = l1KvTensor_.ReinterpretCast<ElementType>();
        LocalTensor<ElementType> l1HoldBase = l1HoldTensor_.ReinterpretCast<ElementType>()[hs * L1_HOLD_SLOT_ELEMS];
        LocalTensor<ElementType> l0A = l0ATensor_.ReinterpretCast<ElementType>();
        LocalTensor<ElementType> l0B = l0BTensor_.ReinterpretCast<ElementType>();

        WaitFlag<HardEvent::MTE1_MTE2>(pMte1ToMte2Event_);
        CopyNdToNz<ElementType>(l1P, reinterpret_cast<__gm__ ElementType *>(probGm), mTile_, task.nAlign, task.nAlign, mTile_);
        SetFlag<HardEvent::MTE2_MTE1>(pMte2ToMte1Event_);
        WaitFlag<HardEvent::MTE2_MTE1>(pMte2ToMte1Event_);

        const uint32_t holdRows = task.nActual - streamPanels * V_PANEL_ROWS;
        const uint32_t holdAlign = AlignUp16(holdRows);

        if (streamPanels == 0U) {
            // 100% L1 hit (all <= 128-token tiles, including Decode ORI!).
            for (uint32_t vCol = 0U; vCol < 2U; ++vCol) {
                const uint32_t l0cSlot = l0cIter_ & 1U;
                WaitFlag<HardEvent::FIX_M>(l0FixToMEvent_[l0cSlot]);
                ConsumeMm2Panel<ElementType>(l1HoldBase[vCol * L1_KV_ELEMS], l1P, l0A, l0B, 0U, holdRows, holdAlign, true,
                                       true, l0cSlot);
                EmitMm2Partial(partialGm, vCol, l0cSlot);
            }
            SetFlag<HardEvent::MTE1_MTE2>(holdMte1ToMte2Event_[hs]);
            SetFlag<HardEvent::MTE1_MTE2>(pMte1ToMte2Event_);
            return;
        }

        // Prime first streamed panel of vCol=0.
        IssueMm2PanelHalf<ElementType>(0U, kvNopeL, kvRing_ & 1U);
        for (uint32_t vCol = 0U; vCol < 2U; ++vCol) {
            __gm__ ElementType *curHalf = (vCol == 0U) ? kvNopeL : kvNopeR;
            const uint32_t l0cSlot = l0cIter_ & 1U;
            WaitFlag<HardEvent::FIX_M>(l0FixToMEvent_[l0cSlot]);
            for (uint32_t kp = 0U; kp < streamPanels; ++kp) {
                const uint32_t curSlot = (kvRing_ + kp) & 1U;
                if (kp + 1U < streamPanels) {
                    IssueMm2PanelHalf<ElementType>(kp + 1U, curHalf, (kvRing_ + kp + 1U) & 1U);
                } else if (vCol == 0U) {
                    // Prefetch vCol=1's kp=0 into the other stream slot right before
                    // crunching vCol=0's last streamed panel + l1Hold_ panel!
                    IssueMm2PanelHalf<ElementType>(0U, kvNopeR, (kvRing_ + kp + 1U) & 1U);
                }
                WaitFlag<HardEvent::MTE2_MTE1>(kvMte2ToMte1Event_[curSlot]);
                ConsumeMm2Panel<ElementType>(l1KvBase[curSlot * L1_KV_ELEMS], l1P, l0A, l0B, kp * V_PANEL_ROWS, V_PANEL_ROWS,
                                       V_PANEL_ROWS, kp == 0U, false, l0cSlot);
                SetFlag<HardEvent::MTE1_MTE2>(kvMte1ToMte2Event_[curSlot]);
            }
            kvRing_ += streamPanels;

            // Final panel (kPanels - 1) hits directly in l1Hold_[hs] (ZERO MTE2!).
            ConsumeMm2Panel<ElementType>(l1HoldBase[vCol * L1_KV_ELEMS], l1P, l0A, l0B, streamPanels * V_PANEL_ROWS, holdRows,
                                   holdAlign, false, true, l0cSlot);
            EmitMm2Partial(partialGm, vCol, l0cSlot);
        }
        SetFlag<HardEvent::MTE1_MTE2>(holdMte1ToMte2Event_[hs]);
        SetFlag<HardEvent::MTE1_MTE2>(pMte1ToMte2Event_);
    }

private:
    static constexpr uint32_t AlignUp16(uint32_t v)
    {
        return (v + 15U) & ~15U;
    }

    // V6.2 Prefill: QK scores are consumed exactly once by Vec1. On 910B3 the
    // Fixpipe score store + Vec1 score load are a large fraction of the L2
    // traffic, so Prefill writes them as FP16 (Decode keeps FP32 bit-for-bit).
    __aicore__ inline void EmitScore(__gm__ uint8_t *scoreGm, uint32_t colOff, uint32_t nSize, uint32_t dstStride,
                                     LocalTensor<float> l0c)
    {
        FixpipeParamsV220 fix;
        fix.nSize = static_cast<uint16_t>(nSize);
        fix.mSize = mTile_;
        fix.srcStride = mTile_;
        fix.dstStride = dstStride;
        fix.unitFlag = 0b11;
        fix.ndNum = 1;
        if (scoreFp16_) {
            fix.quantPre = QuantMode_t::F322F16;
            GlobalTensor<half> scoreHalfGm;
            scoreHalfGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(scoreGm) + colOff);
            Fixpipe<half, float, CFG_ROW_MAJOR>(scoreHalfGm, l0c, fix);
        } else {
            GlobalTensor<float> scoreFp32Gm;
            scoreFp32Gm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(scoreGm) + colOff);
            Fixpipe(scoreFp32Gm, l0c, fix);
        }
    }

    template <typename ElementType = bfloat16_t>
    __aicore__ inline void EnsureQueryLoaded(__gm__ ElementType *query)
    {
        if (!qRowValid_ || reinterpret_cast<__gm__ uint8_t *>(query) != qPtr_) {
            if (qRowValid_) {
                SetFlag<HardEvent::MTE1_MTE2>(qMte1ToMte2Event_);
            }
            LoadQuery<ElementType>(query);
            qRowValid_ = true;
            qPtr_ = reinterpret_cast<__gm__ uint8_t *>(query);
        }
    }

    template <typename ElementType = bfloat16_t>
    __aicore__ inline void ConsumeHoldPanel0(LocalTensor<ElementType> l1P0, LocalTensor<ElementType> l0A, LocalTensor<ElementType> l0B,
                                             uint32_t nSzAlign, uint32_t l0cSlot)
    {
        for (uint32_t s = 0U; s < 4U; ++s) {
            const uint32_t ab = abIter_ & 1U;
            WaitFlag<HardEvent::M_MTE1>(l0MToMte1Event_[ab]);
            LoadB<ElementType>(l0B[ab * L0B_ELEMS], l1P0[s * K_L0 * nSzAlign], nSzAlign, K_L0);
            SetFlag<HardEvent::MTE1_M>(l0Mte1ToMEvent_[ab]);
            WaitFlag<HardEvent::MTE1_M>(l0Mte1ToMEvent_[ab]);

            MmadParams mm;
            mm.m = mTile_;
            mm.n = nSzAlign;
            mm.k = K_L0;
            mm.cmatrixInitVal = (s == 0U);
            mm.cmatrixSource = false;
            mm.unitFlag = 0b10;
            Mmad(l0CTensor_[l0cSlot * mTile_ * N_TILE], l0A[s * mTile_ * K_L0], l0B[ab * L0B_ELEMS], mm);
            MmadTailGuard(mm);
            SetFlag<HardEvent::M_MTE1>(l0MToMte1Event_[ab]);
            abIter_++;
        }
    }

    template <typename ElementType = bfloat16_t>
    __aicore__ inline void ConsumeHoldPanel1(LocalTensor<ElementType> l1P1, LocalTensor<ElementType> l1Q, LocalTensor<ElementType> l0A,
                                             LocalTensor<ElementType> l0B, uint32_t nSzAlign, uint32_t l0cSlot)
    {
        for (uint32_t s = 0U; s < 4U; ++s) {
            const uint32_t ab = abIter_ & 1U;
            WaitFlag<HardEvent::M_MTE1>(l0MToMte1Event_[ab]);
            LoadA<ElementType>(l0A[(L0A_PING_OFF + ab * K_L0) * mTile_], l1Q[(s * K_L0) * mTile_], mTile_, K_L0);
            LoadB<ElementType>(l0B[ab * L0B_ELEMS], l1P1[s * K_L0 * nSzAlign], nSzAlign, K_L0);
            SetFlag<HardEvent::MTE1_M>(l0Mte1ToMEvent_[ab]);
            WaitFlag<HardEvent::MTE1_M>(l0Mte1ToMEvent_[ab]);

            MmadParams mm;
            mm.m = mTile_;
            mm.n = nSzAlign;
            mm.k = K_L0;
            mm.cmatrixInitVal = false;
            mm.cmatrixSource = false;
            mm.unitFlag = 0b10;
            Mmad(l0CTensor_[l0cSlot * mTile_ * N_TILE], l0A[(L0A_PING_OFF + ab * K_L0) * mTile_],
                 l0B[ab * L0B_ELEMS], mm);
            MmadTailGuard(mm);
            SetFlag<HardEvent::M_MTE1>(l0MToMte1Event_[ab]);
            abIter_++;
        }
    }

    template <typename ElementType = bfloat16_t>
    __aicore__ inline void ConsumeHoldRope(LocalTensor<ElementType> l1R, LocalTensor<ElementType> l1Q, LocalTensor<ElementType> l0A,
                                           LocalTensor<ElementType> l0B, uint32_t nSzAlign, uint32_t l0cSlot)
    {
        const uint32_t ab = abIter_ & 1U;
        WaitFlag<HardEvent::M_MTE1>(l0MToMte1Event_[ab]);
        LoadA<ElementType>(l0A[(L0A_PING_OFF + ab * K_L0) * mTile_], l1Q[N_TILE * mTile_], mTile_, ROPE_DIM);
        LoadB<ElementType>(l0B[ab * L0B_ELEMS], l1R, nSzAlign, ROPE_DIM);
        SetFlag<HardEvent::MTE1_M>(l0Mte1ToMEvent_[ab]);
        WaitFlag<HardEvent::MTE1_M>(l0Mte1ToMEvent_[ab]);

        MmadParams mm;
        mm.m = mTile_;
        mm.n = nSzAlign;
        mm.k = ROPE_DIM;
        mm.cmatrixInitVal = false;
        mm.cmatrixSource = false;
        mm.unitFlag = 0b11;
        Mmad(l0CTensor_[l0cSlot * mTile_ * N_TILE], l0A[(L0A_PING_OFF + ab * K_L0) * mTile_],
             l0B[ab * L0B_ELEMS], mm);
        MmadTailGuard(mm);
        SetFlag<HardEvent::M_MTE1>(l0MToMte1Event_[ab]);
        abIter_++;
    }

    template <typename ElementType = bfloat16_t>
    __aicore__ inline void ConsumeMm2Panel(LocalTensor<ElementType> l1V, LocalTensor<ElementType> l1P, LocalTensor<ElementType> l0A,
                                           LocalTensor<ElementType> l0B, uint32_t panelGlobalK, uint32_t pRows,
                                           uint32_t pRowsAlign, bool isFirstPanel, bool isLastPanel, uint32_t l0cSlot)
    {
        for (uint32_t sub = 0U; sub < pRows; sub += K_L0) {
            const uint32_t kSz = (pRows - sub < K_L0) ? (pRows - sub) : K_L0;
            const uint32_t kSzAlign = AlignUp16(kSz);
            const uint32_t globalK = panelGlobalK + sub;
            const bool isFirst = (isFirstPanel && sub == 0U);
            const bool isLast = (isLastPanel && sub + K_L0 >= pRows);
            const uint32_t ab = abIter_ & 1U;
            WaitFlag<HardEvent::M_MTE1>(l0MToMte1Event_[ab]);
            LoadA<ElementType>(l0A[(L0A_PING_OFF + ab * K_L0) * mTile_], l1P[globalK * mTile_], mTile_, kSzAlign);
            LoadBTransposed<ElementType>(l0B[ab * L0B_ELEMS], l1V, kSzAlign, N_TILE, pRowsAlign, sub);
            SetFlag<HardEvent::MTE1_M>(l0Mte1ToMEvent_[ab]);
            WaitFlag<HardEvent::MTE1_M>(l0Mte1ToMEvent_[ab]);

            MmadParams mm;
            mm.m = mTile_;
            mm.n = N_TILE;
            mm.k = kSzAlign;
            mm.cmatrixInitVal = isFirst;
            mm.cmatrixSource = false;
            mm.unitFlag = isLast ? 0b11 : 0b10;
            Mmad(l0CTensor_[l0cSlot * mTile_ * N_TILE], l0A[(L0A_PING_OFF + ab * K_L0) * mTile_],
                 l0B[ab * L0B_ELEMS], mm);
            MmadTailGuard(mm);
            SetFlag<HardEvent::M_MTE1>(l0MToMte1Event_[ab]);
            abIter_++;
        }
    }

    __aicore__ inline void EmitMm2Partial(__gm__ uint8_t *partialGm, uint32_t vCol, uint32_t l0cSlot)
    {
        FixpipeParamsV220 fix;
        fix.nSize = N_TILE;
        fix.mSize = mTile_;
        fix.srcStride = mTile_;
        fix.dstStride = N_TILE;
        fix.unitFlag = 0b11;
        fix.ndNum = 1;
        GlobalTensor<float> outGm;
        outGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(partialGm) +
                              static_cast<uint64_t>(vCol) * mTile_ * N_TILE);
        Fixpipe(outGm, l0CTensor_[l0cSlot * mTile_ * N_TILE], fix);
        SetFlag<HardEvent::FIX_M>(l0FixToMEvent_[l0cSlot]);
        l0cIter_++;
    }

    __aicore__ inline void CopyOriSegsToL1(LocalTensor<bfloat16_t> l1Kv, __gm__ bfloat16_t *preOri,
                                           __gm__ bfloat16_t *zeroSentinel, uint32_t p0, uint32_t off0, uint32_t len0,
                                           uint32_t p1, uint32_t len1, uint32_t nActual, uint32_t nSzAlign,
                                           uint32_t colOff, uint32_t panelCols)
    {
        if (len0 > 0U) {
            if (p0 != 0xffffffffU) {
                __gm__ bfloat16_t *s0 = preOri + (static_cast<uint64_t>(p0) * 128U + off0) * QK_DIM + colOff;
                CopyNdToNz(l1Kv, s0, len0, panelCols, QK_DIM, nSzAlign);
            } else {
                for (uint32_t r = 0U; r < len0; r += 16U) {
                    const uint32_t chunk = (len0 - r < 16U) ? (len0 - r) : 16U;
                    CopyNdToNz(l1Kv[r * 16U], zeroSentinel, chunk, panelCols, QK_DIM, nSzAlign);
                }
            }
        }
        if (len1 > 0U) {
            if (p1 != 0xffffffffU) {
                __gm__ bfloat16_t *s1 = preOri + (static_cast<uint64_t>(p1) * 128U) * QK_DIM + colOff;
                CopyNdToNz(l1Kv[len0 * 16U], s1, len1, panelCols, QK_DIM, nSzAlign);
            } else {
                for (uint32_t r = 0U; r < len1; r += 16U) {
                    const uint32_t chunk = (len1 - r < 16U) ? (len1 - r) : 16U;
                    CopyNdToNz(l1Kv[(len0 + r) * 16U], zeroSentinel, chunk, panelCols, QK_DIM, nSzAlign);
                }
            }
        }
        if (nActual < nSzAlign) {
            CopyNdToNz(l1Kv[nActual * 16U], zeroSentinel, nSzAlign - nActual, panelCols, QK_DIM, nSzAlign);
        }
    }

    template <typename ElementType = bfloat16_t>
    __aicore__ inline void IssueMm1Panel256(uint32_t p, __gm__ ElementType *kvNopeL, __gm__ ElementType *kvNopeR,
                                            __gm__ ElementType *kvRope, uint32_t nSzAlign, uint32_t kvSlot)
    {
        __gm__ ElementType *src = (p < 2U)
                                 ? (kvNopeL + p * 128U)
                                 : ((p < 4U) ? (kvNopeR + (p - 2U) * 128U) : kvRope);
        const uint32_t srcStride = (p < 4U) ? HALF_DIM : ROPE_DIM;
        const uint32_t panelK = (p < 4U) ? 128U : ROPE_DIM;
        WaitFlag<HardEvent::MTE1_MTE2>(kvMte1ToMte2Event_[kvSlot]);
        CopyNdToNz<ElementType>(l1KvTensor_.ReinterpretCast<ElementType>()[kvSlot * L1_KV_ELEMS], src, nSzAlign, panelK, srcStride,
                          nSzAlign);
        SetFlag<HardEvent::MTE2_MTE1>(kvMte2ToMte1Event_[kvSlot]);
    }

    template <typename ElementType = bfloat16_t>
    __aicore__ inline void ConsumeMm1Panel(uint32_t kvSlot, uint32_t qPanelOff, uint32_t panelK, uint32_t nSzAlign,
                                           uint32_t l0cSlot)
    {
        LocalTensor<ElementType> l1Kv = l1KvTensor_.ReinterpretCast<ElementType>()[kvSlot * L1_KV_ELEMS];
        LocalTensor<ElementType> l1Q = l1QTensor_.ReinterpretCast<ElementType>();
        LocalTensor<ElementType> l0A = l0ATensor_.ReinterpretCast<ElementType>();
        LocalTensor<ElementType> l0B = l0BTensor_.ReinterpretCast<ElementType>();
        WaitFlag<HardEvent::MTE2_MTE1>(kvMte2ToMte1Event_[kvSlot]);
        for (uint32_t kOff = 0U; kOff < panelK; kOff += K_L0) {
            const uint32_t l0K = (panelK - kOff < K_L0) ? (panelK - kOff) : K_L0;
            const uint32_t ab = abIter_ & 1U;
            const uint32_t globalK = qPanelOff + kOff;
            const bool pinnedA = (globalK < 256U);
            WaitFlag<HardEvent::M_MTE1>(l0MToMte1Event_[ab]);
            if (!pinnedA) {
                LoadA<ElementType>(l0A[(L0A_PING_OFF + ab * K_L0) * mTile_], l1Q[(globalK - 256U) * mTile_], mTile_, l0K);
            }
            LoadB<ElementType>(l0B[ab * L0B_ELEMS], l1Kv[kOff * nSzAlign], nSzAlign, l0K);
            SetFlag<HardEvent::MTE1_M>(l0Mte1ToMEvent_[ab]);
            WaitFlag<HardEvent::MTE1_M>(l0Mte1ToMEvent_[ab]);

            MmadParams mm;
            mm.m = mTile_;
            mm.n = nSzAlign;
            mm.k = l0K;
            mm.cmatrixInitVal = (qPanelOff == 0U && kOff == 0U);
            mm.cmatrixSource = false;
            mm.unitFlag = (qPanelOff == NOPE_DIM && kOff + l0K == panelK) ? 0b11 : 0b10;
            LocalTensor<ElementType> aTensor = pinnedA ? l0A[globalK * mTile_]
                                                 : l0A[(L0A_PING_OFF + ab * K_L0) * mTile_];
            Mmad(l0CTensor_[l0cSlot * mTile_ * N_TILE], aTensor, l0B[ab * L0B_ELEMS], mm);
            MmadTailGuard(mm);
            SetFlag<HardEvent::M_MTE1>(l0MToMte1Event_[ab]);
            abIter_++;
        }
        SetFlag<HardEvent::MTE1_MTE2>(kvMte1ToMte2Event_[kvSlot]);
    }

    template <typename ElementType = bfloat16_t>
    __aicore__ inline void IssueMm2PanelHalf(uint32_t kp, __gm__ ElementType *kvNopeHalf, uint32_t kvSlot)
    {
        WaitFlag<HardEvent::MTE1_MTE2>(kvMte1ToMte2Event_[kvSlot]);
        // 100% contiguous 64 KiB linear burst: srcDValue == dValue == 256!
        __gm__ ElementType *src = kvNopeHalf + static_cast<uint64_t>(kp * V_PANEL_ROWS) * HALF_DIM;
        CopyNdToNz<ElementType>(l1KvTensor_.ReinterpretCast<ElementType>()[kvSlot * L1_KV_ELEMS], src, V_PANEL_ROWS, HALF_DIM,
                          HALF_DIM, V_PANEL_ROWS);
        SetFlag<HardEvent::MTE2_MTE1>(kvMte2ToMte1Event_[kvSlot]);
    }

    template <typename ElementType = bfloat16_t>
    __aicore__ inline void LoadQuery(__gm__ ElementType *query)
    {
        if (qRowValid_) {
            SetFlag<HardEvent::M_MTE1>(qPinMToMte1Event_);
            WaitFlag<HardEvent::M_MTE1>(qPinMToMte1Event_);
        }
        WaitFlag<HardEvent::MTE1_MTE2>(qMte1ToMte2Event_);
        LocalTensor<ElementType> l1Q = l1QTensor_.ReinterpretCast<ElementType>();
        LocalTensor<ElementType> l0A = l0ATensor_.ReinterpretCast<ElementType>();
        CopyNdToNz<ElementType>(l1Q, query, qRows_, 256U, QK_DIM, mTile_);
        if (qRows_ < mTile_) {
            // Native small N1: never read past the TND q buffer, and keep the
            // Cube pad rows exactly zero so they can never leak NaN / denormal
            // patterns into the shared L0C / partial tiles.
            CopyNdToNz<ElementType>(l1Q[qRows_ * 16U], reinterpret_cast<__gm__ ElementType *>(zeroSentinel_), mTile_ - qRows_,
                          256U, QK_DIM, mTile_);
        }
        SetFlag<HardEvent::MTE2_MTE1>(qMte2ToMte1Event_);
        WaitFlag<HardEvent::MTE2_MTE1>(qMte2ToMte1Event_);
        for (uint32_t s = 0U; s < L0A_Q_PIN_SLICES; ++s) {
            LoadA<ElementType>(l0A[s * mTile_ * K_L0], l1Q[s * K_L0 * mTile_], mTile_, K_L0);
        }
        SetFlag<HardEvent::MTE1_M>(qPinMte1ToMEvent_);
        WaitFlag<HardEvent::MTE1_M>(qPinMte1ToMEvent_);
        SetFlag<HardEvent::MTE1_MTE2>(qMte1ToMte2Event_);
        WaitFlag<HardEvent::MTE1_MTE2>(qMte1ToMte2Event_);

        CopyNdToNz<ElementType>(l1Q, query + 256U, qRows_, 256U, QK_DIM, mTile_);
        if (qRows_ < mTile_) {
            CopyNdToNz<ElementType>(l1Q[qRows_ * 16U], reinterpret_cast<__gm__ ElementType *>(zeroSentinel_) + 256U,
                          mTile_ - qRows_, 256U, QK_DIM, mTile_);
        }
        CopyNdToNz<ElementType>(l1Q[256U * mTile_], query + NOPE_DIM, qRows_, ROPE_DIM, QK_DIM, mTile_);
        if (qRows_ < mTile_) {
            CopyNdToNz<ElementType>(l1Q[256U * mTile_ + qRows_ * 16U],
                          reinterpret_cast<__gm__ ElementType *>(zeroSentinel_) + NOPE_DIM, mTile_ - qRows_, ROPE_DIM,
                          QK_DIM, mTile_);
        }
        SetFlag<HardEvent::MTE2_MTE1>(qMte2ToMte1Event_);
        WaitFlag<HardEvent::MTE2_MTE1>(qMte2ToMte1Event_);
    }

    __aicore__ inline void MmadTailGuard(const MmadParams &mm)
    {
        if ((mm.m / 16U) * (mm.n / 16U) < 10U) {
            PipeBarrier<PIPE_M>();
        }
    }

    template <typename ElementType = bfloat16_t>
    __aicore__ inline static void CopyNdToNz(LocalTensor<ElementType> dst, __gm__ ElementType *src, uint32_t rows,
                                             uint32_t cols, uint32_t srcStride, uint32_t dstRows)
    {
        GlobalTensor<ElementType> srcGm;
        srcGm.SetGlobalBuffer(src);
        Nd2NzParams p;
        p.ndNum = 1;
        p.nValue = rows;
        p.dValue = cols;
        p.srcDValue = srcStride;
        p.dstNzC0Stride = dstRows;
        p.dstNzNStride = 1;
        p.srcNdMatrixStride = 0;
        p.dstNzMatrixStride = 0;
        DataCopy(dst, srcGm, p);
    }

    template <typename ElementType = bfloat16_t>
    __aicore__ inline void LoadA(LocalTensor<ElementType> dst, LocalTensor<ElementType> src, uint32_t m, uint32_t k)
    {
        LoadData3DParamsV2<ElementType> p;
        p.l1H = m / 16U;
        p.l1W = 16;
        p.padList[0] = 0;
        p.padList[1] = 0;
        p.padList[2] = 0;
        p.padList[3] = 255;
        p.mExtension = m;
        p.kExtension = k;
        p.mStartPt = 0;
        p.kStartPt = 0;
        p.strideW = 1;
        p.strideH = 1;
        p.filterW = 1;
        p.filterSizeW = 0;
        p.filterH = 1;
        p.filterSizeH = 0;
        p.dilationFilterW = 1;
        p.dilationFilterH = 1;
        p.enTranspose = 0;
        p.fMatrixCtrl = 0;
        p.channelSize = k;
        LoadData<ElementType, LOAD3DV2_CONFIG>(dst, src, p);
    }

    template <typename ElementType = bfloat16_t>
    __aicore__ inline void LoadB(LocalTensor<ElementType> dst, LocalTensor<ElementType> src, uint32_t n, uint32_t k)
    {
        LoadData2DParams p;
        p.startIndex = 0;
        p.repeatTimes = ((n + 15U) / 16U) * k / (32U / sizeof(ElementType));
        p.srcStride = 1;
        p.dstGap = 0;
        p.ifTranspose = false;
        LoadData(dst, src, p);
    }

    template <typename ElementType = bfloat16_t>
    __aicore__ inline void LoadBTransposed(LocalTensor<ElementType> dst, LocalTensor<ElementType> src,
                                           uint32_t kSzAlign, uint32_t nSz,
                                           uint32_t panelRowsAlign, uint32_t mStartPt)
    {
        LoadData3DParamsV2<ElementType> p;
        p.l1H = panelRowsAlign / 16U;
        p.l1W = 16;
        p.padList[0] = 0;
        p.padList[1] = 0;
        p.padList[2] = 0;
        p.padList[3] = 255;
        p.mExtension = kSzAlign;
        p.kExtension = nSz;
        p.mStartPt = mStartPt;
        p.kStartPt = 0;
        p.strideW = 1;
        p.strideH = 1;
        p.filterW = 1;
        p.filterSizeW = 0;
        p.filterH = 1;
        p.filterSizeH = 0;
        p.dilationFilterW = 1;
        p.dilationFilterH = 1;
        p.enTranspose = 1;
        p.fMatrixCtrl = 0;
        p.channelSize = nSz;
        LoadData<ElementType, LOAD3DV2_CONFIG>(dst, src, p);
    }

    static constexpr AscendC::IsResetLoad3dConfig LOAD3DV2_CONFIG = {true, true};

    uint32_t mTile_ = 64;
    uint32_t qRows_ = 64;
    __gm__ bfloat16_t *zeroSentinel_ = nullptr;
    uint32_t kvTileRows_ = KV_TILE;
    bool scoreFp16_ = false;
    uint32_t abIter_ = 0U;
    uint32_t kvRing_ = 0U;
    uint32_t l0cIter_ = 0U;
    __gm__ uint8_t *qPtr_ = nullptr;
    bool qRowValid_ = false;

    TEventID qMte2ToMte1Event_ = 0;
    TEventID qMte1ToMte2Event_ = 0;
    TEventID pMte2ToMte1Event_ = 0;
    TEventID pMte1ToMte2Event_ = 0;
    TEventID kvMte2ToMte1Event_[KV_STREAM] = {0, 0};
    TEventID kvMte1ToMte2Event_[KV_STREAM] = {0, 0};
    TEventID holdMte2ToMte1Event_[KV_STREAM] = {0, 0};
    TEventID holdMte1ToMte2Event_[HOLD_SLOTS] = {0, 0};
    TEventID l0Mte1ToMEvent_[2] = {0, 0};
    TEventID l0MToMte1Event_[2] = {0, 0};
    TEventID l0FixToMEvent_[2] = {0, 0};
    TEventID qPinMte1ToMEvent_ = 0;
    TEventID qPinMToMte1Event_ = 0;

    TBuf<TPosition::A1> l1Q_;
    TBuf<TPosition::A1> l1P_;
    TBuf<TPosition::B1> l1Kv_;
    TBuf<TPosition::B1> l1Hold_;
    TBuf<TPosition::A2> l0A_;
    TBuf<TPosition::B2> l0B_;
    TBuf<TPosition::CO1> l0C_;
    LocalTensor<bfloat16_t> l1QTensor_;
    LocalTensor<bfloat16_t> l1PTensor_;
    LocalTensor<bfloat16_t> l1KvTensor_;
    LocalTensor<bfloat16_t> l1HoldTensor_;
    LocalTensor<bfloat16_t> l0ATensor_;
    LocalTensor<bfloat16_t> l0BTensor_;
    LocalTensor<float> l0CTensor_;
};

} // namespace MqsmlaQm2

#endif // MIXED_QUANT_SPARSE_FLASH_MLA_QM2_CUBE_H
