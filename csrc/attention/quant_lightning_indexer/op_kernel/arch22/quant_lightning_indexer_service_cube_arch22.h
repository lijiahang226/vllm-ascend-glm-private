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
 * \file quant_lightning_indexer_service_cube_arch22.h
 * \brief use 5 buffer for matmul l1, better pipeline
 */
#ifndef quant_lightning_indexer_SERVICE_CUBE_H
#define quant_lightning_indexer_SERVICE_CUBE_H

#include "kernel_operator.h"
#include "kernel_operator_list_tensor_intf.h"
#include "kernel_tiling/kernel_tiling.h"
#include "lib/matmul_intf.h"
#include "lib/matrix/matmul/tiling.h"
#include "../quant_lightning_indexer_common.h"

namespace QLIKernel {
using namespace QLICommon;
struct MmInfo {
    int64_t s2L0LoopId;
    int64_t s1gL0LoopId;
    int64_t s2L0RealSize;
    int64_t s2GmOffset;
};

template <typename QLIT>
class QLIMatmul {
public:
    using Q_T = typename QLIT::queryType;
    using K_T = typename QLIT::keyType;

    __aicore__ inline QLIMatmul(){};
    __aicore__ inline void InitBuffers(TPipe* pipe);
    __aicore__ inline void InitMm1GlobalTensor(const GlobalTensor<int32_t>& blkTableGm, const GlobalTensor<K_T>& keyGm,
                                               const GlobalTensor<Q_T>& queryGm, const GlobalTensor<float>& mm1ResGm,
                                               const GlobalTensor<half>& weightWorkspaceGm);
    __aicore__ inline void InitParams(const ConstInfo& constInfo, bool useDecodeTwoRowTiles, bool highBatchLongKv,
                                      bool useUniformThreeRowQk, uint64_t totalQueries);
    __aicore__ inline void AllocEventID();
    __aicore__ inline void FreeEventID();
    __aicore__ inline void ComputeMm1(const QLICommon::RunInfo& runInfo);

    static constexpr IsResetLoad3dConfig LOAD3DV2_CONFIG = {true, true}; // isSetFMatrix isSetPadding;
    static constexpr uint64_t DOUBLE_BUF_NUM = 2;
    static constexpr uint64_t L0AB_BUF_NUM = 4;
    static constexpr uint64_t KEY_PREFETCH_SLOT_COUNT = 3;
    static constexpr uint64_t KEY_PREFETCH_DISTANCE = KEY_PREFETCH_SLOT_COUNT - 1;
    static constexpr uint32_t KEY_PREFETCH_MIN_BATCH = 16;
    static constexpr uint32_t KEY_PREFETCH_MIN_KV = 256 * 1024;

    static constexpr uint32_t KEY_MTE1_MTE2_EVENT = EVENT_ID2;
    static constexpr uint32_t QW_MTE1_MTE2_EVENT = EVENT_ID5; // KEY_MTE1_MTE2_EVENT + DOUBLE_BUF_NUM;
    static constexpr uint32_t M_MTE1_EVENT = EVENT_ID3;
    static constexpr uint32_t L0A_DRAIN_M_MTE1_EVENT = EVENT_ID0;
    static constexpr uint32_t M_FIX_EVENT = EVENT_ID0;
    static constexpr uint32_t FIX_M_EVENT = EVENT_ID2;
    static constexpr uint32_t FIX_MTE1_EVENT = EVENT_ID4;

    static constexpr uint64_t S8_BLOCK_CUBE = 32;

    static constexpr uint64_t S1_L0C_OFFSET = 64;

    static constexpr uint32_t MTE2_MTE1_EVENT = EVENT_ID2;
    static constexpr uint32_t KEY_PREFETCH_MTE2_MTE1_EVENT = EVENT_ID3; // IDs 3 through 5.
    static constexpr uint32_t MTE1_M_EVENT = EVENT_ID2;

    static constexpr uint64_t D_BASIC_BLOCK = 128;
    static constexpr uint64_t S1G_BASIC_BLOCK_L1 = 256;

    static constexpr uint64_t S1G_BASIC_BLOCK_L0 = 128;
    static constexpr uint64_t S2_BASIC_BLOCK_L0 = 128;

    static constexpr uint64_t QUERY_BUFFER_OFFSET = S1G_BASIC_BLOCK_L1 * D_BASIC_BLOCK;
    static constexpr uint64_t SL1_BUFFER_OFFSET = S1G_BASIC_BLOCK_L0 * S2_BASIC_BLOCK_L0;
    static constexpr uint64_t KEY_BUFFER_OFFSET = S2_BASIC_BLOCK_L0 * D_BASIC_BLOCK;
    static constexpr uint64_t WEIGHT_BUFFER_OFFSET = S1G_BASIC_BLOCK_L1 * BLOCK_CUBE;
    static constexpr uint64_t L0AB_BUFFER_OFFSET_S8_16K = 16 * 1024;
    static constexpr uint64_t L0AB_BUFFER_OFFSET_FP16_16K = 16 * 512;
    static constexpr uint64_t L0C_BUFFER_OFFSET = 64 * 256;
    static constexpr int64_t DECODE_ROWS_PER_SLICE = 2;
    static constexpr uint64_t RESIDENT_SLICES = 3;
    static constexpr uint64_t RESIDENT_ROWS = RESIDENT_SLICES * DECODE_ROWS_PER_SLICE;
    static constexpr uint64_t RESIDENT_ROW_M = 32;
    static constexpr uint64_t RESIDENT_SLICE_M = DECODE_ROWS_PER_SLICE * RESIDENT_ROW_M;
    static constexpr uint64_t RESIDENT_Q_SLOT_BYTES = L0AB_BUFFER_OFFSET_S8_16K;
    static constexpr uint64_t RESIDENT_W_BASE_BYTES = RESIDENT_SLICES * RESIDENT_Q_SLOT_BYTES;
    static constexpr uint64_t RESIDENT_W_ROW_BYTES = 2 * BLOCK_CUBE * BLOCK_CUBE * sizeof(half);
    static constexpr bool DECODE_RELOAD_K_PER_SLICE = false;
    static constexpr uint64_t LONGQ_PAIR_WINDOW = 2048;
    static constexpr uint64_t LONGQ_PAIR_ROWS = 4;
    static constexpr uint32_t LONGQ_PAIR_MIN_QUERY = 1024;
    static constexpr uint64_t LONGQ_PAIR_M = 2 * RESIDENT_ROW_M;
    static constexpr uint64_t LONGQ_PAIR_N = 2 * S2_BASIC_BLOCK_L0;
    static constexpr uint64_t LONGQ_PAIR_FIRST_WS_SLOT = 2;
    static_assert(RESIDENT_SLICE_M == LONGQ_PAIR_M);
    static_assert(LONGQ_PAIR_M * D_BASIC_BLOCK <= RESIDENT_Q_SLOT_BYTES);
    static_assert(RESIDENT_W_BASE_BYTES + RESIDENT_ROWS * RESIDENT_W_ROW_BYTES <=
                  4 * L0AB_BUFFER_OFFSET_S8_16K);
    static_assert(LONGQ_PAIR_N * D_BASIC_BLOCK == DOUBLE_BUF_NUM * KEY_BUFFER_OFFSET);
    static_assert(LONGQ_PAIR_N * D_BASIC_BLOCK == 2 * L0AB_BUFFER_OFFSET_S8_16K);
    static_assert(LONGQ_PAIR_M * LONGQ_PAIR_N == L0C_BUFFER_OFFSET);
    static_assert(LONGQ_PAIR_M * LONGQ_PAIR_N == SL1_BUFFER_OFFSET);
    static_assert(RESIDENT_ROW_M * LONGQ_PAIR_N * sizeof(half) == L0AB_BUFFER_OFFSET_S8_16K);
    static_assert(S1_L0C_OFFSET * S2_BASIC_BLOCK_L0 + BLOCK_CUBE * LONGQ_PAIR_N <= L0C_BUFFER_OFFSET);
    static constexpr uint64_t THREE_ROW_QK_SLICES = 2;
    static constexpr uint64_t THREE_ROW_QK_ROWS = 3;
    static_assert(THREE_ROW_QK_SLICES * THREE_ROW_QK_ROWS == RESIDENT_ROWS);
    static_assert(THREE_ROW_QK_ROWS * RESIDENT_ROW_M * D_BASIC_BLOCK <= RESIDENT_Q_SLOT_BYTES);
    static_assert(THREE_ROW_QK_SLICES * RESIDENT_Q_SLOT_BYTES <= RESIDENT_W_BASE_BYTES);
    static_assert(THREE_ROW_QK_ROWS * RESIDENT_ROW_M * S2_BASIC_BLOCK_L0 <= L0C_BUFFER_OFFSET);
    static_assert(THREE_ROW_QK_ROWS * RESIDENT_ROW_M <= S1G_BASIC_BLOCK_L0);
    // Padded WS layout inherited by the fallback routes.
    static constexpr uint64_t WS_FIXPIPE_SRC_ND_STRIDE = 4 * S2_BASIC_BLOCK_L0 / BLOCK_CUBE;

private:
    __aicore__ inline void WeightDmaCopy(uint64_t s1gL1RealSize, const QLICommon::RunInfo& runInfo);
    __aicore__ inline void LoadKeyToL0b(uint64_t s2L0RealSize, uint64_t keySlot, uint64_t l0bSlot);
    __aicore__ inline void LoadQueryToL0a(uint64_t s1gL1Offset, uint64_t s1gL1RealSize, uint64_t s1gL0RealSize,
                                             uint64_t l0aByteOffset);
    __aicore__ inline void QueryNd2Nz(uint64_t s1gL1RealSize, const QLICommon::RunInfo& runInfo);
    __aicore__ inline void KeyNd2NzForPA(uint64_t s2L1RealSize, uint64_t s2GmOffset, uint64_t keySlot,
                                         const QLICommon::RunInfo& runInfo);
    __aicore__ inline void PrefetchKeyTile(uint64_t tileOffset, uint64_t keySlot, const QLICommon::RunInfo& runInfo);
    __aicore__ inline void KeyNd2Nz(uint64_t s2L1RealSize, const MmInfo& mmInfo, const QLICommon::RunInfo& runInfo);
    template <bool N256 = false>
    __aicore__ inline void FixpSToL1(uint64_t s1gL0RealSize, uint64_t s2L0RealSize);
    template <bool N256 = false>
    __aicore__ inline void LoadSToL0b(uint64_t l0bSlot, uint64_t s2L0RealSize, uint64_t sL1BufIdx,
                                      int64_t mStartPt);
    __aicore__ inline void LoadWeightToL0a(uint64_t s1gL1Offset, uint64_t l0aByteOffset);
    template <bool DENSE_WS>
    __aicore__ inline void ComputeWs(uint64_t l0bSlot, uint64_t s2L0RealSize, int64_t s1gOffset,
                                      uint64_t l0aByteOffset);
    template <bool DENSE_WS>
    __aicore__ inline void FixpResToGm(uint64_t s1L0RealCount, uint64_t s2L0RealSize, uint64_t s1GmOffset,
                                       uint64_t s2GmOffset, const QLICommon::RunInfo& runInfo);
    __aicore__ inline void ComputeQk(uint64_t s1gL0RealSize, uint64_t s2L0RealSize, uint64_t l0aByteOffset,
                                    uint64_t l0bSlot);
    __aicore__ inline void ComputeMm1N256(const QLICommon::RunInfo& runInfo);
    __aicore__ inline void ComputeMm1DecodeN256(const QLICommon::RunInfo& runInfo, bool loadQw);
    __aicore__ inline void ProcessDecodeN256Qk(uint64_t panel, uint64_t slice, bool loadQw,
                                               const QLICommon::RunInfo& runInfo);
    __aicore__ inline void ProcessDecodeN256Ws(uint64_t panel, uint64_t slice, uint64_t sSlot,
                                               const QLICommon::RunInfo& runInfo);
    __aicore__ inline void ProcessN256Qk(uint64_t panel, uint64_t slice, const QLICommon::RunInfo& runInfo);
    __aicore__ inline void ProcessN256Ws(uint64_t panel, uint64_t slice, uint64_t sSlot,
                                         const QLICommon::RunInfo& runInfo);
    template <bool RESIDENT_L0A, bool DENSE_WS>
    __aicore__ inline void ProcessWs(uint64_t s1gL0RealSize, uint64_t s1gL1Offset, uint64_t sL1BufIdx,
                                     const MmInfo& mmInfo, const QLICommon::RunInfo& runInfo);
    template <bool RELOAD_K_PER_SLICE, bool PREFETCH_K, bool RESIDENT_L0A, bool THREE_ROW_QK>
    __aicore__ inline void ProcessQk(uint64_t s1gL0RealSize, uint64_t s1gL1Offset, uint64_t s1L0LoopCnt,
                                     const MmInfo& mmInfo, const QLICommon::RunInfo& runInfo);
    __aicore__ inline bool UseKeyPrefetch() const;
    template <bool DECODE_TWO_ROW_SLICES, bool PREFETCH_K = false, bool RESIDENT_L0A = false,
              bool THREE_ROW_QK = false>
    __aicore__ inline void ComputeMm1Tiles(const QLICommon::RunInfo& runInfo);
    __aicore__ inline uint64_t GetS2PanelLoopCount(const QLICommon::RunInfo& runInfo) const;
    __aicore__ inline void CalcMmInfo(MmInfo& mmInfo, uint64_t loopIdx, uint64_t s1L0LoopCnt, const MmInfo& lastMmInfo,
                                      const QLICommon::RunInfo& runInfo);
    static constexpr LI_LAYOUT Q_LAYOUT_T = QLIT::layout;
    static constexpr LI_LAYOUT K_LAYOUT_T = QLIT::keyLayout;
    GlobalTensor<int32_t> blkTableGm_;
    GlobalTensor<K_T> keyGm_;
    GlobalTensor<Q_T> queryGm_;
    GlobalTensor<half> weightGm_;
    GlobalTensor<float> mm1ResGm_;

    TBuf<TPosition::A1> bufQL1_;
    LocalTensor<Q_T> queryL1_;
    TBuf<TPosition::B1> bufKeyL1_;
    LocalTensor<K_T> keyL1_;
    TBuf<TPosition::A1> bufWeightL1_;
    LocalTensor<half> weightL1_;
    TBuf<TPosition::B1> bufSL1_;
    LocalTensor<half> sL1_;

    TBuf<TPosition::A2> bufL0A_;
    LocalTensor<Q_T> l0a_;
    TBuf<TPosition::B2> bufL0B_;
    LocalTensor<K_T> l0b_;

    TBuf<TPosition::CO1> bufL0C_;
    LocalTensor<int32_t> cL0_;

    uint64_t keyL1BufIdx_ = 0;
    uint64_t qwL1Mte2BufIdx_ = 0;
    uint64_t sL1BufIdx_ = 0;
    uint64_t l0BufIdx_ = 0;
    uint64_t l0cBufIdx_ = 0;

    bool previousResidentL0A_ = false;
    bool useDecodeTwoRowTiles_ = false;
    bool highBatchLongKv_ = false;
    bool useUniformThreeRowQk_ = false;
    bool useDecodeN256_ = false;
    bool decodeN256QwResident_ = false;
    uint64_t decodeN256PreviousWindow_ = 0;
    uint64_t decodeN256PreviousRequest_ = 0;
    uint64_t decodeN256PreviousGroup_ = 0;
    bool useLongQPair_ = false;
#if defined(__DAV_C220_CUBE__) && (!defined(__TILING_KEY__) || (__TILING_KEY__ == 1191379458ULL))
    bool extendLongQPairPrefill_ = false;
#endif
#line 210
    ConstInfo constInfo_;
};

template <typename QLIT>
__aicore__ inline void QLIMatmul<QLIT>::InitParams(const ConstInfo& constInfo, bool useDecodeTwoRowTiles, bool highBatchLongKv,
                                      bool useUniformThreeRowQk, uint64_t totalQueries)
{
    if constexpr (QLIT::pageAttention && Q_LAYOUT_T == LI_LAYOUT::TND && K_LAYOUT_T == LI_LAYOUT::PA_BSND &&
                  std::is_same_v<Q_T, int8_t> && std::is_same_v<K_T, int8_t> &&
                  std::is_same_v<typename QLIT::outputType, int32_t> &&
                  std::is_same_v<typename QLIT::weightType, half> && std::is_same_v<typename QLIT::scaleType, half>) {
        const bool longQPairGeometry = !useDecodeTwoRowTiles && constInfo.kCacheBlockSize == S2_BASIC_BLOCK_L0 &&
            static_cast<uint64_t>(constInfo.maxBlockNumPerBatch) * S2_BASIC_BLOCK_L0 == constInfo.kSeqSize &&
            constInfo.headDim == D_BASIC_BLOCK && constInfo.gSize == RESIDENT_ROW_M && constInfo.kHeadNum == 1 &&
            constInfo.attenMaskFlag && constInfo.sparseCount == LONGQ_PAIR_WINDOW &&
            constInfo.s1BaseSize == LONGQ_PAIR_ROWS && constInfo.s2BaseSize == LONGQ_PAIR_WINDOW &&
            constInfo.actualLenQDims != 0 && constInfo.actualLenDims != 0;
        const bool longQPairCapacity =
#if defined(__DAV_C220_CUBE__) && (!defined(__TILING_KEY__) || (__TILING_KEY__ == 1124270594ULL) || (__TILING_KEY__ == 1191379458ULL))
            (constInfo.kSeqSize <= 65536 ||
             (constInfo.kSeqSize <= 524288 &&
              (static_cast<uint64_t>(constInfo.batchSize) * constInfo.kSeqSize >= 4ULL * 1024 * 1024 ||
               (constInfo.kSeqSize > 262144 &&
                static_cast<uint64_t>(constInfo.batchSize) * constInfo.kSeqSize >= 2ULL * 1024 * 1024))) ||
             (constInfo.batchSize >= 8 && constInfo.batchSize < 16 &&
              constInfo.kSeqSize >= 256 * 1024 && constInfo.kSeqSize <= 1024 * 1024 &&
              totalQueries == static_cast<uint64_t>(constInfo.batchSize) * RESIDENT_ROWS));
#else
            constInfo.kSeqSize <= 65536;
#endif
        useLongQPair_ = longQPairGeometry && longQPairCapacity;
#if defined(__DAV_C220_CUBE__) && (!defined(__TILING_KEY__) || (__TILING_KEY__ == 1191379458ULL))
        if constexpr (QLIT::longPrefill) {
            extendLongQPairPrefill_ = longQPairGeometry && constInfo.kSeqSize > 524288 &&
                constInfo.kSeqSize <= 1048576 &&
                totalQueries >= static_cast<uint64_t>(constInfo.batchSize) * LONGQ_PAIR_MIN_QUERY;
        }
#endif
#line 241
        useDecodeN256_ = useUniformThreeRowQk && useDecodeTwoRowTiles && highBatchLongKv &&
            totalQueries == static_cast<uint64_t>(constInfo.batchSize) * RESIDENT_ROWS &&
            constInfo.kCacheBlockSize == S2_BASIC_BLOCK_L0 &&
            static_cast<uint64_t>(constInfo.maxBlockNumPerBatch) * S2_BASIC_BLOCK_L0 == constInfo.kSeqSize &&
            constInfo.headDim == D_BASIC_BLOCK && constInfo.gSize == RESIDENT_ROW_M && constInfo.kHeadNum == 1 &&
            constInfo.attenMaskFlag && constInfo.sparseCount == LONGQ_PAIR_WINDOW &&
            constInfo.s1BaseSize == RESIDENT_ROWS && constInfo.s2BaseSize == LONGQ_PAIR_WINDOW &&
            constInfo.actualLenQDims != 0 && constInfo.actualLenDims != 0;
    }
    useDecodeTwoRowTiles_ = useDecodeTwoRowTiles;
    highBatchLongKv_ = highBatchLongKv;
    useUniformThreeRowQk_ = useUniformThreeRowQk;
    constInfo_ = constInfo;
}

template <typename QLIT>
__aicore__ inline void QLIMatmul<QLIT>::ComputeMm1(const QLICommon::RunInfo& runInfo)
{
    const bool previousDecodeN256QwResident = decodeN256QwResident_;
    decodeN256QwResident_ = false;
#if defined(__DAV_C220_CUBE__) && (!defined(__TILING_KEY__) || (__TILING_KEY__ == 1124270594ULL) || (__TILING_KEY__ == 1191379458ULL))
    if constexpr (QLIT::pageAttention && Q_LAYOUT_T == LI_LAYOUT::TND && K_LAYOUT_T == LI_LAYOUT::PA_BSND &&
                  std::is_same_v<Q_T, int8_t> && std::is_same_v<K_T, int8_t> &&
                  std::is_same_v<typename QLIT::outputType, int32_t> &&
                  std::is_same_v<typename QLIT::weightType, half> &&
                  std::is_same_v<typename QLIT::scaleType, half>) {
        const bool mediumDecode = constInfo_.batchSize >= 16 &&
            constInfo_.kSeqSize >= 8 * 1024 && constInfo_.kSeqSize <= 32 * 1024 &&
            static_cast<uint64_t>(constInfo_.batchSize) * constInfo_.kSeqSize >= 256 * 1024;
        const bool largeDecode = constInfo_.batchSize >= 8 && constInfo_.batchSize < 16 &&
            constInfo_.kSeqSize >= 256 * 1024 && constInfo_.kSeqSize <= 1024 * 1024;
        if (useLongQPair_ && (mediumDecode || largeDecode)) {
            constexpr uint64_t queryRows = 6;
            // Query row 0 sees KV - 5. All other rows in the first group see at least that much.
            const uint64_t tileEnd = (static_cast<uint64_t>(runInfo.s2Idx) + 1) * LONGQ_PAIR_WINDOW;
            const bool useDecodePair = runInfo.actS1Size == queryRows && runInfo.gS1Idx == 0 &&
                runInfo.actMBaseSize == LONGQ_PAIR_ROWS * RESIDENT_ROW_M &&
                runInfo.actualSingleProcessSInnerSize == LONGQ_PAIR_WINDOW &&
                runInfo.actS2Size == constInfo_.kSeqSize &&
                tileEnd + queryRows - 1 <= runInfo.actS2Size;
            if (previousResidentL0A_ != useDecodePair) {
                // Native rotates L0A; the N256 helper holds fixed Q and W slices.
                SetFlag<HardEvent::M_MTE1>(L0A_DRAIN_M_MTE1_EVENT);
                WaitFlag<HardEvent::M_MTE1>(L0A_DRAIN_M_MTE1_EVENT);
            }
            previousResidentL0A_ = useDecodePair;
            if (useDecodePair) {
                ComputeMm1N256(runInfo);
                return;
            }
        }
    }
#endif
#line 456
#if defined(__DAV_C220_CUBE__) && (!defined(__TILING_KEY__) || (__TILING_KEY__ == 1191379458ULL))
    const bool useLongQPairPrefill = useLongQPair_ || (QLIT::longPrefill && extendLongQPairPrefill_);
#else
    const bool useLongQPairPrefill = useLongQPair_;
#endif
#line 503
    if (useLongQPairPrefill && runInfo.actS1Size >= LONGQ_PAIR_MIN_QUERY &&
        runInfo.actS2Size == constInfo_.kSeqSize && runInfo.actS2Size >= runInfo.actS1Size &&
        runInfo.actMBaseSize == LONGQ_PAIR_ROWS * RESIDENT_ROW_M &&
        runInfo.actualSingleProcessSInnerSize == LONGQ_PAIR_WINDOW) {
        const uint64_t firstRow =
            static_cast<uint64_t>(runInfo.gS1Idx) * LONGQ_PAIR_ROWS + 1;
        const uint64_t tileEnd = (static_cast<uint64_t>(runInfo.s2Idx) + 1) * LONGQ_PAIR_WINDOW;
        // The first row has the smallest causal prefix in this group.
        const uint64_t firstRowVisible = static_cast<uint64_t>(runInfo.actS2Size) - runInfo.actS1Size + firstRow;
        if (firstRow + LONGQ_PAIR_ROWS - 1 <= runInfo.actS1Size && tileEnd <= firstRowVisible) {
            ComputeMm1N256(runInfo);
            return;
        }
    }
    if constexpr (!DECODE_RELOAD_K_PER_SLICE && Q_LAYOUT_T == LI_LAYOUT::TND &&
                  K_LAYOUT_T == LI_LAYOUT::PA_BSND && QLIT::pageAttention && sizeof(Q_T) == 1 && sizeof(K_T) == 1) {
        if (useUniformThreeRowQk_) {
            const uint64_t tileEnd = (static_cast<uint64_t>(runInfo.s2Idx) + 1) * constInfo_.s2BaseSize;
            const bool residentL0A = useDecodeTwoRowTiles_ &&
                                     constInfo_.s1BaseSize == RESIDENT_ROWS &&
                                     constInfo_.s2BaseSize == 2048 && runInfo.actS1Size == RESIDENT_ROWS &&
                                     runInfo.gS1Idx == 0 && runInfo.actMBaseSize == RESIDENT_ROWS * RESIDENT_ROW_M &&
                                     runInfo.actualSingleProcessSInnerSize == 2048 &&
                                     tileEnd + RESIDENT_ROWS - 1 <= runInfo.actS2Size;
            if (previousResidentL0A_ || residentL0A) {
                // Adjacent tiles share L0A even when their operand layouts differ.
                SetFlag<HardEvent::M_MTE1>(L0A_DRAIN_M_MTE1_EVENT);
                WaitFlag<HardEvent::M_MTE1>(L0A_DRAIN_M_MTE1_EVENT);
            }
            previousResidentL0A_ = residentL0A;
            if (residentL0A && useDecodeN256_ && runInfo.actS2Size == constInfo_.kSeqSize) {
                // Resident L0A is reusable only across consecutive wide windows of this group.
                const bool reuseQw = !runInfo.isFirstS2InnerLoop && previousDecodeN256QwResident &&
                    decodeN256PreviousWindow_ + 1 == static_cast<uint64_t>(runInfo.s2Idx) &&
                    decodeN256PreviousRequest_ == runInfo.bN2Idx && decodeN256PreviousGroup_ == runInfo.gS1Idx;
                ComputeMm1DecodeN256(runInfo, !reuseQw);
                decodeN256QwResident_ = !runInfo.isLastS2InnerLoop;
                decodeN256PreviousWindow_ = runInfo.s2Idx;
                decodeN256PreviousRequest_ = runInfo.bN2Idx;
                decodeN256PreviousGroup_ = runInfo.gS1Idx;
            } else if (residentL0A) {
                ComputeMm1Tiles<true, false, true, true>(runInfo);
            } else {
                // Keep the donor's two-slot, padded M64 tail when its causal cutoff intersects this window.
                ComputeMm1Tiles<true>(runInfo);
            }
            return;
        }
    }
    if constexpr (!DECODE_RELOAD_K_PER_SLICE && Q_LAYOUT_T == LI_LAYOUT::TND && K_LAYOUT_T == LI_LAYOUT::PA_BSND) {
        const bool prefetchK = UseKeyPrefetch() && runInfo.actS2Size >= KEY_PREFETCH_MIN_KV &&
                               runInfo.actualSingleProcessSInnerSize > S2_BASIC_BLOCK_L0;
        const uint64_t tileEnd = (static_cast<uint64_t>(runInfo.s2Idx) + 1) * constInfo_.s2BaseSize;
        const bool residentL0A = prefetchK && QLIT::pageAttention && sizeof(Q_T) == 1 && sizeof(K_T) == 1 &&
                                 constInfo_.s2BaseSize == 2048 && runInfo.actS1Size == RESIDENT_ROWS &&
                                 runInfo.gS1Idx == 0 && runInfo.actMBaseSize == RESIDENT_ROWS * RESIDENT_ROW_M &&
                                 runInfo.actualSingleProcessSInnerSize == 2048 &&
                                 tileEnd + RESIDENT_ROWS - 1 <= runInfo.actS2Size;
        if (previousResidentL0A_ || residentL0A) {
            // Both operand layouts write L0A. All previous Mmad reads must finish first.
            SetFlag<HardEvent::M_MTE1>(L0A_DRAIN_M_MTE1_EVENT);
            WaitFlag<HardEvent::M_MTE1>(L0A_DRAIN_M_MTE1_EVENT);
        }
        previousResidentL0A_ = residentL0A;
        if (residentL0A) {
            ComputeMm1Tiles<true, true, true>(runInfo);
            return;
        }
        if (prefetchK) {
            ComputeMm1Tiles<true, true>(runInfo);
            return;
        }
    }
    if (useDecodeTwoRowTiles_) {
        ComputeMm1Tiles<true>(runInfo);
    } else {
        ComputeMm1Tiles<false>(runInfo);
    }
}

// blkNum, blkSize, N2, D
// batch, s1, g, 1
// batch, s1, n2, g, d
// s1g, d
// s1, g, s2  -->  2 * 64* 128
// s1,g,1(16), 2,64,16
// s2, d -> 128,128
// A: s1,g,1(16) B: s1,g,s2  C: s1, 1(16), s2

#define QLI_VARIANT_DEFAULT
#include "../quant_lightning_indexer_cube_impl.h"
#undef QLI_VARIANT_DEFAULT

} // namespace QLIKernel
#endif
