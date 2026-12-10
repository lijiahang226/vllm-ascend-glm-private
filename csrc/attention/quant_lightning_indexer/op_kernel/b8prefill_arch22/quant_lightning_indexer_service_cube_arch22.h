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
#ifndef B8PREFILL_quant_lightning_indexer_SERVICE_CUBE_H
#define B8PREFILL_quant_lightning_indexer_SERVICE_CUBE_H

#include "kernel_operator.h"
#include "kernel_operator_list_tensor_intf.h"
#include "kernel_tiling/kernel_tiling.h"
#include "lib/matmul_intf.h"
#include "lib/matrix/matmul/tiling.h"
#include "../quant_lightning_indexer_common.h"

namespace QLIB8PrefillKernel {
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
    __aicore__ inline void SetSplitB8Scores(bool enabled) { splitB8Scores_ = enabled; }
    __aicore__ inline void ComputeMm1(const QLICommon::RunInfo& runInfo);
    __aicore__ inline void PrefetchUniformB8Query(const QLICommon::RunInfo& runInfo)
    {
        if constexpr (PAIRED_WS_LAYOUT<QLIT>) {
            if (splitB8Scores_ && UseFourRowN128<QLIT>(constInfo_, runInfo)) {
                WaitFlag<HardEvent::MTE1_MTE2>(QW_MTE1_MTE2_EVENT + qwL1Mte2BufIdx_ % DOUBLE_BUF_NUM);
                QueryNd2Nz(runInfo.actMBaseSize, runInfo);
#if !defined(__TILING_KEY__) || (__TILING_KEY__ == 1157825026ULL)
                // QK only consumes the freshly copied query and the key page.
                // This never writes the GM score slot whose credit is still held by Vector.
                const uint64_t savedL0c = l0cBufIdx_;
                l0cBufIdx_ = 1;
                ProcessN128QkFourRows(0, false, runInfo);
                // Both S slots are free after the previous window drains.
                // Consume the first slot before issuing a third QK page.
                l0cBufIdx_ = 1;
                ProcessN128QkFourRows(1, false, runInfo);
                l0cBufIdx_ = savedL0c;
#endif
            }
        }
    }

    static constexpr IsResetLoad3dConfig LOAD3DV2_CONFIG = {true, true}; // isSetFMatrix isSetPadding;
    static constexpr IsResetLoad3dConfig KEEP_KEY_LOAD3D = {false, false};
    static constexpr uint64_t DOUBLE_BUF_NUM = 2;
    static constexpr uint64_t L0AB_BUF_NUM = 4;
    static constexpr uint64_t KEY_PREFETCH_SLOT_COUNT = 3;
    static constexpr uint64_t PREFILL_CACHED_KEY_PAGES = 20;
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
    template <bool SET_CONFIG>
    __aicore__ inline void LoadB8KeyToL0a(uint64_t keySlot, uint64_t offset);
    __aicore__ inline void LoadQueryToL0a(uint64_t s1gL1Offset, uint64_t s1gL1RealSize, uint64_t s1gL0RealSize,
                                             uint64_t l0aByteOffset);
    __aicore__ inline void QueryNd2Nz(uint64_t s1gL1RealSize, const QLICommon::RunInfo& runInfo);
    __aicore__ inline void KeyNd2NzForPA(uint64_t s2L1RealSize, uint64_t s2GmOffset, uint64_t keySlot,
                                         const QLICommon::RunInfo& runInfo);
    __aicore__ inline void PrefetchKeyTile(uint64_t tileOffset, uint64_t keySlot, const QLICommon::RunInfo& runInfo);
    __aicore__ inline void KeyNd2Nz(uint64_t s2L1RealSize, const MmInfo& mmInfo, const QLICommon::RunInfo& runInfo);
    template <bool N256 = false>
    __aicore__ inline void FixpSToL1(uint64_t s1gL0RealSize, uint64_t s2L0RealSize);
    template <bool N256 = false, bool PAIRED = false, bool FOUR_ROWS = false>
    __aicore__ inline void LoadSToL0b(uint64_t l0bSlot, uint64_t s2L0RealSize, uint64_t sL1BufIdx,
                                      int64_t mStartPt);
    template <bool PAIRED = false, bool FOUR_ROWS = false>
    __aicore__ inline void LoadWeightToL0a(uint64_t s1gL1Offset, uint64_t l0aByteOffset);
    template <bool DENSE_WS>
    __aicore__ inline void ComputeWs(uint64_t l0bSlot, uint64_t s2L0RealSize, int64_t s1gOffset,
                                      uint64_t l0aByteOffset);
    template <bool DENSE_WS>
    __aicore__ inline void FixpResToGm(uint64_t s1L0RealCount, uint64_t s2L0RealSize, uint64_t s1GmOffset,
                                       uint64_t s2GmOffset, const QLICommon::RunInfo& runInfo);
    __aicore__ inline void ComputeQk(uint64_t s1gL0RealSize, uint64_t s2L0RealSize, uint64_t l0aByteOffset,
                                    uint64_t l0bSlot);
    template <bool CAUSAL_TAIL = false>
    __aicore__ inline void ComputeMm1N256(const QLICommon::RunInfo& runInfo);
    __aicore__ inline void ComputeMm1DecodeN256(const QLICommon::RunInfo& runInfo, bool loadQw);
    __aicore__ inline void ProcessDecodeN256Qk(uint64_t panel, uint64_t slice, bool loadQw,
                                               const QLICommon::RunInfo& runInfo);
    __aicore__ inline void ProcessDecodeN256Ws(uint64_t panel, uint64_t slice, uint64_t sSlot,
                                               const QLICommon::RunInfo& runInfo);
    __aicore__ inline void ProcessN256Qk(uint64_t panel, uint64_t slice, const QLICommon::RunInfo& runInfo);
    __aicore__ inline bool B8QueryOperandsResident(const QLICommon::RunInfo& runInfo) const
    {
        if constexpr (FOUR_SCORE_SLOT_LAYOUT<QLIT>) {
            // In this shape every window of this group, including its tail,
            // uses the same N256 L0A offsets for Q and packed weights.
            return ScoreSlotCount<QLIT>(constInfo_) == 4 && runInfo.actS1Size == 4096 &&
                runInfo.actS2Size == 16384 && !runInfo.isFirstS2InnerLoop;
        }
        return false;
    }
    __aicore__ inline void ComputeMm1N128FourRows(const QLICommon::RunInfo& runInfo, bool queryResident);
    __aicore__ inline void ProcessN128QkFourRows(uint64_t page, bool queryResident, const QLICommon::RunInfo& runInfo);
    template <bool FOUR_ROWS = false, bool BATCH_STORE = false>
    __aicore__ inline void ProcessN256WsPair(uint64_t panel, uint64_t slice, uint64_t sSlot,
                                              const QLICommon::RunInfo& runInfo);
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
    bool splitB8Scores_;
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
        useLongQPair_ = !useDecodeTwoRowTiles && constInfo.kCacheBlockSize == S2_BASIC_BLOCK_L0 &&
            static_cast<uint64_t>(constInfo.maxBlockNumPerBatch) * S2_BASIC_BLOCK_L0 == constInfo.kSeqSize &&
#if defined(__DAV_C220_CUBE__) && (!defined(__TILING_KEY__) || (__TILING_KEY__ == 1157825026ULL))
            (constInfo.kSeqSize <= 65536 ||
             (constInfo.batchSize <= 4 && totalQueries >= 1024 * constInfo.batchSize &&
              constInfo.kSeqSize >= 262144 && constInfo.kSeqSize <= 1048576)) &&
#else
#line 267
            constInfo.kSeqSize <= 65536 &&
#endif
#line 268
            constInfo.headDim == D_BASIC_BLOCK && constInfo.gSize == RESIDENT_ROW_M && constInfo.kHeadNum == 1 &&
            constInfo.attenMaskFlag && constInfo.sparseCount == LONGQ_PAIR_WINDOW &&
            constInfo.s1BaseSize == LONGQ_PAIR_ROWS && constInfo.s2BaseSize == LONGQ_PAIR_WINDOW &&
            constInfo.actualLenQDims != 0 && constInfo.actualLenDims != 0;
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
__aicore__ inline void QLIMatmul<QLIT>::InitBuffers(TPipe* pipe)
{
    pipe->InitBuffer(bufQL1_, DOUBLE_BUF_NUM * S1G_BASIC_BLOCK_L1 * D_BASIC_BLOCK * sizeof(Q_T));
    queryL1_ = bufQL1_.Get<Q_T>();
    uint64_t keySlotCount = UseKeyPrefetch() ? KEY_PREFETCH_SLOT_COUNT : DOUBLE_BUF_NUM;
    if constexpr (FOUR_SCORE_SLOT_LAYOUT<QLIT>) {
        if (PairedWsEnabled<QLIT>(constInfo_) && constInfo_.maxBlockNumPerBatch == 128) {
            keySlotCount = DOUBLE_BUF_NUM + PREFILL_CACHED_KEY_PAGES;
        }
    }
    pipe->InitBuffer(bufKeyL1_, keySlotCount * KEY_BUFFER_OFFSET * sizeof(K_T));
    keyL1_ = bufKeyL1_.Get<K_T>();

    pipe->InitBuffer(bufWeightL1_, DOUBLE_BUF_NUM * S1G_BASIC_BLOCK_L1 * BLOCK_CUBE * sizeof(half));
    weightL1_ = bufWeightL1_.Get<half>();
    pipe->InitBuffer(bufSL1_, DOUBLE_BUF_NUM * S2_BASIC_BLOCK_L0 * S1G_BASIC_BLOCK_L0 * sizeof(half));
    sL1_ = bufSL1_.Get<half>();

    pipe->InitBuffer(bufL0A_, 64 * 1024);
    l0a_ = bufL0A_.Get<Q_T>();
    pipe->InitBuffer(bufL0B_, 64 * 1024);
    l0b_ = bufL0B_.Get<K_T>();

    pipe->InitBuffer(bufL0C_, 128 * 1024);
    cL0_ = bufL0C_.Get<int32_t>();
}

template <typename QLIT>
__aicore__ inline void QLIMatmul<QLIT>::InitMm1GlobalTensor(const GlobalTensor<int32_t>& blkTableGm,
                                                            const GlobalTensor<K_T>& keyGm,
                                                            const GlobalTensor<Q_T>& queryGm,
                                                            const GlobalTensor<float>& mm1ResGm,
                                                            const GlobalTensor<half>& weightWorkspaceGm)
{
    blkTableGm_ = blkTableGm;
    keyGm_ = keyGm;
    queryGm_ = queryGm;
    mm1ResGm_ = mm1ResGm;
    weightGm_ = weightWorkspaceGm;
}

template <typename QLIT>
template <bool RESIDENT_L0A, bool DENSE_WS>
__aicore__ inline void QLIMatmul<QLIT>::ProcessWs(uint64_t s1gL0RealSize, uint64_t s1gL1Offset, uint64_t sL1BufIdx,
                                                  const MmInfo& mmInfo, const QLICommon::RunInfo& runInfo)
{
    WaitFlag<HardEvent::FIX_M>(FIX_M_EVENT + l0cBufIdx_ % DOUBLE_BUF_NUM);
    for (int64_t s1gOffset = 0; s1gOffset < s1gL0RealSize; s1gOffset += constInfo_.gSize) {
        WaitFlag<HardEvent::M_MTE1>(M_MTE1_EVENT + l0BufIdx_ % L0AB_BUF_NUM);
        LoadSToL0b(l0BufIdx_, mmInfo.s2L0RealSize, sL1BufIdx, s1gOffset);
        const uint64_t weightOffset = s1gL1Offset + s1gOffset;
        const uint64_t l0aByteOffset = RESIDENT_L0A ?
            RESIDENT_W_BASE_BYTES + (weightOffset / RESIDENT_ROW_M) * RESIDENT_W_ROW_BYTES :
            (l0BufIdx_ % L0AB_BUF_NUM) * L0AB_BUFFER_OFFSET_S8_16K;
        if constexpr (!RESIDENT_L0A) {
            LoadWeightToL0a(weightOffset, l0aByteOffset);
        }

        ComputeWs<DENSE_WS>(l0BufIdx_, mmInfo.s2L0RealSize, s1gOffset, l0aByteOffset);

        SetFlag<HardEvent::M_MTE1>(M_MTE1_EVENT + l0BufIdx_ % L0AB_BUF_NUM);
        l0BufIdx_++;
    }

    FixpResToGm<DENSE_WS>(s1gL0RealSize / constInfo_.gSize, mmInfo.s2L0RealSize, s1gL1Offset / constInfo_.gSize,
                mmInfo.s2L0LoopId * S2_BASIC_BLOCK_L0, runInfo);
    SetFlag<HardEvent::FIX_M>(FIX_M_EVENT + l0cBufIdx_ % DOUBLE_BUF_NUM);
    l0cBufIdx_++;
}

template <typename QLIT>
template <bool RELOAD_K_PER_SLICE, bool PREFETCH_K, bool RESIDENT_L0A, bool THREE_ROW_QK>
__aicore__ inline void QLIMatmul<QLIT>::ProcessQk(uint64_t s1gL0RealSize, uint64_t s1gL1Offset, uint64_t s1L0LoopCnt,
                                                  const MmInfo& mmInfo, const QLICommon::RunInfo& runInfo)
{
    static_assert(!RESIDENT_L0A || PREFETCH_K || THREE_ROW_QK);
    static_assert(!THREE_ROW_QK || (RESIDENT_L0A && !PREFETCH_K && !RELOAD_K_PER_SLICE));
    constexpr uint64_t keySlotCount = PREFETCH_K ? KEY_PREFETCH_SLOT_COUNT : DOUBLE_BUF_NUM;
    const uint64_t keySlot = keyL1BufIdx_ % keySlotCount;
    if constexpr (PREFETCH_K) {
        static_assert(!RELOAD_K_PER_SLICE);
        if (mmInfo.s1gL0LoopId == 0) {
            if (mmInfo.s2L0LoopId == 0) {
                PrefetchKeyTile(0, keySlot, runInfo);
                PrefetchKeyTile(S2_BASIC_BLOCK_L0, (keySlot + 1) % keySlotCount, runInfo);
            }
            WaitFlag<HardEvent::MTE2_MTE1>(KEY_PREFETCH_MTE2_MTE1_EVENT + keySlot);
            // The third slot was either empty or released by the preceding page's final Q slice.
            PrefetchKeyTile(mmInfo.s2GmOffset + KEY_PREFETCH_DISTANCE * S2_BASIC_BLOCK_L0,
                            (keySlot + KEY_PREFETCH_DISTANCE) % keySlotCount, runInfo);
            if constexpr (RESIDENT_L0A) {
                if (mmInfo.s2L0LoopId == 0) {
                    // The first private ready wait also covers this S1 group's L1 Q and W copies.
                    for (uint64_t slice = 0; slice < RESIDENT_SLICES; ++slice) {
                        LoadQueryToL0a(slice * RESIDENT_SLICE_M, runInfo.actMBaseSize, RESIDENT_SLICE_M,
                                       slice * RESIDENT_Q_SLOT_BYTES);
                    }
                    for (uint64_t row = 0; row < RESIDENT_ROWS; ++row) {
                        LoadWeightToL0a(row * RESIDENT_ROW_M, RESIDENT_W_BASE_BYTES + row * RESIDENT_W_ROW_BYTES);
                    }
                }
            }
        }
    } else if (RELOAD_K_PER_SLICE || mmInfo.s1gL0LoopId == 0) {
        WaitFlag<HardEvent::MTE1_MTE2>(KEY_MTE1_MTE2_EVENT + keySlot);
        if constexpr (K_LAYOUT_T == LI_LAYOUT::PA_BSND) {
            // Reload control uses the same logical page in every slice.
            const uint64_t pageOffset = RELOAD_K_PER_SLICE ?
                mmInfo.s2L0LoopId * S2_BASIC_BLOCK_L0 : mmInfo.s2GmOffset;
            KeyNd2NzForPA(mmInfo.s2L0RealSize, runInfo.s2Idx * constInfo_.s2BaseSize + pageOffset, keySlot, runInfo);
        } else {
            KeyNd2Nz(mmInfo.s2L0RealSize, mmInfo, runInfo);
        }

        SetFlag<HardEvent::MTE2_MTE1>(MTE2_MTE1_EVENT);
        WaitFlag<HardEvent::MTE2_MTE1>(MTE2_MTE1_EVENT);
        if constexpr (THREE_ROW_QK) {
            if (mmInfo.s2L0LoopId == 0) {
                // The first wait also covers this S1 group's native L1 Q and W copies.
                constexpr uint64_t qSlices = THREE_ROW_QK_SLICES;
                constexpr uint64_t qSliceM = THREE_ROW_QK_ROWS * RESIDENT_ROW_M;
                for (uint64_t slice = 0; slice < qSlices; ++slice) {
                    LoadQueryToL0a(slice * qSliceM, runInfo.actMBaseSize, qSliceM, slice * RESIDENT_Q_SLOT_BYTES);
                }
                for (uint64_t row = 0; row < RESIDENT_ROWS; ++row) {
                    LoadWeightToL0a(row * RESIDENT_ROW_M, RESIDENT_W_BASE_BYTES + row * RESIDENT_W_ROW_BYTES);
                }
            }
        }
    }

    WaitFlag<HardEvent::M_MTE1>(M_MTE1_EVENT + l0BufIdx_ % L0AB_BUF_NUM);
    const uint64_t l0aByteOffset = RESIDENT_L0A ?
        mmInfo.s1gL0LoopId * RESIDENT_Q_SLOT_BYTES :
        (l0BufIdx_ % L0AB_BUF_NUM) * L0AB_BUFFER_OFFSET_S8_16K * sizeof(Q_T);
    if constexpr (!RESIDENT_L0A) {
        LoadQueryToL0a(s1gL1Offset, runInfo.actMBaseSize, s1gL0RealSize, l0aByteOffset);
    }
    if constexpr (THREE_ROW_QK) {
        // After the first panel, the three pipelined WS rows touch the other
        // three B slots before the second QK slice returns to the first slot.
        if (mmInfo.s2L0LoopId == 0 || mmInfo.s1gL0LoopId == 0) {
            LoadKeyToL0b(mmInfo.s2L0RealSize, keySlot, l0BufIdx_);
        }
    } else {
        LoadKeyToL0b(mmInfo.s2L0RealSize, keySlot, l0BufIdx_);
    }

    if (RELOAD_K_PER_SLICE || mmInfo.s1gL0LoopId + 1 >= s1L0LoopCnt) {
        SetFlag<HardEvent::MTE1_MTE2>(KEY_MTE1_MTE2_EVENT + keySlot);
        keyL1BufIdx_++;
    }

    WaitFlag<HardEvent::FIX_M>(FIX_M_EVENT + l0cBufIdx_ % DOUBLE_BUF_NUM);
    ComputeQk(s1gL0RealSize, mmInfo.s2L0RealSize, l0aByteOffset, l0BufIdx_);
    SetFlag<HardEvent::M_MTE1>(M_MTE1_EVENT + l0BufIdx_ % L0AB_BUF_NUM);

    FixpSToL1(s1gL0RealSize, mmInfo.s2L0RealSize);
    SetFlag<HardEvent::FIX_M>(FIX_M_EVENT + l0cBufIdx_ % DOUBLE_BUF_NUM);
    l0BufIdx_++;
    l0cBufIdx_++;
}

template <typename QLIT>
__aicore__ inline void QLIMatmul<QLIT>::CalcMmInfo(MmInfo& mmInfo, uint64_t loopIdx, uint64_t s1L0LoopCnt,
                                                   const MmInfo& lastMmInfo, const QLICommon::RunInfo& runInfo)
{
    mmInfo.s2L0LoopId = loopIdx / s1L0LoopCnt;
    mmInfo.s1gL0LoopId = loopIdx % s1L0LoopCnt;

    if (mmInfo.s1gL0LoopId == 0) {
        mmInfo.s2GmOffset = mmInfo.s2L0LoopId * S2_BASIC_BLOCK_L0;
        mmInfo.s2L0RealSize = mmInfo.s2GmOffset + S2_BASIC_BLOCK_L0 > runInfo.actualSingleProcessSInnerSize ?
                                  runInfo.actualSingleProcessSInnerSize - mmInfo.s2GmOffset :
                                  S2_BASIC_BLOCK_L0;
    } else {
        mmInfo.s2L0RealSize = lastMmInfo.s2L0RealSize;
    }
}

template <typename QLIT>
__aicore__ inline bool QLIMatmul<QLIT>::UseKeyPrefetch() const
{
    return !useUniformThreeRowQk_ && !DECODE_RELOAD_K_PER_SLICE && Q_LAYOUT_T == LI_LAYOUT::TND && K_LAYOUT_T == LI_LAYOUT::PA_BSND &&
           useDecodeTwoRowTiles_ && constInfo_.s1BaseSize == 6 && highBatchLongKv_ &&
           constInfo_.batchSize >= KEY_PREFETCH_MIN_BATCH;
}

template <typename QLIT>
__aicore__ inline uint64_t QLIMatmul<QLIT>::GetS2PanelLoopCount(const QLICommon::RunInfo& runInfo) const
{
    const uint64_t physicalWidth = runInfo.actualSingleProcessSInnerSize;
    const uint64_t physicalPanelCount = CeilDiv(physicalWidth, S2_BASIC_BLOCK_L0);
    if constexpr (Q_LAYOUT_T == LI_LAYOUT::TND && K_LAYOUT_T == LI_LAYOUT::PA_BSND) {
        constexpr uint64_t minLongQuery = 1024;
        if (constInfo_.attenMaskFlag && constInfo_.kCacheBlockSize == S2_BASIC_BLOCK_L0 &&
            runInfo.actS1Size >= minLongQuery && runInfo.actS2Size >= runInfo.actS1Size &&
            physicalWidth % S2_BASIC_BLOCK_L0 == 0) {
            const uint64_t queryEnd =
                static_cast<uint64_t>(runInfo.gS1Idx) * constInfo_.s1BaseSize + runInfo.actMBaseSize / constInfo_.gSize;
            const uint64_t maxVisible = runInfo.actS2Size - runInfo.actS1Size + queryEnd;
            const uint64_t tileStart = static_cast<uint64_t>(runInfo.s2Idx) * constInfo_.s2BaseSize;
            // isLastS2InnerLoop can mark a core split. Test the Q group's causal boundary.
            if (tileStart < maxVisible && maxVisible - tileStart <= constInfo_.s2BaseSize) {
                const uint64_t visiblePanelCount = CeilDiv(maxVisible - tileStart, S2_BASIC_BLOCK_L0);
                return Min(physicalPanelCount, visiblePanelCount);
            }
        }
    }
    return physicalPanelCount;
}

template <typename QLIT>
__aicore__ inline void QLIMatmul<QLIT>::ComputeMm1(const QLICommon::RunInfo& runInfo)
{
    const bool previousDecodeN256QwResident = decodeN256QwResident_;
    decodeN256QwResident_ = false;
    if constexpr (PAIRED_WS_LAYOUT<QLIT>) {
        if (useLongQPair_ && UseFourRowN128<QLIT>(constInfo_, runInfo)) {
            // Six-row decode and the transposed four-row prefill are mutually exclusive.
            ComputeMm1N128FourRows(runInfo, previousDecodeN256QwResident);
            decodeN256QwResident_ = !runInfo.isLastS2InnerLoop;
            return;
        }
    }
    if (useLongQPair_ && runInfo.actS1Size >= LONGQ_PAIR_MIN_QUERY &&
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
        if constexpr (FOUR_SCORE_SLOT_LAYOUT<QLIT>) {
            if (ScoreSlotCount<QLIT>(constInfo_) == 4 && constInfo_.kSeqSize == 16384 && runInfo.actS1Size == 4096 &&
                firstRow + LONGQ_PAIR_ROWS - 1 <= runInfo.actS1Size) {
                ComputeMm1N256<true>(runInfo);
                return;
            }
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

template <typename QLIT>
__aicore__ inline void QLIMatmul<QLIT>::ProcessN256Qk(uint64_t panel, uint64_t slice,
                                                    const QLICommon::RunInfo& runInfo)
{
    if (slice == 0) {
        // Both K L1 slots are one NZ matrix; both physical L0B slots stay live through slice 1.
        WaitFlag<HardEvent::MTE1_MTE2>(KEY_MTE1_MTE2_EVENT + 0);
        WaitFlag<HardEvent::MTE1_MTE2>(KEY_MTE1_MTE2_EVENT + 1);
        const uint64_t tileOffset = static_cast<uint64_t>(runInfo.s2Idx) * LONGQ_PAIR_WINDOW;
        KeyNd2NzForPA(LONGQ_PAIR_N, tileOffset + panel * LONGQ_PAIR_N, 0, runInfo);
        SetFlag<HardEvent::MTE2_MTE1>(MTE2_MTE1_EVENT);
        WaitFlag<HardEvent::MTE2_MTE1>(MTE2_MTE1_EVENT);
        WaitFlag<HardEvent::M_MTE1>(M_MTE1_EVENT + 0);
        WaitFlag<HardEvent::M_MTE1>(M_MTE1_EVENT + 1);
        LoadKeyToL0b(LONGQ_PAIR_N, 0, 0);
        SetFlag<HardEvent::MTE1_MTE2>(KEY_MTE1_MTE2_EVENT + 0);
        SetFlag<HardEvent::MTE1_MTE2>(KEY_MTE1_MTE2_EVENT + 1);
    }

    const uint64_t qOffset = slice * L0AB_BUFFER_OFFSET_S8_16K;
    if (panel == 0 && !B8QueryOperandsResident(runInfo)) {
        LoadQueryToL0a(slice * LONGQ_PAIR_M, runInfo.actMBaseSize, LONGQ_PAIR_M, qOffset);
    }
    WaitFlag<HardEvent::FIX_M>(FIX_M_EVENT + l0cBufIdx_ % DOUBLE_BUF_NUM);
    ComputeQk(LONGQ_PAIR_M, LONGQ_PAIR_N, qOffset, 0);
    if (slice == 1) {
        SetFlag<HardEvent::M_MTE1>(M_MTE1_EVENT + 0);
        SetFlag<HardEvent::M_MTE1>(M_MTE1_EVENT + 1);
    }

    FixpSToL1<true>(LONGQ_PAIR_M, LONGQ_PAIR_N);
    SetFlag<HardEvent::FIX_M>(FIX_M_EVENT + l0cBufIdx_ % DOUBLE_BUF_NUM);
    ++l0cBufIdx_;
    SetFlag<HardEvent::FIX_MTE1>(FIX_MTE1_EVENT + sL1BufIdx_ % DOUBLE_BUF_NUM);
    ++sL1BufIdx_;
}

template <typename QLIT>
__aicore__ inline void QLIMatmul<QLIT>::ProcessN256Ws(uint64_t panel, uint64_t slice, uint64_t sSlot,
                                                    const QLICommon::RunInfo& runInfo)
{
    WaitFlag<HardEvent::FIX_MTE1>(FIX_MTE1_EVENT + sSlot % DOUBLE_BUF_NUM);
    WaitFlag<HardEvent::FIX_M>(FIX_M_EVENT + l0cBufIdx_ % DOUBLE_BUF_NUM);
    for (uint64_t row = 0; row < 2; ++row) {
        const uint64_t slot = LONGQ_PAIR_FIRST_WS_SLOT + row;
        const uint64_t mOffset = row * RESIDENT_ROW_M;
        constexpr uint64_t weightSliceBytes = 16 * 64 * sizeof(int8_t);
        const uint64_t wOffset = slot * L0AB_BUFFER_OFFSET_S8_16K + slice * weightSliceBytes;
        WaitFlag<HardEvent::M_MTE1>(M_MTE1_EVENT + slot);
        LoadSToL0b<true>(slot, LONGQ_PAIR_N, sSlot, mOffset);
        if (panel == 0) {
            LoadWeightToL0a(slice * LONGQ_PAIR_M + mOffset, wOffset);
        }
        ComputeWs<false>(slot, LONGQ_PAIR_N, mOffset, wOffset);
        SetFlag<HardEvent::M_MTE1>(M_MTE1_EVENT + slot);
    }

    FixpResToGm<false>(2, LONGQ_PAIR_N, slice * 2, panel * LONGQ_PAIR_N, runInfo);
    SetFlag<HardEvent::FIX_M>(FIX_M_EVENT + l0cBufIdx_ % DOUBLE_BUF_NUM);
    ++l0cBufIdx_;
}

template <typename QLIT>
template <bool FOUR_ROWS, bool BATCH_STORE>
__aicore__ inline void QLIMatmul<QLIT>::ProcessN256WsPair(uint64_t panel, uint64_t slice, uint64_t sSlot,
                                                        const QLICommon::RunInfo& runInfo)
{
    constexpr uint64_t keys = FOUR_ROWS ? S2_BASIC_BLOCK_L0 : LONGQ_PAIR_N;
    constexpr uint64_t reduction = FOUR_ROWS ? 2 * LONGQ_PAIR_M : LONGQ_PAIR_M;
    constexpr uint64_t firstSlot = LONGQ_PAIR_FIRST_WS_SLOT;
    constexpr uint64_t packedWeightBase = LONGQ_PAIR_ROWS * RESIDENT_ROW_M;
    constexpr uint64_t weightSliceBytes = BLOCK_CUBE * LONGQ_PAIR_M * sizeof(half);
    const uint64_t weightOffset = firstSlot * L0AB_BUFFER_OFFSET_S8_16K + slice * weightSliceBytes;
    constexpr uint64_t storePages = L0C_BUFFER_OFFSET / (BLOCK_CUBE * S2_BASIC_BLOCK_L0);
    const uint64_t cOffset = BATCH_STORE ? (panel % storePages) * BLOCK_CUBE * S2_BASIC_BLOCK_L0 :
        (l0cBufIdx_ % DOUBLE_BUF_NUM) * L0C_BUFFER_OFFSET;
    WaitFlag<HardEvent::FIX_MTE1>(FIX_MTE1_EVENT + sSlot % DOUBLE_BUF_NUM);
    WaitFlag<HardEvent::M_MTE1>(M_MTE1_EVENT + firstSlot);
    WaitFlag<HardEvent::M_MTE1>(M_MTE1_EVENT + firstSlot + 1);
    if constexpr (FOUR_ROWS && BATCH_STORE) {
        // The transposed QK Fixpipe store already has weight-score B's ZN layout.
        LoadData2DParams sCopy;
        sCopy.startIndex = 0;
        sCopy.repeatTimes = keys / BLOCK_CUBE * reduction / BLOCK_CUBE;
        sCopy.srcStride = 1;
        sCopy.dstGap = 0;
        sCopy.ifTranspose = false;
        LoadData(l0b_.template ReinterpretCast<half>()[firstSlot * L0AB_BUFFER_OFFSET_FP16_16K],
                 sL1_[(sSlot % DOUBLE_BUF_NUM) * SL1_BUFFER_OFFSET], sCopy);
    } else {
        LoadSToL0b<!FOUR_ROWS, true, FOUR_ROWS>(firstSlot, keys, sSlot, 0);
    }
    if (panel == 0 && !B8QueryOperandsResident(runInfo)) {
        LoadWeightToL0a<true, FOUR_ROWS>(packedWeightBase + slice * LONGQ_PAIR_M, weightOffset);
    }
    if constexpr (!BATCH_STORE) {
        WaitFlag<HardEvent::FIX_M>(FIX_M_EVENT + l0cBufIdx_ % DOUBLE_BUF_NUM);
    } else if (panel % storePages == 0) {
        // Bank 0 holds scores for one store batch. Bank 1 always holds QK.
        WaitFlag<HardEvent::FIX_M>(FIX_M_EVENT);
    }
    SetFlag<HardEvent::MTE1_M>(MTE1_M_EVENT);
    WaitFlag<HardEvent::MTE1_M>(MTE1_M_EVENT);
    MmadParams params;
    params.m = BLOCK_CUBE;
    params.n = keys;
    params.k = reduction;
    params.cmatrixInitVal = true;
    params.cmatrixSource = false;
    Mmad(cL0_.template ReinterpretCast<float>()[cOffset],
         l0a_.template ReinterpretCast<half>()[weightOffset / sizeof(half)],
         l0b_.template ReinterpretCast<half>()[firstSlot * L0AB_BUFFER_OFFSET_FP16_16K], params);
    SetFlag<HardEvent::M_MTE1>(M_MTE1_EVENT + firstSlot);
    SetFlag<HardEvent::M_MTE1>(M_MTE1_EVENT + firstSlot + 1);

    if constexpr (!BATCH_STORE) {
        SetFlag<HardEvent::M_FIX>(M_FIX_EVENT);
        WaitFlag<HardEvent::M_FIX>(M_FIX_EVENT);
        AscendC::DataCopyCO12DstParams copy;
        copy.mSize = FOUR_ROWS ? LONGQ_PAIR_ROWS : 2;
        copy.nSize = keys;
        copy.srcStride = BLOCK_CUBE;
        copy.dstStride = constInfo_.s2BaseSize;
        copy.quantPre = QuantMode_t::NoQuant;
        copy.nz2ndEn = true;
        copy.reluPre = 0;
        AscendC::SetFixpipeNz2ndFlag(1, 1, constInfo_.s2BaseSize);
        const uint64_t scoreSlot = runInfo.loop & (ScoreSlotCount<QLIT>(constInfo_) - 1U);
        const uint64_t row = scoreSlot * LONGQ_PAIR_ROWS + slice * 2;
        AscendC::DataCopy(mm1ResGm_[row * copy.dstStride + panel * keys],
                          cL0_.template ReinterpretCast<float>()[cOffset], copy);
        SetFlag<HardEvent::FIX_M>(FIX_M_EVENT + l0cBufIdx_ % DOUBLE_BUF_NUM);
        ++l0cBufIdx_;
    }
}


template <typename QLIT>
__aicore__ inline void QLIMatmul<QLIT>::ProcessN128QkFourRows(uint64_t page, bool queryResident,
                                                               const QLICommon::RunInfo& runInfo)
{
    // Key A alternates between the second and fourth L0A banks.
    const uint64_t keySlot = page % DOUBLE_BUF_NUM;
    WaitFlag<HardEvent::MTE1_MTE2>(KEY_MTE1_MTE2_EVENT + keySlot);
    const uint64_t keyOffset = static_cast<uint64_t>(runInfo.s2Idx) * LONGQ_PAIR_WINDOW +
        page * S2_BASIC_BLOCK_L0;
    uint64_t l1Slot = keySlot;
    bool ready = false;
    if constexpr (FOUR_SCORE_SLOT_LAYOUT<QLIT>) {
        const uint64_t logicalPage = keyOffset / S2_BASIC_BLOCK_L0;
        if (logicalPage < PREFILL_CACHED_KEY_PAGES) {
            // These fields are otherwise used by the mutually exclusive
            // six-row Decode route. Cache state is private to this AIC.
            const uint64_t request = runInfo.bN2Idx + 1;
            if (decodeN256PreviousRequest_ != request) {
                decodeN256PreviousRequest_ = request;
                decodeN256PreviousWindow_ = 0;
            }
            l1Slot = DOUBLE_BUF_NUM + logicalPage;
            const uint64_t bit = 1ULL << logicalPage;
            ready = (decodeN256PreviousWindow_ & bit) != 0;
            decodeN256PreviousWindow_ |= bit;
        }
    }
    if (!ready) {
        KeyNd2NzForPA(S2_BASIC_BLOCK_L0, keyOffset, l1Slot, runInfo);
    }
    if (!ready || (page == 0 && runInfo.isFirstS2InnerLoop)) {
        // Query and packed weights are new for this group even on a key hit.
        SetFlag<HardEvent::MTE2_MTE1>(MTE2_MTE1_EVENT);
        WaitFlag<HardEvent::MTE2_MTE1>(MTE2_MTE1_EVENT);
    }
    WaitFlag<HardEvent::M_MTE1>(M_MTE1_EVENT + keySlot);
    constexpr uint64_t panel = 2 * LONGQ_PAIR_M;
    const uint64_t keyOffsetA = (1 + 2 * keySlot) * L0AB_BUFFER_OFFSET_S8_16K;
    if (page == 0) {
        // The two WS slots are disjoint from query B. A fallback or
        // a new query group invalidates the resident operand.
        if (runInfo.isFirstS2InnerLoop || !queryResident) {
            // Query B is reused throughout this window. Drain prior reads before
            // replacing it, including when the prior window used the fallback.
            SetFlag<HardEvent::M_MTE1>(L0A_DRAIN_M_MTE1_EVENT);
            WaitFlag<HardEvent::M_MTE1>(L0A_DRAIN_M_MTE1_EVENT);
            if (runInfo.isFirstS2InnerLoop && !splitB8Scores_) {
                // Preserve the original query A range for a later fallback in this group.
                LoadQueryToL0a(0, panel, panel, 0);
            }
            LoadData2DParams queryCopy;
            queryCopy.startIndex = 0;
            queryCopy.repeatTimes = panel / BLOCK_CUBE * D_BASIC_BLOCK / S8_BLOCK_CUBE;
            queryCopy.srcStride = 1;
            queryCopy.dstGap = 0;
            queryCopy.ifTranspose = false;
            LoadData(l0b_, queryL1_.template ReinterpretCast<K_T>()[
                (qwL1Mte2BufIdx_ % DOUBLE_BUF_NUM) * QUERY_BUFFER_OFFSET], queryCopy);
        }
        LoadB8KeyToL0a<true>(l1Slot, keyOffsetA);
    } else {
        LoadB8KeyToL0a<false>(l1Slot, keyOffsetA);
    }
    SetFlag<HardEvent::MTE1_MTE2>(KEY_MTE1_MTE2_EVENT + keySlot);
    WaitFlag<HardEvent::FIX_M>(FIX_M_EVENT + l0cBufIdx_ % DOUBLE_BUF_NUM);
    // Both operands contain INT8 and the dot products are exact INT32.
    // Reversing their order changes only the arrangement of the output.
    ComputeQk(panel, S2_BASIC_BLOCK_L0, keyOffsetA, 0);
    SetFlag<HardEvent::M_MTE1>(M_MTE1_EVENT + keySlot);
    FixpSToL1(2 * LONGQ_PAIR_M, S2_BASIC_BLOCK_L0);
    SetFlag<HardEvent::FIX_M>(FIX_M_EVENT + l0cBufIdx_ % DOUBLE_BUF_NUM);
    ++l0cBufIdx_;
    SetFlag<HardEvent::FIX_MTE1>(FIX_MTE1_EVENT + sL1BufIdx_ % DOUBLE_BUF_NUM);
    ++sL1BufIdx_;
}

template <typename QLIT>
__aicore__ inline void QLIMatmul<QLIT>::ComputeMm1N128FourRows(const QLICommon::RunInfo& runInfo, bool queryResident)
{
    if (runInfo.isFirstS2InnerLoop) {
        if (!splitB8Scores_) {
            WaitFlag<HardEvent::MTE1_MTE2>(QW_MTE1_MTE2_EVENT + qwL1Mte2BufIdx_ % DOUBLE_BUF_NUM);
            QueryNd2Nz(runInfo.actMBaseSize, runInfo);
        }
        WeightDmaCopy(runInfo.actMBaseSize, runInfo);
    }
    const uint64_t pages = GetS2PanelLoopCount(runInfo);
    constexpr uint64_t storePages = L0C_BUFFER_OFFSET / (BLOCK_CUBE * S2_BASIC_BLOCK_L0);
    const uint64_t initialL0cIndex = l0cBufIdx_;
#if !defined(__TILING_KEY__) || (__TILING_KEY__ == 1157825026ULL)
    if (splitB8Scores_ && runInfo.isFirstS2InnerLoop) {
        // The early QK fence covered query and key but preceded the packed-weight DMA.
        SetFlag<HardEvent::MTE2_MTE1>(MTE2_MTE1_EVENT);
        WaitFlag<HardEvent::MTE2_MTE1>(MTE2_MTE1_EVENT);
    } else
#endif
    {
        l0cBufIdx_ = 1;
        ProcessN128QkFourRows(0, queryResident, runInfo);
    }
    for (uint64_t page = 0; page < pages; ++page) {
        bool launchNextQk = page + 1 < pages;
#if !defined(__TILING_KEY__) || (__TILING_KEY__ == 1157825026ULL)
        // The uniform B8 route always has at least two pages in its first window.
        launchNextQk &= !(page == 0 && splitB8Scores_ && runInfo.isFirstS2InnerLoop);
#endif
        if (launchNextQk) {
            l0cBufIdx_ = 1;
            ProcessN128QkFourRows(page + 1, queryResident, runInfo);
        }
        const uint64_t sSlot = sL1BufIdx_ - (page + 1 < pages ? 2 : 1);
        ProcessN256WsPair<true, true>(page, 0, sSlot, runInfo);
        const uint64_t pendingPages = (page % storePages) + 1;
        if (pendingPages == storePages || page + 1 == pages) {
            SetFlag<HardEvent::M_FIX>(M_FIX_EVENT);
            WaitFlag<HardEvent::M_FIX>(M_FIX_EVENT);
            AscendC::DataCopyCO12DstParams copy;
            copy.mSize = LONGQ_PAIR_ROWS;
            copy.nSize = pendingPages * S2_BASIC_BLOCK_L0;
            copy.srcStride = BLOCK_CUBE;
            copy.dstStride = constInfo_.s2BaseSize;
            copy.quantPre = QuantMode_t::NoQuant;
            copy.nz2ndEn = true;
            copy.reluPre = 0;
            AscendC::SetFixpipeNz2ndFlag(1, 1, constInfo_.s2BaseSize);
            const uint64_t scoreSlot = runInfo.loop & (ScoreSlotCount<QLIT>(constInfo_) - 1U);
            const uint64_t start = (page + 1 - pendingPages) * S2_BASIC_BLOCK_L0;
            AscendC::DataCopy(mm1ResGm_[scoreSlot * LONGQ_PAIR_ROWS * copy.dstStride + start],
                              cL0_.template ReinterpretCast<float>(), copy);
            SetFlag<HardEvent::FIX_M>(FIX_M_EVENT);
            if constexpr (PAIRED_WS_LAYOUT<QLIT>) {
                if (page + 1 == storePages && splitB8Scores_ && SplitB8ScoreWindow<QLIT>(constInfo_, runInfo)) {
                    // The FIX-domain signal follows the first half-window's GM store.
                    // ProcessBaseBlock sends the second signal after the final store.
                    CrossCoreSetFlag<QLICommon::ConstInfo::FIA_SYNC_MODE2, PIPE_FIX>(B8_FIRST_HALF_READY);
                }
            }
        }
    }
    l0cBufIdx_ = initialL0cIndex + 2 * pages;
    if (runInfo.isLastS2InnerLoop) {
        SetFlag<HardEvent::MTE1_MTE2>(QW_MTE1_MTE2_EVENT + qwL1Mte2BufIdx_ % DOUBLE_BUF_NUM);
        ++qwL1Mte2BufIdx_;
    }
}

template <typename QLIT>
template <bool CAUSAL_TAIL>
__aicore__ inline void QLIMatmul<QLIT>::ComputeMm1N256(const QLICommon::RunInfo& runInfo)
{
    if (runInfo.isFirstS2InnerLoop) {
        WaitFlag<HardEvent::MTE1_MTE2>(QW_MTE1_MTE2_EVENT + qwL1Mte2BufIdx_ % DOUBLE_BUF_NUM);
        QueryNd2Nz(runInfo.actMBaseSize, runInfo);
        WeightDmaCopy(runInfo.actMBaseSize, runInfo);
    }

    // Keep WS one QK slice behind. Each reused S slot has already fed both WS reads,
    // since their Mmad and GM FIX precede the next QK-to-S FIX on the same FIX pipe.
    uint64_t sliceCount = 2 * (LONGQ_PAIR_WINDOW / LONGQ_PAIR_N);
    if constexpr (CAUSAL_TAIL) {
        // One N256 panel holds two 128-key pages and has two Q slices.
        // The rounded-up page is inside the real 16K cache. Vector masks it.
        sliceCount = 2 * CeilDiv(GetS2PanelLoopCount(runInfo), 2);
    }
    bool ranPaired = false;
    if constexpr (PAIRED_WS_LAYOUT<QLIT>) {
        if (PairedWsEnabled<QLIT>(constInfo_)) {
            ProcessN256Qk(0, 0, runInfo);
            for (uint64_t slice = 1; slice < sliceCount; ++slice) {
                ProcessN256Qk(slice / 2, slice % 2, runInfo);
                const uint64_t previous = slice - 1;
                ProcessN256WsPair(previous / 2, previous % 2, sL1BufIdx_ - 2, runInfo);
            }
            ProcessN256WsPair((sliceCount - 1) / 2, 1, sL1BufIdx_ - 1, runInfo);
            ranPaired = true;
        }
    }
    if (!ranPaired) {
        ProcessN256Qk(0, 0, runInfo);
        for (uint64_t slice = 1; slice < sliceCount; ++slice) {
            ProcessN256Qk(slice / 2, slice % 2, runInfo);
            const uint64_t previous = slice - 1;
            ProcessN256Ws(previous / 2, previous % 2, sL1BufIdx_ - 2, runInfo);
        }
        ProcessN256Ws((sliceCount - 1) / 2, 1, sL1BufIdx_ - 1, runInfo);
    }

    if (runInfo.isLastS2InnerLoop) {
        SetFlag<HardEvent::MTE1_MTE2>(QW_MTE1_MTE2_EVENT + qwL1Mte2BufIdx_ % DOUBLE_BUF_NUM);
        ++qwL1Mte2BufIdx_;
    }
}

template <typename QLIT>
__aicore__ inline void QLIMatmul<QLIT>::ProcessDecodeN256Qk(uint64_t panel, uint64_t slice, bool loadQw,
                                                    const QLICommon::RunInfo& runInfo)
{
    if (slice == 0) {
        // Both K L1 slots are one NZ matrix; both physical L0B slots stay live through all three slices.
        WaitFlag<HardEvent::MTE1_MTE2>(KEY_MTE1_MTE2_EVENT + 0);
        WaitFlag<HardEvent::MTE1_MTE2>(KEY_MTE1_MTE2_EVENT + 1);
        const uint64_t tileOffset = static_cast<uint64_t>(runInfo.s2Idx) * LONGQ_PAIR_WINDOW;
        KeyNd2NzForPA(LONGQ_PAIR_N, tileOffset + panel * LONGQ_PAIR_N, 0, runInfo);
        SetFlag<HardEvent::MTE2_MTE1>(MTE2_MTE1_EVENT);
        WaitFlag<HardEvent::MTE2_MTE1>(MTE2_MTE1_EVENT);
        if (loadQw) {
            for (uint64_t qSlice = 0; qSlice < RESIDENT_SLICES; ++qSlice) {
                LoadQueryToL0a(qSlice * LONGQ_PAIR_M, runInfo.actMBaseSize, LONGQ_PAIR_M,
                               qSlice * RESIDENT_Q_SLOT_BYTES);
            }
            for (uint64_t row = 0; row < RESIDENT_ROWS; ++row) {
                LoadWeightToL0a(row * RESIDENT_ROW_M, RESIDENT_W_BASE_BYTES + row * RESIDENT_W_ROW_BYTES);
            }
        }
        WaitFlag<HardEvent::M_MTE1>(M_MTE1_EVENT + 0);
        WaitFlag<HardEvent::M_MTE1>(M_MTE1_EVENT + 1);
        LoadKeyToL0b(LONGQ_PAIR_N, 0, 0);
        SetFlag<HardEvent::MTE1_MTE2>(KEY_MTE1_MTE2_EVENT + 0);
        SetFlag<HardEvent::MTE1_MTE2>(KEY_MTE1_MTE2_EVENT + 1);
    }

    l0cBufIdx_ = 0;
    const uint64_t qOffset = slice * RESIDENT_Q_SLOT_BYTES;
    WaitFlag<HardEvent::FIX_M>(FIX_M_EVENT + l0cBufIdx_ % DOUBLE_BUF_NUM);
    ComputeQk(LONGQ_PAIR_M, LONGQ_PAIR_N, qOffset, 0);
    if (slice + 1 == RESIDENT_SLICES) {
        SetFlag<HardEvent::M_MTE1>(M_MTE1_EVENT + 0);
        SetFlag<HardEvent::M_MTE1>(M_MTE1_EVENT + 1);
    }

    FixpSToL1<true>(LONGQ_PAIR_M, LONGQ_PAIR_N);
    SetFlag<HardEvent::FIX_M>(FIX_M_EVENT + l0cBufIdx_ % DOUBLE_BUF_NUM);
    ++l0cBufIdx_;
    SetFlag<HardEvent::FIX_MTE1>(FIX_MTE1_EVENT + sL1BufIdx_ % DOUBLE_BUF_NUM);
    ++sL1BufIdx_;
}

template <typename QLIT>
__aicore__ inline void QLIMatmul<QLIT>::ProcessDecodeN256Ws(uint64_t panel, uint64_t slice, uint64_t sSlot,
                                                    const QLICommon::RunInfo& runInfo)
{
    l0cBufIdx_ = 1;
    WaitFlag<HardEvent::FIX_MTE1>(FIX_MTE1_EVENT + sSlot % DOUBLE_BUF_NUM);
    WaitFlag<HardEvent::FIX_M>(FIX_M_EVENT + l0cBufIdx_ % DOUBLE_BUF_NUM);
    for (uint64_t row = 0; row < DECODE_ROWS_PER_SLICE; ++row) {
        const uint64_t slot = LONGQ_PAIR_FIRST_WS_SLOT + row;
        const uint64_t mOffset = row * RESIDENT_ROW_M;
        const uint64_t wOffset = RESIDENT_W_BASE_BYTES +
            (slice * DECODE_ROWS_PER_SLICE + row) * RESIDENT_W_ROW_BYTES;
        WaitFlag<HardEvent::M_MTE1>(M_MTE1_EVENT + slot);
        LoadSToL0b<true>(slot, LONGQ_PAIR_N, sSlot, mOffset);
        ComputeWs<true>(slot, LONGQ_PAIR_N, mOffset, wOffset);
        SetFlag<HardEvent::M_MTE1>(M_MTE1_EVENT + slot);
    }

    FixpResToGm<true>(DECODE_ROWS_PER_SLICE, LONGQ_PAIR_N, slice * DECODE_ROWS_PER_SLICE,
                       panel * LONGQ_PAIR_N, runInfo);
    SetFlag<HardEvent::FIX_M>(FIX_M_EVENT + l0cBufIdx_ % DOUBLE_BUF_NUM);
    ++l0cBufIdx_;
}

template <typename QLIT>
__aicore__ inline void QLIMatmul<QLIT>::ComputeMm1DecodeN256(const QLICommon::RunInfo& runInfo, bool loadQw)
{
    if (runInfo.isFirstS2InnerLoop) {
        WaitFlag<HardEvent::MTE1_MTE2>(QW_MTE1_MTE2_EVENT + qwL1Mte2BufIdx_ % DOUBLE_BUF_NUM);
        QueryNd2Nz(runInfo.actMBaseSize, runInfo);
        WeightDmaCopy(runInfo.actMBaseSize, runInfo);
    }

    // Keep WS one QK slice behind. Each reused S slot has already fed both WS reads,
    // since their Mmad and GM FIX precede the next QK-to-S FIX on the same FIX pipe.
    constexpr uint64_t sliceCount = RESIDENT_SLICES * (LONGQ_PAIR_WINDOW / LONGQ_PAIR_N);
    ProcessDecodeN256Qk(0, 0, loadQw, runInfo);
    for (uint64_t slice = 1; slice < sliceCount; ++slice) {
        ProcessDecodeN256Qk(slice / RESIDENT_SLICES, slice % RESIDENT_SLICES, false, runInfo);
        const uint64_t previous = slice - 1;
        ProcessDecodeN256Ws(previous / RESIDENT_SLICES, previous % RESIDENT_SLICES, sL1BufIdx_ - 2, runInfo);
    }
    ProcessDecodeN256Ws((sliceCount - 1) / RESIDENT_SLICES, RESIDENT_SLICES - 1, sL1BufIdx_ - 1, runInfo);

    if (runInfo.isLastS2InnerLoop) {
        SetFlag<HardEvent::MTE1_MTE2>(QW_MTE1_MTE2_EVENT + qwL1Mte2BufIdx_ % DOUBLE_BUF_NUM);
        ++qwL1Mte2BufIdx_;
    }
}

template <typename QLIT>
template <bool DECODE_TWO_ROW_SLICES, bool PREFETCH_K, bool RESIDENT_L0A, bool THREE_ROW_QK>
__aicore__ inline void QLIMatmul<QLIT>::ComputeMm1Tiles(const QLICommon::RunInfo& runInfo)
{
    if (runInfo.isFirstS2InnerLoop) {
        WaitFlag<HardEvent::MTE1_MTE2>(QW_MTE1_MTE2_EVENT + qwL1Mte2BufIdx_ % DOUBLE_BUF_NUM);
        QueryNd2Nz(runInfo.actMBaseSize, runInfo); // 256 * 128 // L1BasicBlock
        WeightDmaCopy(runInfo.actMBaseSize, runInfo);
    }
    int64_t loopIdx = 0;
    int64_t s2L0LoopCnt = DECODE_TWO_ROW_SLICES
        ? CeilDiv(runInfo.actualSingleProcessSInnerSize, S2_BASIC_BLOCK_L0)
        : GetS2PanelLoopCount(runInfo);
    static_assert(!THREE_ROW_QK || (DECODE_TWO_ROW_SLICES && RESIDENT_L0A));
    const int64_t rowsPerSlice =
        THREE_ROW_QK ? THREE_ROW_QK_ROWS : (DECODE_TWO_ROW_SLICES ? DECODE_ROWS_PER_SLICE : constInfo_.s1BaseSize / 2);
    const int64_t s1L0LoopCnt = QLICommon::CeilDiv<uint64_t>(runInfo.actMBaseSize / constInfo_.gSize,
                                                              rowsPerSlice);
    const int64_t sliceM = constInfo_.gSize * rowsPerSlice;
    constexpr uint32_t MAX_SLICES = DECODE_TWO_ROW_SLICES && !THREE_ROW_QK ? 3 : 2;
    int64_t s1gL1Offset[MAX_SLICES] = {0, sliceM};
    int64_t s1gL0RealSize[MAX_SLICES] = {
        s1L0LoopCnt > 1 ? sliceM : runInfo.actMBaseSize,
        runInfo.actMBaseSize - s1gL1Offset[1]};
    if constexpr (DECODE_TWO_ROW_SLICES && !THREE_ROW_QK) {
        if (s1L0LoopCnt == 3) {
            s1gL1Offset[2] = 2 * sliceM;
            s1gL0RealSize[1] = sliceM;
            s1gL0RealSize[2] = runInfo.actMBaseSize - s1gL1Offset[2];
        }
    }
    constexpr bool RELOAD_K_PER_SLICE = DECODE_TWO_ROW_SLICES && DECODE_RELOAD_K_PER_SLICE;
    MmInfo mmInfo[2];
    CalcMmInfo(mmInfo[loopIdx & 1], loopIdx, s1L0LoopCnt, mmInfo[(loopIdx + 1) & 1], runInfo);

    ProcessQk<RELOAD_K_PER_SLICE, PREFETCH_K, RESIDENT_L0A, THREE_ROW_QK>(s1gL0RealSize[mmInfo[loopIdx & 1].s1gL0LoopId % s1L0LoopCnt],
              s1gL1Offset[mmInfo[loopIdx & 1].s1gL0LoopId % s1L0LoopCnt], s1L0LoopCnt, mmInfo[loopIdx & 1], runInfo);

    SetFlag<HardEvent::FIX_MTE1>(FIX_MTE1_EVENT + sL1BufIdx_ % DOUBLE_BUF_NUM);
    sL1BufIdx_++;
    loopIdx++;

    while (loopIdx < s2L0LoopCnt * s1L0LoopCnt) {
        CalcMmInfo(mmInfo[loopIdx & 1], loopIdx, s1L0LoopCnt, mmInfo[(loopIdx + 1) & 1], runInfo);

        ProcessQk<RELOAD_K_PER_SLICE, PREFETCH_K, RESIDENT_L0A, THREE_ROW_QK>(s1gL0RealSize[mmInfo[loopIdx & 1].s1gL0LoopId % s1L0LoopCnt],
                  s1gL1Offset[mmInfo[loopIdx & 1].s1gL0LoopId % s1L0LoopCnt], s1L0LoopCnt, mmInfo[loopIdx & 1],
                  runInfo);

        SetFlag<HardEvent::FIX_MTE1>(FIX_MTE1_EVENT + sL1BufIdx_ % DOUBLE_BUF_NUM);
        sL1BufIdx_++;

        WaitFlag<HardEvent::FIX_MTE1>(FIX_MTE1_EVENT + sL1BufIdx_ % DOUBLE_BUF_NUM);

        ProcessWs<RESIDENT_L0A, THREE_ROW_QK>(s1gL0RealSize[mmInfo[(loopIdx + 1) & 1].s1gL0LoopId % s1L0LoopCnt],
                  s1gL1Offset[mmInfo[(loopIdx + 1) & 1].s1gL0LoopId % s1L0LoopCnt], sL1BufIdx_,
                  mmInfo[(loopIdx + 1) & 1], runInfo);
        loopIdx++;
    }

    WaitFlag<HardEvent::FIX_MTE1>(FIX_MTE1_EVENT + (sL1BufIdx_ + 1) % DOUBLE_BUF_NUM);

    ProcessWs<RESIDENT_L0A, THREE_ROW_QK>(s1gL0RealSize[mmInfo[(loopIdx + 1) & 1].s1gL0LoopId % s1L0LoopCnt],
              s1gL1Offset[mmInfo[(loopIdx + 1) & 1].s1gL0LoopId % s1L0LoopCnt], sL1BufIdx_ - 1,
              mmInfo[(loopIdx + 1) & 1], runInfo);

    if (runInfo.isLastS2InnerLoop) {
        SetFlag<HardEvent::MTE1_MTE2>(QW_MTE1_MTE2_EVENT + qwL1Mte2BufIdx_ % DOUBLE_BUF_NUM);
        qwL1Mte2BufIdx_++;
    }
}

template <typename QLIT>
__aicore__ inline void QLIMatmul<QLIT>::PrefetchKeyTile(uint64_t tileOffset, uint64_t keySlot,
                                                       const QLICommon::RunInfo& runInfo)
{
    if (tileOffset >= runInfo.actualSingleProcessSInnerSize) {
        return;
    }
    const uint64_t remainingRows = runInfo.actualSingleProcessSInnerSize - tileOffset;
    const uint64_t rows = remainingRows < S2_BASIC_BLOCK_L0 ? remainingRows : S2_BASIC_BLOCK_L0;
    WaitFlag<HardEvent::MTE1_MTE2>(KEY_MTE1_MTE2_EVENT + keySlot);
    KeyNd2NzForPA(rows, runInfo.s2Idx * constInfo_.s2BaseSize + tileOffset, keySlot, runInfo);
    SetFlag<HardEvent::MTE2_MTE1>(KEY_PREFETCH_MTE2_MTE1_EVENT + keySlot);
}

// blkNum, blkSize, N2, D
template <typename QLIT>
__aicore__ inline void QLIMatmul<QLIT>::KeyNd2NzForPA(uint64_t s2L1RealSize, uint64_t s2GmOffset, uint64_t keySlot,
                                                      const QLICommon::RunInfo& runInfo)
{
    uint64_t s2L1Offset = 0;
    while (s2L1Offset < s2L1RealSize) {
        uint64_t s2BlkId = (s2L1Offset + s2GmOffset) / constInfo_.kCacheBlockSize;
        uint64_t s2BlkOffset = (s2L1Offset + s2GmOffset) % constInfo_.kCacheBlockSize;
        uint64_t keyGmOffset =
            blkTableGm_.GetValue(runInfo.bIdx * constInfo_.maxBlockNumPerBatch + s2BlkId) * constInfo_.keyStride0 +
            s2BlkOffset * constInfo_.headDim;
        uint64_t s2Mte2Size = s2L1RealSize - s2L1Offset;
        s2Mte2Size = s2BlkOffset + s2Mte2Size >= constInfo_.kCacheBlockSize ? constInfo_.kCacheBlockSize - s2BlkOffset :
                                                                              s2Mte2Size;
        Nd2NzParams nd2nzPara;
        nd2nzPara.ndNum = 1;
        nd2nzPara.nValue = s2Mte2Size; // 行数
        nd2nzPara.dValue = constInfo_.headDim;
        nd2nzPara.srcDValue = constInfo_.headDim;
        nd2nzPara.dstNzC0Stride = CeilAlign(s2L1RealSize, (uint64_t)BLOCK_CUBE); // 对齐到16 单位block
        nd2nzPara.dstNzNStride = 1;
        nd2nzPara.srcNdMatrixStride = 0;
        nd2nzPara.dstNzMatrixStride = 0;
        DataCopy(keyL1_[keySlot * KEY_BUFFER_OFFSET + s2L1Offset * S8_BLOCK_CUBE],
                 keyGm_[keyGmOffset], nd2nzPara);

        s2L1Offset += s2Mte2Size;
    }
}

template <typename QLIT>
__aicore__ inline void QLIMatmul<QLIT>::KeyNd2Nz(uint64_t s2L1RealSize, const MmInfo& mmInfo,
                                                 const QLICommon::RunInfo& runInfo)
{
    uint64_t dStride = constInfo_.headDim;
    if constexpr (K_LAYOUT_T == LI_LAYOUT::BSND || K_LAYOUT_T == LI_LAYOUT::TND) {
        dStride = constInfo_.headDim * constInfo_.kHeadNum; // constInfo_.kHeadNum
    }
    Nd2NzParams nd2nzPara;
    nd2nzPara.ndNum = 1;
    nd2nzPara.nValue = s2L1RealSize; // 行数
    nd2nzPara.dValue = constInfo_.headDim;
    nd2nzPara.srcDValue = dStride;
    nd2nzPara.dstNzC0Stride = CeilAlign(s2L1RealSize, (uint64_t)BLOCK_CUBE); // 对齐到16 单位block
    nd2nzPara.dstNzNStride = 1;
    nd2nzPara.srcNdMatrixStride = 0;
    nd2nzPara.dstNzMatrixStride = 0;
    // 默认一块buf最多放两份
    DataCopy(keyL1_[(keyL1BufIdx_ % DOUBLE_BUF_NUM) * KEY_BUFFER_OFFSET],
             keyGm_[runInfo.tensorKeyOffset + mmInfo.s2GmOffset * constInfo_.headDim], nd2nzPara);
}

// batch, s1, g, 1
template <typename QLIT>
__aicore__ inline void QLIMatmul<QLIT>::WeightDmaCopy(uint64_t s1gL1RealSize, const QLICommon::RunInfo& runInfo)
{
    DataCopyParams copyInParams;
    copyInParams.blockCount = 1;
    copyInParams.blockLen = s1gL1RealSize;
    copyInParams.srcStride = 0;
    copyInParams.dstStride = 0;
    if constexpr (PAIRED_WS_LAYOUT<QLIT>) {
        if (PairedWsEnabled<QLIT>(constInfo_)) {
            const bool packedOnly = splitB8Scores_ && UseFourRowN128<QLIT>(constInfo_, runInfo);
            const uint64_t packedOffset = packedOnly ? LONGQ_PAIR_ROWS * RESIDENT_ROW_M * BLOCK_CUBE : 0;
            if (!packedOnly && s1gL1RealSize == LONGQ_PAIR_ROWS * RESIDENT_ROW_M) {
                // Fallbacks may consume the leading unpacked weights.
                copyInParams.blockLen *= 2;
            }
            DataCopy(weightL1_[(qwL1Mte2BufIdx_ % DOUBLE_BUF_NUM) * WEIGHT_BUFFER_OFFSET + packedOffset],
                     weightGm_[(runInfo.loop % DOUBLE_BUF_NUM) * WEIGHT_BUFFER_OFFSET + packedOffset], copyInParams);
            return;
        }
    }
    DataCopy(weightL1_[(qwL1Mte2BufIdx_ % DOUBLE_BUF_NUM) * WEIGHT_BUFFER_OFFSET],
             weightGm_[runInfo.loop % DOUBLE_BUF_NUM * BLOCK_CUBE * constInfo_.mBaseSize], copyInParams);
}

// batch, s1, n2, g, d
template <typename QLIT>
__aicore__ inline void QLIMatmul<QLIT>::QueryNd2Nz(uint64_t s1gL1RealSize, const QLICommon::RunInfo& runInfo)
{
    Nd2NzParams nd2nzPara;
    nd2nzPara.ndNum = 1;
    nd2nzPara.nValue = s1gL1RealSize; // 行数
    nd2nzPara.dValue = constInfo_.headDim;
    nd2nzPara.srcDValue = constInfo_.headDim;
    nd2nzPara.dstNzC0Stride = CeilAlign(s1gL1RealSize, (uint64_t)BLOCK_CUBE); // 对齐到16 单位block
    nd2nzPara.dstNzNStride = 1;
    nd2nzPara.srcNdMatrixStride = 0;
    nd2nzPara.dstNzMatrixStride = 0;
    // 默认一块buf最多放两份
    DataCopy(queryL1_[(qwL1Mte2BufIdx_ % DOUBLE_BUF_NUM) * QUERY_BUFFER_OFFSET], queryGm_[runInfo.tensorQueryOffset],
             nd2nzPara);
}

// s1g, d
template <typename QLIT>
template <bool SET_CONFIG>
__aicore__ inline void QLIMatmul<QLIT>::LoadB8KeyToL0a(uint64_t keySlot, uint64_t offset)
{
    LoadData3DParamsV2<Q_T> loadData3DParams;
    // SetFmatrixParams
    loadData3DParams.l1H = S2_BASIC_BLOCK_L0 / BLOCK_CUBE; // Hin=M1=8
    loadData3DParams.l1W = BLOCK_CUBE;                         // Win=M0
    loadData3DParams.channelSize = constInfo_.headDim;         // Cin=K

    loadData3DParams.padList[0] = 0;
    loadData3DParams.padList[1] = 0;
    loadData3DParams.padList[2] = 0;
    loadData3DParams.padList[3] = 255; // 尾部数据不影响滑窗的结果

    // SetLoadToA0Params
    loadData3DParams.mExtension = S2_BASIC_BLOCK_L0;      // M height维度目的
    loadData3DParams.kExtension = constInfo_.headDim; // K   width维度目的
    loadData3DParams.mStartPt = 0;
    loadData3DParams.kStartPt = 0;
    loadData3DParams.strideW = 1;
    loadData3DParams.strideH = 1;
    loadData3DParams.filterW = 1;
    loadData3DParams.filterSizeW = (1 >> 8) & 255;
    loadData3DParams.filterH = 1;
    loadData3DParams.filterSizeH = (1 >> 8) & 255;
    loadData3DParams.dilationFilterW = 1;
    loadData3DParams.dilationFilterH = 1;
    loadData3DParams.enTranspose = 0;
    loadData3DParams.fMatrixCtrl = 0;

    LoadData<Q_T, SET_CONFIG ? LOAD3DV2_CONFIG : KEEP_KEY_LOAD3D>(
        l0a_[offset / sizeof(Q_T)],
        keyL1_.template ReinterpretCast<Q_T>()[keySlot * KEY_BUFFER_OFFSET], loadData3DParams);
}

template <typename QLIT>
__aicore__ inline void QLIMatmul<QLIT>::LoadQueryToL0a(uint64_t s1gL1Offset, uint64_t s1gL1RealSize,
                                                       uint64_t s1gL0RealSize, uint64_t l0aByteOffset)
{
    LoadData3DParamsV2<Q_T> loadData3DParams;
    // SetFmatrixParams
    loadData3DParams.l1H = CeilDiv(s1gL1RealSize, BLOCK_CUBE); // Hin=M1=8
    loadData3DParams.l1W = BLOCK_CUBE;                         // Win=M0
    loadData3DParams.channelSize = constInfo_.headDim;         // Cin=K

    loadData3DParams.padList[0] = 0;
    loadData3DParams.padList[1] = 0;
    loadData3DParams.padList[2] = 0;
    loadData3DParams.padList[3] = 255; // 尾部数据不影响滑窗的结果

    // SetLoadToA0Params
    loadData3DParams.mExtension = s1gL0RealSize;      // M height维度目的
    loadData3DParams.kExtension = constInfo_.headDim; // K   width维度目的
    loadData3DParams.mStartPt = s1gL1Offset;
    loadData3DParams.kStartPt = 0;
    loadData3DParams.strideW = 1;
    loadData3DParams.strideH = 1;
    loadData3DParams.filterW = 1;
    loadData3DParams.filterSizeW = (1 >> 8) & 255;
    loadData3DParams.filterH = 1;
    loadData3DParams.filterSizeH = (1 >> 8) & 255;
    loadData3DParams.dilationFilterW = 1;
    loadData3DParams.dilationFilterH = 1;
    loadData3DParams.enTranspose = 0;
    loadData3DParams.fMatrixCtrl = 0;

    LoadData<Q_T, LOAD3DV2_CONFIG>(l0a_[l0aByteOffset / sizeof(Q_T)],
                                   queryL1_[(qwL1Mte2BufIdx_ % DOUBLE_BUF_NUM) * QUERY_BUFFER_OFFSET],
                                   loadData3DParams);
}

// s1, g, s2  -->  2 * 64* 128
template <typename QLIT>
template <bool N256, bool PAIRED, bool FOUR_ROWS>
__aicore__ inline void QLIMatmul<QLIT>::LoadSToL0b(uint64_t l0bSlot, uint64_t s2L0RealSize, uint64_t sL1BufIdx,
                                                   int64_t mStartPt)
{
    LoadData3DParamsV2<half> loadData3DParams;
    // SetFmatrixParams
    loadData3DParams.l1H = (N256 ? LONGQ_PAIR_M : S1G_BASIC_BLOCK_L0) / BLOCK_CUBE;
    loadData3DParams.l1W = BLOCK_CUBE;                                  // Win=M0
    loadData3DParams.channelSize = CeilAlign(s2L0RealSize, BLOCK_CUBE); // Cin=K

    loadData3DParams.padList[0] = 0;
    loadData3DParams.padList[1] = 0;
    loadData3DParams.padList[2] = 0;
    loadData3DParams.padList[3] = 255; // 尾部数据不影响滑窗的结果

    // SetLoadToA0Params
    loadData3DParams.mExtension = FOUR_ROWS ? 2 * LONGQ_PAIR_M :
        (PAIRED ? LONGQ_PAIR_M : constInfo_.gSize);                    // M height维度目的
    loadData3DParams.kExtension = CeilAlign(s2L0RealSize, BLOCK_CUBE); // K   width维度目的
    loadData3DParams.kStartPt = 0;
    loadData3DParams.strideW = 1;
    loadData3DParams.strideH = 1;
    loadData3DParams.filterW = 1;
    loadData3DParams.filterSizeW = (1 >> 8) & 255;
    loadData3DParams.filterH = 1;
    loadData3DParams.filterSizeH = (1 >> 8) & 255;
    loadData3DParams.dilationFilterW = 1;
    loadData3DParams.dilationFilterH = 1;
    loadData3DParams.enTranspose = 1;
    loadData3DParams.fMatrixCtrl = 0;

    loadData3DParams.mStartPt = mStartPt;
    LoadData<half, LOAD3DV2_CONFIG>(
        l0b_.template ReinterpretCast<half>()[(l0bSlot % L0AB_BUF_NUM) * L0AB_BUFFER_OFFSET_FP16_16K],
        sL1_[(sL1BufIdx % DOUBLE_BUF_NUM) * SL1_BUFFER_OFFSET], loadData3DParams);
}

// s1,g,1(16), 2,64,16
template <typename QLIT>
template <bool PAIRED, bool FOUR_ROWS>
__aicore__ inline void QLIMatmul<QLIT>::LoadWeightToL0a(uint64_t s1gL1Offset, uint64_t l0aByteOffset)
{
    LoadData2DParams loadData2DParams;
    loadData2DParams.startIndex = 0;
    loadData2DParams.repeatTimes = FOUR_ROWS ? 2 * LONGQ_PAIR_M / BLOCK_CUBE :
        (PAIRED ? LONGQ_PAIR_M / BLOCK_CUBE : CeilDiv(constInfo_.gSize, BLOCK_CUBE));
    loadData2DParams.srcStride = 1;
    loadData2DParams.dstGap = 0;
    loadData2DParams.ifTranspose = true;
    LoadData(l0a_.template ReinterpretCast<half>()[l0aByteOffset / sizeof(half)],
             weightL1_[(qwL1Mte2BufIdx_ % DOUBLE_BUF_NUM) * WEIGHT_BUFFER_OFFSET + s1gL1Offset * BLOCK_CUBE],
             loadData2DParams);
}

// s2, d -> 128,128
template <typename QLIT>
__aicore__ inline void QLIMatmul<QLIT>::LoadKeyToL0b(uint64_t s2L0RealSize, uint64_t keySlot, uint64_t l0bSlot)
{
    LoadData2DParams loadData2DParams;
    loadData2DParams.startIndex = 0;
    loadData2DParams.repeatTimes = CeilDiv(s2L0RealSize, BLOCK_CUBE) * CeilDiv(constInfo_.headDim, S8_BLOCK_CUBE);
    loadData2DParams.srcStride = 1;
    loadData2DParams.dstGap = 0;
    loadData2DParams.ifTranspose = false;
    LoadData(l0b_[(l0bSlot % L0AB_BUF_NUM) * L0AB_BUFFER_OFFSET_S8_16K],
             keyL1_[keySlot * KEY_BUFFER_OFFSET], loadData2DParams);
}

// A: s1,g,1(16) B: s1,g,s2  C: s1, 1(16), s2
template <typename QLIT>
template <bool DENSE_WS>
__aicore__ inline void QLIMatmul<QLIT>::ComputeWs(uint64_t l0bSlot, uint64_t s2L0RealSize, int64_t s1gOffset,
                                      uint64_t l0aByteOffset)
{
    SetFlag<HardEvent::MTE1_M>(MTE1_M_EVENT);
    WaitFlag<HardEvent::MTE1_M>(MTE1_M_EVENT);
    MmadParams mmadParams;
    mmadParams.m = BLOCK_CUBE;
    mmadParams.n = s2L0RealSize;
    mmadParams.k = constInfo_.gSize;
    mmadParams.cmatrixInitVal = true;
    mmadParams.cmatrixSource = false;
    const uint64_t wsRowOffset = DENSE_WS ? s1gOffset : (s1gOffset / constInfo_.gSize) * S1_L0C_OFFSET;
    Mmad(cL0_.template ReinterpretCast<float>()[(l0cBufIdx_ % DOUBLE_BUF_NUM) * L0C_BUFFER_OFFSET +
                                                wsRowOffset * S2_BASIC_BLOCK_L0],
         l0a_.template ReinterpretCast<half>()[l0aByteOffset / sizeof(half)],
         l0b_.template ReinterpretCast<half>()[(l0bSlot % L0AB_BUF_NUM) * L0AB_BUFFER_OFFSET_FP16_16K], mmadParams);
}

template <typename QLIT>
__aicore__ inline void QLIMatmul<QLIT>::ComputeQk(uint64_t s1gL0RealSize, uint64_t s2L0RealSize, uint64_t l0aByteOffset,
                                                  uint64_t l0bSlot)
{
    SetFlag<HardEvent::MTE1_M>(MTE1_M_EVENT);
    WaitFlag<HardEvent::MTE1_M>(MTE1_M_EVENT);

    MmadParams mmadParams;
    mmadParams.m = CeilAlign(s1gL0RealSize, BLOCK_CUBE);
    mmadParams.n = s2L0RealSize;
    mmadParams.k = constInfo_.headDim;
    mmadParams.cmatrixInitVal = true;
    mmadParams.cmatrixSource = false;
    Mmad(cL0_[(l0cBufIdx_ % DOUBLE_BUF_NUM) * L0C_BUFFER_OFFSET],
         l0a_[l0aByteOffset / sizeof(Q_T)],
         l0b_[(l0bSlot % L0AB_BUF_NUM) * L0AB_BUFFER_OFFSET_S8_16K], mmadParams);
    if ((mmadParams.m / 16) * (mmadParams.n / 16) < 10) {
        PipeBarrier<PIPE_M>();
    }
}

template <typename QLIT>
template <bool N256>
__aicore__ inline void QLIMatmul<QLIT>::FixpSToL1(uint64_t s1gL0RealSize, uint64_t s2L0RealSize)
{
    SetFlag<HardEvent::M_FIX>(M_FIX_EVENT);
    WaitFlag<HardEvent::M_FIX>(M_FIX_EVENT);
    DataCopyCO12DstParams params;
    params.mSize = CeilAlign(s1gL0RealSize, BLOCK_CUBE);
    params.nSize = CeilAlign(s2L0RealSize, BLOCK_CUBE);
    params.dstStride = N256 ? LONGQ_PAIR_M : S1G_BASIC_BLOCK_L0;
    params.srcStride = params.mSize;
    params.quantPre = QuantMode_t::DEQF16;
    params.reluPre = 1;
    params.channelSplit = 0;
    params.nz2ndEn = 0;
    SetFixpipePreQuantFlag(0x3a800000);
    DataCopy(sL1_[(sL1BufIdx_ % DOUBLE_BUF_NUM) * SL1_BUFFER_OFFSET],
             cL0_[(l0cBufIdx_ % DOUBLE_BUF_NUM) * L0C_BUFFER_OFFSET], params);
}

template <typename QLIT>
template <bool DENSE_WS>
__aicore__ inline void QLIMatmul<QLIT>::FixpResToGm(uint64_t s1L0RealCount, uint64_t s2L0RealSize, uint64_t s1GmOffset,
                                                    uint64_t s2GmOffset, const QLICommon::RunInfo& runInfo)
{
    SetFlag<HardEvent::M_FIX>(M_FIX_EVENT);
    WaitFlag<HardEvent::M_FIX>(M_FIX_EVENT);

    AscendC::DataCopyCO12DstParams intriParams;
    intriParams.mSize = 1;
    intriParams.nSize = s2L0RealSize;
    intriParams.dstStride = constInfo_.s2BaseSize;
    intriParams.srcStride = 16;
    // set mode according to dtype
    intriParams.quantPre = QuantMode_t::NoQuant;
    intriParams.nz2ndEn = true;
    intriParams.reluPre = 0;
    // Match the G32 WS Mmad destination spacing when the six-row route uses the dense layout.
    constexpr uint64_t srcNdStride = DENSE_WS ? RESIDENT_ROW_M * S2_BASIC_BLOCK_L0 / (BLOCK_CUBE * BLOCK_CUBE)
                                             : WS_FIXPIPE_SRC_ND_STRIDE;
    AscendC::SetFixpipeNz2ndFlag(s1L0RealCount, srcNdStride, constInfo_.s2BaseSize);
    if constexpr (FOUR_SCORE_SLOT_LAYOUT<QLIT>) {
        AscendC::DataCopy(mm1ResGm_[(runInfo.loop & (ScoreSlotCount<QLIT>(constInfo_) - 1U)) * constInfo_.mBaseSize / constInfo_.gSize * constInfo_.s2BaseSize +
                                    s1GmOffset * intriParams.dstStride + s2GmOffset],
                          cL0_.template ReinterpretCast<float>()[(l0cBufIdx_ % DOUBLE_BUF_NUM) * L0C_BUFFER_OFFSET],
                          intriParams);
    } else {
        AscendC::DataCopy(mm1ResGm_[(runInfo.loop % 2) * constInfo_.mBaseSize / constInfo_.gSize * constInfo_.s2BaseSize +
                                    s1GmOffset * intriParams.dstStride + s2GmOffset],
                          cL0_.template ReinterpretCast<float>()[(l0cBufIdx_ % DOUBLE_BUF_NUM) * L0C_BUFFER_OFFSET],
                          intriParams);
    }
}

template <typename QLIT>
__aicore__ inline void QLIMatmul<QLIT>::AllocEventID()
{
    SetFlag<HardEvent::MTE1_MTE2>(KEY_MTE1_MTE2_EVENT + 0);
    SetFlag<HardEvent::MTE1_MTE2>(KEY_MTE1_MTE2_EVENT + 1);
    SetFlag<HardEvent::MTE1_MTE2>(KEY_MTE1_MTE2_EVENT + 2);

    SetFlag<HardEvent::MTE1_MTE2>(QW_MTE1_MTE2_EVENT + 0);
    SetFlag<HardEvent::MTE1_MTE2>(QW_MTE1_MTE2_EVENT + 1);

    SetFlag<HardEvent::M_MTE1>(M_MTE1_EVENT + 0);
    SetFlag<HardEvent::M_MTE1>(M_MTE1_EVENT + 1);
    SetFlag<HardEvent::M_MTE1>(M_MTE1_EVENT + 2);
    SetFlag<HardEvent::M_MTE1>(M_MTE1_EVENT + 3);

    SetFlag<HardEvent::FIX_M>(FIX_M_EVENT + 0);
    SetFlag<HardEvent::FIX_M>(FIX_M_EVENT + 1);
}

template <typename QLIT>
__aicore__ inline void QLIMatmul<QLIT>::FreeEventID()
{
    WaitFlag<HardEvent::MTE1_MTE2>(KEY_MTE1_MTE2_EVENT + 0);
    WaitFlag<HardEvent::MTE1_MTE2>(KEY_MTE1_MTE2_EVENT + 1);
    WaitFlag<HardEvent::MTE1_MTE2>(KEY_MTE1_MTE2_EVENT + 2);

    WaitFlag<HardEvent::MTE1_MTE2>(QW_MTE1_MTE2_EVENT + 0);
    WaitFlag<HardEvent::MTE1_MTE2>(QW_MTE1_MTE2_EVENT + 1);

    WaitFlag<HardEvent::M_MTE1>(M_MTE1_EVENT + 0);
    WaitFlag<HardEvent::M_MTE1>(M_MTE1_EVENT + 1);
    WaitFlag<HardEvent::M_MTE1>(M_MTE1_EVENT + 2);
    WaitFlag<HardEvent::M_MTE1>(M_MTE1_EVENT + 3);

    WaitFlag<HardEvent::FIX_M>(FIX_M_EVENT + 0);
    WaitFlag<HardEvent::FIX_M>(FIX_M_EVENT + 1);
}
} // namespace QLIB8PrefillKernel
#endif
