/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QUANT_LIGHTNING_INDEXER_CUBE_BASE_H
#define QUANT_LIGHTNING_INDEXER_CUBE_BASE_H

#include "kernel_operator.h"
#include "kernel_operator_list_tensor_intf.h"
#include "kernel_tiling/kernel_tiling.h"
#include "lib/matmul_intf.h"
#include "lib/matrix/matmul/tiling.h"
#include "quant_lightning_indexer_common.h"

namespace QLIKernel {

using namespace AscendC;
using namespace QLICommon;

struct MmInfo {
    int64_t s2L0LoopId;
    int64_t s1gL0LoopId;
    int64_t s2L0RealSize;
    int64_t s2GmOffset;
};

template <typename QLIT>
class QLICubeBase {
public:
    using Q_T = typename QLIT::queryType;
    using K_T = typename QLIT::keyType;

    static constexpr IsResetLoad3dConfig LOAD3DV2_CONFIG = {true, true};
    static constexpr IsResetLoad3dConfig KEEP_KEY_LOAD3D = {false, false};
    static constexpr uint64_t DOUBLE_BUF_NUM = 2;
    static constexpr uint64_t L0AB_BUF_NUM = 4;
    static constexpr uint64_t KV8K_CACHE_PAGES = 20;

    static constexpr uint32_t KEY_MTE1_MTE2_EVENT = EVENT_ID2;
    static constexpr uint32_t QW_MTE1_MTE2_EVENT = EVENT_ID5;
    static constexpr uint32_t M_MTE1_EVENT = EVENT_ID3;
    static constexpr uint32_t L0A_DRAIN_M_MTE1_EVENT = EVENT_ID0;
    static constexpr uint32_t M_FIX_EVENT = EVENT_ID0;
    static constexpr uint32_t FIX_M_EVENT = EVENT_ID2;
    static constexpr uint32_t FIX_MTE1_EVENT = EVENT_ID4;
    static constexpr uint32_t MTE2_MTE1_EVENT = EVENT_ID2;
    static constexpr uint32_t QW_MTE2_MTE1_EVENT = EVENT_ID4;
    static constexpr uint32_t MTE1_M_EVENT = EVENT_ID2;

    static constexpr uint64_t S8_BLOCK_CUBE = 32;
    static constexpr uint64_t S1_L0C_OFFSET = 64;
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

    static constexpr uint64_t LONGQ_PAIR_WINDOW = 2048;
    static constexpr uint64_t LONGQ_PAIR_ROWS = 4;
    static constexpr uint64_t LONGQ_PAIR_M = 2 * RESIDENT_ROW_M;
    static constexpr uint64_t LONGQ_PAIR_N = 2 * S2_BASIC_BLOCK_L0;
    static constexpr uint64_t LONGQ_PAIR_FIRST_WS_SLOT = 2;
    static constexpr uint64_t WS_FIXPIPE_SRC_ND_STRIDE = 4 * S2_BASIC_BLOCK_L0 / BLOCK_CUBE;

    static_assert(RESIDENT_SLICE_M == LONGQ_PAIR_M);
    static_assert(LONGQ_PAIR_M * D_BASIC_BLOCK <= RESIDENT_Q_SLOT_BYTES);
    static_assert(RESIDENT_W_BASE_BYTES + RESIDENT_ROWS * RESIDENT_W_ROW_BYTES <= 4 * L0AB_BUFFER_OFFSET_S8_16K);
    static_assert(LONGQ_PAIR_N * D_BASIC_BLOCK == DOUBLE_BUF_NUM * KEY_BUFFER_OFFSET);
    static_assert(LONGQ_PAIR_N * D_BASIC_BLOCK == 2 * L0AB_BUFFER_OFFSET_S8_16K);
    static_assert(LONGQ_PAIR_M * LONGQ_PAIR_N == L0C_BUFFER_OFFSET);
    static_assert(LONGQ_PAIR_M * LONGQ_PAIR_N == SL1_BUFFER_OFFSET);
    static_assert(RESIDENT_ROW_M * LONGQ_PAIR_N * sizeof(half) == L0AB_BUFFER_OFFSET_S8_16K);
    static_assert(S1_L0C_OFFSET * S2_BASIC_BLOCK_L0 + BLOCK_CUBE * LONGQ_PAIR_N <= L0C_BUFFER_OFFSET);

    __aicore__ inline void InitBuffersBase(TPipe* pipe, uint64_t keySlotCount = DOUBLE_BUF_NUM)
    {
        pipe->InitBuffer(bufQL1_, DOUBLE_BUF_NUM * S1G_BASIC_BLOCK_L1 * D_BASIC_BLOCK * sizeof(Q_T));
        queryL1_ = bufQL1_.Get<Q_T>();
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

    __aicore__ inline void InitMm1GlobalTensor(const GlobalTensor<int32_t>& blkTableGm,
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

    __aicore__ inline void AllocEventID()
    {
        SetFlag<HardEvent::MTE1_MTE2>(KEY_MTE1_MTE2_EVENT + 0);
        SetFlag<HardEvent::MTE1_MTE2>(KEY_MTE1_MTE2_EVENT + 1);
        SetFlag<HardEvent::MTE1_MTE2>(QW_MTE1_MTE2_EVENT + 0);
        SetFlag<HardEvent::MTE1_MTE2>(QW_MTE1_MTE2_EVENT + 1);
        SetFlag<HardEvent::M_MTE1>(M_MTE1_EVENT + 0);
        SetFlag<HardEvent::M_MTE1>(M_MTE1_EVENT + 1);
        SetFlag<HardEvent::M_MTE1>(M_MTE1_EVENT + 2);
        SetFlag<HardEvent::M_MTE1>(M_MTE1_EVENT + 3);
        SetFlag<HardEvent::FIX_M>(FIX_M_EVENT + 0);
        SetFlag<HardEvent::FIX_M>(FIX_M_EVENT + 1);
    }

    __aicore__ inline void FreeEventID()
    {
        WaitFlag<HardEvent::MTE1_MTE2>(KEY_MTE1_MTE2_EVENT + 0);
        WaitFlag<HardEvent::MTE1_MTE2>(KEY_MTE1_MTE2_EVENT + 1);
        WaitFlag<HardEvent::MTE1_MTE2>(QW_MTE1_MTE2_EVENT + 0);
        WaitFlag<HardEvent::MTE1_MTE2>(QW_MTE1_MTE2_EVENT + 1);
        WaitFlag<HardEvent::M_MTE1>(M_MTE1_EVENT + 0);
        WaitFlag<HardEvent::M_MTE1>(M_MTE1_EVENT + 1);
        WaitFlag<HardEvent::M_MTE1>(M_MTE1_EVENT + 2);
        WaitFlag<HardEvent::M_MTE1>(M_MTE1_EVENT + 3);
        WaitFlag<HardEvent::FIX_M>(FIX_M_EVENT + 0);
        WaitFlag<HardEvent::FIX_M>(FIX_M_EVENT + 1);
    }

protected:
    __aicore__ inline void KeyNd2NzForPA(uint64_t s2L1RealSize, uint64_t s2GmOffset, uint64_t keySlot,
                                         const RunInfo& runInfo)
    {
        uint64_t s2L1Offset = 0;
        while (s2L1Offset < s2L1RealSize) {
            const uint64_t s2BlkId = (s2L1Offset + s2GmOffset) / constInfo_.kCacheBlockSize;
            const uint64_t s2BlkOffset = (s2L1Offset + s2GmOffset) % constInfo_.kCacheBlockSize;
            // Scalar GetValue avoids 16B alignment restrictions on odd block_table widths.
            const uint64_t physBlock = static_cast<uint64_t>(
                blkTableGm_.GetValue(static_cast<int64_t>(runInfo.bIdx) * constInfo_.maxBlockNumPerBatch + s2BlkId));
            const uint64_t keyGmOffset = physBlock * constInfo_.keyStride0 + s2BlkOffset * constInfo_.headDim;
            uint64_t s2Mte2Size = s2L1RealSize - s2L1Offset;
            if (s2BlkOffset + s2Mte2Size >= constInfo_.kCacheBlockSize) {
                s2Mte2Size = constInfo_.kCacheBlockSize - s2BlkOffset;
            }
            Nd2NzParams nd2nzPara;
            nd2nzPara.ndNum = 1;
            nd2nzPara.nValue = static_cast<uint16_t>(s2Mte2Size);
            nd2nzPara.dValue = static_cast<uint16_t>(constInfo_.headDim);
            nd2nzPara.srcDValue = static_cast<uint16_t>(constInfo_.headDim);
            nd2nzPara.dstNzC0Stride = static_cast<uint16_t>(CeilAlign(s2L1RealSize, static_cast<uint64_t>(BLOCK_CUBE)));
            nd2nzPara.dstNzNStride = 1;
            nd2nzPara.srcNdMatrixStride = 0;
            nd2nzPara.dstNzMatrixStride = 0;
            DataCopy(keyL1_[keySlot * KEY_BUFFER_OFFSET + s2L1Offset * S8_BLOCK_CUBE], keyGm_[keyGmOffset], nd2nzPara);
            s2L1Offset += s2Mte2Size;
        }
    }

    __aicore__ inline uint64_t ScoreSlotRows() const
    {
        return scoreSlotRows_ != 0 ? scoreSlotRows_ : (constInfo_.mBaseSize / constInfo_.gSize);
    }

    __aicore__ inline uint64_t WeightSlotM() const
    {
        return weightSlotM_ != 0 ? weightSlotM_ : constInfo_.mBaseSize;
    }

    __aicore__ inline void WeightDmaCopy(uint64_t s1gL1RealSize, const RunInfo& runInfo)
    {
        DataCopyParams copyInParams;
        copyInParams.blockCount = 1;
        copyInParams.blockLen = static_cast<uint16_t>(s1gL1RealSize);
        copyInParams.srcStride = 0;
        copyInParams.dstStride = 0;
        DataCopy(weightL1_[(qwL1Mte2BufIdx_ % DOUBLE_BUF_NUM) * WEIGHT_BUFFER_OFFSET],
                 weightGm_[(runInfo.loop % DOUBLE_BUF_NUM) * BLOCK_CUBE * WeightSlotM()], copyInParams);
    }

    __aicore__ inline void QueryNd2NzAt(uint64_t s1gL1RealSize, uint64_t dstByteOffset, uint64_t queryGmOffset)
    {
        Nd2NzParams nd2nzPara;
        nd2nzPara.ndNum = 1;
        nd2nzPara.nValue = static_cast<uint16_t>(s1gL1RealSize);
        nd2nzPara.dValue = static_cast<uint16_t>(constInfo_.headDim);
        nd2nzPara.srcDValue = static_cast<uint16_t>(constInfo_.headDim);
        nd2nzPara.dstNzC0Stride = static_cast<uint16_t>(CeilAlign(s1gL1RealSize, static_cast<uint64_t>(BLOCK_CUBE)));
        nd2nzPara.dstNzNStride = 1;
        nd2nzPara.srcNdMatrixStride = 0;
        nd2nzPara.dstNzMatrixStride = 0;
        DataCopy(queryL1_[(qwL1Mte2BufIdx_ % DOUBLE_BUF_NUM) * QUERY_BUFFER_OFFSET + dstByteOffset / sizeof(Q_T)],
                 queryGm_[queryGmOffset], nd2nzPara);
    }

    __aicore__ inline void QueryNd2Nz(uint64_t s1gL1RealSize, const RunInfo& runInfo)
    {
        QueryNd2NzAt(s1gL1RealSize, 0, runInfo.tensorQueryOffset);
    }

    __aicore__ inline void LoadQueryToL0a(uint64_t s1gL1Offset, uint64_t s1gL1RealSize, uint64_t s1gL0RealSize,
                                          uint64_t l0aByteOffset)
    {
        LoadData3DParamsV2<Q_T> p;
        p.l1H = static_cast<uint16_t>(CeilDiv(s1gL1RealSize, static_cast<uint64_t>(BLOCK_CUBE)));
        p.l1W = BLOCK_CUBE;
        p.channelSize = static_cast<uint16_t>(constInfo_.headDim);
        p.padList[0] = 0;
        p.padList[1] = 0;
        p.padList[2] = 0;
        p.padList[3] = 255;
        p.mExtension = static_cast<uint16_t>(s1gL0RealSize);
        p.kExtension = static_cast<uint16_t>(constInfo_.headDim);
        p.mStartPt = static_cast<uint16_t>(s1gL1Offset);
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
        LoadData<Q_T, LOAD3DV2_CONFIG>(l0a_[l0aByteOffset / sizeof(Q_T)],
                                       queryL1_[(qwL1Mte2BufIdx_ % DOUBLE_BUF_NUM) * QUERY_BUFFER_OFFSET], p);
    }

    template <bool SET_CONFIG>
    __aicore__ inline void LoadB8KeyToL0a(uint64_t keySlot, uint64_t offset)
    {
        LoadData3DParamsV2<Q_T> p;
        p.l1H = S2_BASIC_BLOCK_L0 / BLOCK_CUBE;
        p.l1W = BLOCK_CUBE;
        p.channelSize = static_cast<uint16_t>(constInfo_.headDim);
        p.padList[0] = 0;
        p.padList[1] = 0;
        p.padList[2] = 0;
        p.padList[3] = 255;
        p.mExtension = S2_BASIC_BLOCK_L0;
        p.kExtension = static_cast<uint16_t>(constInfo_.headDim);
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
        if constexpr (SET_CONFIG) {
            LoadData<Q_T, LOAD3DV2_CONFIG>(l0a_[offset / sizeof(Q_T)],
                                           keyL1_.template ReinterpretCast<Q_T>()[keySlot * KEY_BUFFER_OFFSET], p);
        } else {
            LoadData<Q_T, KEEP_KEY_LOAD3D>(l0a_[offset / sizeof(Q_T)],
                                           keyL1_.template ReinterpretCast<Q_T>()[keySlot * KEY_BUFFER_OFFSET], p);
        }
    }

    template <bool N256 = false>
    __aicore__ inline void LoadSToL0b(uint64_t l0bSlot, uint64_t s2L0RealSize, uint64_t sL1BufIdx, int64_t mStartPt)
    {
        LoadData3DParamsV2<half> p;
        p.l1H = (N256 ? LONGQ_PAIR_M : S1G_BASIC_BLOCK_L0) / BLOCK_CUBE;
        p.l1W = BLOCK_CUBE;
        p.channelSize = static_cast<uint16_t>(CeilAlign(s2L0RealSize, static_cast<uint64_t>(BLOCK_CUBE)));
        p.padList[0] = 0;
        p.padList[1] = 0;
        p.padList[2] = 0;
        p.padList[3] = 255;
        p.mExtension = static_cast<uint16_t>(constInfo_.gSize);
        p.kExtension = static_cast<uint16_t>(CeilAlign(s2L0RealSize, static_cast<uint64_t>(BLOCK_CUBE)));
        p.mStartPt = static_cast<uint16_t>(mStartPt);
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
        LoadData<half, LOAD3DV2_CONFIG>(
            l0b_.template ReinterpretCast<half>()[(l0bSlot % L0AB_BUF_NUM) * L0AB_BUFFER_OFFSET_FP16_16K],
            sL1_[(sL1BufIdx % DOUBLE_BUF_NUM) * SL1_BUFFER_OFFSET], p);
    }

    __aicore__ inline void LoadSToL0bPacked2RowTail(uint64_t l0bSlot, uint64_t s2L0RealSize, uint64_t sL1BufIdx)
    {
        LoadData3DParamsV2<half> p;
        p.l1H = S1G_BASIC_BLOCK_L0 / BLOCK_CUBE;
        p.l1W = BLOCK_CUBE;
        p.channelSize = static_cast<uint16_t>(CeilAlign(s2L0RealSize, static_cast<uint64_t>(BLOCK_CUBE)));
        p.padList[0] = 0;
        p.padList[1] = 0;
        p.padList[2] = 0;
        p.padList[3] = 255;
        p.mExtension = static_cast<uint16_t>(LONGQ_PAIR_M);
        p.kExtension = static_cast<uint16_t>(CeilAlign(s2L0RealSize, static_cast<uint64_t>(BLOCK_CUBE)));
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
        p.enTranspose = 1;
        p.fMatrixCtrl = 0;
        LoadData<half, LOAD3DV2_CONFIG>(
            l0b_.template ReinterpretCast<half>()[(l0bSlot % L0AB_BUF_NUM) * L0AB_BUFFER_OFFSET_FP16_16K],
            sL1_[(sL1BufIdx % DOUBLE_BUF_NUM) * SL1_BUFFER_OFFSET], p);
    }

    __aicore__ inline void LoadSToL0bPacked2RowN128(uint64_t l0bSlot, uint64_t sId)
    {
        LoadData3DParamsV2<half> p;
        p.l1H = LONGQ_PAIR_M / BLOCK_CUBE;
        p.l1W = BLOCK_CUBE;
        p.channelSize = static_cast<uint16_t>(S2_BASIC_BLOCK_L0);
        p.padList[0] = 0;
        p.padList[1] = 0;
        p.padList[2] = 0;
        p.padList[3] = 255;
        p.mExtension = static_cast<uint16_t>(LONGQ_PAIR_M);
        p.kExtension = static_cast<uint16_t>(S2_BASIC_BLOCK_L0);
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
        p.enTranspose = 1;
        p.fMatrixCtrl = 0;
        LoadData<half, LOAD3DV2_CONFIG>(
            l0b_.template ReinterpretCast<half>()[(l0bSlot % L0AB_BUF_NUM) * L0AB_BUFFER_OFFSET_FP16_16K],
            sL1_[sId * (SL1_BUFFER_OFFSET / 2)], p);
    }

    template <bool FOUR_ROWS = false>
    __aicore__ inline void LoadWeightToL0a(uint64_t s1gL1Offset, uint64_t l0aByteOffset)
    {
        LoadData2DParams p;
        p.startIndex = 0;
        p.repeatTimes = static_cast<uint8_t>(
            FOUR_ROWS ? (LONGQ_PAIR_ROWS * RESIDENT_ROW_M / BLOCK_CUBE)
                      : CeilDiv(constInfo_.gSize, static_cast<uint64_t>(BLOCK_CUBE)));
        p.srcStride = 1;
        p.dstGap = 0;
        p.ifTranspose = true;
        LoadData(l0a_.template ReinterpretCast<half>()[l0aByteOffset / sizeof(half)],
                 weightL1_[(qwL1Mte2BufIdx_ % DOUBLE_BUF_NUM) * WEIGHT_BUFFER_OFFSET + s1gL1Offset * BLOCK_CUBE], p);
    }

    __aicore__ inline void LoadWeightToL0aTwoRows(uint64_t s1gL1Offset, uint64_t l0aByteOffset)
    {
        LoadData2DParams p;
        p.startIndex = 0;
        p.repeatTimes = static_cast<uint8_t>(LONGQ_PAIR_M / BLOCK_CUBE);
        p.srcStride = 1;
        p.dstGap = 0;
        p.ifTranspose = true;
        LoadData(l0a_.template ReinterpretCast<half>()[l0aByteOffset / sizeof(half)],
                 weightL1_[(qwL1Mte2BufIdx_ % DOUBLE_BUF_NUM) * WEIGHT_BUFFER_OFFSET + s1gL1Offset * BLOCK_CUBE], p);
    }

    __aicore__ inline void LoadWeightToL0aSixRows(uint64_t l0aByteOffset)
    {
        LoadData2DParams p;
        p.startIndex = 0;
        p.repeatTimes = static_cast<uint8_t>(RESIDENT_ROWS * RESIDENT_ROW_M / BLOCK_CUBE);
        p.srcStride = 1;
        p.dstGap = 0;
        p.ifTranspose = true;
        LoadData(l0a_.template ReinterpretCast<half>()[l0aByteOffset / sizeof(half)],
                 weightL1_[(qwL1Mte2BufIdx_ % DOUBLE_BUF_NUM) * WEIGHT_BUFFER_OFFSET], p);
    }

    __aicore__ inline void LoadKeyToL0b(uint64_t s2L0RealSize, uint64_t keySlot, uint64_t l0bSlot)
    {
        LoadData2DParams p;
        p.startIndex = 0;
        p.repeatTimes = static_cast<uint8_t>(
            CeilDiv(s2L0RealSize, static_cast<uint64_t>(BLOCK_CUBE)) * CeilDiv(constInfo_.headDim, S8_BLOCK_CUBE));
        p.srcStride = 1;
        p.dstGap = 0;
        p.ifTranspose = false;
        LoadData(l0b_[(l0bSlot % L0AB_BUF_NUM) * L0AB_BUFFER_OFFSET_S8_16K], keyL1_[keySlot * KEY_BUFFER_OFFSET], p);
    }

    template <bool DENSE_WS>
    __aicore__ inline void ComputeWs(uint64_t l0bSlot, uint64_t s2L0RealSize, int64_t s1gOffset,
                                     uint64_t l0aByteOffset)
    {
        SetFlag<HardEvent::MTE1_M>(MTE1_M_EVENT);
        WaitFlag<HardEvent::MTE1_M>(MTE1_M_EVENT);
        MmadParams mmadParams;
        mmadParams.m = BLOCK_CUBE;
        mmadParams.n = static_cast<uint16_t>(s2L0RealSize);
        mmadParams.k = static_cast<uint16_t>(constInfo_.gSize);
        mmadParams.cmatrixInitVal = true;
        mmadParams.cmatrixSource = false;
        const uint64_t wsRowOffset =
            DENSE_WS ? static_cast<uint64_t>(s1gOffset) : (static_cast<uint64_t>(s1gOffset) / constInfo_.gSize) * S1_L0C_OFFSET;
        Mmad(cL0_.template ReinterpretCast<float>()[(l0cBufIdx_ % DOUBLE_BUF_NUM) * L0C_BUFFER_OFFSET +
                                                    wsRowOffset * S2_BASIC_BLOCK_L0],
             l0a_.template ReinterpretCast<half>()[l0aByteOffset / sizeof(half)],
             l0b_.template ReinterpretCast<half>()[(l0bSlot % L0AB_BUF_NUM) * L0AB_BUFFER_OFFSET_FP16_16K], mmadParams);
    }

    template <bool WAIT_MTE1 = true>
    __aicore__ inline void ComputeWsPacked2Row(uint64_t l0bSlot, uint64_t s2L0RealSize, uint64_t l0cElemOffset,
                                               uint64_t l0aByteOffset)
    {
        if constexpr (WAIT_MTE1) {
            SetFlag<HardEvent::MTE1_M>(MTE1_M_EVENT);
            WaitFlag<HardEvent::MTE1_M>(MTE1_M_EVENT);
        }
        MmadParams mmadParams;
        mmadParams.m = BLOCK_CUBE;
        mmadParams.n = static_cast<uint16_t>(s2L0RealSize);
        mmadParams.k = static_cast<uint16_t>(LONGQ_PAIR_M);
        mmadParams.cmatrixInitVal = true;
        mmadParams.cmatrixSource = false;
        Mmad(cL0_.template ReinterpretCast<float>()[l0cElemOffset],
             l0a_.template ReinterpretCast<half>()[l0aByteOffset / sizeof(half)],
             l0b_.template ReinterpretCast<half>()[(l0bSlot % L0AB_BUF_NUM) * L0AB_BUFFER_OFFSET_FP16_16K], mmadParams);
    }

    __aicore__ inline void ComputeQkN128NoWait(uint64_t l0aByteOffset, uint64_t l0bSlot, uint64_t cid)
    {
        MmadParams mmadParams;
        mmadParams.m = static_cast<uint16_t>(LONGQ_PAIR_M);
        mmadParams.n = static_cast<uint16_t>(S2_BASIC_BLOCK_L0);
        mmadParams.k = static_cast<uint16_t>(constInfo_.headDim);
        mmadParams.cmatrixInitVal = true;
        mmadParams.cmatrixSource = false;
        Mmad(cL0_[cid * (L0C_BUFFER_OFFSET / 2)], l0a_[l0aByteOffset / sizeof(Q_T)],
             l0b_[(l0bSlot % L0AB_BUF_NUM) * L0AB_BUFFER_OFFSET_S8_16K], mmadParams);
    }

    __aicore__ inline void ComputeQkNoWait(uint64_t s1gL0RealSize, uint64_t s2L0RealSize, uint64_t l0aByteOffset,
                                           uint64_t l0bSlot)
    {
        MmadParams mmadParams;
        mmadParams.m = static_cast<uint16_t>(CeilAlign(s1gL0RealSize, static_cast<uint64_t>(BLOCK_CUBE)));
        mmadParams.n = static_cast<uint16_t>(s2L0RealSize);
        mmadParams.k = static_cast<uint16_t>(constInfo_.headDim);
        mmadParams.cmatrixInitVal = true;
        mmadParams.cmatrixSource = false;
        Mmad(cL0_[(l0cBufIdx_ % DOUBLE_BUF_NUM) * L0C_BUFFER_OFFSET], l0a_[l0aByteOffset / sizeof(Q_T)],
             l0b_[(l0bSlot % L0AB_BUF_NUM) * L0AB_BUFFER_OFFSET_S8_16K], mmadParams);
        if ((mmadParams.m / 16) * (mmadParams.n / 16) < 10) {
            PipeBarrier<PIPE_M>();
        }
    }

    __aicore__ inline void ComputeQk(uint64_t s1gL0RealSize, uint64_t s2L0RealSize, uint64_t l0aByteOffset,
                                     uint64_t l0bSlot)
    {
        SetFlag<HardEvent::MTE1_M>(MTE1_M_EVENT);
        WaitFlag<HardEvent::MTE1_M>(MTE1_M_EVENT);
        ComputeQkNoWait(s1gL0RealSize, s2L0RealSize, l0aByteOffset, l0bSlot);
    }

    template <bool N256 = false>
    __aicore__ inline void FixpSToL1(uint64_t s1gL0RealSize, uint64_t s2L0RealSize)
    {
        SetFlag<HardEvent::M_FIX>(M_FIX_EVENT);
        WaitFlag<HardEvent::M_FIX>(M_FIX_EVENT);
        DataCopyCO12DstParams params;
        params.mSize = static_cast<uint16_t>(CeilAlign(s1gL0RealSize, static_cast<uint64_t>(BLOCK_CUBE)));
        params.nSize = static_cast<uint16_t>(CeilAlign(s2L0RealSize, static_cast<uint64_t>(BLOCK_CUBE)));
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

    __aicore__ inline void FixpSToL1N128NoWait(uint64_t sId, uint64_t cid)
    {
        DataCopyCO12DstParams params;
        params.mSize = static_cast<uint16_t>(LONGQ_PAIR_M);
        params.nSize = static_cast<uint16_t>(S2_BASIC_BLOCK_L0);
        params.dstStride = LONGQ_PAIR_M;
        params.srcStride = LONGQ_PAIR_M;
        params.quantPre = QuantMode_t::DEQF16;
        params.reluPre = 1;
        params.channelSplit = 0;
        params.nz2ndEn = 0;
        SetFixpipePreQuantFlag(0x3a800000);
        DataCopy(sL1_[sId * (SL1_BUFFER_OFFSET / 2)], cL0_[cid * (L0C_BUFFER_OFFSET / 2)], params);
    }

    template <bool DENSE_WS>
    __aicore__ inline void FixpResToGm(uint64_t s1L0RealCount, uint64_t s2L0RealSize, uint64_t s1GmOffset,
                                       uint64_t s2GmOffset, const RunInfo& runInfo)
    {
        SetFlag<HardEvent::M_FIX>(M_FIX_EVENT);
        WaitFlag<HardEvent::M_FIX>(M_FIX_EVENT);
        DataCopyCO12DstParams intriParams;
        intriParams.mSize = 1;
        intriParams.nSize = static_cast<uint16_t>(s2L0RealSize);
        intriParams.dstStride = constInfo_.s2BaseSize;
        intriParams.srcStride = 16;
        intriParams.quantPre = QuantMode_t::NoQuant;
        intriParams.nz2ndEn = true;
        intriParams.reluPre = 0;
        constexpr uint64_t srcNdStride =
            DENSE_WS ? (RESIDENT_ROW_M * S2_BASIC_BLOCK_L0 / (BLOCK_CUBE * BLOCK_CUBE)) : WS_FIXPIPE_SRC_ND_STRIDE;
        SetFixpipeNz2ndFlag(static_cast<uint16_t>(s1L0RealCount), static_cast<uint16_t>(srcNdStride),
                            static_cast<uint16_t>(constInfo_.s2BaseSize));
        DataCopy(mm1ResGm_[(runInfo.loop & scoreRingMask_) * ScoreSlotRows() * constInfo_.s2BaseSize +
                           s1GmOffset * intriParams.dstStride + s2GmOffset],
                 cL0_.template ReinterpretCast<float>()[(l0cBufIdx_ % DOUBLE_BUF_NUM) * L0C_BUFFER_OFFSET],
                 intriParams);
    }

    __aicore__ inline void FixpResToGmPackedPageNoWait(uint64_t cBank, uint64_t s2GmOffset, const RunInfo& runInfo)
    {
        constexpr uint64_t sliceElems = BLOCK_CUBE * S2_BASIC_BLOCK_L0;
        constexpr uint64_t bankElems = RESIDENT_SLICES * sliceElems;
        DataCopyCO12DstParams intriParams;
        intriParams.mSize = static_cast<uint16_t>(DECODE_ROWS_PER_SLICE);
        intriParams.nSize = static_cast<uint16_t>(S2_BASIC_BLOCK_L0);
        intriParams.dstStride = constInfo_.s2BaseSize;
        intriParams.srcStride = BLOCK_CUBE;
        intriParams.quantPre = QuantMode_t::NoQuant;
        intriParams.nz2ndEn = true;
        intriParams.reluPre = 0;
        constexpr uint16_t srcNdStride = static_cast<uint16_t>(sliceElems / (BLOCK_CUBE * BLOCK_CUBE));
        SetFixpipeNz2ndFlag(static_cast<uint16_t>(RESIDENT_SLICES), srcNdStride,
                            static_cast<uint16_t>(DECODE_ROWS_PER_SLICE * constInfo_.s2BaseSize));
        DataCopy(mm1ResGm_[(runInfo.loop & scoreRingMask_) * ScoreSlotRows() * constInfo_.s2BaseSize + s2GmOffset],
                 cL0_.template ReinterpretCast<float>()[L0C_BUFFER_OFFSET + cBank * bankElems], intriParams);
    }

    __aicore__ inline void FixpResToGmPackedSlice(uint64_t s2L0RealSize, uint64_t s1GmOffset, uint64_t s2GmOffset,
                                                  const RunInfo& runInfo)
    {
        SetFlag<HardEvent::M_FIX>(M_FIX_EVENT);
        WaitFlag<HardEvent::M_FIX>(M_FIX_EVENT);
        DataCopyCO12DstParams intriParams;
        intriParams.mSize = static_cast<uint16_t>(DECODE_ROWS_PER_SLICE);
        intriParams.nSize = static_cast<uint16_t>(s2L0RealSize);
        intriParams.dstStride = constInfo_.s2BaseSize;
        intriParams.srcStride = BLOCK_CUBE;
        intriParams.quantPre = QuantMode_t::NoQuant;
        intriParams.nz2ndEn = true;
        intriParams.reluPre = 0;
        SetFixpipeNz2ndFlag(1, 1, static_cast<uint16_t>(constInfo_.s2BaseSize));
        DataCopy(mm1ResGm_[(runInfo.loop & scoreRingMask_) * ScoreSlotRows() * constInfo_.s2BaseSize +
                           s1GmOffset * intriParams.dstStride + s2GmOffset],
                 cL0_.template ReinterpretCast<float>()[(l0cBufIdx_ % DOUBLE_BUF_NUM) * L0C_BUFFER_OFFSET],
                 intriParams);
    }

    __aicore__ inline void CalcMmInfo(MmInfo& mmInfo, uint64_t loopIdx, uint64_t s1L0LoopCnt, const MmInfo& lastMmInfo,
                                      const RunInfo& runInfo)
    {
        mmInfo.s2L0LoopId = static_cast<int64_t>(loopIdx / s1L0LoopCnt);
        mmInfo.s1gL0LoopId = static_cast<int64_t>(loopIdx % s1L0LoopCnt);
        if (mmInfo.s1gL0LoopId == 0) {
            mmInfo.s2GmOffset = mmInfo.s2L0LoopId * static_cast<int64_t>(S2_BASIC_BLOCK_L0);
            const uint64_t rem = runInfo.actualSingleProcessSInnerSize - static_cast<uint64_t>(mmInfo.s2GmOffset);
            mmInfo.s2L0RealSize = static_cast<int64_t>(rem < S2_BASIC_BLOCK_L0 ? rem : S2_BASIC_BLOCK_L0);
        } else {
            mmInfo.s2L0RealSize = lastMmInfo.s2L0RealSize;
        }
    }

    template <uint64_t MIN_LONG_QUERY>
    __aicore__ inline uint64_t GetCausalPanelCount(const RunInfo& runInfo) const
    {
        const uint64_t physicalWidth = runInfo.actualSingleProcessSInnerSize;
        const uint64_t physicalPanelCount = CeilDiv(physicalWidth, S2_BASIC_BLOCK_L0);
        if (constInfo_.attenMaskFlag && constInfo_.kCacheBlockSize == S2_BASIC_BLOCK_L0 &&
            runInfo.actS1Size >= MIN_LONG_QUERY && runInfo.actS2Size >= runInfo.actS1Size) {
            const uint64_t queryEnd =
                static_cast<uint64_t>(runInfo.gS1Idx) * constInfo_.s1BaseSize + runInfo.actMBaseSize / constInfo_.gSize;
            const uint64_t maxVisible = runInfo.actS2Size - runInfo.actS1Size + queryEnd;
            const uint64_t tileStart = static_cast<uint64_t>(runInfo.s2Idx) * constInfo_.s2BaseSize;
            if (tileStart < maxVisible && maxVisible - tileStart <= constInfo_.s2BaseSize) {
                const uint64_t visiblePanelCount = CeilDiv(maxVisible - tileStart, S2_BASIC_BLOCK_L0);
                return Min(physicalPanelCount, visiblePanelCount);
            }
        }
        return physicalPanelCount;
    }

    // ---- Shared Compute Engine 1: General N128 tile loop (Baseline / Tail fallback) ----
    __aicore__ inline void ProcessQkTile(uint64_t s1gL0RealSize, uint64_t s1gL1Offset, uint64_t s1L0LoopCnt,
                                         const MmInfo& mmInfo, const RunInfo& runInfo)
    {
        const uint64_t kBufSlot = keyL1BufIdx_ % DOUBLE_BUF_NUM;
        if (mmInfo.s1gL0LoopId == 0) {
            WaitFlag<HardEvent::MTE1_MTE2>(KEY_MTE1_MTE2_EVENT + kBufSlot);
            KeyNd2NzForPA(static_cast<uint64_t>(mmInfo.s2L0RealSize),
                          static_cast<uint64_t>(runInfo.s2Idx) * constInfo_.s2BaseSize +
                              static_cast<uint64_t>(mmInfo.s2GmOffset),
                          kBufSlot, runInfo);
            SetFlag<HardEvent::MTE2_MTE1>(MTE2_MTE1_EVENT);
            WaitFlag<HardEvent::MTE2_MTE1>(MTE2_MTE1_EVENT);
        }
        WaitFlag<HardEvent::M_MTE1>(M_MTE1_EVENT + l0BufIdx_ % L0AB_BUF_NUM);
        const uint64_t l0aByteOffset = (l0BufIdx_ % L0AB_BUF_NUM) * L0AB_BUFFER_OFFSET_S8_16K * sizeof(Q_T);
        LoadQueryToL0a(s1gL1Offset, runInfo.actMBaseSize, s1gL0RealSize, l0aByteOffset);
        LoadKeyToL0b(static_cast<uint64_t>(mmInfo.s2L0RealSize), kBufSlot, l0BufIdx_);
        if (static_cast<uint64_t>(mmInfo.s1gL0LoopId) + 1 >= s1L0LoopCnt) {
            SetFlag<HardEvent::MTE1_MTE2>(KEY_MTE1_MTE2_EVENT + kBufSlot);
            ++keyL1BufIdx_;
        }
        WaitFlag<HardEvent::FIX_M>(FIX_M_EVENT + l0cBufIdx_ % DOUBLE_BUF_NUM);
        ComputeQk(s1gL0RealSize, static_cast<uint64_t>(mmInfo.s2L0RealSize), l0aByteOffset, l0BufIdx_);
        SetFlag<HardEvent::M_MTE1>(M_MTE1_EVENT + l0BufIdx_ % L0AB_BUF_NUM);
        FixpSToL1<false>(s1gL0RealSize, static_cast<uint64_t>(mmInfo.s2L0RealSize));
        SetFlag<HardEvent::FIX_M>(FIX_M_EVENT + l0cBufIdx_ % DOUBLE_BUF_NUM);
        ++l0BufIdx_;
        ++l0cBufIdx_;
    }

    __aicore__ inline void ProcessWsTile(uint64_t s1gL0RealSize, uint64_t s1gL1Offset, uint64_t sL1BufIdx,
                                         const MmInfo& mmInfo, const RunInfo& runInfo, bool packTwoRows = false)
    {
        WaitFlag<HardEvent::FIX_M>(FIX_M_EVENT + l0cBufIdx_ % DOUBLE_BUF_NUM);
        if (packTwoRows && s1gL0RealSize == LONGQ_PAIR_M) {
            WaitFlag<HardEvent::M_MTE1>(M_MTE1_EVENT + l0BufIdx_ % L0AB_BUF_NUM);
            LoadSToL0bPacked2RowTail(l0BufIdx_, static_cast<uint64_t>(mmInfo.s2L0RealSize), sL1BufIdx);
            const uint64_t l0aByteOffset = (l0BufIdx_ % L0AB_BUF_NUM) * L0AB_BUFFER_OFFSET_S8_16K;
            LoadWeightToL0aTwoRows(s1gL1Offset, l0aByteOffset);
            ComputeWsPacked2Row<true>(l0BufIdx_, static_cast<uint64_t>(mmInfo.s2L0RealSize),
                                      (l0cBufIdx_ % DOUBLE_BUF_NUM) * L0C_BUFFER_OFFSET, l0aByteOffset);
            SetFlag<HardEvent::M_MTE1>(M_MTE1_EVENT + l0BufIdx_ % L0AB_BUF_NUM);
            ++l0BufIdx_;
            FixpResToGmPackedSlice(static_cast<uint64_t>(mmInfo.s2L0RealSize), s1gL1Offset / constInfo_.gSize,
                                   static_cast<uint64_t>(mmInfo.s2L0LoopId) * S2_BASIC_BLOCK_L0, runInfo);
        } else {
            for (int64_t s1gOffset = 0; s1gOffset < static_cast<int64_t>(s1gL0RealSize);
                 s1gOffset += static_cast<int64_t>(constInfo_.gSize)) {
                WaitFlag<HardEvent::M_MTE1>(M_MTE1_EVENT + l0BufIdx_ % L0AB_BUF_NUM);
                LoadSToL0b<false>(l0BufIdx_, static_cast<uint64_t>(mmInfo.s2L0RealSize), sL1BufIdx, s1gOffset);
                const uint64_t l0aByteOffset = (l0BufIdx_ % L0AB_BUF_NUM) * L0AB_BUFFER_OFFSET_S8_16K;
                LoadWeightToL0a<false>(s1gL1Offset + static_cast<uint64_t>(s1gOffset), l0aByteOffset);
                ComputeWs<false>(l0BufIdx_, static_cast<uint64_t>(mmInfo.s2L0RealSize), s1gOffset, l0aByteOffset);
                SetFlag<HardEvent::M_MTE1>(M_MTE1_EVENT + l0BufIdx_ % L0AB_BUF_NUM);
                ++l0BufIdx_;
            }
            FixpResToGm<false>(s1gL0RealSize / constInfo_.gSize, static_cast<uint64_t>(mmInfo.s2L0RealSize),
                               s1gL1Offset / constInfo_.gSize,
                               static_cast<uint64_t>(mmInfo.s2L0LoopId) * S2_BASIC_BLOCK_L0, runInfo);
        }
        SetFlag<HardEvent::FIX_M>(FIX_M_EVENT + l0cBufIdx_ % DOUBLE_BUF_NUM);
        ++l0cBufIdx_;
    }

    template <bool DECODE_TWO_ROW_SLICES, uint64_t TRIM_MIN_LONG_QUERY = 0>
    __aicore__ inline void ComputeMm1Tiles(const RunInfo& runInfo, bool packTwoRows = false)
    {
        if (runInfo.isFirstS2InnerLoop) {
            WaitFlag<HardEvent::MTE1_MTE2>(QW_MTE1_MTE2_EVENT + qwL1Mte2BufIdx_ % DOUBLE_BUF_NUM);
            QueryNd2Nz(runInfo.actMBaseSize, runInfo);
            WeightDmaCopy(runInfo.actMBaseSize, runInfo);
        }
        uint64_t loopIdx = 0;
        const uint64_t s2L0LoopCnt = (!DECODE_TWO_ROW_SLICES && TRIM_MIN_LONG_QUERY > 0)
                                         ? GetCausalPanelCount<TRIM_MIN_LONG_QUERY>(runInfo)
                                         : CeilDiv(static_cast<uint64_t>(runInfo.actualSingleProcessSInnerSize),
                                                   S2_BASIC_BLOCK_L0);
        const uint64_t rowsPerSlice =
            DECODE_TWO_ROW_SLICES ? static_cast<uint64_t>(DECODE_ROWS_PER_SLICE) : (constInfo_.s1BaseSize / 2);
        const uint64_t s1L0LoopCnt = CeilDiv(static_cast<uint64_t>(runInfo.actMBaseSize) / constInfo_.gSize, rowsPerSlice);
        const uint64_t sliceM = constInfo_.gSize * rowsPerSlice;
        constexpr uint32_t MAX_SLICES = DECODE_TWO_ROW_SLICES ? 3 : 2;
        uint64_t s1gL1Offset[MAX_SLICES] = {0, sliceM};
        uint64_t s1gL0RealSize[MAX_SLICES] = {s1L0LoopCnt > 1 ? sliceM : runInfo.actMBaseSize,
                                              runInfo.actMBaseSize - s1gL1Offset[1]};
        if constexpr (DECODE_TWO_ROW_SLICES) {
            if (s1L0LoopCnt == 3) {
                s1gL1Offset[2] = 2 * sliceM;
                s1gL0RealSize[1] = sliceM;
                s1gL0RealSize[2] = runInfo.actMBaseSize - s1gL1Offset[2];
            }
        }
        MmInfo mmInfo[2];
        CalcMmInfo(mmInfo[0], 0, s1L0LoopCnt, mmInfo[1], runInfo);
        ProcessQkTile(s1gL0RealSize[mmInfo[0].s1gL0LoopId % s1L0LoopCnt],
                      s1gL1Offset[mmInfo[0].s1gL0LoopId % s1L0LoopCnt], s1L0LoopCnt, mmInfo[0], runInfo);
        SetFlag<HardEvent::FIX_MTE1>(FIX_MTE1_EVENT + sL1BufIdx_ % DOUBLE_BUF_NUM);
        ++sL1BufIdx_;
        ++loopIdx;

        while (loopIdx < s2L0LoopCnt * s1L0LoopCnt) {
            CalcMmInfo(mmInfo[loopIdx & 1], loopIdx, s1L0LoopCnt, mmInfo[(loopIdx + 1) & 1], runInfo);
            ProcessQkTile(s1gL0RealSize[mmInfo[loopIdx & 1].s1gL0LoopId % s1L0LoopCnt],
                          s1gL1Offset[mmInfo[loopIdx & 1].s1gL0LoopId % s1L0LoopCnt], s1L0LoopCnt, mmInfo[loopIdx & 1],
                          runInfo);
            SetFlag<HardEvent::FIX_MTE1>(FIX_MTE1_EVENT + sL1BufIdx_ % DOUBLE_BUF_NUM);
            ++sL1BufIdx_;
            WaitFlag<HardEvent::FIX_MTE1>(FIX_MTE1_EVENT + sL1BufIdx_ % DOUBLE_BUF_NUM);
            ProcessWsTile(s1gL0RealSize[mmInfo[(loopIdx + 1) & 1].s1gL0LoopId % s1L0LoopCnt],
                          s1gL1Offset[mmInfo[(loopIdx + 1) & 1].s1gL0LoopId % s1L0LoopCnt], sL1BufIdx_,
                          mmInfo[(loopIdx + 1) & 1], runInfo, packTwoRows);
            ++loopIdx;
        }
        WaitFlag<HardEvent::FIX_MTE1>(FIX_MTE1_EVENT + (sL1BufIdx_ + 1) % DOUBLE_BUF_NUM);
        ProcessWsTile(s1gL0RealSize[mmInfo[(loopIdx + 1) & 1].s1gL0LoopId % s1L0LoopCnt],
                      s1gL1Offset[mmInfo[(loopIdx + 1) & 1].s1gL0LoopId % s1L0LoopCnt], sL1BufIdx_ - 1,
                      mmInfo[(loopIdx + 1) & 1], runInfo, packTwoRows);
        if (runInfo.isLastS2InnerLoop) {
            SetFlag<HardEvent::MTE1_MTE2>(QW_MTE1_MTE2_EVENT + qwL1Mte2BufIdx_ % DOUBLE_BUF_NUM);
            ++qwL1Mte2BufIdx_;
        }
    }

    // ---- Shared Compute Engine 2: 4-row Dynamic N256 (b1long <131K, seed_four, prefill) ----
    __aicore__ inline void ProcessN256Qk(uint64_t panel, uint64_t slice, const RunInfo& runInfo)
    {
        if (slice == 0) {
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
        if (panel == 0) {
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

    __aicore__ inline void ProcessN256Ws(uint64_t panel, uint64_t slice, uint64_t sSlot, const RunInfo& runInfo)
    {
        WaitFlag<HardEvent::FIX_MTE1>(FIX_MTE1_EVENT + sSlot % DOUBLE_BUF_NUM);
        WaitFlag<HardEvent::FIX_M>(FIX_M_EVENT + l0cBufIdx_ % DOUBLE_BUF_NUM);
        for (uint64_t row = 0; row < 2; ++row) {
            const uint64_t slot = LONGQ_PAIR_FIRST_WS_SLOT + row;
            const uint64_t mOffset = row * RESIDENT_ROW_M;
            constexpr uint64_t weightSliceBytes = 16 * 64 * sizeof(int8_t);
            const uint64_t wOffset = slot * L0AB_BUFFER_OFFSET_S8_16K + slice * weightSliceBytes;
            WaitFlag<HardEvent::M_MTE1>(M_MTE1_EVENT + slot);
            LoadSToL0b<true>(slot, LONGQ_PAIR_N, sSlot, static_cast<int64_t>(mOffset));
            if (panel == 0) {
                LoadWeightToL0a<false>(slice * LONGQ_PAIR_M + mOffset, wOffset);
            }
            ComputeWs<false>(slot, LONGQ_PAIR_N, static_cast<int64_t>(mOffset), wOffset);
            SetFlag<HardEvent::M_MTE1>(M_MTE1_EVENT + slot);
        }
        FixpResToGm<false>(2, LONGQ_PAIR_N, slice * 2, panel * LONGQ_PAIR_N, runInfo);
        SetFlag<HardEvent::FIX_M>(FIX_M_EVENT + l0cBufIdx_ % DOUBLE_BUF_NUM);
        ++l0cBufIdx_;
    }

    __aicore__ inline void ComputeMm1N256(const RunInfo& runInfo)
    {
        if (runInfo.isFirstS2InnerLoop) {
            WaitFlag<HardEvent::MTE1_MTE2>(QW_MTE1_MTE2_EVENT + qwL1Mte2BufIdx_ % DOUBLE_BUF_NUM);
            QueryNd2Nz(runInfo.actMBaseSize, runInfo);
            WeightDmaCopy(runInfo.actMBaseSize, runInfo);
        }
        constexpr uint64_t sliceCount = 2 * (LONGQ_PAIR_WINDOW / LONGQ_PAIR_N);
        ProcessN256Qk(0, 0, runInfo);
        for (uint64_t slice = 1; slice < sliceCount; ++slice) {
            ProcessN256Qk(slice / 2, slice % 2, runInfo);
            const uint64_t previous = slice - 1;
            ProcessN256Ws(previous / 2, previous % 2, sL1BufIdx_ - 2, runInfo);
        }
        ProcessN256Ws((sliceCount - 1) / 2, 1, sL1BufIdx_ - 1, runInfo);
        if (runInfo.isLastS2InnerLoop) {
            SetFlag<HardEvent::MTE1_MTE2>(QW_MTE1_MTE2_EVENT + qwL1Mte2BufIdx_ % DOUBLE_BUF_NUM);
            ++qwL1Mte2BufIdx_;
        }
    }

    // ---- Shared Compute Engine 3: 6-row Decode N128 Streaming (b1long >=131K, seed_six) ----
    // Fully double-buffered across every on-chip stage (eliminates N256 single-buffer bubbles):
    //   bufKeyL1_: 4x16 KiB (64 KiB, prefetch 2 pages ahead) | L0B[0..1]: 2x16 KiB K | L0B[2..3]: 2x16 KiB S
    //   bufSL1_:   4x16 KiB (64 KiB, lag=3 slices)           | L0C Half0: 2x32 KiB QK| L0C Half1: 2x24 KiB WS (6x128)
    __aicore__ inline void EmitDecodeN128Ws(uint64_t ps, const RunInfo& runInfo)
    {
        constexpr uint64_t wsSliceElems = BLOCK_CUBE * S2_BASIC_BLOCK_L0;
        constexpr uint64_t wsBankElems = RESIDENT_SLICES * wsSliceElems;
        constexpr uint32_t wsFixMEvtBase = EVENT_ID4;
        constexpr uint32_t wsMFixEvtBase = EVENT_ID2;
        const uint64_t ppg = ps / RESIDENT_SLICES;
        const uint64_t psl = ps % RESIDENT_SLICES;
        const uint64_t psid = ps % 4;
        const uint64_t l0bs = LONGQ_PAIR_FIRST_WS_SLOT + (ps % 2);
        const uint64_t cb = ppg % 2;
        const uint64_t wOffset =
            RESIDENT_W_BASE_BYTES + psl * static_cast<uint64_t>(DECODE_ROWS_PER_SLICE) * RESIDENT_W_ROW_BYTES;
        WaitFlag<HardEvent::FIX_MTE1>(EVENT_ID0 + psid);
        WaitFlag<HardEvent::M_MTE1>(M_MTE1_EVENT + l0bs);
        LoadSToL0bPacked2RowN128(l0bs, psid);
        SetFlag<HardEvent::MTE1_FIX>(EVENT_ID0 + psid);
        SetFlag<HardEvent::MTE1_M>(EVENT_ID0 + l0bs);
        if (psl == 0) {
            WaitFlag<HardEvent::FIX_M>(wsFixMEvtBase + cb);
        }
        WaitFlag<HardEvent::MTE1_M>(EVENT_ID0 + l0bs);
        ComputeWsPacked2Row<false>(l0bs, S2_BASIC_BLOCK_L0, L0C_BUFFER_OFFSET + cb * wsBankElems + psl * wsSliceElems,
                                   wOffset);
        SetFlag<HardEvent::M_MTE1>(M_MTE1_EVENT + l0bs);
        if (psl + 1 == RESIDENT_SLICES) {
            SetFlag<HardEvent::M_FIX>(wsMFixEvtBase + cb);
            WaitFlag<HardEvent::M_FIX>(wsMFixEvtBase + cb);
            FixpResToGmPackedPageNoWait(cb, ppg * S2_BASIC_BLOCK_L0, runInfo);
            SetFlag<HardEvent::FIX_M>(wsFixMEvtBase + cb);
        }
    }

    __aicore__ inline void ComputeMm1DecodeN256(const RunInfo& runInfo, bool loadQw)
    {
        constexpr uint64_t pageCount = LONGQ_PAIR_WINDOW / S2_BASIC_BLOCK_L0;
        constexpr uint64_t stepCount = pageCount * RESIDENT_SLICES;
        constexpr uint64_t wsLag = 3;
        constexpr uint32_t wsFixMEvtBase = EVENT_ID4;
        const uint64_t tileOffset = static_cast<uint64_t>(runInfo.s2Idx) * LONGQ_PAIR_WINDOW;

        // Arm extra per-call event IDs (KEY_MTE1_MTE2 2..3, M_MTE1 3..6, FIX_M 2..3 are already armed by AllocEventID).
        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
        SetFlag<HardEvent::FIX_M>(wsFixMEvtBase + 0);
        SetFlag<HardEvent::FIX_M>(wsFixMEvtBase + 1);
        for (uint32_t i = 0; i < 4; ++i) {
            SetFlag<HardEvent::MTE1_FIX>(EVENT_ID0 + i);
        }

        if (runInfo.isFirstS2InnerLoop) {
            WaitFlag<HardEvent::MTE1_MTE2>(QW_MTE1_MTE2_EVENT + qwL1Mte2BufIdx_ % DOUBLE_BUF_NUM);
            QueryNd2Nz(runInfo.actMBaseSize, runInfo);
            WeightDmaCopy(runInfo.actMBaseSize, runInfo);
        }
        // Prefetch first 2 N128 K-pages into L1 key slots 0 and 1.
        for (uint64_t kp = 0; kp < 2; ++kp) {
            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0 + kp);
            KeyNd2NzForPA(S2_BASIC_BLOCK_L0, tileOffset + kp * S2_BASIC_BLOCK_L0, kp, runInfo);
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0 + kp);
        }

        for (uint64_t step = 0; step < stepCount; ++step) {
            const uint64_t pg = step / RESIDENT_SLICES;
            const uint64_t sl = step % RESIDENT_SLICES;
            const uint64_t l0bk = pg % 2;
            if (sl == 0) {
                const uint64_t kb = pg % 4;
                WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0 + kb);
                if (pg == 0 && loadQw) {
                    for (uint64_t qSlice = 0; qSlice < RESIDENT_SLICES; ++qSlice) {
                        LoadQueryToL0a(qSlice * LONGQ_PAIR_M, runInfo.actMBaseSize, LONGQ_PAIR_M,
                                       qSlice * RESIDENT_Q_SLOT_BYTES);
                    }
                    LoadWeightToL0aSixRows(RESIDENT_W_BASE_BYTES);
                }
                WaitFlag<HardEvent::M_MTE1>(M_MTE1_EVENT + l0bk);
                LoadKeyToL0b(S2_BASIC_BLOCK_L0, kb, l0bk);
                SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID0 + kb);
                SetFlag<HardEvent::MTE1_M>(EVENT_ID0 + l0bk);
                if (pg + 2 < pageCount) {
                    const uint64_t nkb = (pg + 2) % 4;
                    WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0 + nkb);
                    KeyNd2NzForPA(S2_BASIC_BLOCK_L0, tileOffset + (pg + 2) * S2_BASIC_BLOCK_L0, nkb, runInfo);
                    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0 + nkb);
                }
            }
            const uint64_t cid = step % 2;
            const uint64_t sid = step % 4;
            if (sl == 0) {
                WaitFlag<HardEvent::MTE1_M>(EVENT_ID0 + l0bk);
            }
            WaitFlag<HardEvent::FIX_M>(FIX_M_EVENT + cid);
            ComputeQkN128NoWait(sl * RESIDENT_Q_SLOT_BYTES, l0bk, cid);
            if (sl + 1 == RESIDENT_SLICES) {
                SetFlag<HardEvent::M_MTE1>(M_MTE1_EVENT + l0bk);
            }
            SetFlag<HardEvent::M_FIX>(EVENT_ID0 + cid);
            WaitFlag<HardEvent::MTE1_FIX>(EVENT_ID0 + sid);
            WaitFlag<HardEvent::M_FIX>(EVENT_ID0 + cid);
            FixpSToL1N128NoWait(sid, cid);
            SetFlag<HardEvent::FIX_M>(FIX_M_EVENT + cid);
            SetFlag<HardEvent::FIX_MTE1>(EVENT_ID0 + sid);

            if (step >= wsLag) {
                EmitDecodeN128Ws(step - wsLag, runInfo);
            }
        }
        for (uint64_t ps = stepCount - wsLag; ps < stepCount; ++ps) {
            EmitDecodeN128Ws(ps, runInfo);
        }

        // Drain extra per-call event IDs (leave AllocEventID's persistent IDs armed).
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
        WaitFlag<HardEvent::FIX_M>(wsFixMEvtBase + 0);
        WaitFlag<HardEvent::FIX_M>(wsFixMEvtBase + 1);
        for (uint32_t i = 0; i < 4; ++i) {
            WaitFlag<HardEvent::MTE1_FIX>(EVENT_ID0 + i);
        }
        if (runInfo.isLastS2InnerLoop) {
            SetFlag<HardEvent::MTE1_MTE2>(QW_MTE1_MTE2_EVENT + qwL1Mte2BufIdx_ % DOUBLE_BUF_NUM);
            ++qwL1Mte2BufIdx_;
        }
    }

    // ---- Shared Compute Engine 4: Packed 4-row N128 (prefill & kv8k_prefill) ----
    template <bool CACHE_KEYS, bool PRESERVE_L0A_Q>
    __aicore__ inline void ProcessN128QkFourRows(uint64_t page, bool queryResident, const RunInfo& runInfo)
    {
        const uint64_t keySlot = page % DOUBLE_BUF_NUM;
        WaitFlag<HardEvent::MTE1_MTE2>(KEY_MTE1_MTE2_EVENT + keySlot);
        const uint64_t keyOffset = static_cast<uint64_t>(runInfo.s2Idx) * LONGQ_PAIR_WINDOW + page * S2_BASIC_BLOCK_L0;
        uint64_t l1Slot = keySlot;
        bool cached = false;
        if constexpr (CACHE_KEYS) {
            const uint64_t logicalPage = keyOffset / S2_BASIC_BLOCK_L0;
            if (cachePackedPrefillKeys_ && logicalPage < KV8K_CACHE_PAGES) {
                const uint64_t request = runInfo.bN2Idx + 1;
                if (cachedKeyRequest_ != request) {
                    cachedKeyRequest_ = request;
                    cachedKeyMask_ = 0;
                }
                const uint64_t bit = 1ULL << logicalPage;
                l1Slot = DOUBLE_BUF_NUM + logicalPage;
                cached = (cachedKeyMask_ & bit) != 0;
                cachedKeyMask_ |= bit;
            }
        }
        if (!cached) {
            KeyNd2NzForPA(S2_BASIC_BLOCK_L0, keyOffset, l1Slot, runInfo);
        }
        if (!cached || (page == 0 && runInfo.isFirstS2InnerLoop)) {
            SetFlag<HardEvent::MTE2_MTE1>(MTE2_MTE1_EVENT);
            WaitFlag<HardEvent::MTE2_MTE1>(MTE2_MTE1_EVENT);
        }
        WaitFlag<HardEvent::M_MTE1>(M_MTE1_EVENT + keySlot);
        constexpr uint64_t panel = 2 * LONGQ_PAIR_M;
        const uint64_t keyOffsetA = (1 + 2 * keySlot) * L0AB_BUFFER_OFFSET_S8_16K;
        if (page == 0) {
            if (runInfo.isFirstS2InnerLoop || !queryResident) {
                SetFlag<HardEvent::M_MTE1>(L0A_DRAIN_M_MTE1_EVENT);
                WaitFlag<HardEvent::M_MTE1>(L0A_DRAIN_M_MTE1_EVENT);
                if constexpr (PRESERVE_L0A_Q) {
                    if (runInfo.isFirstS2InnerLoop) {
                        LoadQueryToL0a(0, panel, panel, 0);
                    }
                }
                LoadData2DParams queryCopy;
                queryCopy.startIndex = 0;
                queryCopy.repeatTimes = panel / BLOCK_CUBE * D_BASIC_BLOCK / S8_BLOCK_CUBE;
                queryCopy.srcStride = 1;
                queryCopy.dstGap = 0;
                queryCopy.ifTranspose = false;
                LoadData(l0b_,
                         queryL1_.template ReinterpretCast<K_T>()[
                             (qwL1Mte2BufIdx_ % DOUBLE_BUF_NUM) * QUERY_BUFFER_OFFSET],
                         queryCopy);
            }
            LoadB8KeyToL0a<true>(l1Slot, keyOffsetA);
        } else {
            LoadB8KeyToL0a<false>(l1Slot, keyOffsetA);
        }
        SetFlag<HardEvent::MTE1_MTE2>(KEY_MTE1_MTE2_EVENT + keySlot);
        WaitFlag<HardEvent::FIX_M>(FIX_M_EVENT + l0cBufIdx_ % DOUBLE_BUF_NUM);
        ComputeQk(panel, S2_BASIC_BLOCK_L0, keyOffsetA, 0);
        SetFlag<HardEvent::M_MTE1>(M_MTE1_EVENT + keySlot);
        FixpSToL1<false>(panel, S2_BASIC_BLOCK_L0);
        SetFlag<HardEvent::FIX_M>(FIX_M_EVENT + l0cBufIdx_ % DOUBLE_BUF_NUM);
        ++l0cBufIdx_;
        SetFlag<HardEvent::FIX_MTE1>(FIX_MTE1_EVENT + sL1BufIdx_ % DOUBLE_BUF_NUM);
        ++sL1BufIdx_;
    }

    __aicore__ inline void ProcessN128PrefillWs(uint64_t page, uint64_t sSlot, const RunInfo& runInfo)
    {
        constexpr uint64_t firstSlot = LONGQ_PAIR_FIRST_WS_SLOT;
        constexpr uint64_t weightOffset = firstSlot * L0AB_BUFFER_OFFSET_S8_16K;
        constexpr uint64_t storePages = L0C_BUFFER_OFFSET / (BLOCK_CUBE * S2_BASIC_BLOCK_L0);
        const uint64_t cOffset = (page % storePages) * BLOCK_CUBE * S2_BASIC_BLOCK_L0;
        WaitFlag<HardEvent::FIX_MTE1>(FIX_MTE1_EVENT + sSlot % DOUBLE_BUF_NUM);
        WaitFlag<HardEvent::M_MTE1>(M_MTE1_EVENT + firstSlot);
        WaitFlag<HardEvent::M_MTE1>(M_MTE1_EVENT + firstSlot + 1);
        LoadData2DParams copy;
        copy.startIndex = 0;
        copy.repeatTimes = (S2_BASIC_BLOCK_L0 / BLOCK_CUBE) * (LONGQ_PAIR_ROWS * RESIDENT_ROW_M / BLOCK_CUBE);
        copy.srcStride = 1;
        copy.dstGap = 0;
        copy.ifTranspose = false;
        LoadData(l0b_.template ReinterpretCast<half>()[firstSlot * L0AB_BUFFER_OFFSET_FP16_16K],
                 sL1_[(sSlot % DOUBLE_BUF_NUM) * SL1_BUFFER_OFFSET], copy);
        if (page == 0 && runInfo.isFirstS2InnerLoop) {
            LoadWeightToL0a<true>(0, weightOffset);
        }
        if (page % storePages == 0) {
            WaitFlag<HardEvent::FIX_M>(FIX_M_EVENT);
        }
        SetFlag<HardEvent::MTE1_M>(MTE1_M_EVENT);
        WaitFlag<HardEvent::MTE1_M>(MTE1_M_EVENT);
        MmadParams params;
        params.m = BLOCK_CUBE;
        params.n = S2_BASIC_BLOCK_L0;
        params.k = LONGQ_PAIR_ROWS * RESIDENT_ROW_M;
        params.cmatrixInitVal = true;
        params.cmatrixSource = false;
        Mmad(cL0_.template ReinterpretCast<float>()[cOffset],
             l0a_.template ReinterpretCast<half>()[weightOffset / sizeof(half)],
             l0b_.template ReinterpretCast<half>()[firstSlot * L0AB_BUFFER_OFFSET_FP16_16K], params);
        SetFlag<HardEvent::M_MTE1>(M_MTE1_EVENT + firstSlot);
        SetFlag<HardEvent::M_MTE1>(M_MTE1_EVENT + firstSlot + 1);
    }

    template <bool CACHE_KEYS, bool PRESERVE_L0A_Q, uint64_t MIN_LONG_QUERY>
    __aicore__ inline void ComputeMm1N128FourRows(const RunInfo& runInfo, bool queryResident, bool prefetched)
    {
        if (runInfo.isFirstS2InnerLoop) {
            if (!prefetched) {
                WaitFlag<HardEvent::MTE1_MTE2>(QW_MTE1_MTE2_EVENT + qwL1Mte2BufIdx_ % DOUBLE_BUF_NUM);
                QueryNd2Nz(runInfo.actMBaseSize, runInfo);
            }
            WeightDmaCopy(runInfo.actMBaseSize, runInfo);
        }
        const uint64_t pages = GetCausalPanelCount<MIN_LONG_QUERY>(runInfo);
        constexpr uint64_t storePages = L0C_BUFFER_OFFSET / (BLOCK_CUBE * S2_BASIC_BLOCK_L0);
        const uint64_t initialL0cIndex = l0cBufIdx_;
        if (prefetched) {
            SetFlag<HardEvent::MTE2_MTE1>(MTE2_MTE1_EVENT);
            WaitFlag<HardEvent::MTE2_MTE1>(MTE2_MTE1_EVENT);
        } else {
            l0cBufIdx_ = 1;
            ProcessN128QkFourRows<CACHE_KEYS, PRESERVE_L0A_Q>(0, queryResident, runInfo);
        }
        for (uint64_t page = 0; page < pages; ++page) {
            if (page + 1 < pages && !(prefetched && page == 0)) {
                l0cBufIdx_ = 1;
                ProcessN128QkFourRows<CACHE_KEYS, PRESERVE_L0A_Q>(page + 1, queryResident, runInfo);
            }
            const uint64_t sSlot = sL1BufIdx_ - (page + 1 < pages ? 2 : 1);
            ProcessN128PrefillWs(page, sSlot, runInfo);
            const uint64_t pendingPages = (page % storePages) + 1;
            if (pendingPages == storePages || page + 1 == pages) {
                SetFlag<HardEvent::M_FIX>(M_FIX_EVENT);
                WaitFlag<HardEvent::M_FIX>(M_FIX_EVENT);
                DataCopyCO12DstParams copy;
                copy.mSize = LONGQ_PAIR_ROWS;
                copy.nSize = static_cast<uint16_t>(pendingPages * S2_BASIC_BLOCK_L0);
                copy.srcStride = BLOCK_CUBE;
                copy.dstStride = constInfo_.s2BaseSize;
                copy.quantPre = QuantMode_t::NoQuant;
                copy.nz2ndEn = true;
                copy.reluPre = 0;
                SetFixpipeNz2ndFlag(1, 1, static_cast<uint16_t>(constInfo_.s2BaseSize));
                const uint64_t scoreSlot = runInfo.loop & scoreRingMask_;
                const uint64_t start = (page + 1 - pendingPages) * S2_BASIC_BLOCK_L0;
                DataCopy(mm1ResGm_[scoreSlot * ScoreSlotRows() * copy.dstStride + start],
                         cL0_.template ReinterpretCast<float>(), copy);
                SetFlag<HardEvent::FIX_M>(FIX_M_EVENT);
            }
        }
        l0cBufIdx_ = initialL0cIndex + 2 * pages;
        if (runInfo.isLastS2InnerLoop) {
            SetFlag<HardEvent::MTE1_MTE2>(QW_MTE1_MTE2_EVENT + qwL1Mte2BufIdx_ % DOUBLE_BUF_NUM);
            ++qwL1Mte2BufIdx_;
        }
    }

    // ---- Shared Compute Engine 5: Paired 8-row (2x4-row) Packed N128 K-Reuse ----
    // K_CACHE_MODE: 0 = stream via keyL1_[0..1], 1 = write full s2-tile to keyL1_[0..15], 2 = read keyL1_[0..15].
    __aicore__ inline void LoadKeyPage128(int64_t blkTableIdx, uint64_t keyStride0, uint64_t l1Slot,
                                          const Nd2NzParams& kNd2Nz)
    {
        const uint64_t physBlock = static_cast<uint64_t>(blkTableGm_.GetValue(blkTableIdx));
        DataCopy(keyL1_[l1Slot * KEY_BUFFER_OFFSET], keyGm_[physBlock * keyStride0], kNd2Nz);
    }

    __aicore__ inline void LoadQwEightRowsToL0(uint64_t qwSlot, uint64_t weightOffset0, uint64_t weightOffset1)
    {
        constexpr uint64_t panel = 2 * LONGQ_PAIR_M;
        SetFlag<HardEvent::M_MTE1>(L0A_DRAIN_M_MTE1_EVENT);
        WaitFlag<HardEvent::M_MTE1>(L0A_DRAIN_M_MTE1_EVENT);
        LoadData2DParams queryCopy;
        queryCopy.startIndex = 0;
        queryCopy.repeatTimes = panel / BLOCK_CUBE * D_BASIC_BLOCK / S8_BLOCK_CUBE;
        queryCopy.srcStride = 1;
        queryCopy.dstGap = 0;
        queryCopy.ifTranspose = false;
        const uint64_t qwBase = qwSlot * QUERY_BUFFER_OFFSET;
        LoadData(l0b_, queryL1_.template ReinterpretCast<K_T>()[qwBase], queryCopy);
        LoadData(l0b_[L0AB_BUFFER_OFFSET_S8_16K],
                 queryL1_.template ReinterpretCast<K_T>()[qwBase + panel * D_BASIC_BLOCK], queryCopy);
        LoadData2DParams wCopy;
        wCopy.startIndex = 0;
        wCopy.repeatTimes = static_cast<uint8_t>(LONGQ_PAIR_ROWS * RESIDENT_ROW_M / BLOCK_CUBE);
        wCopy.srcStride = 1;
        wCopy.dstGap = 0;
        wCopy.ifTranspose = true;
        const uint64_t wBase = qwSlot * WEIGHT_BUFFER_OFFSET;
        LoadData(l0a_.template ReinterpretCast<half>()[weightOffset0 / sizeof(half)], weightL1_[wBase], wCopy);
        LoadData(l0a_.template ReinterpretCast<half>()[weightOffset1 / sizeof(half)],
                 weightL1_[wBase + panel * BLOCK_CUBE], wCopy);
    }

    __aicore__ inline void RunWsGroupHoisted(uint64_t sSlot, bool waitFixM0, uint64_t weightOffset, uint64_t cOffset,
                                             const LoadData2DParams& sCopy, const MmadParams& wsParams)
    {
        constexpr uint64_t firstSlot = LONGQ_PAIR_FIRST_WS_SLOT;
        WaitFlag<HardEvent::FIX_MTE1>(FIX_MTE1_EVENT + sSlot);
        WaitFlag<HardEvent::M_MTE1>(M_MTE1_EVENT + firstSlot);
        WaitFlag<HardEvent::M_MTE1>(M_MTE1_EVENT + firstSlot + 1);
        LoadData(l0b_.template ReinterpretCast<half>()[firstSlot * L0AB_BUFFER_OFFSET_FP16_16K],
                 sL1_[sSlot * SL1_BUFFER_OFFSET], sCopy);
        if (waitFixM0) {
            WaitFlag<HardEvent::FIX_M>(FIX_M_EVENT);
        }
        SetFlag<HardEvent::MTE1_M>(MTE1_M_EVENT);
        WaitFlag<HardEvent::MTE1_M>(MTE1_M_EVENT);
        Mmad(cL0_.template ReinterpretCast<float>()[cOffset],
             l0a_.template ReinterpretCast<half>()[weightOffset / sizeof(half)],
             l0b_.template ReinterpretCast<half>()[firstSlot * L0AB_BUFFER_OFFSET_FP16_16K], wsParams);
        SetFlag<HardEvent::M_MTE1>(M_MTE1_EVENT + firstSlot);
        SetFlag<HardEvent::M_MTE1>(M_MTE1_EVENT + firstSlot + 1);
    }

    template <uint64_t MIN_LONG_QUERY>
    __aicore__ inline void ComputeMm1N128EightRows(const RunInfo& runInfo, bool queryResident)
    {
        constexpr uint64_t panel = 2 * LONGQ_PAIR_M;
        if (runInfo.isFirstS2InnerLoop) {
            PipeBarrier<PIPE_ALL>();
        }
        constexpr uint64_t storePages = 4;
        constexpr uint64_t groupL0cOffset = storePages * BLOCK_CUBE * S2_BASIC_BLOCK_L0;
        constexpr uint64_t weightBytes = LONGQ_PAIR_ROWS * RESIDENT_ROW_M * BLOCK_CUBE * sizeof(half);
        constexpr uint64_t weightOffset0 = LONGQ_PAIR_FIRST_WS_SLOT * L0AB_BUFFER_OFFSET_S8_16K;
        constexpr uint64_t weightOffset1 = weightOffset0 + weightBytes;
        static_assert(weightOffset1 + weightBytes <= 3 * L0AB_BUFFER_OFFSET_S8_16K);
        static_assert(2 * groupL0cOffset == L0C_BUFFER_OFFSET);

        const uint64_t qwSlot = qwL1Mte2BufIdx_ % DOUBLE_BUF_NUM;
        if (runInfo.isFirstS2InnerLoop || !queryResident) {
            if (runInfo.isFirstS2InnerLoop) {
                WaitFlag<HardEvent::MTE1_MTE2>(QW_MTE1_MTE2_EVENT + qwSlot);
                QueryNd2NzAt(panel, 0, runInfo.tensorQueryOffset);
                QueryNd2NzAt(panel, panel * D_BASIC_BLOCK, runInfo.tensorQueryOffset + panel * D_BASIC_BLOCK);
                WeightDmaCopy(2 * panel, runInfo);
                SetFlag<HardEvent::MTE2_MTE1>(QW_MTE2_MTE1_EVENT);
                WaitFlag<HardEvent::MTE2_MTE1>(QW_MTE2_MTE1_EVENT);
            }
            LoadQwEightRowsToL0(qwSlot, weightOffset0, weightOffset1);
        }

        const uint64_t pages = GetCausalPanelCount<MIN_LONG_QUERY>(runInfo);
        const int64_t batchBlkBase =
            static_cast<int64_t>(runInfo.bIdx) * constInfo_.maxBlockNumPerBatch + static_cast<int64_t>(runInfo.s2Idx) * 16;
        const uint64_t keyStride0 = constInfo_.keyStride0;
        const uint64_t scoreBase = (runInfo.loop & scoreRingMask_) * ScoreSlotRows() * constInfo_.s2BaseSize;
        const uint64_t s2BaseSize = constInfo_.s2BaseSize;

        Nd2NzParams kNd2Nz;
        kNd2Nz.ndNum = 1;
        kNd2Nz.nValue = static_cast<uint16_t>(S2_BASIC_BLOCK_L0);
        kNd2Nz.dValue = static_cast<uint16_t>(D_BASIC_BLOCK);
        kNd2Nz.srcDValue = static_cast<uint16_t>(D_BASIC_BLOCK);
        kNd2Nz.dstNzC0Stride = static_cast<uint16_t>(S2_BASIC_BLOCK_L0);
        kNd2Nz.dstNzNStride = 1;
        kNd2Nz.srcNdMatrixStride = 0;
        kNd2Nz.dstNzMatrixStride = 0;

        MmadParams qkParams;
        qkParams.m = static_cast<uint16_t>(panel);
        qkParams.n = static_cast<uint16_t>(S2_BASIC_BLOCK_L0);
        qkParams.k = static_cast<uint16_t>(D_BASIC_BLOCK);
        qkParams.cmatrixInitVal = true;
        qkParams.cmatrixSource = false;

        MmadParams wsParams;
        wsParams.m = BLOCK_CUBE;
        wsParams.n = static_cast<uint16_t>(S2_BASIC_BLOCK_L0);
        wsParams.k = static_cast<uint16_t>(LONGQ_PAIR_ROWS * RESIDENT_ROW_M);
        wsParams.cmatrixInitVal = true;
        wsParams.cmatrixSource = false;

        LoadData2DParams sCopy;
        sCopy.startIndex = 0;
        sCopy.repeatTimes = (S2_BASIC_BLOCK_L0 / BLOCK_CUBE) * (LONGQ_PAIR_ROWS * RESIDENT_ROW_M / BLOCK_CUBE);
        sCopy.srcStride = 1;
        sCopy.dstGap = 0;
        sCopy.ifTranspose = false;

        DataCopyCO12DstParams sFixParams;
        sFixParams.mSize = static_cast<uint16_t>(panel);
        sFixParams.nSize = static_cast<uint16_t>(S2_BASIC_BLOCK_L0);
        sFixParams.dstStride = static_cast<uint16_t>(S1G_BASIC_BLOCK_L0);
        sFixParams.srcStride = static_cast<uint16_t>(panel);
        sFixParams.quantPre = QuantMode_t::DEQF16;
        sFixParams.reluPre = 1;
        sFixParams.channelSplit = 0;
        sFixParams.nz2ndEn = 0;

        DataCopyCO12DstParams outFixParams;
        outFixParams.mSize = LONGQ_PAIR_ROWS;
        outFixParams.srcStride = BLOCK_CUBE;
        outFixParams.dstStride = static_cast<uint16_t>(s2BaseSize);
        outFixParams.quantPre = QuantMode_t::NoQuant;
        outFixParams.nz2ndEn = true;
        outFixParams.reluPre = 0;

        SetFixpipePreQuantFlag(0x3a800000);
        SetFixpipeNz2ndFlag(1, 1, static_cast<uint16_t>(s2BaseSize));

        auto cL0Qk = cL0_[L0C_BUFFER_OFFSET];
        auto cL0Ws = cL0_.template ReinterpretCast<float>();
        auto l0bQ1 = l0b_[L0AB_BUFFER_OFFSET_S8_16K];
        auto sL1Slot1 = sL1_[SL1_BUFFER_OFFSET];

        WaitFlag<HardEvent::MTE1_MTE2>(KEY_MTE1_MTE2_EVENT + 0);
        LoadKeyPage128(batchBlkBase, keyStride0, 0, kNd2Nz);
        SetFlag<HardEvent::MTE2_MTE1>(MTE2_MTE1_EVENT + 0);
        if (pages > 1) {
            WaitFlag<HardEvent::MTE1_MTE2>(KEY_MTE1_MTE2_EVENT + 1);
            LoadKeyPage128(batchBlkBase + 1, keyStride0, 1, kNd2Nz);
            SetFlag<HardEvent::MTE2_MTE1>(MTE2_MTE1_EVENT + 1);
        }

        const uint64_t keyOffsetA0 = L0AB_BUFFER_OFFSET_S8_16K;
        WaitFlag<HardEvent::MTE2_MTE1>(MTE2_MTE1_EVENT + 0);
        WaitFlag<HardEvent::M_MTE1>(M_MTE1_EVENT + 0);
        LoadB8KeyToL0a<true>(0, keyOffsetA0);
        SetFlag<HardEvent::MTE1_MTE2>(KEY_MTE1_MTE2_EVENT + 0);

        WaitFlag<HardEvent::FIX_M>(FIX_M_EVENT + 1);
        SetFlag<HardEvent::MTE1_M>(MTE1_M_EVENT);
        WaitFlag<HardEvent::MTE1_M>(MTE1_M_EVENT);
        Mmad(cL0Qk, l0a_[keyOffsetA0], l0b_, qkParams);
        SetFlag<HardEvent::M_FIX>(M_FIX_EVENT);
        WaitFlag<HardEvent::M_FIX>(M_FIX_EVENT);
        DataCopy(sL1_, cL0Qk, sFixParams);
        SetFlag<HardEvent::FIX_M>(FIX_M_EVENT + 1);
        SetFlag<HardEvent::FIX_MTE1>(FIX_MTE1_EVENT + 0);

        WaitFlag<HardEvent::FIX_M>(FIX_M_EVENT + 1);
        Mmad(cL0Qk, l0a_[keyOffsetA0], l0bQ1, qkParams);
        SetFlag<HardEvent::M_MTE1>(M_MTE1_EVENT + 0);
        SetFlag<HardEvent::M_FIX>(M_FIX_EVENT);
        WaitFlag<HardEvent::M_FIX>(M_FIX_EVENT);
        DataCopy(sL1Slot1, cL0Qk, sFixParams);
        SetFlag<HardEvent::FIX_M>(FIX_M_EVENT + 1);
        SetFlag<HardEvent::FIX_MTE1>(FIX_MTE1_EVENT + 1);

        for (uint64_t page = 0; page < pages; ++page) {
            const uint64_t mod4 = page & 3ULL;
            const uint64_t cPageOffset = mod4 * (BLOCK_CUBE * S2_BASIC_BLOCK_L0);
            RunWsGroupHoisted(0, mod4 == 0, weightOffset0, cPageOffset, sCopy, wsParams);

            const uint64_t nextPage = page + 1;
            const uint64_t nextSlot = nextPage & 1ULL;
            const uint64_t nextKeyOffsetA = (1 + (nextSlot << 1)) * L0AB_BUFFER_OFFSET_S8_16K;
            if (nextPage < pages) {
                const uint64_t prefetchPage = page + 2;
                if (prefetchPage < pages) {
                    const uint64_t prefetchSlot = prefetchPage & 1ULL;
                    WaitFlag<HardEvent::MTE1_MTE2>(KEY_MTE1_MTE2_EVENT + prefetchSlot);
                    LoadKeyPage128(batchBlkBase + static_cast<int64_t>(prefetchPage), keyStride0, prefetchSlot, kNd2Nz);
                    SetFlag<HardEvent::MTE2_MTE1>(MTE2_MTE1_EVENT + prefetchSlot);
                }
                WaitFlag<HardEvent::MTE2_MTE1>(MTE2_MTE1_EVENT + nextSlot);
                WaitFlag<HardEvent::M_MTE1>(M_MTE1_EVENT + nextSlot);
                LoadB8KeyToL0a<false>(nextSlot, nextKeyOffsetA);
                SetFlag<HardEvent::MTE1_MTE2>(KEY_MTE1_MTE2_EVENT + nextSlot);

                WaitFlag<HardEvent::FIX_M>(FIX_M_EVENT + 1);
                SetFlag<HardEvent::MTE1_M>(MTE1_M_EVENT);
                WaitFlag<HardEvent::MTE1_M>(MTE1_M_EVENT);
                Mmad(cL0Qk, l0a_[nextKeyOffsetA], l0b_, qkParams);
                SetFlag<HardEvent::M_FIX>(M_FIX_EVENT);
                WaitFlag<HardEvent::M_FIX>(M_FIX_EVENT);
                DataCopy(sL1_, cL0Qk, sFixParams);
                SetFlag<HardEvent::FIX_M>(FIX_M_EVENT + 1);
                SetFlag<HardEvent::FIX_MTE1>(FIX_MTE1_EVENT + 0);
            }

            RunWsGroupHoisted(1, false, weightOffset1, groupL0cOffset + cPageOffset, sCopy, wsParams);

            const uint64_t pendingPages = mod4 + 1;
            if (pendingPages == storePages || nextPage == pages) {
                SetFlag<HardEvent::M_FIX>(M_FIX_EVENT);
                WaitFlag<HardEvent::M_FIX>(M_FIX_EVENT);
                outFixParams.nSize = static_cast<uint16_t>(pendingPages * S2_BASIC_BLOCK_L0);
                const uint64_t start = (nextPage - pendingPages) * S2_BASIC_BLOCK_L0;
                DataCopy(mm1ResGm_[scoreBase + start], cL0Ws, outFixParams);
                DataCopy(mm1ResGm_[scoreBase + LONGQ_PAIR_ROWS * s2BaseSize + start], cL0Ws[groupL0cOffset],
                         outFixParams);
                SetFlag<HardEvent::FIX_M>(FIX_M_EVENT);
            }

            if (nextPage < pages) {
                WaitFlag<HardEvent::FIX_M>(FIX_M_EVENT + 1);
                Mmad(cL0Qk, l0a_[nextKeyOffsetA], l0bQ1, qkParams);
                SetFlag<HardEvent::M_MTE1>(M_MTE1_EVENT + nextSlot);
                SetFlag<HardEvent::M_FIX>(M_FIX_EVENT);
                WaitFlag<HardEvent::M_FIX>(M_FIX_EVENT);
                DataCopy(sL1Slot1, cL0Qk, sFixParams);
                SetFlag<HardEvent::FIX_M>(FIX_M_EVENT + 1);
                SetFlag<HardEvent::FIX_MTE1>(FIX_MTE1_EVENT + 1);
            }
        }
        if (runInfo.isLastS2InnerLoop) {
            SetFlag<HardEvent::MTE1_MTE2>(QW_MTE1_MTE2_EVENT + qwSlot);
            ++qwL1Mte2BufIdx_;
        }
    }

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

    uint64_t scoreSlotRows_ = 0;
    uint64_t scoreRingMask_ = 1;
    uint64_t weightSlotM_ = 0;
    bool cachePackedPrefillKeys_ = false;
    uint64_t cachedKeyRequest_ = 0;
    uint64_t cachedKeyMask_ = 0;
    ConstInfo constInfo_{};
};

} // namespace QLIKernel

#endif // QUANT_LIGHTNING_INDEXER_CUBE_BASE_H
