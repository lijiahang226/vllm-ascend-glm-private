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

    __aicore__ inline void WeightDmaCopy(uint64_t s1gL1RealSize, const RunInfo& runInfo)
    {
        DataCopyParams copyInParams;
        copyInParams.blockCount = 1;
        copyInParams.blockLen = static_cast<uint16_t>(s1gL1RealSize);
        copyInParams.srcStride = 0;
        copyInParams.dstStride = 0;
        DataCopy(weightL1_[(qwL1Mte2BufIdx_ % DOUBLE_BUF_NUM) * WEIGHT_BUFFER_OFFSET],
                 weightGm_[(runInfo.loop % DOUBLE_BUF_NUM) * BLOCK_CUBE * constInfo_.mBaseSize], copyInParams);
    }

    __aicore__ inline void QueryNd2Nz(uint64_t s1gL1RealSize, const RunInfo& runInfo)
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
        DataCopy(queryL1_[(qwL1Mte2BufIdx_ % DOUBLE_BUF_NUM) * QUERY_BUFFER_OFFSET],
                 queryGm_[runInfo.tensorQueryOffset], nd2nzPara);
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

    __aicore__ inline void ComputeQk(uint64_t s1gL0RealSize, uint64_t s2L0RealSize, uint64_t l0aByteOffset,
                                     uint64_t l0bSlot)
    {
        SetFlag<HardEvent::MTE1_M>(MTE1_M_EVENT);
        WaitFlag<HardEvent::MTE1_M>(MTE1_M_EVENT);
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
        DataCopy(mm1ResGm_[(runInfo.loop % 2) * (constInfo_.mBaseSize / constInfo_.gSize) * constInfo_.s2BaseSize +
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
            runInfo.actS1Size >= MIN_LONG_QUERY && runInfo.actS2Size >= runInfo.actS1Size &&
            (physicalWidth % S2_BASIC_BLOCK_L0) == 0) {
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
                                         const MmInfo& mmInfo, const RunInfo& runInfo)
    {
        WaitFlag<HardEvent::FIX_M>(FIX_M_EVENT + l0cBufIdx_ % DOUBLE_BUF_NUM);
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
        SetFlag<HardEvent::FIX_M>(FIX_M_EVENT + l0cBufIdx_ % DOUBLE_BUF_NUM);
        ++l0cBufIdx_;
    }

    template <bool DECODE_TWO_ROW_SLICES, uint64_t TRIM_MIN_LONG_QUERY = 0>
    __aicore__ inline void ComputeMm1Tiles(const RunInfo& runInfo)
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
                          mmInfo[(loopIdx + 1) & 1], runInfo);
            ++loopIdx;
        }
        WaitFlag<HardEvent::FIX_MTE1>(FIX_MTE1_EVENT + (sL1BufIdx_ + 1) % DOUBLE_BUF_NUM);
        ProcessWsTile(s1gL0RealSize[mmInfo[(loopIdx + 1) & 1].s1gL0LoopId % s1L0LoopCnt],
                      s1gL1Offset[mmInfo[(loopIdx + 1) & 1].s1gL0LoopId % s1L0LoopCnt], sL1BufIdx_ - 1,
                      mmInfo[(loopIdx + 1) & 1], runInfo);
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

    // ---- Shared Compute Engine 3: 6-row Decode N256 (b1long >=131K, seed_six) ----
    __aicore__ inline void ProcessDecodeN256Qk(uint64_t panel, uint64_t slice, bool loadQw, const RunInfo& runInfo)
    {
        if (slice == 0) {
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
                    LoadWeightToL0a<false>(row * RESIDENT_ROW_M, RESIDENT_W_BASE_BYTES + row * RESIDENT_W_ROW_BYTES);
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

    __aicore__ inline void ProcessDecodeN256Ws(uint64_t panel, uint64_t slice, uint64_t sSlot, const RunInfo& runInfo)
    {
        l0cBufIdx_ = 1;
        WaitFlag<HardEvent::FIX_MTE1>(FIX_MTE1_EVENT + sSlot % DOUBLE_BUF_NUM);
        WaitFlag<HardEvent::FIX_M>(FIX_M_EVENT + l0cBufIdx_ % DOUBLE_BUF_NUM);
        for (uint64_t row = 0; row < static_cast<uint64_t>(DECODE_ROWS_PER_SLICE); ++row) {
            const uint64_t slot = LONGQ_PAIR_FIRST_WS_SLOT + row;
            const uint64_t mOffset = row * RESIDENT_ROW_M;
            const uint64_t wOffset =
                RESIDENT_W_BASE_BYTES + (slice * DECODE_ROWS_PER_SLICE + row) * RESIDENT_W_ROW_BYTES;
            WaitFlag<HardEvent::M_MTE1>(M_MTE1_EVENT + slot);
            LoadSToL0b<true>(slot, LONGQ_PAIR_N, sSlot, static_cast<int64_t>(mOffset));
            ComputeWs<true>(slot, LONGQ_PAIR_N, static_cast<int64_t>(mOffset), wOffset);
            SetFlag<HardEvent::M_MTE1>(M_MTE1_EVENT + slot);
        }
        FixpResToGm<true>(DECODE_ROWS_PER_SLICE, LONGQ_PAIR_N, slice * DECODE_ROWS_PER_SLICE, panel * LONGQ_PAIR_N,
                          runInfo);
        SetFlag<HardEvent::FIX_M>(FIX_M_EVENT + l0cBufIdx_ % DOUBLE_BUF_NUM);
        ++l0cBufIdx_;
    }

    __aicore__ inline void ComputeMm1DecodeN256(const RunInfo& runInfo, bool loadQw)
    {
        if (runInfo.isFirstS2InnerLoop) {
            WaitFlag<HardEvent::MTE1_MTE2>(QW_MTE1_MTE2_EVENT + qwL1Mte2BufIdx_ % DOUBLE_BUF_NUM);
            QueryNd2Nz(runInfo.actMBaseSize, runInfo);
            WeightDmaCopy(runInfo.actMBaseSize, runInfo);
        }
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
                const uint64_t scoreSlot = runInfo.loop % DOUBLE_BUF_NUM;
                const uint64_t start = (page + 1 - pendingPages) * S2_BASIC_BLOCK_L0;
                DataCopy(mm1ResGm_[scoreSlot * LONGQ_PAIR_ROWS * copy.dstStride + start],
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

    bool cachePackedPrefillKeys_ = false;
    uint64_t cachedKeyRequest_ = 0;
    uint64_t cachedKeyMask_ = 0;
    ConstInfo constInfo_{};
};

} // namespace QLIKernel

#endif // QUANT_LIGHTNING_INDEXER_CUBE_BASE_H
