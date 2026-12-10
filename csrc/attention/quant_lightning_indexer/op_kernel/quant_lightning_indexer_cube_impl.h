/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Shared QLIMatmul member definitions, included inside each variant's namespace.
// The variant selector chooses definitions with the same implementation.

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

#if defined(QLI_VARIANT_DEFAULT) || \
    defined(QLI_VARIANT_SEED) || \
    defined(QLI_VARIANT_B8_MID_SEED) || \
    defined(QLI_VARIANT_STOCK_MID) || \
    defined(QLI_VARIANT_B1_LONG) || \
    defined(QLI_VARIANT_B8_MID) || \
    defined(QLI_VARIANT_DEFAULT_PRIVATE) || \
    defined(QLI_VARIANT_B8_PREFILL)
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
#endif

#if defined(QLI_VARIANT_DEFAULT) || \
    defined(QLI_VARIANT_SHORT) || \
    defined(QLI_VARIANT_SEED) || \
    defined(QLI_VARIANT_B8_MID_SEED) || \
    defined(QLI_VARIANT_STOCK_MID) || \
    defined(QLI_VARIANT_B1_LONG) || \
    defined(QLI_VARIANT_B8_MID) || \
    defined(QLI_VARIANT_DEFAULT_PRIVATE)
template <typename QLIT>
__aicore__ inline void QLIMatmul<QLIT>::WeightDmaCopy(uint64_t s1gL1RealSize, const QLICommon::RunInfo& runInfo)
{
    DataCopyParams copyInParams;
    copyInParams.blockCount = 1;
    copyInParams.blockLen = s1gL1RealSize;
    copyInParams.srcStride = 0;
    copyInParams.dstStride = 0;
    DataCopy(weightL1_[(qwL1Mte2BufIdx_ % DOUBLE_BUF_NUM) * WEIGHT_BUFFER_OFFSET],
             weightGm_[runInfo.loop % DOUBLE_BUF_NUM * BLOCK_CUBE * constInfo_.mBaseSize], copyInParams);
}
#endif

#if defined(QLI_VARIANT_DEFAULT) || \
    defined(QLI_VARIANT_SEED) || \
    defined(QLI_VARIANT_B8_MID_SEED) || \
    defined(QLI_VARIANT_B1_LONG) || \
    defined(QLI_VARIANT_B8_MID) || \
    defined(QLI_VARIANT_DEFAULT_PRIVATE) || \
    defined(QLI_VARIANT_B8_PREFILL)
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
__aicore__ inline bool QLIMatmul<QLIT>::UseKeyPrefetch() const
{
    return !useUniformThreeRowQk_ && !DECODE_RELOAD_K_PER_SLICE && Q_LAYOUT_T == LI_LAYOUT::TND && K_LAYOUT_T == LI_LAYOUT::PA_BSND &&
           useDecodeTwoRowTiles_ && constInfo_.s1BaseSize == 6 && highBatchLongKv_ &&
           constInfo_.batchSize >= KEY_PREFETCH_MIN_BATCH;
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
#endif

#if defined(QLI_VARIANT_DEFAULT) || \
    defined(QLI_VARIANT_SEED) || \
    defined(QLI_VARIANT_B8_MID_SEED) || \
    defined(QLI_VARIANT_STOCK_MID) || \
    defined(QLI_VARIANT_B1_LONG) || \
    defined(QLI_VARIANT_B8_MID) || \
    defined(QLI_VARIANT_DEFAULT_PRIVATE)
template <typename QLIT>
__aicore__ inline void QLIMatmul<QLIT>::ComputeMm1N256(const QLICommon::RunInfo& runInfo)
{
    if (runInfo.isFirstS2InnerLoop) {
        WaitFlag<HardEvent::MTE1_MTE2>(QW_MTE1_MTE2_EVENT + qwL1Mte2BufIdx_ % DOUBLE_BUF_NUM);
        QueryNd2Nz(runInfo.actMBaseSize, runInfo);
        WeightDmaCopy(runInfo.actMBaseSize, runInfo);
    }

    // Keep WS one QK slice behind. Each reused S slot has already fed both WS reads,
    // since their Mmad and GM FIX precede the next QK-to-S FIX on the same FIX pipe.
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
#endif

#if defined(QLI_VARIANT_DEFAULT) || \
    defined(QLI_VARIANT_SEED) || \
    defined(QLI_VARIANT_B1_LONG) || \
    defined(QLI_VARIANT_B8_MID) || \
    defined(QLI_VARIANT_DEFAULT_PRIVATE) || \
    defined(QLI_VARIANT_B8_PREFILL)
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
#endif

#if defined(QLI_VARIANT_DEFAULT) || \
    defined(QLI_VARIANT_SEED) || \
    defined(QLI_VARIANT_B8_MID_SEED) || \
    defined(QLI_VARIANT_B1_LONG) || \
    defined(QLI_VARIANT_B8_MID) || \
    defined(QLI_VARIANT_B8_PREFILL)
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
#endif

#if defined(QLI_VARIANT_DEFAULT) || \
    defined(QLI_VARIANT_SEED) || \
    defined(QLI_VARIANT_B8_MID_SEED) || \
    defined(QLI_VARIANT_B1_LONG) || \
    defined(QLI_VARIANT_B8_MID) || \
    defined(QLI_VARIANT_DEFAULT_PRIVATE)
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
    AscendC::DataCopy(mm1ResGm_[(runInfo.loop % 2) * constInfo_.mBaseSize / constInfo_.gSize * constInfo_.s2BaseSize +
                                s1GmOffset * intriParams.dstStride + s2GmOffset],
                      cL0_.template ReinterpretCast<float>()[(l0cBufIdx_ % DOUBLE_BUF_NUM) * L0C_BUFFER_OFFSET],
                      intriParams);
}
#endif

#if defined(QLI_VARIANT_DEFAULT) || \
    defined(QLI_VARIANT_SEED) || \
    defined(QLI_VARIANT_B8_MID_SEED) || \
    defined(QLI_VARIANT_STOCK_MID) || \
    defined(QLI_VARIANT_B1_LONG) || \
    defined(QLI_VARIANT_B8_MID)
template <typename QLIT>
__aicore__ inline void QLIMatmul<QLIT>::LoadWeightToL0a(uint64_t s1gL1Offset, uint64_t l0aByteOffset)
{
    LoadData2DParams loadData2DParams;
    loadData2DParams.startIndex = 0;
    loadData2DParams.repeatTimes = CeilDiv(constInfo_.gSize, BLOCK_CUBE);
    loadData2DParams.srcStride = 1;
    loadData2DParams.dstGap = 0;
    loadData2DParams.ifTranspose = true;
    LoadData(l0a_.template ReinterpretCast<half>()[l0aByteOffset / sizeof(half)],
             weightL1_[(qwL1Mte2BufIdx_ % DOUBLE_BUF_NUM) * WEIGHT_BUFFER_OFFSET + s1gL1Offset * BLOCK_CUBE],
             loadData2DParams);
}
#endif

#if defined(QLI_VARIANT_DEFAULT) || \
    defined(QLI_VARIANT_SEED) || \
    defined(QLI_VARIANT_B8_MID_SEED) || \
    defined(QLI_VARIANT_B1_LONG) || \
    defined(QLI_VARIANT_B8_MID)
template <typename QLIT>
__aicore__ inline void QLIMatmul<QLIT>::InitBuffers(TPipe* pipe)
{
    pipe->InitBuffer(bufQL1_, DOUBLE_BUF_NUM * S1G_BASIC_BLOCK_L1 * D_BASIC_BLOCK * sizeof(Q_T));
    queryL1_ = bufQL1_.Get<Q_T>();
    const uint64_t keySlotCount = UseKeyPrefetch() ? KEY_PREFETCH_SLOT_COUNT : DOUBLE_BUF_NUM;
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
template <bool N256>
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
    loadData3DParams.mExtension = constInfo_.gSize;                    // M height维度目的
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
#endif

#if defined(QLI_VARIANT_DEFAULT_PRIVATE) || \
    defined(QLI_VARIANT_B8_PREFILL)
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
#endif

#if defined(QLI_VARIANT_SEED) || \
    defined(QLI_VARIANT_B8_MID_SEED)
template <typename QLIT>
__aicore__ inline void QLIMatmul<QLIT>::ProcessDecodeN256Window(
    const QLICommon::RunInfo& runInfo, bool previousQwResident)
{
    const bool reuseQw = !runInfo.isFirstS2InnerLoop && previousQwResident &&
        decodeN256PreviousWindow_ + 1 == static_cast<uint64_t>(runInfo.s2Idx) &&
        decodeN256PreviousRequest_ == runInfo.bN2Idx && decodeN256PreviousGroup_ == runInfo.gS1Idx;
    ComputeMm1DecodeN256(runInfo, !reuseQw);
    decodeN256QwResident_ = !runInfo.isLastS2InnerLoop;
    decodeN256PreviousWindow_ = runInfo.s2Idx;
    decodeN256PreviousRequest_ = runInfo.bN2Idx;
    decodeN256PreviousGroup_ = runInfo.gS1Idx;
}
#endif

#if defined(QLI_VARIANT_SHORT) || \
    defined(QLI_VARIANT_STOCK_MID)
template <typename QLIT>
__aicore__ inline void QLIMatmul<QLIT>::InitBuffers(TPipe* pipe)
{
    pipe->InitBuffer(bufQL1_, DOUBLE_BUF_NUM * S1G_BASIC_BLOCK_L1 * D_BASIC_BLOCK * sizeof(Q_T));
    queryL1_ = bufQL1_.Get<Q_T>();
    pipe->InitBuffer(bufKeyL1_, DOUBLE_BUF_NUM * S2_BASIC_BLOCK_L0 * D_BASIC_BLOCK * sizeof(K_T));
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
    AscendC::SetFixpipeNz2ndFlag(s1L0RealCount, constInfo_.s1BaseSize * S2_BASIC_BLOCK_L0 / BLOCK_CUBE,
                                 constInfo_.s2BaseSize);
    AscendC::DataCopy(mm1ResGm_[(runInfo.loop % 2) * constInfo_.mBaseSize / constInfo_.gSize * constInfo_.s2BaseSize +
                                s1GmOffset * intriParams.dstStride + s2GmOffset],
                      cL0_.template ReinterpretCast<float>()[(l0cBufIdx_ % DOUBLE_BUF_NUM) * L0C_BUFFER_OFFSET],
                      intriParams);
}
#endif
