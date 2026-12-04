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
 * \file quant_lightning_indexer_v2_topk.h
 * \brief
 */
#ifndef QUANT_LIGHTNING_INDEXER_V2_TOPK_H
#define QUANT_LIGHTNING_INDEXER_V2_TOPK_H

#include "kernel_operator.h"
#include "vf_topk.h"
#include "vf_topk_16_gather_quant_v2.h"

namespace topk {
template <typename T>
class LITopk {
public:
    __aicore__ inline void operator()(LocalTensor<uint32_t> &outputIdxLocal, LocalTensor<T> &inputLocal,
                                      uint32_t s2SeqLen)
    {}
};

// Radix selection visits equal cutoff keys in input order. Each merge
// puts the already-selected prefix before the next consecutive range, so
// ties keep the lower logical token IDs independent of chunk and core splits.
template <bool LD>
__simd_vf__ void RemapFp32TopK(__ubuf__ uint32_t *out, __ubuf__ uint32_t *picked,
                              __ubuf__ uint32_t *ids, uint32_t keep, uint32_t offset, uint32_t loops)
{
    auto all = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALL>();
    for (uint32_t i = 0; i < loops; ++i) {
        Reg::RegTensor<uint32_t> positions, mapped;
        Reg::LoadAlign<uint32_t>(positions, picked + i * 64);
        if constexpr (LD) {
            Reg::Gather(mapped, ids, positions, all);
        } else {
            Reg::MaskReg old;
            Reg::Compares<uint32_t, CMPMODE::LT>(old, positions, keep, all);
            Reg::RegTensor<uint32_t> fresh;
            Reg::Adds(fresh, positions, offset, all);
            Reg::Gather(mapped, ids, positions, old);
            Reg::Select(mapped, mapped, fresh, old);
        }
        Reg::StoreAlign<uint32_t>(out + i * 64, mapped, all);
    }
}

template <>
class LITopk<uint32_t> {
public:
    __aicore__ inline void Init(uint32_t topK, uint32_t trunkLen)
    {
        topK_ = topK;
        trunkLen_ = trunkLen;
    }

    __aicore__ inline uint32_t GetSharedTmpBufferSize() const
    {
        // One extra vector covers the cutoff scan's final partial vector.
        return (2 * topK_ + 5 * 256 + 2 * 64) * sizeof(uint32_t);
    }

    __aicore__ inline void InitBuffers(LocalTensor<uint32_t> &scratch, LocalTensor<uint32_t> &)
    {
        picked_ = scratch;
        history_ = picked_[topK_ + 64];
        histogram_ = history_[topK_];
        bin0_ = histogram_[256];
        bin1_ = bin0_[256];
        bin2_ = bin1_[256];
        bin3_ = bin2_[256];
        kth_ = bin3_[256];
    }

    __aicore__ inline void TopK(LocalTensor<uint32_t> &input, LocalTensor<uint32_t> &output,
                                LocalTensor<uint32_t> &values, uint32_t length, uint32_t loop,
                                uint32_t total, bool, bool, uint32_t offset)
    {
        Select(input, values, length);
        if (loop == 0) {
            AscendC::DataCopy(output, picked_, topK_);
        } else {
            RemapFp32TopK<false>((__ubuf__ uint32_t *)output.GetPhyAddr(),
                (__ubuf__ uint32_t *)picked_.GetPhyAddr(), (__ubuf__ uint32_t *)history_.GetPhyAddr(),
                topK_, loop * trunkLen_ - topK_, topK_ / 64);
        }
        PipeBarrier<PIPE_V>();
        if (loop + 1 < total) {
            AscendC::DataCopy(history_, output, topK_);
            PipeBarrier<PIPE_V>();
        }
        if (offset != 0) {
            topkb16gather::IndicesAddOffset(output, offset, topK_);
        }
    }

    __aicore__ inline void LdTopK(LocalTensor<uint32_t> &input, LocalTensor<uint32_t> ids,
                                  LocalTensor<uint32_t> &output, LocalTensor<uint32_t> &values,
                                  uint32_t length, uint32_t, uint32_t)
    {
        Select(input, values, length);
        RemapFp32TopK<true>((__ubuf__ uint32_t *)output.GetPhyAddr(),
            (__ubuf__ uint32_t *)picked_.GetPhyAddr(), (__ubuf__ uint32_t *)ids.GetPhyAddr(),
            0, 0, topK_ / 64);
        PipeBarrier<PIPE_V>();
    }

private:
    __aicore__ inline void Select(LocalTensor<uint32_t> &input, LocalTensor<uint32_t> &values,
                                  uint32_t length)
    {
        topkb32::LiTopKVF(picked_, values, input, picked_, values, histogram_,
                          bin0_, bin1_, bin2_, bin3_, kth_, topK_, length);
        PipeBarrier<PIPE_V>();
    }

    LocalTensor<uint32_t> picked_, history_, histogram_, bin0_, bin1_, bin2_, bin3_, kth_;
    uint32_t topK_, trunkLen_;
};

template <>
class LITopk<uint16_t> {
public:
    __aicore__ inline uint32_t GetSharedTmpBufferSize()
    {
        // 2 * QLIV2Common::Align(topK, (uint32_t)256): 两块hisIndexLocal;
        // 3 * 256: histogramsLocal idxHighLocal idxLowLocal; 64: nkValueLocal
        uint64_t bufferSize1 = (2 * QLIV2Common::Align(topK, (uint32_t)256) + 3 * 256 + 64) * sizeof(uint32_t);
        // QLIV2Common::Align(topK, (uint32_t)256) + trunkLen：tmpIndexLocal
        uint64_t bufferSize2 = (QLIV2Common::Align(topK, (uint32_t)256) + trunkLen) * sizeof(uint16_t);
        uint64_t reuseBufferSize = QLIV2Common::Align(topK, (uint32_t)256) * sizeof(uint32_t);
        return bufferSize1 + bufferSize2 - reuseBufferSize;
    }

    __aicore__ inline void Init(uint32_t topK, uint32_t trunkLen)
    {
        this->topK = topK;
        this->trunkLen = trunkLen;
    }

    __aicore__ inline void InitBuffers(LocalTensor<uint32_t> &sharedTmpBuffer, LocalTensor<uint32_t> &indicesOutLocal)
    {
        LocalTensor<uint32_t> hisIndexLocal1 = indicesOutLocal;
        LocalTensor<uint32_t> hisIndexLocal2 = sharedTmpBuffer[0];
        hisIndexLocal[0] = hisIndexLocal1;
        hisIndexLocal[1] = hisIndexLocal2;
        histogramsLocal = hisIndexLocal2[QLIV2Common::Align(topK, (uint32_t)256)];
        idxHighLocal = histogramsLocal[256];
        idxLowLocal = idxHighLocal[256];
        nkValueLocal = idxLowLocal[256];
        LocalTensor<uint32_t> tmpIndexLocalTmp = nkValueLocal[64];
        tmpIndexLocal = tmpIndexLocalTmp.template ReinterpretCast<uint16_t>();
    }

    __aicore__ inline void TopK(LocalTensor<uint16_t> &mrgValueLocal, LocalTensor<uint32_t> &indicesOutLocal,
                                LocalTensor<uint16_t> &hisValueLocal, uint32_t s2SeqLen, uint32_t loopIdx,
                                uint32_t s2LoopNum, bool isNeedLD, bool returnValueFlag, uint32_t outputIdxOffset)
    {
        // true: 开启返回hisValueLocal
        if (s2LoopNum == 1) {
            if (isNeedLD || returnValueFlag) {
                topkb16gather::LiTopKVF<true>(tmpIndexLocal, hisValueLocal, mrgValueLocal, histogramsLocal,
                                              idxHighLocal, idxLowLocal, nkValueLocal, topK, s2SeqLen);
            } else {
                topkb16gather::LiTopKVF<false>(tmpIndexLocal, hisValueLocal, mrgValueLocal, histogramsLocal,
                                               idxHighLocal, idxLowLocal, nkValueLocal, topK, s2SeqLen);
            }
            PipeBarrier<PIPE_V>();
            Cast(indicesOutLocal, tmpIndexLocal, RoundMode::CAST_NONE, topK);
            if (outputIdxOffset != 0) {
                topkb16gather::IndicesAddOffset(indicesOutLocal, outputIdxOffset, topK);
            }
            return;
        }
        if (loopIdx == 0 && !isNeedLD) {
            topkb16gather::LiTopKVF<true>(tmpIndexLocal, hisValueLocal, mrgValueLocal, histogramsLocal, idxHighLocal,
                                          idxLowLocal, nkValueLocal, topK, s2SeqLen);
            PipeBarrier<PIPE_V>();
            Cast(hisIndexLocal[(loopIdx + 1) % 2], tmpIndexLocal, RoundMode::CAST_NONE, topK);
        } else if (loopIdx != 0 && !isNeedLD) {
            topkb16gather::LiTopKVF<true>(tmpIndexLocal, hisValueLocal, mrgValueLocal, histogramsLocal, idxHighLocal,
                                          idxLowLocal, nkValueLocal, topK, s2SeqLen);
            PipeBarrier<PIPE_V>();
            uint32_t curProcess = topK < trunkLen ? loopIdx * trunkLen - QLIV2Common::Align(topK, (uint32_t)256) :
                                                    (loopIdx - 1) * trunkLen;
            topkb16gather::LiTopKGatherVF(hisIndexLocal[(loopIdx + 1) % 2], hisValueLocal, mrgValueLocal, tmpIndexLocal,
                                          hisIndexLocal[loopIdx % 2], topK, curProcess, s2SeqLen);
            if (loopIdx == s2LoopNum - 1) {
                PipeBarrier<PIPE_V>();
                if ((loopIdx + 1) % 2 == 1) { // 2:pingpong
                    AscendC::DataCopy(indicesOutLocal, hisIndexLocal[(loopIdx + 1) % 2],
                                      QLIV2Common::Align(topK, (uint32_t)256));
                }
            }
        }

        if (loopIdx == 0 && isNeedLD) {
            topkb16gather::LiTopKVF<true>(tmpIndexLocal, hisValueLocal, mrgValueLocal, histogramsLocal, idxHighLocal,
                                          idxLowLocal, nkValueLocal, topK, s2SeqLen);
            PipeBarrier<PIPE_V>();
            Cast(hisIndexLocal[(loopIdx + 1) % 2], tmpIndexLocal, RoundMode::CAST_NONE, topK);
            PipeBarrier<PIPE_V>();
            AscendC::DataCopy(indicesOutLocal, hisIndexLocal[(loopIdx + 1) % 2],
                              QLIV2Common::Align(topK, (uint32_t)256));
        } else if (loopIdx != 0 && isNeedLD) {
            topkb16gather::LiTopKVF<true>(tmpIndexLocal, hisValueLocal, mrgValueLocal, histogramsLocal, idxHighLocal,
                                          idxLowLocal, nkValueLocal, topK, s2SeqLen);
            PipeBarrier<PIPE_V>();
            uint32_t curProcess = topK < trunkLen ? loopIdx * trunkLen - QLIV2Common::Align(topK, (uint32_t)256) :
                                                    (loopIdx - 1) * trunkLen;
            topkb16gather::LiTopKGatherVF(hisIndexLocal[(loopIdx + 1) % 2], hisValueLocal, mrgValueLocal, tmpIndexLocal,
                                          hisIndexLocal[loopIdx % 2], topK, curProcess, s2SeqLen);
            PipeBarrier<PIPE_V>();
            AscendC::DataCopy(indicesOutLocal, hisIndexLocal[(loopIdx + 1) % 2],
                              QLIV2Common::Align(topK, (uint32_t)256));
        }
        if (outputIdxOffset != 0) {
            topkb16gather::IndicesAddOffset(indicesOutLocal, outputIdxOffset, topK);
        }
    }
    __aicore__ inline void LdTopK(LocalTensor<uint16_t> &mrgValueLocal, LocalTensor<uint32_t> indexLocal,
                                  LocalTensor<uint32_t> &indicesOutLocal, LocalTensor<uint16_t> &hisValueLocal,
                                  uint32_t s2SeqLen, uint32_t loopIdx, uint32_t s2LoopNum)
    {
        topkb16gather::LiTopKVF<true>(tmpIndexLocal, hisValueLocal, mrgValueLocal, histogramsLocal, idxHighLocal,
                                      idxLowLocal, nkValueLocal, topK, s2SeqLen);
        PipeBarrier<PIPE_V>();
        topkb16gather::LiTopKLDGatherVF(indicesOutLocal, tmpIndexLocal, indexLocal, topK);
    }

private:
    LocalTensor<uint32_t> hisIndexLocal[2]; // 每trunkLen长度的s2选出的topK个索引
    LocalTensor<uint32_t> histogramsLocal;  // 直方图的临时Buf 256 * 4B
    LocalTensor<uint32_t> idxHighLocal;     // 输入数据高8位Buf 256 * 4B
    LocalTensor<uint32_t> idxLowLocal;      // 输入数据低8位Buf 256 * 4B
    LocalTensor<uint32_t> nkValueLocal;     // next_k 暂存Buf 64 * 4B
    LocalTensor<uint16_t> tmpIndexLocal;    // 每trunkLen + topK的临时index
    uint32_t topK = 512;
    uint32_t trunkLen = 16384;
};
} // namespace topk
#endif // QUANT_LIGHTNING_INDEXER_V2_TOPK_H
