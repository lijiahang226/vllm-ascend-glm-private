/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QUANT_LIGHTNING_INDEXER_BASELINE_H
#define QUANT_LIGHTNING_INDEXER_BASELINE_H

#include "quant_lightning_indexer_cube_base.h"
#include "quant_lightning_indexer_schedule_base.h"
#include "quant_lightning_indexer_vector_base.h"

namespace QLIKernel {

template <typename QLIT>
class BaselineCube : public QLICubeBase<QLIT> {
public:
    using Base = QLICubeBase<QLIT>;
    __aicore__ inline void InitParams(const ConstInfo& constInfo) { this->constInfo_ = constInfo; }
    __aicore__ inline void InitBuffers(TPipe* pipe) { this->InitBuffersBase(pipe); }
    __aicore__ inline void ComputeMm1(const RunInfo& runInfo) { this->template ComputeMm1Tiles<false>(runInfo); }
};

template <typename QLIT>
class BaselineVector : public QLIVectorBase<QLIT> {
public:
    using Base = QLIVectorBase<QLIT>;

    __aicore__ inline void InitParams(const ConstInfo& constInfo) { this->InitParamsBase(constInfo); }

    __aicore__ inline void InitBuffers(TPipe* pipe)
    {
        pipe->InitBuffer(this->paramBuf_, LD_PARAM_NUM * sizeof(int64_t));
        pipe->InitBuffer(this->inQueue_, 2, this->s2BaseSize_ * sizeof(float) * 2);
        pipe->InitBuffer(this->outQueue_, 1, BASE_TOPK * sizeof(float));
        pipe->InitBuffer(this->indexBuf_, this->s2BaseSize_ * sizeof(int32_t));
        pipe->InitBuffer(this->tmpBuf_, 64 * 1024);
        pipe->InitBuffer(this->sortOutBuf_, CeilDiv(this->s1BaseSize_, 2) * BASE_TOPK_VALUE_IDX_SIZE * sizeof(float));

        this->globalTopkIndice_ = this->indexBuf_.template Get<int32_t>();
        this->globalTopkUb_ = this->sortOutBuf_.template Get<float>();
        ArithProgression<int32_t>(this->globalTopkIndice_, 0, 1, this->s2BaseSize_);
        this->InitLdParamsSentinel();
    }

    __aicore__ inline void ProcessVec0(const RunInfo& info) { this->template ProcessVec0Base<false>(info); }
    __aicore__ inline void ProcessVec1(const RunInfo& info) { this->template ProcessBaselineVec1<true>(info); }
    __aicore__ inline void ProcessLD() { this->ProcessLDBase(); }
};

template <typename QLIT>
class BaselineKernel : public QLIScheduleBase<QLIT, BaselineCube<QLIT>, BaselineVector<QLIT>> {
public:
    using Base = QLIScheduleBase<QLIT, BaselineCube<QLIT>, BaselineVector<QLIT>>;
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
        this->SplitCoreBase(this->aiCoreIdx, this->usedCoreNum, this->splitCoreInfo);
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
        this->ProcessMainBase();
        if ASCEND_IS_AIV {
            this->vectorService.InitLDBuffers(this->pipe);
            ICachePreLoad(Base::LD_PREFETCH_LEN);
            SyncAll();
            if (this->splitCoreInfo.isLD) {
                this->vectorService.ProcessLD();
            }
        }
    }
};

} // namespace QLIKernel

#endif // QUANT_LIGHTNING_INDEXER_BASELINE_H
