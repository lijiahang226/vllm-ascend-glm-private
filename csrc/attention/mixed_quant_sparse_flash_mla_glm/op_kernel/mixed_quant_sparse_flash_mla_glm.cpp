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
 * \file mixed_quant_sparse_flash_mla_glm.cpp
 * \brief V6.1 A3 (arch22) self-contained entry: one kernel, one tiling key,
 *        and no metadata tensor at all.
 *
 * Contract: layout_q=TND, layout_kv=PA_BSND (656B per-token interleaved),
 * quant_mode=2, CSA template, topk_value_mode=1. The host rejects everything
 * else, so the single ASCENDC_TPL_SEL selection below instantiates exactly one
 * kernel object.
 */

#if ASC_DEVKIT_MAJOR >= 9
#include "kernel_vec_intf.h"
#include "kernel_cube_intf.h"
#else
#include "kernel_operator.h"
#endif
#include "lib/matmul_intf.h"
#include "arch22/mixed_quant_sparse_flash_mla_glm_template_tiling_key_arch22.h"
#include "arch22/mixed_quant_sparse_flash_mla_glm_qm2_kernel.h"

using namespace AscendC;

template <int FLASH_DECODE, int LAYOUT_T, int KV_LAYOUT_T, int TEMPLATE_MODE, int SPLIT_G, int QUANT_MODE,
          int KV_DTYPE, int BATCH_CONSISTENCY, int IS_VEC_S2PHYADDR, int HIGH_PERF, int TOPK_VALUE_MODE>
__global__ __aicore__ void mixed_quant_sparse_flash_mla_glm(
    __gm__ uint8_t* query, __gm__ uint8_t* oriKV, __gm__ uint8_t* cmpKV, __gm__ uint8_t* oriSparseIndices,
    __gm__ uint8_t* cmpSparseIndices, __gm__ uint8_t* oriBlockTable, __gm__ uint8_t* cmpBlockTable,
    __gm__ uint8_t* cuSeqlensQ, __gm__ uint8_t* cuSeqlensOriKv, __gm__ uint8_t* cuSeqlensCmpKv,
    __gm__ uint8_t* seqUsedQ, __gm__ uint8_t* seqUsedOriKv, __gm__ uint8_t* seqUsedCmpKv, __gm__ uint8_t* cmpResidualKv,
    __gm__ uint8_t* oriTopkLength, __gm__ uint8_t* cmpTopkLength, __gm__ uint8_t* sinks,
    __gm__ uint8_t* attentionOut, __gm__ uint8_t* softmax_lse, __gm__ uint8_t* workspace, __gm__ uint8_t* tiling)
{
    static_assert(FLASH_DECODE == 0, "V6.0 A3 model-only supports one CSA decode flag");
    static_assert(LAYOUT_T == QSMLA_LAYOUT_TND, "V6.0 A3 model-only requires layout_q=TND");
    static_assert(KV_LAYOUT_T == QSMLA_LAYOUT_PA_BSND, "V6.0 A3 model-only requires layout_kv=PA_BSND");
    static_assert(TEMPLATE_MODE == CSA_TEMPLATE, "V6.0 A3 model-only supports the CSA template");
    static_assert(SPLIT_G == 0, "V6.0 A3 model-only does not Split-G");
    static_assert(QUANT_MODE == QUANT_NONCONTIGUOUS, "V6.0 A3 model-only requires quant_mode=2");
    static_assert(KV_DTYPE == DTYPE_FP8_E4M3FN, "V6.0 A3 model-only requires FP8 E4M3FN KV");
    static_assert(BATCH_CONSISTENCY == 0, "V6.0 A3 model-only does not support batch consistency");
    static_assert(IS_VEC_S2PHYADDR == 0, "V6.0 A3 model-only uses the QM2 S2 physical address path");
    static_assert(HIGH_PERF == 0, "V6.0 A3 model-only keeps the V5 baseline pipeline");
    static_assert(TOPK_VALUE_MODE == TOPK_INDEX, "V6.0 A3 model-only requires topk_value_mode=1");
    // Optional tensors are absent on the model contract; the parameter slots
    // (oriSparseIndices, cuSeqlensOriKv/CmpKv, cmpResidualKv, ori/cmp topk length,
    // sinks) stay in the ABI but are never read by this kernel.
    (void)oriSparseIndices;
    (void)cuSeqlensOriKv;
    (void)cuSeqlensCmpKv;
    (void)cmpResidualKv;
    (void)oriTopkLength;
    (void)cmpTopkLength;
    (void)sinks;

    REGISTER_TILING_DEFAULT(optiling::MixedQuantSparseFlashMlaGlmQm2TilingData);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);

    TPipe tPipe;
    __gm__ uint8_t* user = GetUserWorkspace(workspace);
    GET_TILING_DATA_WITH_STRUCT(optiling::MixedQuantSparseFlashMlaGlmQm2TilingData, qm2TilingData, tiling);
    MqsmlaQm2::Kernel op;
    op.Init(tPipe, qm2TilingData, query, oriKV, cmpKV, oriBlockTable, cmpBlockTable, cmpSparseIndices, cuSeqlensQ,
            seqUsedQ, seqUsedOriKv, seqUsedCmpKv, attentionOut, softmax_lse, user);
    op.Process();
}
