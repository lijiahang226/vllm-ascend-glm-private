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
 * \file quant_lightning_indexer.cpp
 * \brief
 */

#include "kernel_operator.h"
#include "lib/matmul_intf.h"
#include "quant_lightning_indexer_template_tiling_key.h"

#include "arch22/quant_lightning_indexer_kernel_arch22.h"
#include "arch22/quant_lightning_indexer_short_kv.h"
#include "short_arch22/quant_lightning_indexer_kernel_arch22.h"
#include "seed_arch22/quant_lightning_indexer_kernel_arch22.h"
#if !defined(__TILING_KEY__) || (__TILING_KEY__ == 1224933890ULL)
#include "seed_b8_mid_arch22/quant_lightning_indexer_kernel_arch22.h"
#endif
#if !defined(__TILING_KEY__) || (__TILING_KEY__ == 1258488322ULL)
#include "stock_mid_arch22/quant_lightning_indexer_kernel_arch22.h"
#endif
#line 28
#include "b1long_arch22/quant_lightning_indexer_kernel_arch22.h"
#include "b8mid_arch22/quant_lightning_indexer_kernel_arch22.h"
#include "defaultprivate_arch22/quant_lightning_indexer_kernel_arch22.h"
#include "b8prefill_arch22/quant_lightning_indexer_kernel_arch22.h"

using namespace QLIKernel;

template <bool PAGE_ATTENTION>
struct QLILongPrefillType : QLIType<int8_t, int8_t, int32_t, PAGE_ATTENTION,
                                  QLICommon::LI_LAYOUT::TND, QLICommon::LI_LAYOUT::PA_BSND> {
    static constexpr bool longPrefill = true;
};

#define TRY_QLI_SHORT_KV(data, pipe) \
    if constexpr (PAGE_ATTENTION && (((Q_LAYOUT_T == QLI_ARCH22_Q_B8_MID_SEED_SELECTOR || Q_LAYOUT_T == QLI_ARCH22_Q_B16_MID_SEED_SELECTOR || Q_LAYOUT_T == QLI_ARCH22_Q_LONG_PREFILL_SELECTOR) && K_LAYOUT_T == QLI_LAYOUT_PA_BSND) || \
                  (Q_LAYOUT_T == QLI_LAYOUT_TND && (K_LAYOUT_T == QLI_LAYOUT_PA_BSND || \
                   K_LAYOUT_T == QLI_ARCH22_PA_SHORT_SELECTOR || K_LAYOUT_T == QLI_ARCH22_PA_SEED_SELECTOR || \
                   K_LAYOUT_T == QLI_ARCH22_PA_B1_LONG_SELECTOR || K_LAYOUT_T == QLI_ARCH22_PA_B8_32K_SELECTOR || \
                   K_LAYOUT_T == QLI_ARCH22_PA_DEFAULT_PRIVATE_SELECTOR)))) { \
        if (ShortKv::TryWriteIndices(data, actualSeqLengthsQ, actualSeqLengthsK, sparseIndices, pipe)) { \
            return; \
        } \
    }
#line 49

#define INVOKE_LI_NO_KFC_OP_TYPE(templateClass, ...) \
    do { \
        GET_TILING_DATA_WITH_STRUCT(QLITilingData, tiling_data_in, tiling); \
        TRY_QLI_SHORT_KV(tiling_data_in, tPipe); \
        templateClass<__VA_ARGS__> op; \
        const QLITilingData* __restrict tiling_data = &tiling_data_in; \
        op.Init(query, key, weights, queryScale, keyScale, actualSeqLengthsQ, actualSeqLengthsK, blocktable, \
                sparseIndices, user, tiling_data, &tPipe); \
        op.Process(); \
    } while (0)

#define INVOKE_LI_NO_KFC_OP_IMPL(templateClass, ...) \
    INVOKE_LI_NO_KFC_OP_TYPE(templateClass, QLIType<__VA_ARGS__>)

template <int DT_Q, int DT_K, int DT_OUT, int PAGE_ATTENTION, int Q_LAYOUT_T, int K_LAYOUT_T>
__global__ __aicore__ void vllm_ascend_quant_lightning_indexer(__gm__ uint8_t* query, __gm__ uint8_t* key, __gm__ uint8_t* weights,
                                                   __gm__ uint8_t* queryScale, __gm__ uint8_t* keyScale,
                                                   __gm__ uint8_t* actualSeqLengthsQ, __gm__ uint8_t* actualSeqLengthsK,
                                                   __gm__ uint8_t* blocktable, __gm__ uint8_t* sparseIndices,
                                                   __gm__ uint8_t* workspace, __gm__ uint8_t* tiling)
{
    TPipe tPipe;
    __gm__ uint8_t* user = GetUserWorkspace(workspace);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);

#if !defined(__TILING_KEY__) || (__TILING_KEY__ == 1191379458ULL)
    if constexpr (Q_LAYOUT_T == QLI_ARCH22_Q_LONG_PREFILL_SELECTOR) {
        INVOKE_LI_NO_KFC_OP_TYPE(QLIKernel::QLIPreload, QLILongPrefillType<PAGE_ATTENTION>);
        return;
    }
#endif
#if !defined(__TILING_KEY__) || (__TILING_KEY__ == 1224933890ULL)
    if constexpr (Q_LAYOUT_T == QLI_ARCH22_Q_B8_MID_SEED_SELECTOR && K_LAYOUT_T == QLI_LAYOUT_PA_BSND) {
        INVOKE_LI_NO_KFC_OP_IMPL(QLIB8MidSeedKernel::QLIPreload, int8_t, int8_t, int32_t, PAGE_ATTENTION,
                                 QLICommon::LI_LAYOUT::TND, QLICommon::LI_LAYOUT::PA_BSND);
    } else
#endif
#if !defined(__TILING_KEY__) || (__TILING_KEY__ == 1258488322ULL)
    if constexpr (Q_LAYOUT_T == QLI_ARCH22_Q_B16_MID_SEED_SELECTOR && K_LAYOUT_T == QLI_LAYOUT_PA_BSND) {
        INVOKE_LI_NO_KFC_OP_IMPL(StockMidQLIKernel::QLIPreload, int8_t, int8_t, int32_t, PAGE_ATTENTION,
                                 QLICommon::LI_LAYOUT::TND, QLICommon::LI_LAYOUT::PA_BSND);
    } else
#endif
#line 91
    if constexpr (K_LAYOUT_T == QLI_ARCH22_PA_SHORT_SELECTOR) {
        INVOKE_LI_NO_KFC_OP_IMPL(QLIShortKernel::QLIPreload, int8_t, int8_t, int32_t, PAGE_ATTENTION,
                                 LI_LAYOUT(Q_LAYOUT_T), QLICommon::LI_LAYOUT::PA_BSND);
    } else if constexpr (K_LAYOUT_T == QLI_ARCH22_PA_SEED_SELECTOR) {
        INVOKE_LI_NO_KFC_OP_IMPL(QLISeedKernel::QLIPreload, int8_t, int8_t, int32_t, PAGE_ATTENTION,
                                 LI_LAYOUT(Q_LAYOUT_T), QLICommon::LI_LAYOUT::PA_BSND);
    } else if constexpr (K_LAYOUT_T == QLI_ARCH22_PA_B1_LONG_SELECTOR) {
        INVOKE_LI_NO_KFC_OP_IMPL(QLIB1LongKernel::QLIPreload, int8_t, int8_t, int32_t, PAGE_ATTENTION,
                                 LI_LAYOUT(Q_LAYOUT_T), QLICommon::LI_LAYOUT::PA_BSND);
    } else if constexpr (K_LAYOUT_T == QLI_ARCH22_PA_B8_32K_SELECTOR) {
        INVOKE_LI_NO_KFC_OP_IMPL(QLIB8MidKernel::QLIPreload, int8_t, int8_t, int32_t, PAGE_ATTENTION,
                                 LI_LAYOUT(Q_LAYOUT_T), QLICommon::LI_LAYOUT::PA_BSND);
    } else if constexpr (K_LAYOUT_T == QLI_ARCH22_PA_DEFAULT_PRIVATE_SELECTOR) {
        INVOKE_LI_NO_KFC_OP_IMPL(QLIDefaultPrivateKernel::QLIPreload, int8_t, int8_t, int32_t, PAGE_ATTENTION,
                                 LI_LAYOUT(Q_LAYOUT_T), QLICommon::LI_LAYOUT::PA_BSND);
    } else if constexpr (Q_LAYOUT_T == QLI_ARCH22_Q_B8_PREFILL_SELECTOR && K_LAYOUT_T == QLI_LAYOUT_PA_BSND) {
        INVOKE_LI_NO_KFC_OP_IMPL(QLIB8PrefillKernel::QLIPreload, int8_t, int8_t, int32_t, PAGE_ATTENTION,
                                 QLICommon::LI_LAYOUT::TND, QLICommon::LI_LAYOUT::PA_BSND);
    } else {
        INVOKE_LI_NO_KFC_OP_IMPL(QLIPreload, int8_t, int8_t, int32_t, PAGE_ATTENTION, LI_LAYOUT(Q_LAYOUT_T),
                                 LI_LAYOUT(K_LAYOUT_T));
    }
}
