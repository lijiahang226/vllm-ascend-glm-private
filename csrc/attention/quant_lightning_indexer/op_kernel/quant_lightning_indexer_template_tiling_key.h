/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef TEMPLATE_TILING_KEY_LI_H_
#define TEMPLATE_TILING_KEY_LI_H_

#include "ascendc/host_api/tiling/template_argument.h"

#define LI_TPL_IN8 2
#define LI_TPL_INT32 3

#define QLI_LAYOUT_TND 1
#define QLI_LAYOUT_PA_BSND 2

#define ASCENDC_TPL_4_BW 4

// UINT keys encode declaration ordinals. Keep the unused slots reserved so
// the five selected kernels retain their original profiling keys.
#define QLI_ARCH22_PA_B1_LONG_SELECTOR 5
#define QLI_ARCH22_PA_KV8K_PREFILL_SELECTOR 3
#define QLI_ARCH22_Q_B8_PREFILL_SELECTOR 2
#define QLI_ARCH22_Q_B8_MID_SEED_SELECTOR 4

ASCENDC_TPL_ARGS_DECL(
    VllmAscendQuantLightningIndexer,
    ASCENDC_TPL_DTYPE_DECL(DT_Q, LI_TPL_IN8),
    ASCENDC_TPL_DTYPE_DECL(DT_K, LI_TPL_IN8),
    ASCENDC_TPL_DTYPE_DECL(DT_OUT, LI_TPL_INT32),
    ASCENDC_TPL_BOOL_DECL(PAGE_ATTENTION, 1, 0),
    ASCENDC_TPL_UINT_DECL(Q_LAYOUT_T, ASCENDC_TPL_4_BW, ASCENDC_TPL_UI_LIST,
                          0, QLI_LAYOUT_TND, QLI_ARCH22_Q_B8_PREFILL_SELECTOR, 3, QLI_ARCH22_Q_B8_MID_SEED_SELECTOR),
    ASCENDC_TPL_UINT_DECL(K_LAYOUT_T, ASCENDC_TPL_4_BW, ASCENDC_TPL_UI_LIST,
                          0, 1, QLI_LAYOUT_PA_BSND, QLI_ARCH22_PA_KV8K_PREFILL_SELECTOR, 4,
                          QLI_ARCH22_PA_B1_LONG_SELECTOR), );

ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_DTYPE_SEL(DT_Q, LI_TPL_IN8),
        ASCENDC_TPL_DTYPE_SEL(DT_K, LI_TPL_IN8),
        ASCENDC_TPL_DTYPE_SEL(DT_OUT, LI_TPL_INT32),
        ASCENDC_TPL_BOOL_SEL(PAGE_ATTENTION, 1),
        ASCENDC_TPL_UINT_SEL(Q_LAYOUT_T, ASCENDC_TPL_UI_LIST, QLI_LAYOUT_TND),
        ASCENDC_TPL_UINT_SEL(K_LAYOUT_T, ASCENDC_TPL_UI_LIST,
                             QLI_LAYOUT_PA_BSND, QLI_ARCH22_PA_B1_LONG_SELECTOR,
                             QLI_ARCH22_PA_KV8K_PREFILL_SELECTOR), ),
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_DTYPE_SEL(DT_Q, LI_TPL_IN8),
        ASCENDC_TPL_DTYPE_SEL(DT_K, LI_TPL_IN8),
        ASCENDC_TPL_DTYPE_SEL(DT_OUT, LI_TPL_INT32),
        ASCENDC_TPL_BOOL_SEL(PAGE_ATTENTION, 1),
        ASCENDC_TPL_UINT_SEL(Q_LAYOUT_T, ASCENDC_TPL_UI_LIST,
                             QLI_ARCH22_Q_B8_PREFILL_SELECTOR, QLI_ARCH22_Q_B8_MID_SEED_SELECTOR),
        ASCENDC_TPL_UINT_SEL(K_LAYOUT_T, ASCENDC_TPL_UI_LIST, QLI_LAYOUT_PA_BSND), ), );

#endif // TEMPLATE_TILING_KEY_LI_H_
