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
 * \file mixed_quant_sparse_flash_mla_glm_tiling.h
 * \brief
 */
#ifndef MIXED_QUANT_SPARSE_FLASH_MLA_TILING_H
#define MIXED_QUANT_SPARSE_FLASH_MLA_TILING_H

#include <graph/utils/type_utils.h>
#include <exe_graph/runtime/tiling_context.h>
#include <tiling/platform/platform_ascendc.h>
#include "register/tilingdata_base.h"
#include "register/op_def_registry.h"
#include "tiling/tiling_api.h"
#include "log/log.h"
#include "err/ops_err.h"
#include "platform/platform_info.h"
#include "mixed_quant_sparse_flash_mla_glm_check.h"
#include "shared/common/smla_host_common_defs.h"

namespace optiling {

std::string MQSMLALayoutToSerialString(MQSMLALayout layout);

// ---------------算子Tiling类---------------
class MixedQuantSparseFlashMlaGlmTiling {
public:
    explicit MixedQuantSparseFlashMlaGlmTiling(gert::TilingContext* context)
        : context_(context) {};
    ge::graphStatus DoOpTiling(MQSMLATilingInfo* tilingInfo);

private:
    ge::graphStatus DoFp8PlanarCsaTiling(const MQSMLATilingInfo& info);
    gert::TilingContext* context_ = nullptr;
    uint32_t blockDim_{0};
    uint64_t workspaceSize_{0};
    uint64_t tilingKey_{0};

    MQSMLATilingInfo* qsmlaInfo_ = nullptr;
};

} // namespace optiling
#endif
