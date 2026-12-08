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
 * \file mixed_quant_sparse_flash_mla_glm_infershape.cpp
 * \brief
 */

#include <register/op_impl_registry.h>
#include "err/ops_err.h"
#include "mixed_quant_sparse_flash_mla_glm_check.h"
#include "shared/common/smla_infershape_common.h"

using namespace ge;
using namespace optiling;

namespace ops {
ge::graphStatus InferShapeMixedQuantSparseFlashMlaGlm(gert::InferShapeContext* context)
{
    OP_CHECK_IF(
        context == nullptr,
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON("MixedQuantSparseFlashMlaGlm", "context", "InferShapeContext is nullptr"),
        return ge::GRAPH_FAILED);
    ge::graphStatus status =
        SMLAInferShape(context, "MixedQuantSparseFlashMlaGlm", MQ_ATTR_RETURN_SOFTMAX_LSE_INDEX, MQ_ATTR_LAYOUT_Q_INDEX,
                       MQ_ATTR_LAYOUT_KV_INDEX, MQ_ATTR_QUANT_SCALE_INDEX, MQ_ATTR_ROPE_HEAD_DIM_INDEX);
    if (status != ge::GRAPH_SUCCESS) {
        return status;
    }
    // V8: signed INT8 PA_BSND 656B shares the asymmetric 576->512 head geometry
    // with quant_mode=2. Shared SMLAInferShape only trims RoPE for quant_mode=2,
    // so apply the same 576->512 adjustment when quant_mode=1 is selected.
    const auto* attrs = context->GetAttrs();
    const int64_t* quantMode = attrs == nullptr ? nullptr : attrs->GetAttrPointer<int64_t>(MQ_ATTR_QUANT_SCALE_INDEX);
    const int64_t* ropeHeadDim =
        attrs == nullptr ? nullptr : attrs->GetAttrPointer<int64_t>(MQ_ATTR_ROPE_HEAD_DIM_INDEX);
    const gert::Shape* queryShape = context->GetInputShape(0);
    gert::Shape* outShape = context->GetOutputShape(0);
    if (quantMode != nullptr && *quantMode == 1 && ropeHeadDim != nullptr && *ropeHeadDim == 64 &&
        queryShape != nullptr && outShape != nullptr && queryShape->GetDimNum() > 0 &&
        queryShape->GetDim(queryShape->GetDimNum() - 1) == 576 &&
        outShape->GetDimNum() == queryShape->GetDimNum()) {
        outShape->SetDim(outShape->GetDimNum() - 1, 512);
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDataTypeMixedQuantSparseFlashMlaGlm(gert::InferDataTypeContext* context)
{
    return SMLAInferDataTypeByInput(context, "MixedQuantSparseFlashMlaGlm");
}

IMPL_OP_INFERSHAPE(MixedQuantSparseFlashMlaGlm)
    .InferShape(InferShapeMixedQuantSparseFlashMlaGlm)
    .InferDataType(InferDataTypeMixedQuantSparseFlashMlaGlm);
} // namespace ops
