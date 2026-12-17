/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <string>

#include <graph/utils/type_utils.h>
#include <register/op_impl_registry.h>

#include "err/ops_err.h"
#include "log/log.h"

namespace ops {
namespace {
constexpr uint32_t QUERY_INDEX = 0;
constexpr uint32_t KEY_INDEX = 1;
constexpr uint32_t ATTR_QUERY_LAYOUT_INDEX = 2;
constexpr uint32_t ATTR_KEY_LAYOUT_INDEX = 3;
constexpr uint32_t ATTR_SPARSE_COUNT_INDEX = 4;
} // namespace

static ge::graphStatus InferShapeVllmAscendQuantLightningIndexer(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        OP_LOGE("VllmAscendQuantLightningIndexer", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    const gert::Shape* queryShape = context->GetInputShape(QUERY_INDEX);
    const gert::Shape* keyShape = context->GetInputShape(KEY_INDEX);
    gert::Shape* outShape = context->GetOutputShape(0);
    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, queryShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, keyShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, outShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);

    const char* queryLayout = attrs->GetStr(ATTR_QUERY_LAYOUT_INDEX);
    const char* keyLayout = attrs->GetStr(ATTR_KEY_LAYOUT_INDEX);
    const int64_t* sparseCount = attrs->GetInt(ATTR_SPARSE_COUNT_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, queryLayout);
    OP_CHECK_NULL_WITH_CONTEXT(context, keyLayout);
    OP_CHECK_NULL_WITH_CONTEXT(context, sparseCount);
    if (std::string(queryLayout) != "TND") {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON("VllmAscendQuantLightningIndexer", "layout_query", queryLayout,
                                              "Layout_query must be TND");
        return ge::GRAPH_FAILED;
    }
    if (std::string(keyLayout) != "PA_BSND") {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON("VllmAscendQuantLightningIndexer", "layout_key", keyLayout,
                                              "Layout_key must be PA_BSND");
        return ge::GRAPH_FAILED;
    }
    if (queryShape->GetDimNum() != 3 || keyShape->GetDimNum() != 4 || *sparseCount <= 0) {
        OP_LOGE("VllmAscendQuantLightningIndexer",
                "Invalid tensor rank or sparse_count for TND/PA_BSND infer shape");
        return ge::GRAPH_FAILED;
    }

    outShape->SetDimNum(3);
    outShape->SetDim(0, queryShape->GetDim(0));
    outShape->SetDim(1, keyShape->GetDim(2));
    outShape->SetDim(2, *sparseCount);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeVllmAscendQuantLightningIndexer(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        OP_LOGE("VllmAscendQuantLightningIndexer", "InferDataTypeContext context is nullptr");
        return ge::GRAPH_FAILED;
    }
    context->SetOutputDataType(0, ge::DT_INT32);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(VllmAscendQuantLightningIndexer)
    .InferShape(InferShapeVllmAscendQuantLightningIndexer)
    .InferDataType(InferDataTypeVllmAscendQuantLightningIndexer);
} // namespace ops
