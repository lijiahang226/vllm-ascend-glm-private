// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#pragma once

#include <limits>

#include "../../aclnn_torch_adapter/op_api_common.h"

namespace vllm_ascend {

inline at::Tensor glm54_quant_lightning_indexer(
    const at::Tensor& query,
    const at::Tensor& key,
    const at::Tensor& weights,
    const at::Tensor& queryScale,
    const at::Tensor& keyScale,
    const at::Tensor& actualSeqLengthsQuery,
    const at::Tensor& actualSeqLengthsKey,
    const at::Tensor& blockTable)
{
    TORCH_CHECK(query.dim() == 3 && query.size(1) == 32 && query.size(2) == 128,
                "GLM-5.4 QLI requires TND query [T, 32, 128]");
    TORCH_CHECK(key.dim() == 4 && key.size(1) == 128 && key.size(2) == 1 && key.size(3) == 128,
                "GLM-5.4 QLI requires PA_BSND key [blocks, 128, 1, 128]");
    TORCH_CHECK(keyScale.dim() == 3 && keyScale.size(0) == key.size(0) &&
                    keyScale.size(1) == 128 && keyScale.size(2) == 1,
                "GLM-5.4 QLI requires PA key scales [blocks, 128, 1]");
    TORCH_CHECK(query.scalar_type() == at::kChar && key.scalar_type() == at::kChar &&
                    weights.scalar_type() == at::kHalf && queryScale.scalar_type() == at::kHalf &&
                    keyScale.scalar_type() == at::kHalf,
                "GLM-5.4 QLI requires INT8 query/key and FP16 weights/scales");
    const auto pageStride = [](const at::Tensor& tensor) -> int64_t {
        if (tensor.is_contiguous()) {
            return -1;
        }
        int64_t expected = 1;
        for (int64_t axis = tensor.dim() - 1; axis > 0; --axis) {
            if (tensor.size(axis) > 1) {
                TORCH_CHECK(tensor.stride(axis) == expected, "GLM-5.4 QLI supports strides only between cache pages");
            }
            expected *= tensor.size(axis);
        }
        return tensor.stride(0);
    };

    char layoutQuery[] = "TND";
    char layoutKey[] = "PA_BSND";
    constexpr int64_t quantMode = 0;
    constexpr int64_t sparseCount = 2048;
    constexpr int64_t sparseMode = 3;
    constexpr int64_t fullWindow = std::numeric_limits<int64_t>::max();
    const int64_t keyStride = pageStride(key);
    const int64_t keyScaleStride = pageStride(keyScale);
    at::Tensor indices = at::empty({query.size(0), 1, sparseCount}, query.options().dtype(at::kInt));
    auto contiguousQuery = query.contiguous();
    auto contiguousWeights = weights.contiguous();
    auto contiguousQueryScale = queryScale.contiguous();
    auto queryLengths = actualSeqLengthsQuery.contiguous();
    auto keyLengths = actualSeqLengthsKey.contiguous();
    auto pages = blockTable.contiguous();
    EXEC_NPU_CMD(aclnnVllmAscendQuantLightningIndexer, contiguousQuery, key, contiguousWeights,
                 contiguousQueryScale, keyScale, queryLengths, keyLengths, pages,
                 quantMode, quantMode, layoutQuery, layoutKey, sparseCount, sparseMode,
                 fullWindow, fullWindow, keyStride, keyScaleStride, indices);
    return indices;
}

} // namespace vllm_ascend
