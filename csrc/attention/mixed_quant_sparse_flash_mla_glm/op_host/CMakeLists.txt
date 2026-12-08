# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

add_op_to_compiled_list()

if (BUILD_OPEN_PROJECT)
    set(mixed_quant_sparse_flash_mla_glm_depends attention/common CACHE INTERNAL "Dependencies for mixed_quant_sparse_flash_mla_glm")
    target_sources(op_host_aclnnInner PRIVATE
        mixed_quant_sparse_flash_mla_glm_def.cpp
    )
endif()

add_ops_compile_options(
    OP_NAME MixedQuantSparseFlashMlaGlm
    OPTIONS --cce-auto-sync=off
            -Wno-deprecated-declarations
            -Werror
            -mllvm -cce-vf-remove-membar=false
            -mllvm -cce-aicore-hoist-movemask=false
)

add_modules_sources(
    OP_API_INDEPENDENT ON
    OP_API_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../op_api
    OPTYPE mixed_quant_sparse_flash_mla_glm
    ACLNNTYPE aclnn_inner
)

add_tiling_modules()
target_sources(${OPHOST_NAME}_tiling_obj PRIVATE
    arch22/mixed_quant_sparse_flash_mla_glm_tiling.cpp
    checkers/mixed_quant_sparse_flash_mla_glm_checker.cpp
    checkers/mixed_quant_variant_checker.cpp
    shared/checkers/base_checker.cpp
    shared/checkers/checker_runner.cpp
    shared/checkers/common_checker.cpp
    shared/checkers/mask_checker.cpp
    shared/checkers/metadata_checker.cpp
    shared/checkers/paged_attention_checker.cpp
    shared/checkers/seq_len_checker.cpp
    shared/checkers/sinks_checker.cpp
    shared/checkers/softmax_lse_checker.cpp
    shared/checkers/sparse_compression_checker.cpp
)
