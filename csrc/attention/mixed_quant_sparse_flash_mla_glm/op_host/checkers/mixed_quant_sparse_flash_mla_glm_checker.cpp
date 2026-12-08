/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "mixed_quant_sparse_flash_mla_glm_checker.h"
#include <memory>
#include "mixed_quant_variant_checker.h"
#include "../shared/checkers/checker_adapter.h"
#include "../shared/checkers/checker_runner.h"
// V6.1 self-contained operator: the shared runner's MetadataChecker demands a
// metadata tensor that no longer exists in the op prototype, so the common
// checkers are registered explicitly here without it.
#include "../shared/checkers/common_checker_sparse_flash_mla.h"
#include "../shared/checkers/mask_checker_sparse_flash_mla.h"
#include "../shared/checkers/paged_attention_checker_sparse_flash_mla.h"
#include "../shared/checkers/seq_len_checker_sparse_flash_mla.h"
#include "../shared/checkers/sinks_checker_sparse_flash_mla.h"
#include "../shared/checkers/softmax_lse_checker_sparse_flash_mla.h"
#include "../shared/checkers/sparse_compression_checker.h"

namespace optiling {
namespace {
using qsmla_glm_checker::CheckContext;

// The shared sparse_flash_mla CommonChecker still hardcodes the 648-byte record
// width for arch22 quant_mode=2. PA_BSND (656-byte interleaved) therefore
// presents a 648-wide shape view to the shared checker; the real layout/width
// agreement is validated in Process() below and again in the arch22 tiling.
// The extra Shape storage keeps that view alive for the whole runner call.
struct MqsmlaCheckContext : CheckContext {
    gert::Shape oriKvShapeView;
    gert::Shape cmpKvShapeView;
};

void BuildContext(const MQSMLATilingInfo& info, MqsmlaCheckContext& context)
{
    qsmla_glm_checker::PopulateCommonContext(context, info);
    context.variant = qsmla_glm_checker::OperatorVariant::MIXED_QUANT;
    context.npuArch = info.npuArch;
    context.qHeadDim = info.qkHeadDim;
    // The shared sparse_flash_mla checkers only recognise the asymmetric
    // 576->512 geometry and absent sinks under quant_mode=2, and expect
    // 608-wide INT8 or 648-wide FP8 KV views. MixedQuantSparseFlashMlaGlmChecker::
    // Process() validates the real quant_mode, KV dtypes and 656-byte record
    // width before invoking the shared runner.
    context.quantMode = 2;
    context.ropeHeadDim = info.ropeHeadDim;
    context.oriKvStrides = info.oriKvStrides;
    context.cmpKvStrides = info.cmpKvStrides;
    if (info.kvLayoutPaBsnd) {
        constexpr int64_t viewWidth = 608;
        auto makeView = [](const gert::Shape& src, gert::Shape& dst) {
            dst = src;
            if (dst.GetDimNum() == 4U) {
                dst.SetDim(3U, viewWidth);
            }
        };
        if (context.oriKv.shape != nullptr) {
            makeView(*context.oriKv.shape, context.oriKvShapeView);
            context.oriKv.shape = &context.oriKvShapeView;
        }
        if (context.cmpKv.shape != nullptr) {
            makeView(*context.cmpKv.shape, context.cmpKvShapeView);
            context.cmpKv.shape = &context.cmpKvShapeView;
        }
    }
}
} // namespace

ge::graphStatus MixedQuantSparseFlashMlaGlmChecker::Process() const
{
    static const struct CachedRunner {
        qsmla_glm_checker::CheckerRunner runner;
        CachedRunner()
        {
            runner.Add(std::make_unique<qsmla_glm_checker::CommonChecker>());
            runner.Add(std::make_unique<qsmla_glm_checker::SeqLenChecker>());
            runner.Add(std::make_unique<qsmla_glm_checker::SparseCompressionChecker>());
            runner.Add(std::make_unique<qsmla_glm_checker::MaskChecker>());
            runner.Add(std::make_unique<qsmla_glm_checker::PagedAttentionChecker>());
            runner.Add(std::make_unique<qsmla_glm_checker::SinksChecker>());
            runner.Add(std::make_unique<qsmla_glm_checker::SoftmaxLseChecker>());
            runner.Add(std::make_unique<qsmla_glm_checker::MixedQuantVariantChecker>());
        }
    } cached;
    // Validate the real V8 INT8-only A3 model contract before presenting the
    // shared checker view: PA_BSND 656B signed INT8 records (quant_mode=1 or 2
    // with DT_INT8), BF16 Q and BF16 output.
    OP_CHECK_IF(info_.npuArch != NpuArch::DAV_2201,
                OP_LOGE(info_.opName, "A3 model-only supports only Ascend A2/A3 (arch22)"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(info_.qType != ge::DT_BF16 || info_.outputType != ge::DT_BF16,
                OP_LOGE(info_.opName, "A3 model-only requires BF16 q and BF16 attn_out"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(info_.oriKvType != ge::DT_INT8 || info_.cmpKvType != ge::DT_INT8,
                OP_LOGE(info_.opName, "V8 INT8-only contract requires both ori_kv and cmp_kv to be INT8"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(info_.quantMode != 1 && info_.quantMode != 2,
                OP_LOGE(info_.opName, "Signed INT8 656B PA_BSND requires quant_mode=1 or 2"),
                return ge::GRAPH_FAILED);
    constexpr int64_t expectedKvDim = 656;
    OP_CHECK_IF(info_.oriKvStorageShape.GetDimNum() != 4U ||
                    info_.oriKvStorageShape.GetDim(3) != expectedKvDim ||
                    info_.cmpKvStorageShape.GetDimNum() != 4U ||
                    info_.cmpKvStorageShape.GetDim(3) != expectedKvDim,
                OP_LOGE(info_.opName, "PA_BSND record width must be 656"),
                return ge::GRAPH_FAILED);
    MqsmlaCheckContext context;
    BuildContext(info_, context);
    return cached.runner.Process(context);
}

} // namespace optiling
