/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "../mixed_quant_sparse_flash_mla_glm_tiling.h"
#include "../../op_kernel/arch22/mixed_quant_sparse_flash_mla_glm_tiling_data_arch22.h"
#include "../../op_kernel/arch22/mixed_quant_sparse_flash_mla_glm_template_tiling_key_arch22.h"
#include <algorithm>
#include <string>
#include <vector>

using namespace ge;
using namespace AscendC;
namespace optiling {

// V6.1 self-contained build: the operator no longer includes any shared
// metadata header, so the MIX-block count helper lives here. One MIX block
// binds one cube to `vectorsPerBlock` vector lanes; the launch is limited by
// whichever runs out first. Works unchanged on 20-core 910B3 and 24-core A3.
inline constexpr uint32_t GetSelfScheduledMixBlocks(uint32_t cubes, uint32_t vectors, uint32_t vectorsPerBlock)
{
    const uint32_t vectorBlocks = vectors < vectorsPerBlock ? vectors : vectors / vectorsPerBlock;
    return cubes < vectorBlocks ? cubes : vectorBlocks;
}

ge::graphStatus MixedQuantSparseFlashMlaGlmTiling::DoFp8PlanarCsaTiling(const MQSMLATilingInfo& info)
{
    constexpr uint32_t VECTORS_PER_BLOCK = 2;
    constexpr uint32_t KV_TILE_DECODE = 512;
    constexpr uint32_t KV_TILE_PREDEQ = 512;
    constexpr uint32_t KV_RING_ALLOC_DECODE = 4; // 3 CMP ring slots + 1 dedicated ORI circular reuse slot
    constexpr uint32_t KV_RING_ALLOC_PREDEQ = 3; // 3 CMP ring slots (ORI goes direct from Phase-1 workspace)
    constexpr uint32_t PRELOAD_NUM = 2;
    constexpr uint32_t BF16_BYTES = 2;
    constexpr uint32_t FP32_BYTES = 4;
    constexpr uint32_t CMP_PLAN_BYTES = 16U * 1024U;
    auto align1k = [](uint32_t value) { return (value + 1023U) & ~1023U; };

    // V8: CANN deterministic level-3 batch invariance is supported natively
    // (forces splitK=1, splitHeads=1, FP32 scores and order-preserving gathers).
    // V8 INT8-only model contract: layout_kv must be PA_BSND and the record
    // width must be exactly 656 bytes (512B signed INT8 NoPE + 128B BF16 RoPE
    // + 16B 4 x FP32 scale).
    {
        OP_CHECK_IF(!info.kvLayoutPaBsnd,
                    OP_LOGE(info.opName, "V6.0 model-only requires layout_kv=PA_BSND"),
                    return ge::GRAPH_FAILED);
        constexpr int64_t expectedKvDim = 656;
        OP_CHECK_IF(info.oriKvStorageShape.GetDimNum() != 4 || info.oriKvStorageShape.GetDim(3) != expectedKvDim ||
                        info.cmpKvStorageShape.GetDimNum() != 4 || info.cmpKvStorageShape.GetDim(3) != expectedKvDim,
                    OP_LOGE(info.opName, "PA_BSND record width must be 656"),
                    return ge::GRAPH_FAILED);
    }
    auto platform = platform_ascendc::PlatformAscendC(info.platformInfo);
    const uint32_t mixCores = GetSelfScheduledMixBlocks(platform.GetCoreNumAic(), platform.GetCoreNumAiv(),
                                                        VECTORS_PER_BLOCK);
    OP_CHECK_IF(mixCores == 0, OP_LOGE(info.opName, "Insufficient cores for one MIX block."), return ge::GRAPH_FAILED);

    auto* data = context_->GetTilingData<MixedQuantSparseFlashMlaGlmQm2TilingData>();
    auto* workspaces = context_->GetWorkspaceSizes(1);
    OP_CHECK_IF(data == nullptr || workspaces == nullptr, OP_LOGE(info.opName, "Missing tiling or workspace buffer."),
                return ge::GRAPH_FAILED);
    *data = {};
    data->batchSize = info.bSize;
    data->queryTokens = info.qTSize;
    data->oriPhysicalBlocks = info.oriKvStorageShape.GetDim(0);
    data->cmpPhysicalBlocks = info.cmpKvStorageShape.GetDim(0);
    data->qkHeadDim = info.qkHeadDim;
    data->ropeHeadDim = info.ropeHeadDim;
    data->vHeadDim = data->qkHeadDim - data->ropeHeadDim;
    data->kvBlockSize = info.oriBlockSize;
    data->oriTableWidth = info.oriMaxBlockNumPerBatch;
    data->cmpTableWidth = info.cmpMaxBlockNumPerBatch;
    data->cmpTopk = info.cmpSparseBlockCount;
    data->cmpMaskMode = info.cmpMaskMode;
    data->hasSeqUsedQ = info.opParamInfo.seqUsedQ.shape != nullptr || info.opParamInfo.seqUsedQ.tensor != nullptr;
    data->returnSoftmaxLse = info.returnSoftmaxLse;
    data->softmaxScale = info.softmaxScale;
    data->kvTile = KV_TILE_DECODE;
    data->batchConsistency = info.batchConsistency ? 1U : 0U;

    // ---- V6.3 Card 2: native small N1 ------------------------------------
    // KV_N == 1 on the model contract, so the group size is exactly N1.
    // N1 == 64 keeps the V6.1 mTile == 64 geometry bit for bit; N1 in
    // {4, 8, 16} runs the Cube at mTile == 16 and writes only N1 real heads.
    const uint32_t numHeadsQ = info.gSize;
    OP_CHECK_IF(numHeadsQ != 4U && numHeadsQ != 8U && numHeadsQ != 16U && numHeadsQ != 64U,
                OP_LOGE(info.opName, "V6.3 model-only requires N1 in {4, 8, 16, 64} (KV_N=1), got gSize=%u", numHeadsQ),
                return ge::GRAPH_FAILED);
    data->numHeadsQ = numHeadsQ;
    constexpr uint32_t SMALL_N_M_TILE = 16U;
    const bool mTile16 = (numHeadsQ <= SMALL_N_M_TILE);
    // Only N1 in {4, 8} leaves Cube pad rows that need a zero Q fill.
    const bool smallN = (numHeadsQ < SMALL_N_M_TILE);
    data->needZeroSentinel = smallN ? 1U : 0U;
    data->zeroSentinelOffset = 0ULL;

    // ---- V3 Part B: pre-dequant-once eligibility -------------------------
    // Phase 1 dequantises every physical page exactly once into planar BF16
    // arrays before any tile work. It only pays off when each row references
    // far more KV than there are pages (high reuse) and the workspace fits.
    constexpr uint64_t PRE_DEQUANT_PAGE_BYTES = 128ULL * (512ULL + 64ULL) * 2ULL; // 144 KiB
    constexpr uint64_t PRE_DEQUANT_WS_CAP_SMALL = 1024ULL << 20;
    constexpr uint64_t PRE_DEQUANT_WS_CAP_LARGE = 2560ULL << 20;
    data->enablePreDequant = 0U;
    data->preDequantPageTokens = 128U;
    data->preDequantBytes = 0ULL;
    data->preDequantOriNopeOffset = 0ULL;
    data->preDequantOriRopeOffset = 0ULL;
    data->preDequantCmpNopeOffset = 0ULL;
    data->preDequantCmpRopeOffset = 0ULL;
    {
        const uint64_t oriPages = data->oriPhysicalBlocks;
        const uint64_t cmpPages = data->cmpPhysicalBlocks;
        const uint64_t wsKv = (oriPages + cmpPages) * PRE_DEQUANT_PAGE_BYTES;
        const uint64_t cap = (data->queryTokens >= 2048ULL) ? PRE_DEQUANT_WS_CAP_LARGE
                                                            : PRE_DEQUANT_WS_CAP_SMALL;
        const uint64_t maxOriS2 = static_cast<uint64_t>(info.s2Size);
        const uint64_t maxCmpS2 = static_cast<uint64_t>(info.cmpS2Size);
        const uint64_t cmpTopk = static_cast<uint64_t>(data->cmpTopk);
        const uint64_t effTokPerQ = (maxOriS2 < 128ULL ? maxOriS2 : 128ULL) +
                                    (maxCmpS2 < cmpTopk ? maxCmpS2 : cmpTopk);
        const uint64_t reuseDenom = (oriPages > 0ULL ? oriPages : 1ULL) * 128ULL;
        const double reuseRatio =
            static_cast<double>(data->queryTokens) * static_cast<double>(effTokPerQ) /
            static_cast<double>(reuseDenom);
        const double minRatio = (wsKv <= (96ULL << 20)) ? 4.0 : 6.0;
        // Enable V3 two-phase pre-dequant once + Direct-AIC ORI + 32-row interleaved BF16 CMP gather.
        constexpr bool PRE_DEQUANT_ENABLED = true;
        if (PRE_DEQUANT_ENABLED && info.oriBlockSize == 128U && info.cmpBlockSize == 128U &&
            data->queryTokens >= static_cast<uint64_t>(mixCores) && wsKv <= cap && reuseRatio >= minRatio) {
            data->enablePreDequant = 1U;
        }
        // ---- V6.3 Card 2 (Part 2 experiment, host only) ------------------
        // Online Decode never reached Phase 1 in V6.1: its per-row reuse ratio
        // (tokens per physical page) stays far below 4..6 even when the whole
        // batch re-reads a small shared pool. A batch-level test is the honest
        // one: the pool pass is amortised once per call, so enable it when the
        // pool still fits the workspace cap AND the batch references at least
        // as many tokens as the pool holds. The pool bomb at P >= 9k does not
        // fit and therefore stays on the online path.
        constexpr bool DECODE_PREDEQUANT_ENABLED = false;
        if (DECODE_PREDEQUANT_ENABLED && data->enablePreDequant == 0U && info.oriBlockSize == 128U &&
            info.cmpBlockSize == 128U && data->queryTokens >= static_cast<uint64_t>(mixCores) && wsKv <= cap) {
            const double poolTokens = static_cast<double>(oriPages + cmpPages) * 128.0;
            const double refTokens =
                static_cast<double>(data->queryTokens) * static_cast<double>(effTokPerQ);
            if (poolTokens > 0.0 && refTokens >= poolTokens) {
                data->enablePreDequant = 1U;
            }
        }
    }

    // V3-D2a: Small-B Decode Split-KV (Uniform for q <= mixCores, Tail-Wave
    // for q > mixCores with small remainder <= mixCores / 2). Keeps mTile == 64
    // full Cube efficiency and zero duplicated KV decode.
    data->splitHeads = 1U;
    data->splitK = 1U;
    data->splitRowBegin = static_cast<uint32_t>(data->queryTokens);
    data->splitSlotBytes = 0U;
    data->splitKvOffset = 0ULL;
    data->splitRankSlice = 0U;
    uint32_t blockDim = mixCores;
    if (!info.batchConsistency && data->enablePreDequant == 0U &&
        (data->cmpMaskMode == 0U || data->cmpMaskMode == 3U) && data->queryTokens > 0ULL && data->cmpTopk >= 512U &&
        info.s2Size >= 1024U && info.cmpS2Size >= 1024U) {
        auto maxTokForSplit = [](uint32_t s, uint32_t topk) -> uint32_t {
            const uint32_t oriBias = (topk >= 512U) ? 128U : 0U;
            const uint32_t effTotal = topk + oriBias;
            const uint32_t align = (topk >= 1024U) ? 256U : 64U;
            uint32_t prev = 0U;
            uint32_t worst = 0U;
            for (uint32_t k = 0U; k < s; ++k) {
                uint32_t end = topk;
                if (k + 1U < s) {
                    const uint32_t pos = ((k + 1U) * effTotal + s / 2U) / s;
                    const uint32_t raw = (pos > oriBias) ? (pos - oriBias) : 0U;
                    end = ((raw + align / 2U) / align) * align;
                    if (end > topk) {
                        end = topk;
                    }
                    if (end < prev) {
                        end = prev;
                    }
                }
                const uint32_t tok = (end - prev) + (k == 0U ? oriBias : 0U);
                if (tok > worst) {
                    worst = tok;
                }
                prev = end;
            }
            return worst;
        };
        const uint64_t q = data->queryTokens;
        // Saturated logical index array (S2 <= topk): only cmpS2Size slots can
        // ever be valid, so score the split by the real token count and slice
        // the compacted plan by rank at runtime (splitRankSlice) instead of by
        // raw slot range.
        const bool saturated = info.cmpS2Size < data->cmpTopk;
        const uint32_t effTopk = saturated ? info.cmpS2Size : data->cmpTopk;
        if (q <= mixCores) {
            uint32_t bestS = 1U;
            uint64_t bestScore = static_cast<uint64_t>(effTopk) + 128ULL;
            for (uint32_t s = 2U; s <= 5U; ++s) {
                const uint64_t waves = (q * s + mixCores - 1ULL) / mixCores;
                const uint64_t score = waves * static_cast<uint64_t>(maxTokForSplit(s, effTopk));
                if (score * 100ULL < bestScore * 85ULL) {
                    bestScore = score;
                    bestS = s;
                }
            }
            if (bestS > 1U) {
                // Never split below one kvTile of real tokens per task: extra
                // splits then add no pipeline overlap but do add a softmax
                // partial (and a merge rescale) per row.
                const uint32_t minSForOneTile =
                    (effTopk + KV_TILE_DECODE - 1U) / KV_TILE_DECODE;
                if (bestS > minSForOneTile && minSForOneTile >= 2U) {
                    bestS = minSForOneTile;
                }
                data->splitK = bestS;
                data->splitRowBegin = 0U;
                blockDim = mixCores;
            }
        } else if (q <= 4ULL * mixCores) {
            const uint32_t rem = static_cast<uint32_t>(q % mixCores);
            if (rem > 0U && rem <= mixCores / 2U) {
                const uint32_t tailS = std::min<uint32_t>(5U, mixCores / rem);
                if (tailS >= 2U) {
                    data->splitK = tailS;
                    data->splitRowBegin = static_cast<uint32_t>(q - rem);
                    blockDim = mixCores;
                }
            }
        }
    }
    if (data->splitK > 1U && info.cmpS2Size < data->cmpTopk) {
        data->splitRankSlice = 1U;
    }
    if (!info.batchConsistency && data->enablePreDequant == 0U && data->splitK == 1U && numHeadsQ == 64U &&
        (data->cmpMaskMode == 0U || data->cmpMaskMode == 3U) && data->queryTokens > 0 &&
        data->queryTokens < 2ULL * mixCores) {
        auto ceilWaves = [mixCores](uint64_t tasks) -> uint64_t {
            return (tasks + mixCores - 1ULL) / mixCores;
        };
        const uint64_t baseWaves = ceilWaves(data->queryTokens);
        uint32_t bestSplit = 1U;
        for (uint32_t s : {2U, 4U}) {
            if (ceilWaves(data->queryTokens * s) == baseWaves) {
                bestSplit = s;
            }
        }
        data->splitHeads = bestSplit;
        blockDim = static_cast<uint32_t>(std::min<uint64_t>(mixCores, data->queryTokens * data->splitHeads));
    }
    if (data->enablePreDequant != 0U) {
        // One head range per query token: every mix block then joins the
        // 40-AIV Phase 1 and each row's tile stream stays deterministic.
        data->splitHeads = 1U;
        data->splitK = 1U;
        data->splitRowBegin = static_cast<uint32_t>(data->queryTokens);
        blockDim = mixCores;
    }
    if (numHeadsQ < 64U) {
        // Native small N1: the Cube always runs the 16-row tile and one mix
        // block owns the whole row, so no head-range split is possible.
        data->splitHeads = 1U;
    }
    data->mTile = mTile16 ? SMALL_N_M_TILE : (info.gSize / data->splitHeads);
    data->blockDim = blockDim;

    const bool preDequantL1 = (data->enablePreDequant != 0U);
    // V5 Track A: rank-sliced (saturated, cmpS2Size < cmpTopk) Decode slices
    // are <= 1k real tokens per task. A 256-token tile both balances them into
    // <= 2 tiles and keeps 50% of each tile resident in l1Hold_; it also cuts
    // the per-split softmax renormalisation error enough to stay inside the
    // CANN same-precision comparator at S2=1k. Raw-slot sliced large-S2 Decode
    // is faster at 512 and keeps the V4 tile geometry bit-for-bit.
    constexpr uint32_t KV_TILE_RANK_SLICE = 256U;
    const uint32_t kvTile = preDequantL1 ? KV_TILE_PREDEQ
                                         : ((data->splitK > 1U && data->splitRankSlice != 0U)
                                                ? KV_TILE_RANK_SLICE
                                                : KV_TILE_DECODE);
    const uint32_t kvRingAlloc = preDequantL1 ? KV_RING_ALLOC_PREDEQ : KV_RING_ALLOC_DECODE;
    data->kvTile = kvTile;

    // ---- V7 Track B: native FP16-Cube online Decode ----------------------
    // Gate strictly to the online Decode path (enablePreDequant == 0): the
    // Phase-1 planar workspace and the direct-AIC ORI path stay BF16.
    // V7 Stage 2a starts on the native small-N1 geometry (mTile == 16) and is
    // widened once the accuracy gate is green.
    // V7 Track B: the FP16 path is implemented (DequantFp16Sub + Mmad<half>)
    // but measured slower than BF16 AND not bit-stable on hardware (a
    // residual AIV/AIC hand-shake defect), so it ships DISABLED. See
    // docs/v7_fp16_cube_decode_report.md.
    constexpr uint32_t FP16_MAX_HEADS = 16U;
    constexpr bool FP16_DECODE_ENABLED = (MQSMLA_FP16_DECODE != 0);
    data->kvFp16 = 0U;
    data->qHalfOffset = 0ULL;
    const bool fp16Decode = FP16_DECODE_ENABLED && data->enablePreDequant == 0U &&
                            info.oriBlockSize == 128U && info.cmpBlockSize == 128U &&
                            numHeadsQ <= FP16_MAX_HEADS;
    if (fp16Decode) {
        data->kvFp16 = 1U;
    }

    // Compact decoded-KV ring plus 2-slot ping-pong score / prob / partial
    // buffers (< 3.8 MiB/core Decode, <= 800 KiB/core Pre-Dequant Prefill).
    auto& gm = data->workspace;
    const uint32_t kvSlotElems = kvTile * data->qkHeadDim;
    const uint32_t scoreSlotElems = data->mTile * kvTile;
    const uint32_t mm2SlotElems = data->mTile * data->vHeadDim;
    // The native small-N1 online Decode keeps its running accumulator in UB, so
    // its GM vec2 ring is dropped entirely (32 KiB/core saved).
    const bool ubAcc = mTile16 && (data->enablePreDequant == 0U);
    const uint32_t vec2SlotElems = (preDequantL1 || ubAcc) ? 0U : (data->mTile * data->vHeadDim);
    gm.kvSlotElems = kvSlotElems;
    gm.mm1SlotElems = scoreSlotElems;
    gm.vec1SlotElems = scoreSlotElems;
    gm.mm2SlotElems = mm2SlotElems;
    gm.vec2SlotElems = vec2SlotElems;
    gm.cmpPlanBytes = CMP_PLAN_BYTES;
    uint32_t cursor = 0U;
    gm.kvMergeOffset = cursor;
    cursor += align1k(kvRingAlloc * kvSlotElems * BF16_BYTES);
    gm.mm1ResOffset = cursor;
    cursor += align1k(PRELOAD_NUM * scoreSlotElems * FP32_BYTES);
    gm.vec1ResOffset = cursor;
    cursor += align1k(PRELOAD_NUM * scoreSlotElems * BF16_BYTES);
    gm.mm2ResOffset = cursor;
    cursor += align1k(PRELOAD_NUM * mm2SlotElems * FP32_BYTES);
    gm.vec2ResOffset = cursor;
    cursor += align1k(PRELOAD_NUM * vec2SlotElems * FP32_BYTES);
    gm.cmpPlanOffset = cursor;
    cursor += align1k(CMP_PLAN_BYTES);
    if (data->kvFp16 != 0U) {
        // Four Q slots: the AIV may run up to KV_RING (3) tiles ahead of the
        // Cube, so up to three rows' Q scratch can still be in flight.
        gm.qHalfOffset = cursor;
        gm.qHalfSlotBytes = align1k(data->mTile * data->qkHeadDim * static_cast<uint32_t>(BF16_BYTES));
        cursor += 4U * gm.qHalfSlotBytes;
    }
    gm.coreBytes = cursor;
    data->qHalfOffset = static_cast<uint64_t>(gm.qHalfOffset);
    uint64_t wsBytes = static_cast<uint64_t>(blockDim) * gm.coreBytes;
    if (data->enablePreDequant != 0U) {
        // Interleaved [P, 128, 576] BF16 pre-dequant arrays (144 KiB/page, 1 KiB
        // aligned).
        const uint64_t oriKvBytes = data->oriPhysicalBlocks * 128ULL * 576ULL * BF16_BYTES;
        const uint64_t cmpKvBytes = data->cmpPhysicalBlocks * 128ULL * 576ULL * BF16_BYTES;
        data->preDequantOriNopeOffset = wsBytes;
        wsBytes += oriKvBytes;
        data->preDequantCmpNopeOffset = wsBytes;
        wsBytes += cmpKvBytes;
        data->preDequantCmpRopeOffset = 0ULL;
    }
    if (data->enablePreDequant != 0U || data->needZeroSentinel != 0U) {
        // 16 zero [576] BF16 rows: NaN-safe direct-AIC ORI tails and the Cube
        // pad rows of the native small-N1 path (N1 in {4, 8}).
        data->zeroSentinelOffset = wsBytes;
        wsBytes += align1k(16U * 576U * BF16_BYTES);
        // Repurpose unused preDequantOriRopeOffset for the same sentinel so the
        // V6.1 pre-dequant path keeps its previous hand-off field.
        data->preDequantOriRopeOffset = data->zeroSentinelOffset;
        if (data->enablePreDequant != 0U) {
            // V6.1 contract: the pre-dequant budget covers the sentinel too.
            data->preDequantBytes = wsBytes - static_cast<uint64_t>(blockDim) * gm.coreBytes;
        }
    }
    if (data->splitK > 1U) {
        const uint32_t oBytes = 2U * data->mTile * 256U * FP32_BYTES;
        const uint32_t msBytes = 2U * data->mTile * FP32_BYTES;
        data->splitSlotBytes = align1k(oBytes + msBytes);
        data->splitKvOffset = wsBytes;
        const uint64_t numSplitRows = data->queryTokens - data->splitRowBegin;
        wsBytes += numSplitRows * static_cast<uint64_t>(data->splitK) * data->splitSlotBytes;
    }
    workspaces[0] = platform.GetLibApiWorkSpaceSize() + static_cast<size_t>(wsBytes);

    context_->SetBlockDim(blockDim);
    context_->SetTilingKey(GET_TPL_TILING_KEY(0U, static_cast<uint32_t>(info.qLayout), QSMLA_LAYOUT_PA_BSND,
                                              CSA_TEMPLATE, 0U, QUANT_NONCONTIGUOUS, DTYPE_FP8_E4M3FN,
                                              0U, 0U, 0U, TOPK_INDEX));
    context_->SetScheduleMode((data->enablePreDequant != 0U || data->splitK > 1U) ? 1 : 0);
    return ge::GRAPH_SUCCESS;
}

} // namespace optiling
