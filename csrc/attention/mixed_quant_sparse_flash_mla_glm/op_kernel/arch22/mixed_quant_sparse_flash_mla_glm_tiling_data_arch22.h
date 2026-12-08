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
 * \file mixed_quant_sparse_flash_mla_glm_tiling_data_arch22.h
 * \brief QM2 PA_BSND 656B CSA tiling data.
 *
 * V6.0 A3 model-only contract: one 512-token KV tile per S2 step. A query row is
 * one ORI tile (SW window, <=128 tokens) plus ceil(cmpTotal / 512) CMP tiles.
 * The per-core workspace is a 3-slot decoded-KV ring plus 2-slot ping-pong
 * score / prob / partial / accumulator buffers, all 1 KiB aligned and L2
 * resident.
 */

#ifndef MIXED_QUANT_SPARSE_FLASH_MLA_TILING_DATA_ARCH22_H
#define MIXED_QUANT_SPARSE_FLASH_MLA_TILING_DATA_ARCH22_H

#include <cstdint>
#include "kernel_tiling/kernel_tiling.h"

// V7 Track B experimental FP16 online-Decode path. Measured slower and not
// bit-stable (see docs/v7_fp16_cube_decode.md), so it is compiled out by
// default; set to 1 to rebuild the experiment (host + kernel must agree).
#ifndef MQSMLA_FP16_DECODE
#define MQSMLA_FP16_DECODE 0
#endif

namespace optiling {

// MIX core i starts at GetUserWorkspace(workspace) + i * coreBytes.
// Every region below is 1 KiB aligned so that per-core strides never inflate
// the AIC fixpipe ratio on A3.
//   [kvMerge]   3 ring slots of BF16 [512, 576] decoded KV (3 x 576 KiB)
//   [mm1Res]    2 slots of FP32 [mTile, 512] QK score (2 x 128 KiB at mTile=64)
//   [vec1Res]   2 slots of BF16 [mTile, 512] softmax probability
//   [mm2Res]    2 slots of FP32 [mTile, 512] PV partial
//   [vec2Res]   2 slots of FP32 [mTile, 512] running accumulator
//   [cmpPlan]   header (8 x int32) + up to cmpTopk packed (phys << 7 | off)
struct MixedQuantSparseFlashMlaGlmQm2Workspace {
    uint32_t kvMergeOffset;
    uint32_t mm1ResOffset;
    uint32_t vec1ResOffset;
    uint32_t mm2ResOffset;
    uint32_t vec2ResOffset;
    uint32_t cmpPlanOffset;
    uint32_t kvSlotElems;   // 512 * qkHeadDim
    uint32_t mm1SlotElems;  // mTile * 512
    uint32_t vec1SlotElems; // mTile * 512
    uint32_t mm2SlotElems;  // mTile * 512
    uint32_t vec2SlotElems; // mTile * 512
    uint32_t cmpPlanBytes;
    uint32_t coreBytes;
    // V7 Track B: per-core 4-slot [mTile, qkHeadDim] FP16 Q scratch. Four slots
    // (not two) are required: the AIV may be up to KV_RING (3) tiles ahead, so
    // up to three rows' Q buffers are still being read by the Cube while the
    // next row is converted.
    uint32_t qHalfOffset;
    uint32_t qHalfSlotBytes;
};

struct MixedQuantSparseFlashMlaGlmQm2TilingData {
    uint64_t queryTokens;
    uint64_t oriPhysicalBlocks;
    uint64_t cmpPhysicalBlocks;
    uint32_t batchSize;
    uint32_t qkHeadDim;
    uint32_t vHeadDim;
    uint32_t ropeHeadDim;
    uint32_t kvBlockSize;
    uint32_t oriTableWidth;
    uint32_t cmpTableWidth;
    uint32_t cmpTopk;
    uint32_t cmpMaskMode;
    uint32_t hasSeqUsedQ;
    uint32_t returnSoftmaxLse;
    uint32_t splitHeads; // Number of independent head ranges per query token.
    uint32_t blockDim;   // Mix blocks launched (AIC == AIV task stride).
    uint32_t mTile;
    uint32_t kvTile;
    // ---- V6.3 Card 2: native small N1 --------------------------------
    // Real query head count N1 in {4, 8, 16, 64}. Q / attn_out / softmax_lse
    // are laid out on the real N1 (no zero padding to 64), while the Cube
    // always runs mTile rows: N1 == 64 keeps mTile == 64, and N1 in {4, 8, 16}
    // uses mTile == 16 with Q rows [N1, 16) zero filled. Only the real N1 rows
    // are ever written back.
    uint32_t numHeadsQ;
    // N1 in {4, 8} needs the 16-row zero Q sentinel for the Cube pad rows.
    uint32_t needZeroSentinel;
    uint64_t zeroSentinelOffset;
    float softmaxScale;
    MixedQuantSparseFlashMlaGlmQm2Workspace workspace;
    // ---- V3 Part B: pre-dequant once -------------------------------------
    // When enablePreDequant != 0 a 40-AIV Phase 1 dequantises every physical
    // page into planar BF16 arrays once, before any tile work, and Phase 2
    // replaces the per-tile Vec0 dequant with a pure DataCopy gather.
    uint32_t enablePreDequant;
    uint32_t preDequantPageTokens; // 128
    uint64_t preDequantOriNopeOffset;
    uint64_t preDequantOriRopeOffset;
    uint64_t preDequantCmpNopeOffset;
    uint64_t preDequantCmpRopeOffset;
    uint64_t preDequantBytes;
    // ---- V3-D2a: Small-B Decode Split-KV ---------------------------------
    // Rows [0, splitRowBegin) run unsplit; rows [splitRowBegin, queryTokens)
    // run across splitK KV slices (mTile == 64, zero duplicated KV decode),
    // followed by AIV-only SyncAll<true>() and 40-AIV parallel LSE merge.
    uint32_t splitK;
    uint32_t splitRowBegin;
    uint32_t splitSlotBytes;
    uint64_t splitKvOffset;
    // V5 Track A: when the logical CMP index array is saturated (cmpS2Size <
    // cmpTopk) a raw slot-range cut is very unbalanced. With this flag each
    // split instead builds the full compacted plan once and keeps its exact
    // rank range [s*cnt/K, (s+1)*cnt/K), giving perfectly even KV work.
    uint32_t splitRankSlice;
    // ---- V7 Track B: native FP16-Cube online Decode -----------------------
    // kvFp16 != 0 means the online (enablePreDequant == 0) path decodes KV,
    // converts Q and casts softmax P to natively supported FP16 so the Cube
    // runs Mmad<float, half, half>. L0C accumulation, scores, softmax and the
    // final attn_out / LSE all stay FP32/BF16 exactly as before.
    uint32_t kvFp16;
    // Per-core 4-slot FP16 Q scratch (zero when kvFp16 == 0).
    uint64_t qHalfOffset;
    // ---- V8: signed INT8 656B KV & deterministic level-3 batch invariance -
    // batchConsistency != 0 enforces CANN deterministic level-3 batch invariance
    // (disables Split-KV, Split-Heads, FP16 QK score and ascending pair swaps).
    uint32_t batchConsistency;
};
} // namespace optiling

#endif // MIXED_QUANT_SPARSE_FLASH_MLA_TILING_DATA_ARCH22_H
