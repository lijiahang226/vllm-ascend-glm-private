/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "kernel_operator.h"
#include "lib/matmul_intf.h"
#include "quant_lightning_indexer_template_tiling_key.h"

#include "quant_lightning_indexer_baseline.h"
#include "quant_lightning_indexer_decode.h"
#include "quant_lightning_indexer_kv8k_prefill.h"
#include "quant_lightning_indexer_prefill.h"
#include "quant_lightning_indexer_short_kv.h"

namespace QLIKernel {

// Keep the six-row workspace, R58 pruning, and OrderedLD out-of-line from the
// 4+2 hot entry so B=2..32 short/mid decode stays below 20 KiB AIV L1I.
// The mixed binary links both cores. Give their out-of-line specializations
// distinct symbols so the linker cannot fold vector code into cube code.
template <typename DType, typename Policy, auto CoreType = g_coreType>
__aicore__ __attribute__((noinline)) void RunColdDecode(
    GM_ADDR query, GM_ADDR key, GM_ADDR weights, GM_ADDR queryScale, GM_ADDR keyScale,
    GM_ADDR actualSeqLengthsQ, GM_ADDR actualSeqLengthsK, GM_ADDR blocktable,
    GM_ADDR sparseIndices, GM_ADDR user, const QLITilingData* routeData, AscendC::TPipe* pipe)
{
    DecodeKernel<DType, Policy> op;
    op.Init(query, key, weights, queryScale, keyScale, actualSeqLengthsQ, actualSeqLengthsK, blocktable,
            sparseIndices, user, routeData, pipe);
    op.Process();
}

// Keep the generic prefill fallback out-of-line from the KV8K hot entry so
// tiling key 1661141506 retains a compact hot L1I footprint (< 26 KiB).
template <typename DType, auto CoreType = g_coreType>
__aicore__ __attribute__((noinline)) void RunColdPrefill(
    GM_ADDR query, GM_ADDR key, GM_ADDR weights, GM_ADDR queryScale, GM_ADDR keyScale,
    GM_ADDR actualSeqLengthsQ, GM_ADDR actualSeqLengthsK, GM_ADDR blocktable,
    GM_ADDR sparseIndices, GM_ADDR user, const QLITilingData* routeData, AscendC::TPipe* pipe)
{
    PrefillKernel<DType> op;
    op.Init(query, key, weights, queryScale, keyScale, actualSeqLengthsQ, actualSeqLengthsK, blocktable,
            sparseIndices, user, routeData, pipe);
    op.Process();
}

} // namespace QLIKernel

namespace {

using DefaultDType = QLICommon::QLIType<int8_t, int8_t, int32_t>;

template <typename KernelT>
__aicore__ inline void InvokeKernel(
    GM_ADDR query, GM_ADDR key, GM_ADDR weights, GM_ADDR queryScale, GM_ADDR keyScale,
    GM_ADDR actualSeqLengthsQ, GM_ADDR actualSeqLengthsK, GM_ADDR blocktable,
    GM_ADDR sparseIndices, GM_ADDR user, const QLITilingData& tilingData, AscendC::TPipe* pipe)
{
    KernelT op;
    op.Init(query, key, weights, queryScale, keyScale, actualSeqLengthsQ, actualSeqLengthsK, blocktable,
            sparseIndices, user, &tilingData, pipe);
    op.Process();
}

} // namespace

template <int DT_Q, int DT_K, int DT_OUT, int PAGE_ATTENTION, int Q_LAYOUT_T, int K_LAYOUT_T>
__global__ __aicore__ void vllm_ascend_quant_lightning_indexer(
    __gm__ uint8_t* query, __gm__ uint8_t* key, __gm__ uint8_t* weights,
    __gm__ uint8_t* queryScale, __gm__ uint8_t* keyScale,
    __gm__ uint8_t* actualSeqLengthsQ, __gm__ uint8_t* actualSeqLengthsK,
    __gm__ uint8_t* blocktable, __gm__ uint8_t* sparseIndices,
    __gm__ uint8_t* workspace, __gm__ uint8_t* tiling)
{
    AscendC::TPipe tPipe;
    __gm__ uint8_t* user = AscendC::GetUserWorkspace(workspace);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);

    GET_TILING_DATA_WITH_STRUCT(QLITilingData, tilingData, tiling);
    if constexpr (PAGE_ATTENTION && Q_LAYOUT_T != QLI_ARCH22_Q_B8_PREFILL_SELECTOR) {
        if (QLIKernel::ShortKv::TryWriteIndices(tilingData, actualSeqLengthsQ, actualSeqLengthsK, sparseIndices,
                                                tPipe)) {
            return;
        }
    }

    if constexpr (Q_LAYOUT_T == QLI_ARCH22_Q_B8_MID_SEED_SELECTOR && K_LAYOUT_T == QLI_LAYOUT_PA_BSND) {
        AscendC::GlobalTensor<uint32_t> lengths;
        AscendC::GlobalTensor<uint32_t> queries;
        lengths.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(actualSeqLengthsK), tilingData.bSize);
        queries.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(actualSeqLengthsQ), tilingData.bSize);
        uint32_t windows = 0;
        bool longRows = true;
        bool known = true;
        for (uint32_t i = 0; i < tilingData.bSize; ++i) {
            const int32_t rawK = static_cast<int32_t>(lengths.GetValue(i));
            if (rawK < 0 || static_cast<uint32_t>(rawK) > tilingData.s2Size || queries.GetValue(i) != 6 * (i + 1)) {
                known = false;
                longRows = false;
                break;
            }
            const uint32_t n = static_cast<uint32_t>(rawK);
            const uint32_t count = (n + 2047U) / 2048U;
            known &= n == 0 || n >= 6;
            longRows &= n >= 32768;
            windows += count;
        }
        if (longRows && windows >= 48) {
            QLIKernel::RunColdDecode<DefaultDType, QLIKernel::SeedSixPolicy>(
                query, key, weights, queryScale, keyScale, actualSeqLengthsQ, actualSeqLengthsK, blocktable,
                sparseIndices, user, &tilingData, &tPipe);
        } else if (known) {
            // Keep the indexed prefix outside DecodeKernel so the compiler can
            // scalarize its pipeline state. The host caps this route at 32 batches.
            uint32_t offsets[2 * 32 + 1];
            offsets[0] = 0;
            for (uint32_t i = 0; i < tilingData.bSize; ++i) {
                const uint32_t n = lengths.GetValue(i);
                // Four queries cover K-2 visible keys, the remaining two cover K.
                offsets[2 * i + 1] = offsets[2 * i] + (n + 2045U) / 2048U;
                offsets[2 * i + 2] = offsets[2 * i + 1] + (n + 2047U) / 2048U;
            }
            QLIKernel::DecodeKernel<DefaultDType, QLIKernel::UniformFourPolicy> op;
            op.Init(query, key, weights, queryScale, keyScale, actualSeqLengthsQ, actualSeqLengthsK, blocktable,
                    sparseIndices, user, &tilingData, &tPipe, offsets);
            op.Process();
        } else {
            QLIKernel::RunColdDecode<DefaultDType, QLIKernel::SeedFourPolicy>(
                query, key, weights, queryScale, keyScale, actualSeqLengthsQ, actualSeqLengthsK, blocktable,
                sparseIndices, user, &tilingData, &tPipe);
        }
    } else if constexpr (K_LAYOUT_T == QLI_ARCH22_PA_B1_LONG_SELECTOR) {
        InvokeKernel<QLIKernel::DecodeKernel<DefaultDType, QLIKernel::B1LongPolicy>>(
            query, key, weights, queryScale, keyScale, actualSeqLengthsQ, actualSeqLengthsK, blocktable,
            sparseIndices, user, tilingData, &tPipe);
    } else if constexpr (K_LAYOUT_T == QLI_ARCH22_PA_KV8K_PREFILL_SELECTOR) {
        bool useKv8k = false;
        if (tilingData.bSize == 1 && (tilingData.tSize == 4096 || tilingData.tSize == 8192) &&
            tilingData.s2Size >= 8192 && tilingData.blockSize == 128 && tilingData.maxBlockNumPerBatch >= 64 &&
            tilingData.gSize == 32 && tilingData.n2Size == 1 && tilingData.sparseMode == 3 &&
            tilingData.sparseCount == QLICommon::BASE_TOPK && tilingData.usedCoreNum == 24 &&
            AscendC::GetBlockNum() == 24 && actualSeqLengthsQ != nullptr && actualSeqLengthsK != nullptr) {
            AscendC::GlobalTensor<uint32_t> queries;
            AscendC::GlobalTensor<uint32_t> lengths;
            queries.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(actualSeqLengthsQ), 1);
            lengths.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(actualSeqLengthsK), 1);
            const int32_t rawQ = static_cast<int32_t>(queries.GetValue(0));
            const int32_t rawK = static_cast<int32_t>(lengths.GetValue(0));
            const uint32_t actQ = rawQ <= 0 ? 0U : QLICommon::Min(static_cast<uint32_t>(rawQ), tilingData.tSize);
            const uint32_t actK = rawK <= 0 ? 0U : QLICommon::Min(static_cast<uint32_t>(rawK), tilingData.s2Size);
            useKv8k = (actQ == tilingData.tSize) && (actK >= actQ) && (actK <= 8192U);
        }
        if (useKv8k) {
            InvokeKernel<QLIKernel::Kv8kPrefillKernel<DefaultDType>>(
                query, key, weights, queryScale, keyScale, actualSeqLengthsQ, actualSeqLengthsK, blocktable,
                sparseIndices, user, tilingData, &tPipe);
        } else {
            QLIKernel::RunColdPrefill<DefaultDType>(
                query, key, weights, queryScale, keyScale, actualSeqLengthsQ, actualSeqLengthsK, blocktable,
                sparseIndices, user, &tilingData, &tPipe);
        }
    } else if constexpr (Q_LAYOUT_T == QLI_ARCH22_Q_B8_PREFILL_SELECTOR && K_LAYOUT_T == QLI_LAYOUT_PA_BSND) {
        InvokeKernel<QLIKernel::PrefillKernel<DefaultDType>>(
            query, key, weights, queryScale, keyScale, actualSeqLengthsQ, actualSeqLengthsK, blocktable,
            sparseIndices, user, tilingData, &tPipe);
    } else {
        InvokeKernel<QLIKernel::BaselineKernel<DefaultDType>>(
            query, key, weights, queryScale, keyScale, actualSeqLengthsQ, actualSeqLengthsK, blocktable,
            sparseIndices, user, tilingData, &tPipe);
    }
}
