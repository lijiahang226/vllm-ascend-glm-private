#ifndef QUANT_LIGHTNING_INDEXER_SHORT_KV_H
#define QUANT_LIGHTNING_INDEXER_SHORT_KV_H

namespace QLIKernel {
namespace ShortKv {

constexpr uint32_t TOP_K = 2048;
constexpr uint32_t MAX_BATCH = 32;
constexpr uint32_t VALUES_PER_BLOCK = 32 / sizeof(int32_t);

// Experimental path for the GLM-5.4 quantized indexer with finite scores.
// Every visible token fits in TopK, and the model accepts any index order.
__aicore__ inline bool TryWriteIndices(const QLITilingData& tiling, GM_ADDR seqQ, GM_ADDR seqK, GM_ADDR output, AscendC::TPipe& pipe)
{
    const uint32_t batch = tiling.bSize;
    if (batch == 0 || batch > MAX_BATCH ||
        (tiling.tSize != batch && tiling.tSize != 6 * batch) ||
        tiling.sparseCount != TOP_K || tiling.sparseMode != 3 || tiling.gSize != 32 ||
        tiling.blockSize != 128 || seqQ == nullptr || seqK == nullptr) {
        return false;
    }
    const uint32_t rowsPerRequest = tiling.tSize == batch ? 1U : 6U;

    AscendC::GlobalTensor<uint32_t> queryLengths;
    AscendC::GlobalTensor<uint32_t> keyLengths;
    queryLengths.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(seqQ), batch);
    keyLengths.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(seqK), batch);

    // Graph replay updates both length tensors. All cores use the same route.
    // A mixed batch with any long request stays on the regular kernel.
    const uint32_t maxKey = tiling.s2Size < TOP_K ? tiling.s2Size : TOP_K;
    bool hasVisibleKeys = false;
    for (uint32_t request = 0; request < batch; ++request) {
        const uint32_t keyRows = keyLengths.GetValue(request);
        if (keyRows > maxKey || queryLengths.GetValue(request) != (request + 1) * rowsPerRequest) {
            return false;
        }
        hasVisibleKeys |= (keyRows != 0);
    }
    if (!hasVisibleKeys) {
        return false;
    }

    if ASCEND_IS_AIV {
        const uint32_t firstRow = AscendC::GetBlockIdx();
        if (firstRow >= tiling.tSize) {
            return true;
        }
        const uint32_t vecCores = AscendC::GetBlockNum() * 2;
        AscendC::GlobalTensor<int32_t> indices;
        indices.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(output), tiling.tSize * TOP_K);
        AscendC::TBuf<AscendC::TPosition::VECCALC> buffer;
        pipe.InitBuffer(buffer, TOP_K * sizeof(int32_t));
        const auto rowIndices = buffer.Get<int32_t>();
        for (uint32_t row = firstRow; row < tiling.tSize; row += vecCores) {
            const uint32_t keyRows = keyLengths.GetValue(row / rowsPerRequest);
            const uint32_t masked = rowsPerRequest - row % rowsPerRequest - 1;
            const uint32_t visible = keyRows > masked ? keyRows - masked : 0;
            // ArithProgression writes full 32-byte blocks. Use scalar stores
            // for the last partial block so the following -1 slots stay intact.
            const uint32_t aligned = visible / VALUES_PER_BLOCK * VALUES_PER_BLOCK;
            if (aligned > 0) {
                AscendC::ArithProgression<int32_t>(rowIndices, 0, 1, aligned);
            }
            if (aligned < TOP_K) {
                // The two vector writes target disjoint UB ranges.
                AscendC::Duplicate(rowIndices[aligned], static_cast<int32_t>(-1), TOP_K - aligned);
            }
            if (aligned != visible) {
                QLIServiceVec::SetWaitFlag<HardEvent::V_S>(HardEvent::V_S);
                for (uint32_t index = aligned; index < visible; ++index) {
                    rowIndices.SetValue(index, static_cast<int32_t>(index));
                }
                QLIServiceVec::SetWaitFlag<HardEvent::S_MTE3>(HardEvent::S_MTE3);
            }
            QLIServiceVec::SetWaitFlag<HardEvent::V_MTE3>(HardEvent::V_MTE3);
            AscendC::DataCopy(indices[row * TOP_K], rowIndices, TOP_K);
            QLIServiceVec::SetWaitFlag<HardEvent::MTE3_V>(HardEvent::MTE3_V);
            if (row + vecCores < tiling.tSize) {
                // The next ArithProgression can seed its first block on Scalar.
                QLIServiceVec::SetWaitFlag<HardEvent::MTE3_S>(HardEvent::MTE3_S);
            }
        }
    }
    return true;
}

}  // namespace ShortKv
}  // namespace QLIKernel

#endif
