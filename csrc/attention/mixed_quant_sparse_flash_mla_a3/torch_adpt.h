// SPDX-License-Identifier: Apache-2.0

#pragma once

namespace vllm_ascend {

inline bool qsmla_symbols_share_provider(const char *marker, const char *workspace, const char *execute)
{
    const auto abi = GetOpApiFuncAddr(marker);
    Dl_info provider{};
    if (abi == nullptr || dladdr(abi, &provider) == 0) {
        return false;
    }
    for (const char *name : {workspace, execute}) {
        const auto entry = GetOpApiFuncAddr(name);
        Dl_info info{};
        if (entry == nullptr || dladdr(entry, &info) == 0 || info.dli_fbase != provider.dli_fbase) {
            return false;
        }
    }
    return true;
}

inline bool packaged_glm_qsmla_available()
{
    static const bool available = qsmla_symbols_share_provider("aclnnMixedQuantSparseFlashMlaGlmInt8V8Abi",
        "aclnnMixedQuantSparseFlashMlaGlmGetWorkspaceSize", "aclnnMixedQuantSparseFlashMlaGlm");
    return available;
}

inline bool is_mixed_quant_sparse_flash_mla_a3_available()
{
    if (packaged_glm_qsmla_available()) {
        return true;
    }
    static const bool standalone = qsmla_symbols_share_provider("aclnnMixedQuantSparseFlashMlaGlm54Int8V8Abi",
        "aclnnMixedQuantSparseFlashMlaGetWorkspaceSize", "aclnnMixedQuantSparseFlashMla");
    return standalone;
}

inline std::tuple<at::Tensor, at::Tensor> npu_mixed_quant_sparse_flash_mla_a3(
    const at::Tensor &query, const at::Tensor &window_cache, const at::Tensor &main_cache,
    const at::Tensor &indices, const at::Tensor &window_table, const at::Tensor &main_table,
    const at::Tensor &query_offsets, const at::Tensor &window_lengths, const at::Tensor &main_lengths,
    double scale, bool return_lse, bool main_causal)
{
    constexpr int64_t latent_dim = 512;
    constexpr int64_t rope_dim = 64;
    constexpr int64_t page_size = 128;
    constexpr int64_t quant_mode = 2;
    constexpr int64_t window_mask = 4;
    constexpr int64_t causal_mask = 3;
    constexpr int64_t kv_heads = 1;
    constexpr int64_t cmp_ratio = 1;
    constexpr int64_t topk_index_mode = 1;
    constexpr int64_t zero = 0;
    constexpr int64_t qk_dim = latent_dim + rope_dim;
    constexpr int64_t window_left = page_size - 1;
    constexpr int64_t record_bytes = 656;

    TORCH_CHECK(is_mixed_quant_sparse_flash_mla_a3_available(),
                "Load the GLM-5.4 QSMLA V8 CANN package before calling the operator");
    TORCH_CHECK(query.dim() == 3 && query.size(0) > 0 && query.size(2) == qk_dim,
                "A3 QSMLA requires a nonempty [T, N, 576] query");
    const auto heads = query.size(1);
    TORCH_CHECK(heads == 4 || heads == 8 || heads == 16 || heads == 64,
                "A3 QSMLA requires 4, 8, 16 or 64 query heads");
    TORCH_CHECK(window_cache.dim() == 4 && main_cache.dim() == 4 &&
                window_cache.scalar_type() == at::kChar && main_cache.scalar_type() == at::kChar &&
                window_cache.size(3) == record_bytes && main_cache.size(3) == record_bytes,
                "A3 QSMLA requires 656-byte signed INT8 PA_BSND KV records");
    auto layout_q = const_cast<char *>("TND");
    auto layout_kv = const_cast<char *>("PA_BSND");
    const int64_t main_mask = main_causal ? causal_mask : zero;

    const c10::optional<at::Tensor> absent;
    auto output = at::empty({query.size(0), heads, latent_dim}, query.options());
    const auto lse_options = query.options().dtype(at::kFloat);
    auto lse = return_lse ? at::empty({kv_heads, query.size(0), heads}, lse_options) : at::empty({0}, lse_options);

    auto launch = [](auto &&...args) {
        if (packaged_glm_qsmla_available()) {
            EXEC_NPU_CMD(aclnnMixedQuantSparseFlashMlaGlm, args...);
        } else {
            EXEC_NPU_CMD(aclnnMixedQuantSparseFlashMla, args...);
        }
    };
    launch(query, window_cache, main_cache, absent, indices, window_table, main_table, query_offsets,
           absent, absent, absent, window_lengths, main_lengths, absent, absent, absent, absent,
           quant_mode, rope_dim, scale, cmp_ratio, window_mask, main_mask, window_left, zero,
           layout_q, layout_kv, topk_index_mode, return_lse, output, lse);
    return {output, lse};
}

}  // namespace vllm_ascend
