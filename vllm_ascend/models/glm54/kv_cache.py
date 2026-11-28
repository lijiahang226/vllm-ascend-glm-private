# SPDX-License-Identifier: Apache-2.0

import weakref

import torch
from torch import nn
from vllm.forward_context import get_forward_context

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.attention.mla_v1 import AscendMLAAttention
from vllm_ascend.models.glm54.cache_config import Glm54WindowCacheSpec
from vllm_ascend.models.glm54.loop import two_bank_mla


class LoopKVCache(AscendMLAAttention):
    """An independently managed window cache for the second loop pass."""

    def __init__(self, source: AscendMLAAttention, prefix: str, window: int, vllm_config):
        nn.Module.__init__(self)
        self._source_ref = weakref.ref(source)
        self.layer_name = prefix
        self.kv_cache = torch.tensor([])
        self.impl = source.impl
        self.impl.has_kv_reuse_cache = True
        self.window = window
        self.saved_indices: torch.Tensor | None = None
        context = vllm_config.compilation_config.static_forward_context
        if prefix in context:
            raise ValueError(f"Duplicate loop cache: {prefix}")
        context[prefix] = self

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            source = self._source_ref()
            if source is None:
                raise RuntimeError("Loop cache outlived its physical layer") from None
            return getattr(source, name)

    def get_attn_backend(self):
        return self._source_ref().get_attn_backend()

    def get_kv_cache_spec(self, vllm_config):
        source = self._source_ref().get_kv_cache_spec(vllm_config)
        return Glm54WindowCacheSpec(
            block_size=source.block_size,
            num_kv_heads=source.num_kv_heads,
            head_size=source.head_size,
            dtype=source.dtype,
            cache_dtype_str=source.cache_dtype_str,
            sliding_window=self.window,
            uses_packed_sfa_main_cache=source.uses_packed_sfa_main_cache,
        )

    def process_weights_after_loading(self, act_dtype=None):
        # The physical layer owns projection weights and their postprocessing.
        pass

    def save_topk(self, indices: torch.Tensor) -> None:
        # The indexer can overwrite its work buffer before the second pass.
        self.saved_indices = indices.clone()

    def attend(self, hidden_states, main_cache, metadata, output):
        impl = self.impl
        num_tokens = metadata.num_actual_tokens
        if num_tokens == 0:
            return output.zero_()
        assert self.saved_indices is not None
        local_metadata = get_forward_context().attn_metadata[self.layer_name]
        hidden_states = hidden_states[:num_tokens]
        cos, sin = metadata.cos[:num_tokens], metadata.sin[:num_tokens]
        slots = local_metadata.slot_mapping[:num_tokens]
        if impl.kv_reuse_prolog_weight_uk is not None:
            _, q_latent, q_rope, _ = impl._sfa_preprocess_prolog_v3(
                hidden_states,
                self.kv_cache,
                cos,
                sin,
                slots,
                attn_metadata=local_metadata,
                weight_uk=impl.kv_reuse_prolog_weight_uk,
                use_indexer=False,
            )
        else:
            q_c, kv = impl._project_native_qkv(hidden_states)
            kv_components = impl.exec_kv(kv, cos, sin, self.kv_cache, slots, local_metadata)
            if impl.uses_packed_sfa_main_cache:
                k_rope, k_latent, scales = kv_components
                impl._store_packed_kv_cache(k_rope, k_latent, scales, self.kv_cache, slots, local_metadata)
            q_latent, q_rope = impl._q_proj_and_k_up_proj(q_c)
            q_rope = impl.rope_single(q_rope, cos, sin)
        kwargs = {"local_block_table": local_metadata.block_table}
        attention = two_bank_mla
        if impl.uses_packed_sfa_main_cache:
            kwargs["quant_block_size"] = impl.sfa_qsfa_tile_size
        elif (
            get_ascend_config().ascend_fusion_config.fusion_ops_two_bank_mla
            and metadata.num_prefills == 0
            and q_latent.shape[-1] == 512
            and q_rope.shape[-1] == 64
        ):
            from vllm_ascend.ops.tilelang.two_bank_mla import CUBE_MAX_HEADS, two_bank_mla_tilelang

            if q_latent.shape[1] <= CUBE_MAX_HEADS:
                attention = two_bank_mla_tilelang
        latent_output = attention(
            q_latent,
            q_rope,
            main_cache,
            self.kv_cache,
            self.saved_indices[:num_tokens],
            metadata.block_table,
            metadata.query_start_loc,
            metadata.seq_lens,
            self.window,
            impl.scale,
            **kwargs,
        )
        impl._start_o_proj_weight_gather()
        impl._finalize_o_proj(impl._v_up_proj(latent_output), output[:num_tokens])
        output[num_tokens:].zero_()
        return output
