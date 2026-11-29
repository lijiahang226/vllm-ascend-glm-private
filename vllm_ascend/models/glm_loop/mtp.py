# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Callable, Iterable
from copy import copy

import torch
from torch import nn
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe import fused_moe_make_expert_params_mapping
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.quantization.utils.quant_utils import GroupShape, scaled_dequantize
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.models.deepseek_v2 import DeepseekV2MixtureOfExperts
from vllm.model_executor.models.interfaces import SupportsMRoPE
from vllm.model_executor.models.utils import maybe_prefix
from vllm.platforms import current_platform
from vllm.v1.worker.gpu.spec_decode.eagle.utils import get_target_lm_head

from .model import GlmLoopDecoderLayer
from .mtp_contract import DRAFT_ATTN_PREFIX, DIRECT_WEIGHTS, draft_weight_names, draft_weight_suffix

logger = init_logger(__name__)

_PACKED_PROJECTIONS = {
    "mlp.shared_experts.gate_proj": ("mlp.shared_experts.gate_up_proj", 0),
    "mlp.shared_experts.up_proj": ("mlp.shared_experts.gate_up_proj", 1),
    "self_attn.q_a_proj": ("self_attn.fused_qkv_a_proj", 0),
    "self_attn.kv_a_proj_with_mqa": ("self_attn.fused_qkv_a_proj", 1),
    "self_attn.indexer.wk": ("self_attn.indexer.wk_weights_proj", 0),
    "self_attn.indexer.weights_proj": ("self_attn.indexer.wk_weights_proj", 1),
}
_BF16_PROJECTIONS = ("self_attn.kv_b_proj", "self_attn.indexer.wk")


def _fp8_to_bf16(weight: torch.Tensor, scales: torch.Tensor, block_shape: tuple[int, int]) -> torch.Tensor:
    rows, cols = block_shape
    if (
        weight.ndim != 2
        or weight.dtype != torch.float8_e4m3fn
        or scales.dtype != torch.float32
        or scales.shape != ((weight.size(0) + rows - 1) // rows, (weight.size(1) + cols - 1) // cols)
    ):
        raise ValueError("GLM loop MTP requires E4M3 weights with matching FP32 tile scales for the BF16 projections")
    return scaled_dequantize(weight, scales, group_shape=GroupShape(rows, cols), out_dtype=torch.bfloat16)


class GlmLoopMTPLayer(GlmLoopDecoderLayer):
    def __init__(self, vllm_config: VllmConfig, prefix: str, physical_layer: int):
        config = vllm_config.model_config.hf_text_config
        topk = torch.empty(
            vllm_config.scheduler_config.max_num_batched_tokens,
            config.index_topk,
            dtype=torch.int32,
            device=current_platform.device_type,
        )
        super().__init__(vllm_config, prefix, topk, physical_layer)
        self.enorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.hnorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.eh_proj = nn.Linear(2 * config.hidden_size, config.hidden_size, bias=False)
        self.shared_head = nn.Module()
        self.shared_head.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(self, positions, previous_hidden_states, inputs_embeds):
        if positions.ndim != 2 or positions.shape[0] != 3:
            raise ValueError("GLM loop MTP requires all three MRoPE position axes")
        text_positions = positions[0]
        inputs_embeds = inputs_embeds.masked_fill((text_positions == 0).unsqueeze(-1), 0)
        fused = self.eh_proj(torch.cat((self.enorm(inputs_embeds), self.hnorm(previous_hidden_states)), dim=-1))
        hidden, residual = super().forward(positions, fused, residual=None)
        if residual is None:
            return self.shared_head.norm(hidden)
        hidden, _ = self.shared_head.norm(hidden, residual)
        return hidden


class GlmLoopMTP(nn.Module, DeepseekV2MixtureOfExperts, SupportsMRoPE):
    has_own_embed_tokens = False
    has_own_lm_head = False
    supports_multimodal_embeddings = True
    packed_modules_mapping = {
        "gate_up_proj": ["gate_proj", "up_proj"],
        "fused_qkv_a_proj": ["q_a_proj", "kv_a_proj_with_mqa"],
        "wk_weights_proj": ["wk", "weights_proj"],
    }

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        spec = vllm_config.speculative_config
        if spec is None or spec.method != "mtp" or spec.num_speculative_tokens != 1:
            raise ValueError("GLM loop draft requires native single-step MTP")
        self.config = spec.draft_model_config.hf_text_config
        self.physical_layer = self.config.num_hidden_layers
        quant = vllm_config.quant_config
        if quant is None or quant.get_name() != "fp8" or not quant.weight_block_size:
            raise ValueError("GLM loop MTP requires the checkpoint FP8 block quantization")
        self.block_shape = tuple(quant.weight_block_size)

        # Only this decoder construction uses the GLM attention descriptor.
        # Global model discovery retains the normalized glm_loop_mtp identity.
        runtime = copy(vllm_config)
        runtime.model_config = copy(spec.draft_model_config)
        text = copy(self.config)
        text.model_type = "glm_loop_text"
        text.rope_parameters = dict(text.rope_parameters)
        text.index_topk_pattern = "F" * (self.physical_layer + 1)
        text.use_index_cache = True
        text.mlp_layer_types = [*text.mlp_layer_types[: self.physical_layer], "sparse"]
        runtime.model_config.hf_config = text
        runtime.model_config.hf_text_config = text
        layer_prefix = maybe_prefix(prefix, f"{DRAFT_ATTN_PREFIX}.{self.physical_layer}")
        with set_current_vllm_config(runtime, prefix=prefix):
            layer = GlmLoopMTPLayer(runtime, layer_prefix, self.physical_layer)

        self.model = nn.Module()
        self.model.layers = nn.ModuleDict({str(self.physical_layer): layer})
        # The v2 target-dependent speculator installs these exact TP modules.
        self.model.embed_tokens = None
        self.lm_head = None
        self._embed_target_multimodal: Callable | None = None
        self._target_mrope_positions: Callable | None = None
        self._proposal_positions: torch.Tensor | None = None
        self.logits_processor = LogitsProcessor(text.vocab_size)
        self.num_expert_groups = text.n_group
        self.expert_weights = []
        self.moe_mlp_layers = [layer.mlp]
        self.moe_layers = [layer.mlp.experts]
        self.num_moe_layers = 1
        self.extract_moe_parameters(layer.mlp)

    def bind_target(self, target: nn.Module, positions: torch.Tensor) -> None:
        if positions.ndim != 2 or positions.shape[0] != 3 or positions.dtype != torch.int64:
            raise RuntimeError("GLM loop MTP requires the target runner's three-axis MRoPE position buffer")
        language = target.get_language_model() if hasattr(target, "get_language_model") else target
        for component, shared, expected in (
            ("input embedding", self.model.embed_tokens, language.model.embed_tokens),
            ("LM head", self.lm_head, get_target_lm_head(target, language)),
        ):
            if (
                shared is None
                or shared is not expected
                or shared.org_vocab_size != self.config.vocab_size
                or shared.weight.shape != (shared.num_embeddings_per_partition, self.config.hidden_size)
                or shared.weight.dtype != torch.bfloat16
            ):
                raise RuntimeError(f"GLM loop MTP requires the target's TP-sharded BF16 {component}")
        self._target_mrope_positions = target.get_mrope_input_positions
        self._proposal_positions = positions
        if target is not language:
            self._embed_target_multimodal = target.embed_input_ids

    def get_mrope_input_positions(self, input_tokens, mm_features):
        if self._target_mrope_positions is None:
            raise RuntimeError("GLM loop MTP did not receive the target's MRoPE position function")
        return self._target_mrope_positions(input_tokens, mm_features)

    def embed_input_ids(self, input_ids: torch.Tensor, multimodal_embeddings=None, *, is_multimodal=None) -> torch.Tensor:
        if self.model.embed_tokens is None:
            raise RuntimeError("GLM loop MTP did not receive the target embedding")
        if multimodal_embeddings is not None and len(multimodal_embeddings) > 0:
            if self._embed_target_multimodal is None or is_multimodal is None:
                raise RuntimeError("GLM loop MTP requires the target's multimodal embedding function and mask")
            return self._embed_target_multimodal(
                input_ids, multimodal_embeddings=multimodal_embeddings, is_multimodal=is_multimodal
            )
        return self.model.embed_tokens(input_ids)

    def forward(self, input_ids, positions, hidden_states, inputs_embeds=None, spec_step_idx=0):
        if spec_step_idx != 0:
            raise ValueError("GLM loop MTP has exactly one draft step")
        if positions.ndim == 1:
            # The generic speculator supplies a linear position view. GLM
            # reads the aligned MRoPE view that the target already prepared.
            if self._proposal_positions is None or positions.shape[0] > self._proposal_positions.shape[1]:
                raise RuntimeError("GLM loop MTP proposal cannot use the target MRoPE positions")
            positions = self._proposal_positions[:, : positions.shape[0]]
        embeds = self.embed_input_ids(input_ids) if inputs_embeds is None else inputs_embeds
        return self.model.layers[str(self.physical_layer)](positions, hidden_states, embeds)

    def compute_logits(self, hidden_states: torch.Tensor, spec_step_idx: int = 0) -> torch.Tensor | None:
        if spec_step_idx != 0 or self.lm_head is None:
            raise RuntimeError("GLM loop MTP requires its first step and the shared target LM head")
        return self.logits_processor(self.lm_head, hidden_states)

    def get_top_tokens(self, hidden_states: torch.Tensor, spec_step_idx: int = 0) -> torch.Tensor:
        if spec_step_idx != 0 or self.lm_head is None:
            raise RuntimeError("GLM loop MTP requires its first step and the shared target LM head")
        return self.logits_processor.get_top_tokens(self.lm_head, hidden_states)

    def is_unused_checkpoint_weight(self, name: str) -> bool:
        return draft_weight_suffix(name, self.physical_layer) is None

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        params = dict(self.named_parameters())
        layer_prefix = f"model.layers.{self.physical_layer}."
        moe = self.moe_layers[0]
        expert_map = moe.expert_map
        if expert_map is None:
            raise RuntimeError("GLM loop MTP requires the rank-local EP expert assignment")
        expert_ids = [index for index, slot in enumerate(expert_map.tolist()) if slot >= 0]
        if len(expert_ids) != self.num_local_physical_experts:
            raise RuntimeError("GLM loop MTP found an invalid EP expert assignment")
        required = draft_weight_names(expert_ids)
        allowed = draft_weight_names(range(self.num_routed_experts))
        expert_params = {
            source: (dest, expert, shard)
            for dest, source, expert, shard in fused_moe_make_expert_params_mapping(
                self,
                ckpt_gate_proj_name="gate_proj",
                ckpt_down_proj_name="down_proj",
                ckpt_up_proj_name="up_proj",
                num_experts=self.num_routed_experts,
            )
        }
        seen = set()
        loaded = set()
        pairs: dict[str, dict[str, torch.Tensor]] = {}
        for name, tensor in weights:
            suffix = draft_weight_suffix(name, self.physical_layer)
            if suffix is None:
                continue
            if suffix not in allowed:
                raise ValueError(f"Unexpected GLM loop MTP checkpoint key: {name}")
            if suffix not in required:
                continue
            if suffix in seen:
                raise ValueError(f"Duplicate GLM loop MTP checkpoint key: {name}")
            projection, component = suffix.rsplit(".", 1)
            if suffix in DIRECT_WEIGHTS:
                expected_dtype = torch.float32 if component == "e_score_correction_bias" else torch.bfloat16
            else:
                expected_dtype = torch.float32 if component == "weight_scale_inv" else torch.float8_e4m3fn
            if tensor.dtype != expected_dtype:
                raise ValueError(f"GLM loop MTP checkpoint key {name} requires {expected_dtype}, found {tensor.dtype}")
            seen.add(suffix)
            if projection in _BF16_PROJECTIONS:
                pairs.setdefault(projection, {})[component] = tensor
                continue
            if suffix.startswith("mlp.experts."):
                mapped, expert, shard = expert_params[f"{projection.removeprefix('mlp.')}."]
                dest = f"{layer_prefix}mlp.{mapped}{component}"
                param = params[dest]
                if not param.weight_loader(param, tensor, dest, shard_id=shard, expert_id=expert, return_success=True):
                    raise RuntimeError(f"GLM loop MTP rank-local expert rejected required key: {name}")
            else:
                dest = self._load_projection(params, layer_prefix, projection, component, tensor)
            loaded.add(dest)
        missing = required - seen
        if missing:
            raise ValueError(f"GLM loop MTP checkpoint is missing rank-local keys: {sorted(missing)}")
        for projection in _BF16_PROJECTIONS:
            pair = pairs[projection]
            dense = _fp8_to_bf16(pair["weight"], pair["weight_scale_inv"], self.block_shape)
            loaded.add(self._load_projection(params, layer_prefix, projection, "weight", dense))
        logger.info(
            "GLM loop MTP physical_layer=%d local_experts=%s loaded_checkpoint_keys=%d",
            self.physical_layer,
            expert_ids,
            len(seen),
        )
        return loaded

    @staticmethod
    def _load_projection(params, layer_prefix, projection, component, tensor):
        packed = _PACKED_PROJECTIONS.get(projection)
        if packed is not None:
            fused, shard = packed
            dest = f"{layer_prefix}{fused}.{component}"
            param = params[dest]
            param.weight_loader(param, tensor, shard)
        else:
            dest = f"{layer_prefix}{projection}.{component}"
            param = params[dest]
            getattr(param, "weight_loader", default_weight_loader)(param, tensor)
        return dest
