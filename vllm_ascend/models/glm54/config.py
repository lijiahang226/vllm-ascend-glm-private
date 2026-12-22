# SPDX-License-Identifier: Apache-2.0

import os

from copy import deepcopy
from dataclasses import dataclass

import torch
from transformers import PretrainedConfig
from vllm.config import CUDAGraphMode, KVTransferConfig
from vllm.distributed.utils import get_pp_indices
from vllm.model_executor.models.config import VerifyAndUpdateConfig
from vllm.transformers_utils.model_arch_config_convertor import ModelArchConfigConvertorBase

from vllm_ascend.device.hardware_profile import DeviceAdaptorFamily, get_current_hardware_profile
from vllm_ascend.distributed.kv_transfer.utils.utils import ASCEND_STORE_CONNECTORS
from vllm_ascend.models.glm54.layout import (
    Glm54Layout,
    default_glm54_pp_partition,
    expand_glm54_config,
    expanded_index_pattern,
    glm54_pp_cuts,
    glm54_stage_plans,
    map_quantization_layers,
)

GLM54_TARGET_TYPES = ("glm_loop", "glm_loop_text")
GLM54_MTP_TYPE = "glm_loop_mtp"
GLM54_MTP_ARCHITECTURE = "GlmLoopMTPModel"


@dataclass(frozen=True)
class LoopConfig:
    start: int
    end: int
    window: int
    cycles: int = 2

    @classmethod
    def from_hf_config(cls, config):
        physical_layers = getattr(config, "loop_physical_num_hidden_layers", getattr(config, "num_hidden_layers", 0))
        if hasattr(config, "loop_prelude_layers"):
            start = config.loop_prelude_layers
            end = start + config.loop_layers
            cycles = config.loop_cycles
            if type(cycles) is not int or cycles < 2:
                raise ValueError("GLM-5.4 requires at least two loop cycles")
            if end + config.loop_coda_layers != physical_layers:
                raise ValueError("GLM-5.4 physical layers must equal prelude + loop + coda")
            values = (start, end, config.loop_swa_window)
        else:
            if getattr(config, "glm54_dummy", False) is not True:
                raise ValueError("GLM-5.4 requires loop regions in the checkpoint config")
            cycles = 2
            values = (config.loop_start_layer, config.loop_end_layer, config.loop_window_size)
        if any(type(value) is not int for value in values):
            raise ValueError("Loop bounds and window size must be integers")
        start, end, window = values
        if not 0 <= start < end <= physical_layers or window <= 0:
            raise ValueError(
                "Expected 0 <= loop_start_layer < loop_end_layer <= num_hidden_layers and a positive window"
            )
        return cls(start, end, window, cycles)


class Glm54TextConfig(PretrainedConfig):
    model_type = "glm_loop_text"
    base_config_key = "text_config"
    ignore_keys_at_rope_validation = {"mrope_section"}

    def __init__(self, **kwargs):
        kwargs.pop("swiglu_limit", None)
        kwargs.setdefault("position_embedding_type", "mrope-interleave")
        kwargs.setdefault("rope_interleave", True)
        kwargs.setdefault("indexer_rope_interleave", True)
        kwargs.setdefault("scoring_func", "sigmoid")
        kwargs.setdefault("topk_method", "noaux_tc")
        kwargs.setdefault("moe_router_dtype", "float32")
        if kwargs.get("rope_parameters") is None and kwargs.get("rope_scaling") is None:
            kwargs["rope_parameters"] = {"rope_type": "default", "rope_theta": 1_000_000, "mrope_section": [8, 12, 12]}
        super().__init__(**kwargs)
        if hasattr(self, "num_hidden_layers"):
            physical_layers = getattr(self, "loop_physical_num_hidden_layers", self.num_hidden_layers)
            if getattr(self, "indexer_types", None) is None:
                self.indexer_types = ["full"] * physical_layers
            if (
                len(self.indexer_types) != physical_layers
                or not self.indexer_types
                or self.indexer_types[0] != "full"
                or any(kind not in ("full", "shared") for kind in self.indexer_types)
            ):
                raise ValueError(
                    "GLM-5.4 requires one full/shared indexer entry per physical layer, starting with full"
                )
            self.index_topk_pattern = "".join("F" if kind == "full" else "S" for kind in self.indexer_types)
            mlp_types = getattr(self, "mlp_layer_types", None)
            if mlp_types is not None:
                dense = next((i for i, kind in enumerate(mlp_types) if kind != "dense"), len(mlp_types))
                if list(mlp_types) != ["dense"] * dense + ["sparse"] * (physical_layers - dense):
                    raise ValueError("GLM-5.4 requires a dense prefix followed by MoE layers")
                if dense > getattr(self, "loop_prelude_layers", physical_layers):
                    raise ValueError("GLM-5.4 requires the shared loop region to follow the dense prefix")
                self.first_k_dense_replace = dense


class Glm54VisionConfig(PretrainedConfig):
    model_type = "glm_loop_vision"
    base_config_key = "vision_config"
    attribute_map = {"num_attention_heads": "num_heads"}

    def __init__(self, **kwargs):
        kwargs.pop("swiglu_limit", None)
        kwargs.setdefault("rms_norm_eps", 1e-5)
        super().__init__(**kwargs)


class Glm54Config(PretrainedConfig):
    model_type = "glm_loop"
    sub_configs = {"text_config": Glm54TextConfig, "vision_config": Glm54VisionConfig}

    def __init__(self, text_config=None, vision_config=None, **kwargs):
        super().__init__(**kwargs)
        self.text_config = (
            Glm54TextConfig(**(text_config or {}))
            if text_config is None or isinstance(text_config, dict)
            else text_config
        )
        # Core HiSparse validation and sparse metadata read the outer config.
        if hasattr(self.text_config, "index_topk"):
            self.index_topk = self.text_config.index_topk
        self.vision_config = (
            Glm54VisionConfig(**(vision_config or {}))
            if vision_config is None or isinstance(vision_config, dict)
            else vision_config
        )


class Glm54Architecture(ModelArchConfigConvertorBase):
    def is_deepseek_mla(self):
        return True


class Glm54MTPArchitecture(Glm54Architecture):
    def get_num_hidden_layers(self):
        return self.hf_text_config.num_nextn_predict_layers


def draft_hf_config(config):
    text = deepcopy(config.get_text_config())
    n_predict = getattr(text, "num_nextn_predict_layers", 0)
    if type(n_predict) is not int or n_predict < 1:
        raise ValueError("GLM-5.4 MTP requires num_nextn_predict_layers > 0")
    layout = Glm54Layout.from_config(text)
    text.num_hidden_layers = layout.physical_layers
    text.index_topk_pattern = "".join("F" if kind == "full" else "S" for kind in text.indexer_types)
    text.model_type = GLM54_MTP_TYPE
    text.architectures = [GLM54_MTP_ARCHITECTURE]
    text.n_predict = n_predict
    if quant := getattr(config, "quantization_config", None) or getattr(text, "quantization_config", None):
        if hasattr(text, "loop_physical_num_hidden_layers"):
            quant = map_quantization_layers(quant, layout, expand=False)
        text.quantization_config = _map_quantization_config(quant, "model.")
    if hasattr(text, "loop_physical_num_hidden_layers"):
        del text.loop_physical_num_hidden_layers
    return text


def _map_quantization_config(quant, language_prefix):
    quant = deepcopy(quant)
    block = quant.get("weight_block_size")
    if quant.get("quant_method") == "mxfp8" and block is not None and list(block) != [1, 32]:
        raise ValueError("GLM-5.4 MXFP8 requires weight_block_size [1, 32]")
    for key in ("modules_to_not_convert", "ignored_layers"):
        if key in quant:
            names = []
            for name in quant[key]:
                for source in ("model.language_model.", "language_model.model."):
                    if name.startswith(source):
                        name = language_prefix + name[len(source) :]
                        break
                names.append(name.replace(".self_attn.indexers_proj.", ".self_attn.indexer.weights_proj."))
            quant[key] = names
    return quant


class Glm54ModelConfig(VerifyAndUpdateConfig):
    @staticmethod
    def verify_and_update_model_config(model_config):
        text = model_config.hf_text_config
        LoopConfig.from_hf_config(text)
        already_expanded = hasattr(text, "loop_physical_num_hidden_layers")
        layout = expand_glm54_config(text)
        prefix = "language_model.model." if model_config.hf_config is not text else "model."
        for config in (model_config.hf_config, text):
            quant = getattr(config, "quantization_config", None)
            if isinstance(quant, dict):
                if config is not text and not already_expanded:
                    quant = map_quantization_layers(quant, layout, expand=True)
                config.quantization_config = _map_quantization_config(quant, prefix)
        model_config.model_arch_config = model_config.get_model_arch_config()

    @staticmethod
    def verify_and_update_config(vllm_config):
        validate_glm54_config(vllm_config)


def _validate_glm54_transfer(vllm_config, transfer):
    connector = getattr(transfer, "kv_connector", None)
    extra = getattr(transfer, "kv_connector_extra_config", None) or {}
    if connector == "MultiConnector":
        # Match upstream MultiConnector: each child has its own role and defaults.
        for child in extra.get("connectors", []):
            if child.get("kv_connector") in (*ASCEND_STORE_CONNECTORS, "MooncakePullConnector", "MooncakeConnectorV2"):
                _validate_glm54_transfer(vllm_config, KVTransferConfig(**child))
        return
    if connector in ASCEND_STORE_CONNECTORS:
        return
    if connector not in ("MooncakePullConnector", "MooncakeConnectorV2"):
        raise ValueError("GLM-5.4 PD requires MooncakePullConnector or MooncakeConnectorV2")
    cache_dtype = vllm_config.cache_config.cache_dtype
    if cache_dtype not in ("auto", "bfloat16", "fp8", "int8"):
        raise ValueError("GLM-5.4 PD supports BF16, FP8 and INT8 KV cache")
    if cache_dtype == "int8" and connector == "MooncakeConnectorV2" and extra.get("use_layerwise", False):
        raise ValueError("GLM-5.4 PD INT8 KV cache requires Mooncake pull mode")
    if bool(getattr(transfer, "is_kv_producer", False)) == bool(getattr(transfer, "is_kv_consumer", False)):
        raise ValueError("GLM-5.4 PD requires exactly one KV transfer role")


def glm54_pp_slot_counts(layout, pp_size):
    """Slots per pipeline stage, as upstream's ``VLLM_PP_LAYER_PARTITION`` defines them."""
    ranges = (get_pp_indices(layout.effective_layers, rank, pp_size) for rank in range(pp_size))
    return [end - start for start, end in ranges]


LOOP_PIPELINE_ENV = "VLLM_GLM54_LOOP_PIPELINE"
"""Set to 1 to let the stages sharing the loop overlap consecutive microbatches."""


def glm54_loop_pipeline(plans):
    """Whether the stages sharing the loop start each microbatch one step ahead.

    The first loop stage then runs a microbatch's first trip as soon as the engine
    has issued its step, and every loop stage runs the second trip in the
    microbatch's own step, handing on the step's own microbatch as usual. The
    last loop stage hands its result to the stage after it inside that step, so
    the stage after the loop must have no work of its own in the step to mix it
    up with: it has to run coda layers only.
    """
    if os.environ.get(LOOP_PIPELINE_ENV, "0") != "1" or plans[0].loop_stages < 2:
        return False
    last = plans[0].loop_first_rank + plans[0].loop_stages - 1
    return last < len(plans) - 1 and plans[last].coda == (0, 0)


def _validate_glm54_pp_config(vllm_config, config):
    """Check what every pipeline stage runs.

    A stage's slots are counted in execution order: a stage that shares the
    loop runs the same layers in every cycle. Every stage starts on a slot
    that computes its own top-k indices, except a stage that continues the
    loop: it may start inside a group of layers sharing one indexer, because
    the stage before it sends that group's table along. The partition comes
    from upstream's ``VLLM_PP_LAYER_PARTITION`` and is checked here again in
    every worker.
    """
    parallel = vllm_config.parallel_config
    pp_size = parallel.pipeline_parallel_size
    if pp_size == 1:
        return
    if vllm_config.model_config.hf_config is not config:
        raise ValueError("GLM-5.4 multimodal requires PP=1")
    layout = Glm54Layout.from_config(config)
    indexer_types = getattr(config, "indexer_types", None)
    pattern = "F" * layout.effective_layers if indexer_types is None else expanded_index_pattern(indexer_types, layout)
    # Outside the loop a stage must start on a full indexer; inside it may be cut after any layer but the last.
    cuts = sorted(
        [
            *glm54_pp_cuts(layout, pattern, 0, layout.effective_layers),
            *range(layout.start + 1, layout.first_loop_end),
        ]
    )
    try:
        example = ",".join(map(str, default_glm54_pp_partition(layout, pattern, pp_size)))
    except ValueError:
        example = ""
    hint = f"; a balanced partition is VLLM_PP_LAYER_PARTITION={example}" if example else ""
    try:
        plans = glm54_stage_plans(layout, glm54_pp_slot_counts(layout, pp_size))
    except ValueError as err:
        raise ValueError(f"{err}{hint}") from err
    for rank, plan in enumerate(plans):
        slots = plan.slots(layout)
        if not slots:
            raise ValueError(f"GLM-5.4 pipeline stage {rank} owns no layers; every stage needs at least one{hint}")
        continues_loop = plan.loop is not None and plan.loop_index > 0
        if pattern[slots[0]] != "F" and not continues_loop:
            raise ValueError(
                f"GLM-5.4 pipeline stage {rank} starts at layer {slots[0]}, which reuses the top-k indices of a "
                "layer on the previous stage; set VLLM_PP_LAYER_PARTITION so every stage starts on a "
                "full-indexer layer, or on any layer of the loop once the stages share it "
                f"(valid cuts: {cuts}{hint})"
            )
    if plans[0].loop_stages > 1:
        if parallel.tensor_parallel_size != 1:
            raise ValueError("GLM-5.4 pipeline stages that share the loop require TP=1")
        if not vllm_config.model_config.enforce_eager:
            raise ValueError("GLM-5.4 pipeline stages that share the loop require eager execution")
        if os.environ.get(LOOP_PIPELINE_ENV, "0") == "1" and not glm54_loop_pipeline(plans):
            raise ValueError(
                f"{LOOP_PIPELINE_ENV}=1 needs a stage after the loop's last one that runs coda layers only; "
                "e.g. 26,28,28,24 or 26,32,24,24, not 26,32,48"
            )


def validate_glm54_config(vllm_config):
    model = vllm_config.model_config
    config = getattr(model, "hf_text_config", model.hf_config)
    loop = LoopConfig.from_hf_config(config)
    parallel = vllm_config.parallel_config
    _validate_glm54_pp_config(vllm_config, config)
    if not getattr(config, "glm54_dummy", False) and (
        getattr(config, "position_embedding_type", "mrope-interleave") != "mrope-interleave"
        or not getattr(config, "rope_interleave", True)
        or not getattr(config, "indexer_rope_interleave", True)
    ):
        raise ValueError("GLM-5.4 requires interleaved MRoPE for attention and indexers")
    if config.num_attention_heads % parallel.tensor_parallel_size:
        raise ValueError("GLM-5.4 attention heads must be divisible by TP size")
    if not model.enforce_eager and vllm_config.compilation_config.cudagraph_mode != CUDAGraphMode.FULL_DECODE_ONLY:
        raise ValueError("GLM-5.4 supports eager and FULL_DECODE_ONLY execution")
    quant = vllm_config.quant_config
    supported_quantization = ("fp8", "mxfp8", "modelopt_mxfp8", "ascend")
    if quant is not None and getattr(quant, "get_name", lambda: "")() not in supported_quantization:
        raise ValueError("GLM-5.4 supports native FP8/MXFP8 or Ascend quantization")
    cache_dtype = vllm_config.cache_config.cache_dtype
    if cache_dtype not in ("auto", "bfloat16", "fp8", "int8"):
        raise ValueError("GLM-5.4 two-bank attention supports BF16, FP8 and INT8 KV")
    if cache_dtype == "int8":
        if get_current_hardware_profile().device_adaptor_family != DeviceAdaptorFamily.STANDARD:
            raise ValueError("GLM-5.4 INT8 KV requires the standard device adaptor")
        if (config.kv_lora_rank, config.qk_rope_head_dim) != (512, 64):
            raise ValueError("GLM-5.4 INT8 KV requires latent512/RoPE64")
    if model.dtype != torch.bfloat16 or not config.q_lora_rank or not config.qk_rope_head_dim:
        raise ValueError("GLM-5.4 requires BF16 with Q-LoRA and RoPE")
    spec = vllm_config.speculative_config
    if spec is not None and getattr(spec, "method", None) != "mtp":
        raise ValueError("GLM-5.4 supports MTP speculative decoding")
    if spec is not None and parallel.pipeline_parallel_size != 1:
        raise ValueError("GLM-5.4 MTP requires PP=1")
    hisparse = getattr(getattr(vllm_config, "attention_config", None), "hisparse_config", None)
    transfer = vllm_config.kv_transfer_config
    if hisparse is not None:
        if transfer is not None and not transfer.has_connector("HiSparseConnector"):
            raise ValueError("GLM-5.4 supports only local HiSparse KV transfer")
        if cache_dtype not in ("int8", "fp8"):
            raise ValueError("GLM-5.4 HiSparse requires packed C8 KV")
        if parallel.pipeline_parallel_size != 1:
            raise ValueError("GLM-5.4 HiSparse requires PP=1")
        if parallel.prefill_context_parallel_size != 1 or parallel.decode_context_parallel_size != 1:
            raise ValueError("GLM-5.4 HiSparse requires PCP=1 and DCP=1")
    elif transfer is not None:
        if parallel.pipeline_parallel_size != 1:
            raise ValueError("GLM-5.4 PD requires PP=1")
        _validate_glm54_transfer(vllm_config, transfer)
    if getattr(parallel, "enable_dbo", False):
        raise ValueError("GLM-5.4 does not support DBO")
    if getattr(config, "llama_4_scaling", None) is not None:
        raise ValueError("GLM-5.4 does not support llama_4_scaling")
    return loop
