# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import re
from dataclasses import dataclass

from vllm.models.glm_loop.common.layout import GLM_LOOP_REQUIRED_INDEX_TOPK

_LAYER_NAME = re.compile(r"^(?P<prefix>(?:[a-zA-Z0-9_]+\.)*layers\.)(?P<index>\d+)(?P<suffix>(?:\..*)?)$")
_DAMP_GATE = re.compile(r"^loop_region_gate_1_(\d+)\.(weight|bias)$")


@dataclass(frozen=True)
class GlmLoopLayout:
    prelude: int
    loop: int
    cycles: int
    coda: int

    @classmethod
    def from_config(cls, config):
        layout = cls(config.loop_prelude_layers, config.loop_layers, config.loop_cycles, config.loop_coda_layers)
        if layout.prelude < 0 or layout.coda < 0 or layout.loop <= 0:
            raise ValueError("GLM loop requires a nonempty recurrent region and nonnegative prelude/coda lengths")
        if layout.cycles != 2:
            raise ValueError("GLM loop dual-bank attention requires exactly two cycles")
        num_physical = getattr(config, "loop_physical_num_hidden_layers", config.num_hidden_layers)
        if layout.physical_layers != num_physical:
            raise ValueError("GLM loop prelude, recurrent body and coda must cover the physical checkpoint layers")
        return layout

    @property
    def physical_layers(self):
        return self.prelude + self.loop + self.coda

    @property
    def coda_start(self):
        return self.prelude + self.cycles * self.loop

    @property
    def executed_layers(self):
        return self.coda_start + self.coda

    def physical_layer(self, slot: int) -> int:
        if slot < self.prelude:
            return slot
        if slot < self.coda_start:
            return self.prelude + (slot - self.prelude) % self.loop
        return slot - (self.cycles - 1) * self.loop

    def execution_slots(self, physical: int) -> tuple[int, ...]:
        if physical < self.prelude:
            return (physical,)
        if physical < self.prelude + self.loop:
            return tuple(physical + cycle * self.loop for cycle in range(self.cycles))
        # Draft keys follow the coda on disk. They retain a separate namespace.
        return (physical + (self.cycles - 1) * self.loop,)

    def has_full_indexer(self, slot: int, physical_indexers: list[str]) -> bool:
        if self.prelude + self.loop <= slot < self.coda_start:
            return False
        return physical_indexers[self.physical_layer(slot)] == "full"

    def validate_stage(self, start: int, end: int, indexer_types: list[str]) -> None:
        if not 0 <= start < end <= self.executed_layers:
            raise ValueError(f"Invalid GLM loop pipeline stage [{start}, {end})")
        if any(self.prelude < cut < self.coda_start for cut in (start, end)):
            raise ValueError("GLM loop PP cuts must keep both recurrent passes on one stage")
        if not self.has_full_indexer(start, indexer_types):
            raise ValueError(f"GLM loop stage starting at slot {start} needs a local full Top-K indexer")
        region_boundaries = {0, self.prelude, self.coda_start, self.executed_layers}
        if start not in region_boundaries or end not in region_boundaries:
            raise ValueError("GLM loop PP cuts must align with the prelude or coda boundary")

    def remap_weight(self, name: str) -> str | None:
        gate = _DAMP_GATE.fullmatch(name)
        if gate:
            cycle, component = gate.groups()
            if int(cycle) >= self.cycles:
                raise ValueError(f"Unknown GLM loop gate {name}")
            return f"model.loop_damp_gates.{cycle}.{component}"
        layer = _LAYER_NAME.fullmatch(name)
        if layer is None:
            return name
        physical = int(layer["index"])
        if physical >= self.physical_layers:
            return None
        slot = self.execution_slots(physical)[0]
        return f"{layer['prefix']}{slot}{layer['suffix']}"

    def expand_quantization(self, quantization: dict) -> dict:
        result = dict(quantization)
        for key in ("ignored_layers", "modules_to_not_convert"):
            if key not in quantization:
                continue
            layers = []
            for name in quantization[key]:
                entry = _LAYER_NAME.fullmatch(name)
                if entry is None:
                    layers.append(name)
                    continue
                for slot in self.execution_slots(int(entry["index"])):
                    layers.append(f"{entry['prefix']}{slot}{entry['suffix']}")
            result[key] = list(dict.fromkeys(layers))
        return result


def expand_glm_loop_config(model_config) -> GlmLoopLayout:
    text = model_config.hf_text_config
    if text.index_topk != GLM_LOOP_REQUIRED_INDEX_TOPK:
        raise ValueError(f"GLM LoopLM requires index_topk={GLM_LOOP_REQUIRED_INDEX_TOPK}, got {text.index_topk!r}")
    layout = GlmLoopLayout.from_config(text)
    physical = layout.physical_layers
    for attr, supported in (
        ("layer_types", {"indexed_attention"}),
        ("mlp_layer_types", {"dense", "sparse"}),
        ("indexer_types", {"full", "shared"}),
    ):
        entries = getattr(text, attr)
        if len(entries) != physical or not set(entries) <= supported:
            raise ValueError(f"GLM loop {attr} must specify a supported type for each physical layer")
    if text.indexer_types[0] != "full":
        raise ValueError("GLM loop requires a full Top-K indexer in the first layer")
    if text.hidden_act != "silu" or text.scoring_func != "sigmoid" or text.topk_method != "noaux_tc":
        raise ValueError("GLM loop requires SiLU, sigmoid MoE routing and noaux_tc Top-K")
    if (text.n_group, text.topk_group, text.norm_topk_prob) != (1, 1, True):
        raise ValueError("GLM loop requires normalized Top-K weights from a single expert group")
    if text.loop_swa_window < 1:
        raise ValueError("GLM loop requires a positive recurrent attention window")

    # Keep the checkpoint's physical metadata intact. Only attention dispatch
    # and the scheduler address logical slots, including the second cache bank.
    text.index_topk_pattern = "".join(
        "F" if layout.has_full_indexer(slot, text.indexer_types) else "S" for slot in range(layout.executed_layers)
    )
    text.use_index_cache = True
    if hasattr(text, "loop_physical_num_hidden_layers"):
        return layout
    text.loop_physical_num_hidden_layers = physical
    text.num_hidden_layers = layout.executed_layers
    for config in (text,) if model_config.hf_config is text else (text, model_config.hf_config):
        quantization = getattr(config, "quantization_config", None)
        if isinstance(quantization, dict):
            config.quantization_config = layout.expand_quantization(quantization)
    return layout
