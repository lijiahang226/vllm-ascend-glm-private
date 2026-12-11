# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Ascend KV cache planning rules for vLLM's pluggable config builder.

vLLM plans the KV cache in ``vllm.v1.core.kv_cache_planning`` and resolves the
planner through ``Platform.get_kv_cache_config_builder_cls`` (see
``NPUPlatform.get_kv_cache_config_builder_cls``). Ascend-specific grouping,
pool accounting, and materialization live here, so the planning module itself
no longer needs a monkey patch for these decisions.
"""

import math
from collections import defaultdict
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, field, fields, replace

from vllm.config import VllmConfig
from vllm.v1.core.kv_cache_planning import (
    DefaultKVCacheConfigBuilder,
    may_override_num_blocks,
    unify_hybrid_kv_cache_specs,
)
from vllm.v1.core.kv_cache_planning import (
    _pool_bytes_per_block as _upstream_pool_bytes_per_block,
)
from vllm.v1.core.kv_cache_planning import (
    get_kv_cache_config_from_groups as _upstream_get_kv_cache_config_from_groups,
)
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    KVCacheGroupRole,
    KVCacheSpec,
    KVCacheTensor,
    MambaSpec,
    MLAAttentionSpec,
)

from vllm_ascend.core.kv_cache_compat import (
    FullAttentionSpec,
    KVCacheGroupSpec,
    LegacyMambaSpec,
    SlidingWindowSpec,
    UniformTypeKVCacheSpecs,
    get_group_layer_layouts,
    legacy_group_view,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.cache_planner import (
    get_cache_reuse_policy,
    get_layerwise_offload_config,
    plan_layerwise_cache_reuse,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.layerwise_cache_layout import (
    LAYERWISE_REUSE_BACKING_BYTES,
    get_layerwise_reuse_backing_bytes,
)
from vllm_ascend.models.deepseek_v4.cache_config import (
    _get_kv_cache_groups_uniform_groups,
    deepseek_v4_pool_bytes_per_block,
    get_deepseek_v4_cache_layout,
    materialize_deepseek_v4_tensors,
)
from vllm_ascend.models.deepseek_v4.cache_config import (
    group_and_unify_kv_cache_specs as group_and_unify_kv_cache_specs,
)
from vllm_ascend.models.deepseek_v4.cache_config import (
    is_deepseek_v4_groups as _is_deepseek_v4_groups,
)
from vllm_ascend.models.deepseek_v41.cache_config import (
    get_deepseek_v41_kv_cache_config,
    get_deepseek_v41_pool_bytes_per_block,
    group_cache_specs,
    group_layer_configs,
    is_deepseek_v41_cache,
    make_cache_groups,
    place_deepseek_v41_cache,
)
from vllm_ascend.models.glm5next.cache_config import (
    _get_glm5_next_cache_layout,
    get_glm5_next_kv_cache_config,
    get_glm5_next_kv_cache_groups,
    get_glm5_next_pool_bytes_per_block,
)
from vllm_ascend.models.glm5next.kv_cache import is_glm5_next_cache_spec
from vllm_ascend.models.glm54.cache_config import (
    Glm54WindowCacheSpec,
    glm54_cache_config,
    glm54_cache_groups,
    glm54_pool_bytes,
    is_glm54_cache_groups,
    is_glm54_model,
)
from vllm_ascend.models.kimi_k3.cache_config import _get_kimi_k3_dspark_mixed_kv_cache_groups
from vllm_ascend.models.kimi_k3.paired_sfa_cache import (
    paired_sfa_cache_config,
    paired_sfa_cache_groups,
    paired_sfa_pool_bytes,
)
from vllm_ascend.models.qwen4_exp.cache_config import (
    get_qwen4_exp_kv_cache_config,
    get_qwen4_exp_kv_cache_groups,
    get_qwen4_exp_pool_bytes_per_block,
)
from vllm_ascend.models.step5.cache_config import (
    get_step5_kv_cache_config_from_groups,
    get_step5_kv_cache_groups,
    get_step5_pool_bytes_per_block,
    is_step5_groups,
    is_step5_kv_cache_spec,
)
from vllm_ascend.platform import adjust_dcp_kv_cache_interleave_size
from vllm_ascend.quantization.methods.kv_cache.turboquant import cache as tq_cache
from vllm_ascend.utils import vllm_version_is

if not vllm_version_is("0.34.0"):
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, MambaManager
    from vllm.v1.kv_cache_interface import KVCacheGroup

    @dataclass
    class _DSparkKVCacheGroup(KVCacheGroup):
        # Keep global ownership when Core projects the group onto a PP rank.
        draft_prefix_only: bool = field(default=False, compare=False)
        resident_context: bool = field(default=False, compare=False)


class AscendKVCacheConfigBuilder(DefaultKVCacheConfigBuilder):
    """Build Ascend cache layouts with vLLM's cross-worker planning flow."""

    def get_kv_cache_groups(
        self,
        vllm_config: VllmConfig,
        kv_cache_spec: dict[str, KVCacheSpec],
        *,
        resolve_dcp_interleave: bool = True,
    ) -> list[KVCacheGroupSpec]:
        """Group layers, preferring the Ascend layout when one applies.

        Precedence: Core HiSparse, GLM-5.4, Kimi-K3.1, GLM-Next, Qwen4-Exp MTP, then DSV4.1 /
        mixed-page-size shared slots, then the Kimi-K3 DSpark mixed grouping,
        then vLLM's generic grouping.
        """
        if vllm_version_is("0.34.0"):
            groups = self._get_release_groups(vllm_config, kv_cache_spec)
        else:
            groups = self._get_native_groups(vllm_config, kv_cache_spec)
            speculative = getattr(vllm_config, "speculative_config", None)
            if speculative is not None and speculative.method == "dspark":
                groups = _annotate_dspark_groups(groups, kv_cache_spec)

        if resolve_dcp_interleave:
            adjust_dcp_kv_cache_interleave_size(vllm_config, groups)
        return groups

    def _get_release_groups(
        self,
        vllm_config: VllmConfig,
        kv_cache_spec: dict[str, KVCacheSpec],
    ) -> list[KVCacheGroupSpec]:
        if getattr(getattr(vllm_config, "attention_config", None), "hisparse_config", None) is not None:
            groups = super().get_kv_cache_groups(vllm_config, kv_cache_spec)
            groups = _adapt_hisparse_groups(vllm_config, groups, kv_cache_spec)
            return _apply_hisparse_ascendstore_admission(vllm_config, groups)
        if is_glm54_model(vllm_config):
            return glm54_cache_groups(vllm_config, kv_cache_spec)
        if vllm_config.model_config.hf_config.model_type == "kimi_k31":
            groups = paired_sfa_cache_groups(vllm_config, kv_cache_spec)
        else:
            groups = get_step5_kv_cache_groups(vllm_config, kv_cache_spec, super().get_kv_cache_groups)

        if groups is None:
            if vllm_config.scheduler_config.disable_hybrid_kv_cache_manager:
                # vLLM's generic grouping promotes local-attention specs before it
                # groups, so the Ascend layouts must see the same promoted specs.
                unify_hybrid_kv_cache_specs(kv_cache_spec)

            if any(is_glm5_next_cache_spec(spec) for spec in kv_cache_spec.values()):
                groups = get_glm5_next_kv_cache_groups(vllm_config, kv_cache_spec)
            else:
                groups = get_qwen4_exp_kv_cache_groups(vllm_config, kv_cache_spec, super().get_kv_cache_groups)

        if groups is None and is_deepseek_v41_cache(kv_cache_spec):
            groups = make_cache_groups(group_cache_specs(kv_cache_spec))

        if groups is None:
            grouped_specs = group_and_unify_kv_cache_specs(kv_cache_spec)
            if grouped_specs is not None and len(grouped_specs) >= 2:
                # A uniform spec is not a mixed-page-size layout; grouping it here
                # would drop the C128 bucket the shared-tuple layout depends on.
                groups = _get_kv_cache_groups_uniform_groups(grouped_specs)

        if groups is None:
            groups = _get_kimi_k3_dspark_mixed_kv_cache_groups(kv_cache_spec)

        if groups is None:
            groups = super().get_kv_cache_groups(vllm_config, kv_cache_spec)
            groups = _apply_hisparse_ascendstore_admission(vllm_config, groups)
        return groups

    def _get_native_groups(self, vllm_config, configs):
        attention = getattr(vllm_config, "attention_config", None)
        if getattr(attention, "hisparse_config", None) is not None:
            groups = super().get_kv_cache_groups(vllm_config, configs)
            groups = _adapt_hisparse_groups(vllm_config, groups, {n: cfg.spec for n, cfg in configs.items()})
            return _apply_hisparse_ascendstore_admission(vllm_config, groups)
        specs = {name: config.spec for name, config in configs.items()}
        if is_deepseek_v41_cache(specs):
            return group_layer_configs(configs)

        def default_groups(config, layouts):
            native = super(AscendKVCacheConfigBuilder, self).get_kv_cache_groups(
                config, {name: replace(configs[name], spec=spec) for name, spec in layouts.items()}
            )
            return [legacy_group_view(group) for group in native]

        if is_glm54_model(vllm_config):
            groups = glm54_cache_groups(vllm_config, specs)
        elif is_step5_kv_cache_spec(specs):
            groups = get_step5_kv_cache_groups(vllm_config, specs, default_groups)
        elif vllm_config.model_config.hf_config.model_type == "kimi_k31":
            groups = paired_sfa_cache_groups(vllm_config, specs, layer_configs=configs)
        elif any(is_glm5_next_cache_spec(spec) for spec in specs.values()):
            groups = get_glm5_next_kv_cache_groups(vllm_config, specs)
        else:
            mixed_specs = group_and_unify_kv_cache_specs(specs)
            if mixed_specs is not None and len(mixed_specs) >= 2:
                groups = _get_kv_cache_groups_uniform_groups(mixed_specs)
            else:
                groups = _get_kimi_k3_dspark_mixed_kv_cache_groups(specs, layer_configs=configs)
                if groups is None:
                    groups = get_qwen4_exp_kv_cache_groups(vllm_config, specs, default_groups)
        if groups is None:
            return super().get_kv_cache_groups(vllm_config, configs)
        return [
            KVCacheGroup.from_layers(
                {name: replace(configs[name], spec=layout) for name, layout in get_group_layer_layouts(group).items()},
                host_resident=group.host_resident,
                enable_kv_transfer=group.enable_kv_transfer,
                role=group.role,
            )
            for group in groups
        ]

    def get_kv_cache_config_from_groups(self, vllm_config, kv_cache_groups, num_blocks) -> KVCacheConfig:
        host_pool_plan: AbstractContextManager[None] = nullcontext()
        if vllm_config.attention_config.hisparse_config is not None:
            from vllm_ascend.hisparse.host_pool import plan_shared_host_pool

            # TODO: Support a shared HiSparse Host pool across TP ranks with AscendStore.
            host_pool_plan = plan_shared_host_pool(vllm_config.kv_transfer_config)
        with host_pool_plan:
            if vllm_version_is("0.34.0"):
                if self._get_native_pool_bytes_per_block(vllm_config, kv_cache_groups) is None:
                    return _attach_transfer_and_speculation_metadata(
                        vllm_config,
                        super().get_kv_cache_config_from_groups(vllm_config, kv_cache_groups, num_blocks),
                    )
                return get_ascend_kv_cache_config_from_groups(vllm_config, kv_cache_groups, num_blocks)
            legacy_groups = [legacy_group_view(group) for group in kv_cache_groups]
            config = None
            if is_deepseek_v41_cache(kv_cache_groups):
                config = place_deepseek_v41_cache(vllm_config, kv_cache_groups, num_blocks)
            elif is_glm54_cache_groups(legacy_groups):
                config = glm54_cache_config(vllm_config, legacy_groups, num_blocks)
            elif vllm_config.model_config.hf_config.model_type == "kimi_k31":
                config = paired_sfa_cache_config(vllm_config, legacy_groups, num_blocks)
            elif _get_glm5_next_cache_layout(legacy_groups) is not None:
                config = get_glm5_next_kv_cache_config(vllm_config, legacy_groups, num_blocks)
            elif is_step5_groups(legacy_groups):
                config = get_step5_kv_cache_config_from_groups(vllm_config, legacy_groups, num_blocks)
            elif (pools := _get_native_replicated_draft_pools(kv_cache_groups)) is not None:
                config = self._place_native_replicated_draft_pools(vllm_config, kv_cache_groups, pools, num_blocks)
            elif _has_deepseek_v4_layout(legacy_groups):
                config = _place_deepseek_v4_cache(vllm_config, kv_cache_groups, legacy_groups, num_blocks)
            else:
                config = get_qwen4_exp_kv_cache_config(vllm_config, legacy_groups, 0, num_blocks=num_blocks)
            if config is None:
                config = super().get_kv_cache_config_from_groups(vllm_config, kv_cache_groups, num_blocks)
            config.kv_cache_groups = kv_cache_groups
            return _attach_transfer_and_speculation_metadata(vllm_config, config)

    def _place_native_replicated_draft_pools(self, vllm_config, groups, pools, num_blocks):
        build_pool = super().get_kv_cache_config_from_groups
        configs = [build_pool(vllm_config, pool, num_blocks) for pool in pools]
        assert all(config.num_blocks == num_blocks for config in configs)
        pool_sizes = [max(tensor.size for tensor in config.kv_cache_tensors) for config in configs]
        size = sum(pool_sizes)
        tensors: list[KVCacheTensor] = []
        offset = 0
        for config, pool_size in zip(configs, pool_sizes):
            tensors.extend(
                replace(tensor, size=size, offset=offset + tensor.offset) for tensor in config.kv_cache_tensors
            )
            offset += pool_size
        return KVCacheConfig(
            num_blocks=num_blocks,
            kv_cache_tensors=tensors,
            kv_cache_groups=groups,
            prefix_cache_retention_interval=vllm_config.cache_config.prefix_cache_retention_interval,
        )

    def _get_pool_bytes_per_block(
        self,
        vllm_config: VllmConfig,
        kv_cache_groups: list[KVCacheGroupSpec],
    ) -> int | None:
        """Return the device memory cost per global block ID."""
        extra_config = get_layerwise_offload_config(getattr(vllm_config, "kv_transfer_config", None))
        if extra_config is not None and kv_cache_groups and get_cache_reuse_policy(vllm_config) is not None:
            probe = self.get_kv_cache_config_from_groups(vllm_config, kv_cache_groups, num_blocks=1)
            backing_bytes = get_layerwise_reuse_backing_bytes(probe)
            if backing_bytes is not None:
                return backing_bytes
        return self._get_native_pool_bytes_per_block(vllm_config, kv_cache_groups)

    def _get_native_pool_bytes_per_block(
        self,
        vllm_config: VllmConfig,
        kv_cache_groups,
    ) -> int | None:
        """Return the pool cost used to build the native descriptors."""
        native_groups = kv_cache_groups
        kv_cache_groups = [legacy_group_view(group) for group in kv_cache_groups]
        if is_glm54_cache_groups(kv_cache_groups):
            return glm54_pool_bytes(kv_cache_groups)
        if vllm_config.model_config.hf_config.model_type == "kimi_k31":
            return paired_sfa_pool_bytes(kv_cache_groups)
        pools = _get_replicated_draft_pools(kv_cache_groups) if vllm_version_is("0.34.0") else None
        if pools is not None:
            return sum(_upstream_pool_bytes_per_block(vllm_config, pool) for pool in pools)
        if is_step5_groups(kv_cache_groups):
            return get_step5_pool_bytes_per_block(kv_cache_groups)
        if not vllm_version_is("0.34.0") and (pools := _get_native_replicated_draft_pools(native_groups)) is not None:
            return sum(_upstream_pool_bytes_per_block(vllm_config, pool) for pool in pools)
        if is_deepseek_v41_cache(kv_cache_groups):
            return get_deepseek_v41_pool_bytes_per_block(kv_cache_groups)
        if _get_glm5_next_cache_layout(kv_cache_groups) is not None:
            return get_glm5_next_pool_bytes_per_block(kv_cache_groups)
        qwen_bytes = get_qwen4_exp_pool_bytes_per_block(kv_cache_groups)
        if qwen_bytes is not None:
            return qwen_bytes
        if tq_cache.uses_turboquant_groups(kv_cache_groups):
            return tq_cache.pool_bytes_per_block(kv_cache_groups)
        if _is_deepseek_v4_groups(kv_cache_groups) or (
            not vllm_version_is("0.34.0") and _has_deepseek_v4_layout(kv_cache_groups)
        ):
            if vllm_version_is("0.34.0"):
                return deepseek_v4_pool_bytes_per_block(kv_cache_groups)
            return _deepseek_v4_pool_bytes_per_block(kv_cache_groups)
        return super()._get_pool_bytes_per_block(vllm_config, native_groups)


def _adapt_hisparse_groups(vllm_config, groups, specs):
    from vllm_ascend.hisparse.binding import use_expanded_hisparse_indexer

    expand_indexer = use_expanded_hisparse_indexer(vllm_config)
    # The non-Push paths continue to use the native Indexer page size.
    for i, group in enumerate(groups):
        if expand_indexer or group.role is not KVCacheGroupRole.HISPARSE_INDEXER:
            continue
        layers = {name: specs[name] for name in group.layer_names}
        block_size = next(iter(layers.values())).block_size
        if legacy_group_view(group).kv_cache_spec.block_size > block_size:
            if not isinstance(group, KVCacheGroupSpec):
                groups[i] = replace(group, kv_cache_specs=layers, block_size=block_size)
            else:
                layout = UniformTypeKVCacheSpecs.from_specs(layers)
                assert layout is not None
                groups[i] = replace(group, kv_cache_spec=layout)
    groups = _retain_hisparse_window_alignment_blocks(vllm_config, groups)
    if not is_glm54_model(vllm_config):
        return groups

    def is_window(group):
        return all(isinstance(spec, Glm54WindowCacheSpec) for spec in get_group_layer_layouts(group).values())

    device_bytes = max(
        sum(spec.page_size_bytes for spec in get_group_layer_layouts(group).values())
        for group in groups
        if not group.host_resident and not is_window(group)
    )
    result = []
    for group in groups:
        if not is_window(group):
            result.append(group)
            continue
        layouts = get_group_layer_layouts(group)
        size = max(device_bytes // next(iter(layouts.values())).page_size_bytes, 1)
        for start in range(0, len(group.layer_names), size):
            names = group.layer_names[start : start + size]
            if not isinstance(group, KVCacheGroupSpec):
                result.append(replace(group, kv_cache_specs={name: group.kv_cache_specs[name] for name in names}))
            else:
                result.append(replace(group, layer_names=names))
    return result


def _retain_hisparse_window_alignment_blocks(vllm_config, groups):
    """Retain SWA blocks back to the nearest hybrid cache-hit alignment boundary on PD decode.

    When HiSparse expands the indexer group's logical block size (e.g. 1792 tokens),
    hybrid prefix-cache lookup requires SWA groups (e.g. 128-token blocks) to have
    cached blocks at ``alignment``-token boundaries. During remote prefill, vLLM's
    ``SlidingWindowManager`` skips everything before ``sliding_window - 1 +
    extra_retained_tokens``, leaving those boundary positions as ``null_block`` and
    collapsing local D-side prefix-cache hits to 0%. Extending ``extra_retained_tokens``
    on PD consumers keeps the latest reachable alignment boundary allocated, transferred,
    and cacheable without modifying vLLM core.
    """
    cache_config = getattr(vllm_config, "cache_config", None)
    if not getattr(cache_config, "enable_prefix_caching", False):
        return groups
    transfer_config = getattr(vllm_config, "kv_transfer_config", None)
    if not getattr(transfer_config, "is_kv_consumer", False):
        return groups

    cacheable_block_sizes = []
    for group in groups:
        if isinstance(group, KVCacheGroupSpec):
            spec = group.kv_cache_spec
            if getattr(spec, "prefix_cacheable", True):
                cacheable_block_sizes.append(spec.block_size)
        elif getattr(group, "prefix_cacheable", True):
            cacheable_block_sizes.append(group.block_size)
    if not cacheable_block_sizes:
        return groups
    alignment = math.lcm(*cacheable_block_sizes)

    spec_config = getattr(vllm_config, "speculative_config", None)
    use_eagle_fn = getattr(spec_config, "use_eagle_block_drop", None)
    use_eagle = bool(use_eagle_fn()) if callable(use_eagle_fn) else False

    updated = list(groups)
    for i, group in enumerate(updated):
        layouts = get_group_layer_layouts(group)
        if not layouts:
            continue
        if not isinstance(group, KVCacheGroupSpec):
            manager_config = getattr(group, "manager_config", None)
            params = getattr(manager_config, "params", None)
            if not (hasattr(params, "sliding_window") and hasattr(params, "extra_retained_tokens")):
                continue
            if alignment <= group.block_size:
                continue
            required_extra = alignment + (group.block_size if use_eagle else 0)
            if params.extra_retained_tokens >= required_extra:
                continue
            new_manager_config = replace(
                manager_config,
                params=replace(params, extra_retained_tokens=required_extra),
            )
            new_layouts = {
                name: replace(spec, extra_retained_tokens=required_extra)
                if hasattr(spec, "extra_retained_tokens") and spec.extra_retained_tokens < required_extra
                else spec
                for name, spec in layouts.items()
            }
            updated[i] = replace(group, kv_cache_specs=new_layouts, manager_config=new_manager_config)
            continue

        if not all(isinstance(spec, SlidingWindowSpec) for spec in layouts.values()):
            continue
        new_layouts = {}
        changed = False
        for name, spec in layouts.items():
            if alignment > spec.block_size:
                required_extra = alignment + (spec.block_size if use_eagle else 0)
                if spec.extra_retained_tokens < required_extra:
                    spec = replace(spec, extra_retained_tokens=required_extra)
                    changed = True
            new_layouts[name] = spec
        if not changed:
            continue
        if isinstance(group.kv_cache_spec, UniformTypeKVCacheSpecs):
            layout = UniformTypeKVCacheSpecs.from_specs(new_layouts)
            assert layout is not None
            updated[i] = replace(group, kv_cache_spec=layout)
        else:
            updated[i] = replace(group, kv_cache_spec=next(iter(new_layouts.values())))
    return updated


def _apply_hisparse_ascendstore_admission(vllm_config, groups):
    if vllm_config.attention_config.hisparse_config is None:
        return groups
    transfer_config = vllm_config.kv_transfer_config
    if transfer_config is None or not transfer_config.has_connector("AscendStoreConnector"):
        return groups

    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.hisparse.admission import (
        AscendStoreHiSparseResidentManager,
        AscendStoreHiSparseResidentSpec,
    )

    if vllm_version_is("0.34.0"):
        from vllm.v1.kv_cache_interface import HiSparseResidentSpec

        for i, group in enumerate(groups):
            spec = group.kv_cache_spec
            if isinstance(spec, HiSparseResidentSpec):
                resident_spec = AscendStoreHiSparseResidentSpec(
                    **{field.name: getattr(spec, field.name) for field in fields(spec) if field.init}
                )
                groups[i] = replace(group, kv_cache_spec=resident_spec)
    else:
        from vllm.v1.core.single_type_kv_cache_manager import HiSparseResidentManager

        for i, group in enumerate(groups):
            if group.manager_cls is HiSparseResidentManager:
                resident_specs = {
                    name: AscendStoreHiSparseResidentSpec(
                        **{field.name: getattr(spec, field.name) for field in fields(spec) if field.init}
                    )
                    for name, spec in group.kv_cache_specs.items()
                }
                groups[i] = replace(
                    group,
                    kv_cache_specs=resident_specs,
                    manager_config=AscendStoreHiSparseResidentManager.config(),
                )
    return groups


def _annotate_dspark_groups(groups, layer_configs):
    from vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.dspark_context import resident_mla_context_group_ids

    resident_groups = set(resident_mla_context_group_ids(groups))
    return [
        _DSparkKVCacheGroup(
            **{f.name: getattr(group, f.name) for f in fields(KVCacheGroup)},
            draft_prefix_only=all(layer_configs[name].is_draft for name in group.layer_names),
            resident_context=i in resident_groups,
        )
        for i, group in enumerate(groups)
    ]


def _get_native_replicated_draft_pools(groups):
    """Reserve a disjoint backing region for each replicated dense draft group."""
    if not any(issubclass(group.manager_cls, MambaManager) for group in groups):
        return None
    target_groups = []
    draft_pools = []
    for group in groups:
        if (
            not group.dcp_sharded
            and issubclass(group.manager_cls, FullAttentionManager)
            and all(not isinstance(spec, MLAAttentionSpec) for spec in group.distinct_specs)
            and group.layer_names
        ):
            draft_pools.append([group])
        else:
            target_groups.append(group)
    if draft_pools and any(group.layer_names for group in target_groups):
        return [target_groups, *draft_pools]
    return None


def _get_replicated_draft_pools(
    groups: list[KVCacheGroupSpec],
) -> list[list[KVCacheGroupSpec]] | None:
    """Keep contiguous dense draft K/V outside the target/state alias pool."""
    has_mamba = False
    target_groups = []
    draft_pools = []
    for group in groups:
        spec = group.kv_cache_spec
        specs = spec.kv_cache_specs.values() if isinstance(spec, UniformTypeKVCacheSpecs) else (spec,)
        has_mamba |= any(isinstance(layout, (MambaSpec, LegacyMambaSpec)) for layout in specs)
        if all(
            isinstance(s, FullAttentionSpec) and not isinstance(s, MLAAttentionSpec) and not s.dcp_sharded
            for s in specs
        ):
            draft_pools.append([group])
        else:
            target_groups.append(group)
    if has_mamba and target_groups and draft_pools:
        return [target_groups, *draft_pools]
    return None


def _get_deepseek_v4_cache_layout(
    kv_cache_groups: list[KVCacheGroupSpec],
) -> tuple[list[int], list[dict[int, list[str]]], list[str], int, int]:
    """Return the geometry shared by DSV4 planning and memory accounting.

    Precondition: kv_cache_groups[0] is the full-MLA group; its page sizes
    define the canonical bucket set. Non-full-MLA groups must have been
    page_size-padded upstream so every layer's page_size matches one of the
    full-MLA bucket sizes.

    For each group, bucket its layers by page_size_bytes and place each layer
    at tuple_idx = position-within-bucket.
    """
    page_sizes = sorted({spec.page_size_bytes for spec in get_group_layer_layouts(kv_cache_groups[0]).values()})

    # Pre-bucket each group's layers by page_size (registration order within
    # bucket). bucketed[g_idx][page_size] = [layer_name, ...].
    mtp_layer_names = []
    mtp_page_size = 0
    bucketed: list[dict[int, list[str]]] = []
    for group in kv_cache_groups:
        specs = get_group_layer_layouts(group)
        b: dict[int, list[str]] = defaultdict(list)
        for name in group.layer_names:
            padded = getattr(specs[name], "page_size_padded", None)
            page_size = padded if padded is not None else specs[name].page_size_bytes
            if "mtp" not in name:
                b[page_size].append(name)
            else:
                mtp_layer_names.append(name)
                mtp_page_size = page_size
        bucketed.append(b)

    # num_layer_tuples = longest bucket list across all groups. For the
    # full-MLA group this equals the count of layers in the largest
    # per-page-size bucket (= get_num_layer_tuples()); for SWA sub-groups
    # this equals the sub-group size (each has a single page_size).
    num_layer_tuples = max(len(layers) for b in bucketed for layers in b.values()) + len(mtp_layer_names)

    return page_sizes, bucketed, mtp_layer_names, mtp_page_size, num_layer_tuples


def _deepseek_v4_pool_bytes_per_block(kv_cache_groups: list[KVCacheGroupSpec]) -> int:
    """Bytes one global block ID consumes across the shared tuple slots.

    vLLM re-plans the ranks with more KV memory against this value. The
    standardized per-group layout has a different divisor from Ascend's
    shared-tuple layout, so deriving it from the tuple geometry keeps every
    rank's ``num_blocks`` consistent.
    """
    page_sizes, _, _, _, num_layer_tuples = _get_deepseek_v4_cache_layout(kv_cache_groups)
    return sum(page_sizes) * num_layer_tuples


def _get_kv_cache_config_deepseek_v4_main(
    vllm_config: VllmConfig,
    kv_cache_groups: list[KVCacheGroupSpec],
    num_blocks: int,
) -> KVCacheConfig:
    tensors: list[KVCacheTensor]
    if tq_cache.uses_turboquant_groups(kv_cache_groups):
        _, tensors = tq_cache.cache_config(kv_cache_groups, num_blocks)
    else:
        layout = get_deepseek_v4_cache_layout(kv_cache_groups)
        tensors = materialize_deepseek_v4_tensors(layout, num_blocks)

    return KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=tensors,
        kv_cache_groups=kv_cache_groups,
        prefix_cache_retention_interval=vllm_config.cache_config.prefix_cache_retention_interval,
    )


def get_ascend_kv_cache_config_from_groups(
    vllm_config: VllmConfig,
    kv_cache_groups: list[KVCacheGroupSpec],
    num_blocks: int,
) -> KVCacheConfig:
    """Describe Core's block count and preserve scheduler transfer metadata.

    Qwen4 retains its budget-based planner. Independent generic draft pools
    retain their existing override behavior.

    The transfer and speculation metadata is attached by
    ``_attach_transfer_and_speculation_metadata`` before returning; see it for
    why the PD role must ride on the config object.
    """
    pools = _get_replicated_draft_pools(kv_cache_groups)
    if not kv_cache_groups:
        kv_cache_config = DefaultKVCacheConfigBuilder().get_kv_cache_config_from_groups(
            vllm_config, kv_cache_groups, num_blocks
        )
    elif is_glm54_cache_groups(kv_cache_groups):
        kv_cache_config = glm54_cache_config(vllm_config, kv_cache_groups, num_blocks)
    elif vllm_config.model_config.hf_config.model_type == "kimi_k31":
        kv_cache_config = paired_sfa_cache_config(vllm_config, kv_cache_groups, num_blocks)
    elif is_step5_groups(kv_cache_groups):
        kv_cache_config = get_step5_kv_cache_config_from_groups(vllm_config, kv_cache_groups, num_blocks)
    elif pools is not None:
        # Preserve #21345's independent-pool override and placement behavior;
        # this path is separate from the model-planner API migration.
        pool_bytes = [_upstream_pool_bytes_per_block(vllm_config, pool) for pool in pools]
        num_blocks = may_override_num_blocks(vllm_config, num_blocks)
        total_size = num_blocks * sum(pool_bytes)
        kv_cache_tensors: list[KVCacheTensor] = []
        offset = 0
        for pool, pool_bytes_per_block in zip(pools, pool_bytes):
            pool_size = num_blocks * pool_bytes_per_block
            pool_config = _upstream_get_kv_cache_config_from_groups(vllm_config, pool, pool_size)
            assert pool_config.num_blocks == num_blocks
            kv_cache_tensors.extend(
                replace(tensor, size=total_size, offset=offset + tensor.offset)
                for tensor in pool_config.kv_cache_tensors
            )
            offset += pool_size
        kv_cache_config = KVCacheConfig(
            num_blocks=num_blocks,
            kv_cache_tensors=kv_cache_tensors,
            kv_cache_groups=kv_cache_groups,
            prefix_cache_retention_interval=vllm_config.cache_config.prefix_cache_retention_interval,
        )
    elif is_deepseek_v41_cache(kv_cache_groups):
        kv_cache_config = get_deepseek_v41_kv_cache_config(vllm_config, kv_cache_groups, num_blocks)
    elif _get_glm5_next_cache_layout(kv_cache_groups) is not None:
        kv_cache_config = get_glm5_next_kv_cache_config(vllm_config, kv_cache_groups, num_blocks)
    elif (qwen_pool_bytes := get_qwen4_exp_pool_bytes_per_block(kv_cache_groups)) is not None:
        kv_cache_config = get_qwen4_exp_kv_cache_config(vllm_config, kv_cache_groups, num_blocks * qwen_pool_bytes)
        assert kv_cache_config is not None
    elif not _is_deepseek_v4_groups(kv_cache_groups):
        kv_cache_config = DefaultKVCacheConfigBuilder().get_kv_cache_config_from_groups(
            vllm_config, kv_cache_groups, num_blocks
        )
    else:
        kv_cache_config = _get_kv_cache_config_deepseek_v4_main(vllm_config, kv_cache_groups, num_blocks)
    return _attach_transfer_and_speculation_metadata(vllm_config, kv_cache_config)


def _attach_transfer_and_speculation_metadata(
    vllm_config: VllmConfig,
    kv_cache_config: KVCacheConfig,
) -> KVCacheConfig:
    """Keep transfer and speculation metadata on every materialization path.

    Attach ``kv_transfer_config`` onto the built config: ``KVCacheConfig`` has
    no native field, and the PD prefill-producer role read back by the kv-cache
    coordinator (see ``patch_kv_cache_coordinator.py``) must ride on the config
    object - the coordinator factory receives ``KVCacheConfig`` but not
    ``VllmConfig``. The attribute survives the scheduler-side ``copy.deepcopy``
    in ``generate_scheduler_kv_cache_config`` and is dropped by worker pickle
    IPC, which never reads it. The hybrid cache coordinator treats a config
    without the role as standalone and would skip the EAGLE replay block drop
    used for external cache loads, so the upstream default materializer's
    result carries it too.
    """
    kv_transfer_config = getattr(vllm_config, "kv_transfer_config", None)
    kv_cache_config.kv_transfer_config = kv_transfer_config
    speculative_config = getattr(vllm_config, "speculative_config", None)
    if speculative_config is not None and speculative_config.method == "dspark":
        groups = kv_cache_config.kv_cache_groups
        if vllm_version_is("0.34.0"):
            from vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.dspark_context import (
                resident_mla_context_group_ids,
            )
            from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.dspark_prefix_layout import (
                draft_only_group_ids,
            )

            # The release scheduler conversion does not preserve per-layer
            # ownership. Snapshot the distinct PD and prefix-store roles.
            kv_cache_config.dspark_context_group_ids = resident_mla_context_group_ids(groups)
            kv_cache_config.dspark_draft_only_group_ids = draft_only_group_ids(groups)
        else:
            kv_cache_config.dspark_context_group_ids = tuple(
                i for i, group in enumerate(groups) if group.resident_context
            )
            kv_cache_config.dspark_draft_only_group_ids = tuple(
                i for i, group in enumerate(groups) if group.draft_prefix_only
            )
    reuse_layout = plan_layerwise_cache_reuse(kv_cache_config, vllm_config)
    if reuse_layout is not None:
        assert kv_transfer_config is not None
        # Core budgets these bytes and the scheduler uses the value to detect reuse.
        kv_cache_config.kv_transfer_config = replace(
            kv_transfer_config,
            kv_connector_extra_config={
                **kv_transfer_config.kv_connector_extra_config,
                LAYERWISE_REUSE_BACKING_BYTES: reuse_layout.kv_cache_tensors[0].size,
            },
        )
    return kv_cache_config


def _has_deepseek_v4_layout(groups: list[KVCacheGroupSpec]) -> bool:
    return any(
        isinstance(spec, MLAAttentionSpec) and spec.model_version == "deepseek_v4"
        for group in groups
        for spec in get_group_layer_layouts(group).values()
    )


def _place_deepseek_v4_cache(vllm_config, groups, layouts, num_blocks: int) -> KVCacheConfig:
    if tq_cache.uses_turboquant_groups(layouts):
        _, tensors = tq_cache.cache_config(layouts, num_blocks)
    else:
        sizes, buckets, draft_names, draft_size, slots = _get_deepseek_v4_cache_layout(layouts)
        stride = sum(sizes) * num_blocks
        offsets = {}
        offset = 0
        for size in sizes:
            offsets[size] = offset
            offset += size * num_blocks
        tensors = [
            KVCacheTensor(
                size=stride * slots, layers=list(names), offset=offsets[size], layer_stride=stride, block_stride=size
            )
            for group in buckets
            for size, names in group.items()
        ]
        tensors.extend(
            KVCacheTensor(
                size=stride * slots,
                layers=[name],
                offset=(slots - len(draft_names) + idx) * stride + offsets[draft_size],
                layer_stride=0,
                block_stride=draft_size,
            )
            for idx, name in enumerate(draft_names)
        )
    return KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=tensors,
        kv_cache_groups=groups,
        prefix_cache_retention_interval=vllm_config.cache_config.prefix_cache_retention_interval,
    )
