# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Keep one HiSparse hot/resident group per role instead of splitting it.

Why
---
``vllm/v1/hisparse/layout.py::_lay_out_hisparse_groups`` prices the HMA device
pool with a single block size and then packs the MLA layers into groups whose
payload stays under ``indexer_page`` (the indexer group's total page bytes).
On GLM-5.4 that budget is smaller than the whole MLA layer set, so the hot and
resident layers are cut into several groups (77 + 1 with the indexer page
padding, 58 + 20 without it).

Each ``HiSparseHotSpec`` group reserves ``cdiv(device_buffer_size, block_size)``
blocks *per request*, so every extra hot group costs another full reservation:
two hot groups reserve 224 blocks per request at ``device_buffer_size=14336``,
one group reserves 112. At the same time the larger block that a merged group
needs is a one-off cost, and it is smaller than the extra reservation.

This patch therefore merges the split groups back per role: the pool keeps one
host group, one indexer group, one resident group, one hot group and the loop
window groups. The block size then follows the merged payload, which the page
padding keeps aligned to a single MLA page.

Gated by ``VLLM_ASCEND_HISPARSE_MERGE_GROUPS`` (default off).
"""

from __future__ import annotations

import os

from vllm.logger import init_logger
from vllm.v1.hisparse import layout as _layout
from vllm.v1.kv_cache_interface import (
    KVCacheGroupRole,
    KVCacheGroupSpec,
    UniformTypeKVCacheSpecs,
)

logger = init_logger(__name__)

_ENV_ENABLE = "VLLM_ASCEND_HISPARSE_MERGE_GROUPS"

_orig_lay_out_hisparse_groups = _layout._lay_out_hisparse_groups


def _enabled() -> bool:
    return os.getenv(_ENV_ENABLE, "0").strip().lower() in ("1", "true", "on", "yes")


def _role_of(group: KVCacheGroupSpec, resident_suffix: str, hot_suffix: str) -> str | None:
    """Classify a hot/resident group by its layer-name suffix."""
    names = group.layer_names
    if not names:
        return None
    if all(name.endswith(resident_suffix) for name in names):
        return "resident"
    if all(name.endswith(hot_suffix) for name in names):
        return "hot"
    return None


def _merge_groups(groups: list[KVCacheGroupSpec]) -> list[KVCacheGroupSpec]:
    resident_suffix = _layout.HISPARSE_RESIDENT_SUFFIX
    hot_suffix = _layout.HISPARSE_HOT_SUFFIX

    merged: dict[str, dict] = {}
    others: list[KVCacheGroupSpec] = []
    for group in groups:
        role = _role_of(group, resident_suffix, hot_suffix)
        if role is None or group.host_resident:
            others.append(group)
            continue
        entry = merged.setdefault(role, {"names": [], "specs": {}, "template": group})
        entry["names"].extend(group.layer_names)
        spec = group.kv_cache_spec
        if isinstance(spec, UniformTypeKVCacheSpecs):
            entry["specs"].update(spec.kv_cache_specs)
        else:
            entry["specs"].update({name: spec for name in group.layer_names})

    result: list[KVCacheGroupSpec] = []
    for entry in merged.values():
        layout_spec = UniformTypeKVCacheSpecs.from_specs(entry["specs"])
        assert layout_spec is not None
        template = entry["template"]
        result.append(
            KVCacheGroupSpec(
                list(entry["names"]),
                layout_spec,
                is_eagle_group=template.is_eagle_group,
                host_resident=False,
                enable_kv_transfer=template.enable_kv_transfer,
                role=template.role,
            )
        )
    # Host group first, then the indexer group, then the merged device groups.
    ordered = [g for g in others if g.host_resident]
    ordered += [g for g in others if not g.host_resident and g.role == KVCacheGroupRole.HISPARSE_INDEXER]
    ordered += [g for g in others if not g.host_resident and g.role != KVCacheGroupRole.HISPARSE_INDEXER]
    return ordered + result


def _lay_out_hisparse_groups(vllm_config, groups):  # type: ignore[no-untyped-def]
    laid_out = _orig_lay_out_hisparse_groups(vllm_config, groups)
    merged = _merge_groups(laid_out)
    logger.info(
        "HiSparse merged groups: %d -> %d (%s).",
        len(laid_out),
        len(merged),
        ", ".join(f"{len(g.layer_names)}L" for g in merged),
    )
    return merged


def _install() -> None:
    if not _enabled():
        return
    _layout._lay_out_hisparse_groups = _lay_out_hisparse_groups
    logger.info("HiSparse group merging enabled.")


_install()
