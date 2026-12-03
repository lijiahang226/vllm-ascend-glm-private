# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run sparse indexer type-selection contracts without loading model weights.

The real AscendConfig derivation assignments and parser methods are extracted
so this regression also runs on development hosts without PyTorch or vLLM.
The harness supplies current-config access and, without vLLM, layer-index extraction.
"""

import ast
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, call

try:
    from vllm.model_executor.models.utils import extract_layer_index
except ImportError:

    def extract_layer_index(name):
        return int(name.split("layers.", 1)[1].split(".", 1)[0])


class _RemoveRuntimeImports(ast.NodeTransformer):
    def visit_ImportFrom(self, node):
        if node.module == "vllm.model_executor.models.utils":
            assert [alias.name for alias in node.names] == ["extract_layer_index"]
            return None
        if node.module == "vllm.config":
            assert [alias.name for alias in node.names] == ["get_current_vllm_config_or_none"]
            return None
        return node


def load_sparse_config_type(use_int8_adaptor=True, current_vllm_config=None):
    source = Path(__file__).resolve().parents[2] / "vllm_ascend/ascend_config.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    config = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "AscendConfig")
    derive = next(
        node for node in config.body if isinstance(node, ast.FunctionDef) and node.name == "derive_and_validate"
    )
    fields = {
        "enable_sparse_li_c8",
        "enable_sparse_li_c4",
        "_sparse_li_c8_layer_ids",
        "_sparse_li_c4_layer_ids",
        "_sparse_li_layer_filter_enabled",
    }
    assignments = [
        node
        for node in derive.body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Attribute) and target.attr in fields for target in ast.walk(node.targets[0]))
    ]
    assert len(assignments) == 5, "Sparse LI derivation changed; update the focused harness"
    configure = ast.parse(
        "def configure(self, vllm_config, use_sparse=True):\n    vc = vllm_config\n    quant_config = vc.quant_config\n"
    ).body[0]
    assert isinstance(configure, ast.FunctionDef)
    configure.body.extend(assignments)
    methods = {
        "_has_sparse_li_layer_config",
        "_parse_sparse_li_layers_from_quant_config",
        "_is_sparse_li_layer",
        "is_sparse_li_c8_layer",
        "is_sparse_li_c4_layer",
    }
    kept_methods = [node for node in config.body if isinstance(node, ast.FunctionDef) and node.name in methods]
    config.body = [configure, *kept_methods]
    config.decorator_list = []
    module = _RemoveRuntimeImports().visit(ast.Module(body=[config], type_ignores=[]))
    namespace = {
        "Any": Any,
        "extract_layer_index": extract_layer_index,
        "HardwareCapability": SimpleNamespace(NATIVE_INT8_SPARSE=object()),
        "get_current_hardware_profile": lambda: SimpleNamespace(supports=lambda capability: use_int8_adaptor),
        "get_current_vllm_config_or_none": lambda: current_vllm_config,
    }
    exec(compile(ast.fix_missing_locations(module), str(source), "exec"), namespace)
    return namespace["AscendConfig"]


def make_config(description, *, dtype="int8", sparse=True, use_int8_adaptor=True, current_vllm_config=None):
    config = load_sparse_config_type(use_int8_adaptor, current_vllm_config)()
    config.configure(
        SimpleNamespace(
            quant_config=SimpleNamespace(quant_description=description),
            attention_config=SimpleNamespace(indexer_kv_dtype=dtype),
        ),
        use_sparse=sparse,
    )
    return config


class TestSparseLIC8ProjectionTypes(unittest.TestCase):
    def test_glm54_maps_all_six_coda_indexers_before_cache_type_selection(self):
        owners = [(54, 82), (58, 86), (62, 90), (66, 94), (70, 98), (74, 102)]
        description = {
            f"model.language_model.layers.{physical}.self_attn.indexer.wq_b.weight": "W8A8_DYNAMIC"
            for physical, _ in owners
        }
        for model_type in ("glm_loop", "glm_loop_text"):
            for physical, runtime in owners:
                with self.subTest(model_type=model_type, physical=physical):
                    runtime_prefix = f"language_model.model.layers.{runtime}.self_attn.indexer.k_cache"
                    checkpoint_prefix = f"model.language_model.layers.{physical}.self_attn.indexer.k_cache"
                    mapper = Mock(return_value=checkpoint_prefix)
                    current = SimpleNamespace(
                        model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type=model_type)),
                        quant_config=SimpleNamespace(quant_prefix_mapper=mapper),
                    )
                    config = make_config(description, current_vllm_config=current)
                    self.assertTrue(config.is_sparse_li_c8_layer(runtime_prefix))
                    mapper.assert_called_once_with(model_type, runtime_prefix)

    def test_glm54_float_rollback_cannot_match_an_unrelated_physical_layer(self):
        description = {
            "model.layers.26.self_attn.indexer.quant_type": "FLOAT",
            "model.layers.26.self_attn.indexer.wq_b.weight": "W8A8_MXFP8",
            "model.layers.54.self_attn.indexer.wq_b.weight": "W8A8_MXFP8",
        }
        mapper = Mock(return_value="model.layers.26.self_attn.indexer.k_cache")
        current = SimpleNamespace(
            model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type="glm_loop_text")),
            quant_config=SimpleNamespace(quant_prefix_mapper=mapper),
        )
        for dtype in ("int8", "mxfp4"):
            with self.subTest(dtype=dtype):
                config = make_config(description, dtype=dtype, current_vllm_config=current)
                self.assertFalse(config.is_sparse_li_c8_layer("model.layers.54.self_attn.indexer.k_cache"))
                self.assertFalse(config.is_sparse_li_c4_layer("model.layers.54.self_attn.indexer.k_cache"))

    def test_mtp_and_other_models_keep_their_own_layer_numbering(self):
        for model_type in ("glm_loop_mtp", "glm_moe_dsa", "kimi_k31"):
            with self.subTest(model_type=model_type):
                mapper = Mock(side_effect=lambda model_type, prefix: prefix)
                current = SimpleNamespace(
                    model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type=model_type)),
                    quant_config=SimpleNamespace(quant_prefix_mapper=mapper),
                )
                config = make_config(
                    {
                        "model.layers.50.self_attn.indexer.wq_b.weight": "W8A8_DYNAMIC",
                        "model.layers.78.self_attn.indexer.quant_type": "FLOAT",
                    },
                    current_vllm_config=current,
                )
                self.assertFalse(config.is_sparse_li_c8_layer("model.layers.78.self_attn.indexer.k_cache"))
                self.assertTrue(config.is_sparse_li_c8_layer("model.layers.50.self_attn.indexer.k_cache"))
                self.assertEqual(
                    mapper.call_args_list,
                    [
                        call(model_type, "model.layers.78.self_attn.indexer.k_cache"),
                        call(model_type, "model.layers.50.self_attn.indexer.k_cache"),
                    ],
                )

    def test_other_models_can_supply_their_own_layer_mapping(self):
        runtime_prefix = "model.layers.82.self_attn.indexer.k_cache"
        checkpoint_prefix = "model.layers.54.self_attn.indexer.k_cache"
        mapper = Mock(return_value=checkpoint_prefix)
        current = SimpleNamespace(
            model_config=SimpleNamespace(
                hf_config=SimpleNamespace(model_type="custom_sparse_model"),
                hf_text_config=SimpleNamespace(model_type="text_submodel"),
            ),
            quant_config=SimpleNamespace(quant_prefix_mapper=mapper),
        )
        config = make_config(
            {"model.layers.54.self_attn.indexer.wq_b.weight": "W8A8_DYNAMIC"}, current_vllm_config=current
        )
        self.assertTrue(config.is_sparse_li_c8_layer(runtime_prefix))
        mapper.assert_called_once_with("custom_sparse_model", runtime_prefix)

    def test_missing_mapping_context_keeps_original_layer_selection(self):
        mapper = Mock(side_effect=AssertionError("A mapper requires a model type"))
        for current in (
            None,
            SimpleNamespace(quant_config=SimpleNamespace(quant_prefix_mapper=mapper)),
            SimpleNamespace(
                model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type="glm_loop")),
                quant_config=None,
            ),
            SimpleNamespace(
                model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type="glm_loop")),
                quant_config=SimpleNamespace(quant_prefix_mapper=None),
            ),
        ):
            with self.subTest(current=current):
                config = make_config(
                    {"model.layers.54.self_attn.indexer.wq_b.weight": "W8A8_DYNAMIC"}, current_vllm_config=current
                )
                self.assertTrue(config.is_sparse_li_c8_layer("model.layers.54.self_attn.indexer.k_cache"))
                self.assertFalse(config.is_sparse_li_c8_layer("model.layers.82.self_attn.indexer.k_cache"))
        mapper.assert_not_called()

    def test_a5_keeps_original_projection_and_explicit_type_resolution(self):
        prefix = "model.layers.3.self_attn.indexer"
        config = make_config({f"{prefix}.wq_b.weight": "W8A8_DYNAMIC"}, use_int8_adaptor=False)
        self.assertFalse(config.is_sparse_li_c8_layer(f"{prefix}.k_cache"))
        config = make_config(
            {f"{prefix}.quant_type": "FLOAT", f"{prefix}.wq_b.weight": "W8A8_MXFP8"}, use_int8_adaptor=False
        )
        self.assertTrue(config.is_sparse_li_c8_layer(f"{prefix}.k_cache"))

    def test_delivered_a3_checkpoint_selects_all_24_dynamic_int8_indexers(self):
        layers = [*range(3, 92, 4), 92]
        description = {
            f"language_model.model.layers.{layer}.self_attn.indexer.wq_b.weight": "W8A8_DYNAMIC" for layer in layers
        }
        config = make_config(description)
        selected = [
            layer
            for layer in layers
            if config.is_sparse_li_c8_layer(f"language_model.model.layers.{layer}.self_attn.indexer.k_cache")
        ]
        self.assertEqual(selected, layers)
        self.assertEqual(len(config._sparse_li_c8_layer_ids), 24)
        self.assertEqual(config._sparse_li_c4_layer_ids, set())

    def test_float_rollbacks_and_unlisted_layers_remain_unquantized(self):
        config = make_config(
            {
                "model.layers.3.self_attn.indexer.wq_b.weight": "W8A8_DYNAMIC",
                "model.layers.7.self_attn.indexer.wq_b.weight": "FLOAT",
                "model.layers.11.self_attn.indexer.quant_type": "BF16",
            }
        )
        self.assertTrue(config.is_sparse_li_c8_layer("model.layers.3.self_attn.indexer.k_cache"))
        for layer in (7, 11, 15):
            with self.subTest(layer=layer):
                self.assertFalse(config.is_sparse_li_c8_layer(f"model.layers.{layer}.self_attn.indexer.k_cache"))

    def test_existing_c8_aliases_remain_supported(self):
        for suffix, quant_type in (("quant_type", "INT8_DYNAMIC"), ("wq_b.weight", "W8A8_MXFP8")):
            for dtype in ("int8", "fp8"):
                with self.subTest(quant_type=quant_type, dtype=dtype):
                    config = make_config({f"model.layers.3.self_attn.indexer.{suffix}": quant_type}, dtype=dtype)
                    self.assertTrue(config.is_sparse_li_c8_layer("model.layers.3.self_attn.indexer.k_cache"))

    def test_explicit_indexer_type_takes_precedence_over_projection_type(self):
        prefix = "model.layers.3.self_attn.indexer"
        for explicit_type in ("FLOAT", "BF16"):
            for projection_type, dtype in (("W8A8_DYNAMIC", "int8"), ("W8A8_MXFP8", "mxfp4")):
                for explicit_first in (False, True):
                    with self.subTest(explicit_type=explicit_type, dtype=dtype, explicit_first=explicit_first):
                        entries = [(f"{prefix}.quant_type", explicit_type), (f"{prefix}.wq_b.weight", projection_type)]
                        description = dict(entries if explicit_first else reversed(entries))
                        config = make_config(description, dtype=dtype)
                        self.assertFalse(config.is_sparse_li_c8_layer(f"{prefix}.k_cache"))
                        self.assertFalse(config.is_sparse_li_c4_layer(f"{prefix}.k_cache"))
        config = make_config({f"{prefix}.quant_type": "INT8_DYNAMIC", f"{prefix}.wq_b.weight": "FLOAT"})
        self.assertTrue(config.is_sparse_li_c8_layer(f"{prefix}.k_cache"))

    def test_projection_type_does_not_enable_an_unrequested_cache_dtype(self):
        description = {"model.layers.3.self_attn.indexer.wq_b.weight": "W8A8_DYNAMIC"}
        for dtype in ("auto", "bfloat16", "fp8", "mxfp4"):
            with self.subTest(dtype=dtype):
                config = make_config(description, dtype=dtype)
                self.assertFalse(config.is_sparse_li_c8_layer("model.layers.3.self_attn.indexer.k_cache"))
                self.assertFalse(config.is_sparse_li_c4_layer("model.layers.3.self_attn.indexer.k_cache"))
        self.assertFalse(
            make_config(description, sparse=False).is_sparse_li_c8_layer("model.layers.3.self_attn.indexer")
        )

    def test_c4_filter_and_metadata_absent_behavior_are_unchanged(self):
        config = make_config({"model.layers.3.self_attn.indexer.wq_b.weight": "W8A8_MXFP8"}, dtype="mxfp4")
        self.assertTrue(config.is_sparse_li_c4_layer("model.layers.3.self_attn.indexer.k_cache"))
        self.assertFalse(config.is_sparse_li_c8_layer("model.layers.3.self_attn.indexer.k_cache"))
        for description in ({}, None, {"indexer_quant_type": "INT8_DYNAMIC"}):
            with self.subTest(description=description):
                self.assertTrue(
                    make_config(description).is_sparse_li_c8_layer("model.layers.3.self_attn.indexer.k_cache")
                )


if __name__ == "__main__":
    unittest.main()
