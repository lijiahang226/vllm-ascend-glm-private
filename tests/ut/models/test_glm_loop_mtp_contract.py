# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import ast
import importlib.util
import json
import sys
from collections.abc import Iterable
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
from unittest import TestCase
from unittest.mock import MagicMock, Mock, patch


ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "vllm_ascend" / "models" / "glm_loop"
SPECULATOR = SOURCE.parents[1] / "worker" / "v2" / "spec_decode" / "target_dependent_ar" / "speculator.py"
HEADERS = Path(__file__).with_name("fixtures") / "glm_loop_mtp_draft_header.json"
PREFIX = "model.language_model.layers.78."
spec = importlib.util.spec_from_file_location("glm_loop_mtp_contract", SOURCE / "mtp_contract.py")
assert spec is not None and spec.loader is not None
contract = importlib.util.module_from_spec(spec)
spec.loader.exec_module(contract)


def model_function(name, symbols):
    source = SOURCE / "mtp.py"
    module = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
    model = next(node for node in module.body if isinstance(node, ast.ClassDef) and node.name == "GlmLoopMTP")
    function = next(node for node in model.body if isinstance(node, ast.FunctionDef) and node.name == name)
    namespace = dict(symbols)
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), "exec"), namespace)
    return namespace[name]


def method_node(source, class_name, method_name):
    module = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
    cls = next(node for node in module.body if isinstance(node, ast.ClassDef) and node.name == class_name)
    return next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == method_name)


class AttentionABITest(TestCase):
    def test_actual_ascend_override_forwards_the_allocator_block_sizes(self):
        class DraftModelSpeculator:
            def set_attn(
                self,
                model_state,
                kv_cache_config,
                block_tables,
                target_input_buffers,
                target_attn_groups,
                kernel_block_sizes,
            ):
                self.record(
                    model_state,
                    kv_cache_config,
                    block_tables,
                    target_input_buffers,
                    target_attn_groups,
                    kernel_block_sizes,
                )

        set_attn = method_node(SPECULATOR, "AscendTargetDependentARSpeculator", "set_attn")
        module = ast.parse(
            "from __future__ import annotations\n"
            "class Speculator(DraftModelSpeculator):\n"
            "    pass\n"
        )
        module.body[-1].body = [set_attn]
        sfa_backend = type("SFAIndexer", (), {})
        qsa = ModuleType("vllm_ascend.models.qwen4_exp.qsa")
        qsa.AscendQSABackend = type("QSA", (), {})
        config = object()
        attn_groups = object()
        context = Mock(side_effect=lambda _: nullcontext())
        select_backend = Mock(return_value=sfa_backend)
        namespace = {
            "DraftModelSpeculator": DraftModelSpeculator,
            "set_current_vllm_config": context,
            "_get_graph_update_backend": select_backend,
            "AscendSFAIndexerBackend": sfa_backend,
            "AscendDSABackend": type("DSA", (), {}),
            "AscendMLABackend": type("MLA", (), {}),
            "AscendSFABackend": type("SFA", (), {}),
            "AscendAttentionBackend": type("GQA", (), {}),
        }
        exec(compile(ast.fix_missing_locations(module), str(SPECULATOR), "exec"), namespace)
        kernel_block_sizes = [128, 16, 128]
        inputs = (*(object() for _ in range(5)), kernel_block_sizes)
        candidate = namespace["Speculator"]()
        candidate.attn_vllm_config = config
        candidate.attn_groups = attn_groups
        candidate.record = Mock()
        with patch.dict(sys.modules, {qsa.__name__: qsa}):
            candidate.set_attn(*inputs)
        candidate.record.assert_called_once_with(*inputs)
        self.assertIs(candidate.record.call_args.args[-1], kernel_block_sizes)
        context.assert_called_once_with(config)
        select_backend.assert_called_once_with(attn_groups)
        self.assertEqual(candidate.attn_architecture, "SFA")


def native_config(checkpoint):
    target = SimpleNamespace(
        model=checkpoint,
        model_weights="",
        revision="provider",
        code_revision=None,
        dtype="bfloat16",
        hf_text_config=SimpleNamespace(num_nextn_predict_layers=1),
    )
    draft = SimpleNamespace(
        model=checkpoint,
        model_weights="",
        revision=target.revision,
        code_revision=target.code_revision,
        dtype=target.dtype,
        quantization="fp8",
        architectures=[contract.DRAFT_ARCHITECTURE],
        hf_text_config=SimpleNamespace(model_type=contract.DRAFT_MODEL_TYPE, num_hidden_layers=78, n_predict=1),
    )
    return SimpleNamespace(
        model_config=target,
        speculative_config=SimpleNamespace(
            model=checkpoint,
            method="mtp",
            num_speculative_tokens=1,
            draft_model_config=draft,
            draft_parallel_config=SimpleNamespace(tensor_parallel_size=8),
            draft_lm_head_quantization=None,
        ),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=8, data_parallel_size=2, pipeline_parallel_size=1, enable_expert_parallel=True
        ),
        lora_config=None,
        use_v2_model_runner=True,
    )


class ConfigAndCheckpointTest(TestCase):
    def test_frozen_native_case_and_other_modes_fail_closed(self):
        cases = (
            ("speculative_config", "method", "dspark", "only native MTP"),
            ("speculative_config", "num_speculative_tokens", 2, "only native MTP"),
            ("speculative_config", "custom_method", "other", "only native MTP"),
            ("speculative_config", "model", "some-other-checkpoint", "identical target checkpoint"),
            ("speculative_config", "draft_parallel_config", None, "equal target and draft TP"),
            ("speculative_config", "draft_lm_head_quantization", "fp8", "shared embedding and LM head"),
            ("speculative_config", "num_speculative_tokens_per_batch_size", [(1, 8, 0)], "fixed one-step"),
            ("speculative_config", "enable_adaptive_verification", True, "fixed one-step"),
            ("speculative_config", "rejection_sample_method", "synthetic", "fixed one-step"),
            ("parallel_config", "enable_expert_parallel", False, "EP16"),
            ("parallel_config", "pipeline_parallel_size", 2, "PP1"),
            ("parallel_config", "data_parallel_size", 1, "DP2"),
        )
        with TemporaryDirectory() as checkpoint:
            contract.validate_native_mtp(native_config(checkpoint), 78)
            for group, field, value, error in cases:
                with self.subTest(field=field):
                    cfg = native_config(checkpoint)
                    setattr(getattr(cfg, group), field, value)
                    with self.assertRaisesRegex(ValueError, error):
                        contract.validate_native_mtp(cfg, 78)

    def test_draft_type_and_loader_overrides_are_checked(self):
        with TemporaryDirectory() as checkpoint:
            for field, value, error in (
                ("model_weights", "other-weights", "identical target checkpoint"),
                ("revision", "other-revision", "identical target checkpoint"),
                ("code_revision", "other-code-revision", "identical target checkpoint"),
                ("architectures", [contract.DRAFT_ARCHITECTURE, "OtherModel"], "single physical draft layer"),
                ("quantization", None, "checkpoint FP8"),
            ):
                with self.subTest(field=field):
                    cfg = native_config(checkpoint)
                    setattr(cfg.speculative_config.draft_model_config, field, value)
                    with self.assertRaisesRegex(ValueError, error):
                        contract.validate_native_mtp(cfg, 78)

    def test_runtime_and_checkpoint_namespaces_are_distinct(self):
        suffix = "self_attn.q_b_proj.weight"
        self.assertEqual(contract.draft_weight_suffix(PREFIX + suffix, 78), suffix)
        self.assertEqual(contract.draft_weight_suffix("model.layers.78." + suffix, 78), suffix)
        for root in ("model.language_model.layers.77.", "model.layers.780.", "mtp.layers.78."):
            with self.subTest(root=root):
                self.assertIsNone(contract.draft_weight_suffix(root + suffix, 78))

    def test_checkpoint_header_and_all_ep_rank_manifests_match(self):
        headers = json.loads(HEADERS.read_text(encoding="utf-8"))
        shared = {contract.draft_weight_suffix(key, 78) for key in headers}
        self.assertEqual(shared, contract.draft_weight_names(()))
        self.assertEqual(len(shared), 33)
        covered = set()
        for rank in range(16):
            local = contract.draft_weight_names(range(rank * 16, (rank + 1) * 16))
            self.assertEqual(len(local), 129)
            self.assertTrue((local - shared).isdisjoint(covered))
            covered.update(local - shared)
        self.assertEqual(covered | shared, contract.draft_weight_names(range(256)))
        self.assertEqual(len(covered | shared), 1569)
        self.assertEqual(headers[PREFIX + "eh_proj.weight"]["shape"], [6144, 12288])
        for name, metadata in headers.items():
            suffix = contract.draft_weight_suffix(name, 78)
            if suffix in contract.DIRECT_WEIGHTS:
                dtype = "F32" if suffix.endswith("e_score_correction_bias") else "BF16"
            else:
                dtype = "F32" if suffix.endswith(".weight_scale_inv") else "F8_E4M3"
            self.assertEqual(metadata["dtype"], dtype, name)
            if dtype == "F8_E4M3":
                scale = headers[name.removesuffix(".weight") + ".weight_scale_inv"]
                self.assertEqual(scale["shape"], [(size + 127) // 128 for size in metadata["shape"]], name)


class DraftWeightsTest(TestCase):
    def setUp(self):
        self.dtypes = SimpleNamespace(float32="F32", bfloat16="BF16", float8_e4m3fn="F8_E4M3")
        self.dequantize = Mock(return_value=SimpleNamespace(dtype="BF16"))
        self.param_loader = Mock(return_value=True)
        self.load_projection = Mock(
            side_effect=lambda params, base, key, component, tensor: f"{base}{key}.{component}"
        )
        self.expert_mapping = [
            (
                "experts.routed_experts.w2_" if projection == "down_proj" else "experts.routed_experts.w13_",
                f"experts.{index}.{projection}.",
                index,
                shard,
            )
            for index in range(256)
            for projection, shard in (("gate_proj", "w1"), ("down_proj", "w2"), ("up_proj", "w3"))
        ]
        namespace = dict(
            Iterable=Iterable,
            torch=SimpleNamespace(Tensor=object, **vars(self.dtypes)),
            draft_weight_suffix=contract.draft_weight_suffix,
            draft_weight_names=contract.draft_weight_names,
            DIRECT_WEIGHTS=contract.DIRECT_WEIGHTS,
            _BF16_PROJECTIONS=("self_attn.kv_b_proj", "self_attn.indexer.wk"),
            _fp8_to_bf16=self.dequantize,
            fused_moe_make_expert_params_mapping=lambda *args, **kwargs: self.expert_mapping,
            logger=Mock(),
        )
        self.load_weights = model_function("load_weights", namespace)

    def model(self, rank):
        params = {
            f"model.layers.78.mlp.experts.routed_experts.{dest}": SimpleNamespace(weight_loader=self.param_loader)
            for dest in ("w13_weight", "w13_weight_scale_inv", "w2_weight", "w2_weight_scale_inv")
        }
        map_slots = [index - rank * 16 if rank * 16 <= index < (rank + 1) * 16 else -1 for index in range(256)]
        return SimpleNamespace(
            physical_layer=78,
            num_routed_experts=256,
            num_local_physical_experts=16,
            block_shape=(128, 128),
            moe_layers=[SimpleNamespace(expert_map=SimpleNamespace(tolist=lambda: map_slots))],
            named_parameters=params.items,
            _load_projection=self.load_projection,
        )

    def weights(self, suffixes=None):
        all_suffixes = contract.draft_weight_names(range(256))
        for suffix in sorted(all_suffixes if suffixes is None else suffixes):
            if suffix in contract.DIRECT_WEIGHTS:
                dtype = "F32" if suffix.endswith("e_score_correction_bias") else "BF16"
            else:
                dtype = "F32" if suffix.endswith(".weight_scale_inv") else "F8_E4M3"
            yield PREFIX + suffix, SimpleNamespace(dtype=dtype)

    def test_actual_loader_uses_local_rank_and_strict_expert_callback(self):
        for rank in (0, 15):
            with self.subTest(rank=rank):
                self.param_loader.reset_mock()
                self.dequantize.reset_mock()
                self.load_projection.reset_mock()
                self.load_weights(self.model(rank), self.weights())
                self.assertEqual(self.param_loader.call_count, 96)
                self.assertEqual(self.dequantize.call_count, 2)
                self.assertEqual(self.load_projection.call_count, 31)
                self.assertEqual(
                    {call.kwargs["expert_id"] for call in self.param_loader.call_args_list},
                    set(range(rank * 16, (rank + 1) * 16)),
                )
                self.assertTrue(all(call.kwargs["return_success"] for call in self.param_loader.call_args_list))

    def test_actual_loader_rejects_corrupt_or_missing_inputs(self):
        pairs = list(self.weights())
        invalid = (
            ([*pairs, pairs[0]], "Duplicate"),
            (pairs[1:], "missing rank-local keys"),
            ([*pairs, (PREFIX + "other.weight", SimpleNamespace(dtype="BF16"))], "Unexpected"),
            ([(pairs[0][0], SimpleNamespace(dtype="F32")), *pairs[1:]], "requires BF16"),
        )
        for weights, error in invalid:
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                self.load_weights(self.model(0), weights)
        self.param_loader.return_value = False
        with self.assertRaisesRegex(RuntimeError, "rank-local expert rejected"):
            self.load_weights(self.model(0), iter(pairs))


class DraftPositionsTest(TestCase):
    def test_forward_uses_aligned_three_axis_view_and_refuses_fallback(self):
        forward = model_function("forward", {})
        axes = MagicMock()
        axes.shape = (3, 8)
        model = SimpleNamespace(
            physical_layer=78,
            _proposal_positions=axes,
            embed_input_ids=Mock(return_value="shared embedding"),
            model=SimpleNamespace(layers={"78": Mock(return_value="draft hidden")}),
        )
        linear = SimpleNamespace(ndim=1, shape=(2,))
        self.assertEqual(forward(model, "IDs", linear, "target hidden"), "draft hidden")
        axes.__getitem__.assert_called_once_with((slice(None), slice(None, 2)))
        model.model.layers["78"].assert_called_once_with(
            axes.__getitem__.return_value, "target hidden", "shared embedding"
        )
        with self.assertRaisesRegex(ValueError, "exactly one draft step"):
            forward(model, "IDs", linear, "target hidden", spec_step_idx=1)
        with self.assertRaisesRegex(RuntimeError, "cannot use the target MRoPE"):
            forward(model, "IDs", SimpleNamespace(ndim=1, shape=(9,)), "target hidden")
        model._proposal_positions = None
        with self.assertRaisesRegex(RuntimeError, "cannot use the target MRoPE"):
            forward(model, "IDs", linear, "target hidden")
