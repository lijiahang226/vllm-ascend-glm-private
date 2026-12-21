# SPDX-License-Identifier: Apache-2.0
"""Exercise the adapter with CPU tensors and mocked native collectives."""

import ast
import importlib.util
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

ROOT = Path(__file__).resolve().parents[3]


class TestDeepInferMegaMoE(unittest.TestCase):
    def setUp(self):
        spec = importlib.util.spec_from_file_location(
            "deepinfer_adapter_under_test", ROOT / "vllm_ascend/ops/fused_moe/deepinfer_megamoe.py"
        )
        self.native = MagicMock()
        self.loader = MagicMock(return_value=self.native)
        self.npu = MagicMock()
        self.npu.npu_dynamic_mx_quant.side_effect = lambda x, **kw: (
            x.to(torch.float8_e4m3fn),
            torch.zeros((len(x), 8), dtype=torch.uint8),
        )
        self.adapter = importlib.util.module_from_spec(spec)
        with patch.dict(
            "sys.modules",
            {
                "torch_npu": self.npu,
                "vllm_ascend.third_party.deepgemm": SimpleNamespace(load_bundled_deepgemm=self.loader),
                "vllm_ascend.distributed.parallel_state": SimpleNamespace(
                    get_mc2_group=lambda: SimpleNamespace(device_group=0)
                ),
            },
        ):
            spec.loader.exec_module(self.adapter)
        self.native.transform_weights_for_mega_moe.side_effect = self.transform
        self.native.SymmBuffer.side_effect = self.buffer
        self.layer = SimpleNamespace(deepinfer_moe_shape=(2, 256, 256), ascend_megamoe_fold_scale=2.5)
        for name in ("w13_weight", "w13_scale", "w2_weight", "w2_scale"):
            setattr(self.layer, "deepinfer_" + name, object())
        self.dispatcher = SimpleNamespace(max_num_tokens_per_rank=16, ep_world_size=2)
        self.weights = SimpleNamespace(shared_w1=None)
        self.inp = SimpleNamespace(
            layer=self.layer,
            dynamic_eplb=False,
            activation="silu",
            routing=SimpleNamespace(apply_router_weight_on_input=False),
            hidden_states=torch.zeros((2, 256), dtype=torch.bfloat16),
            topk_ids=torch.tensor([[0, 1], [2, 3]]),
            topk_weights=torch.tensor([[0.25, 0.75], [0.5, 0.5]]),
        )

    @staticmethod
    def transform(*pairs):
        # Model layout dimensions without claiming to validate device numerics.
        return tuple((w.reshape(*w.shape[:-2], w.shape[-2] // 128, 128, w.shape[-1]), s) for w, s in pairs)

    @staticmethod
    def buffer(group, experts, capacity, topk, hidden, intermediate, **kw):
        return SimpleNamespace(
            x=torch.empty((capacity, hidden), dtype=torch.float8_e4m3fn),
            x_sf=torch.empty((capacity, hidden // 64), dtype=torch.int16),
            topk_idx=torch.empty((capacity, topk), dtype=torch.int64),
            topk_weights=torch.empty((capacity, topk), dtype=torch.float32),
            expert_recv_count=torch.tensor([[3, 1], [2, 0]], dtype=torch.int32),
        )

    def add_shared(self):
        self.weights = SimpleNamespace(
            shared_w1=[torch.zeros((512, 256), dtype=torch.float8_e4m3fn)],
            shared_w2=[torch.zeros((256, 256), dtype=torch.float8_e4m3fn)],
            shared_w1_scale=[torch.zeros((512, 8), dtype=torch.uint8)],
            shared_w2_scale=[torch.zeros((256, 8), dtype=torch.uint8)],
        )

    def run_rejected(self, exception, message):
        with self.assertRaisesRegex(exception, message):
            self.adapter.run_megamoe(self.dispatcher, self.inp, self.weights)
        self.native.fp8_fp4_mega_moe.assert_not_called()

    def test_shared_and_routed_weights_enter_one_kernel(self):
        self.add_shared()
        output, counts = self.adapter.run_megamoe(self.dispatcher, self.inp, self.weights)
        call = self.native.fp8_fp4_mega_moe.call_args
        self.native.fp8_fp4_mega_moe.assert_called_once()
        self.assertIs(call.args[0], output)
        self.assertIs(call.args[1][0], self.layer.deepinfer_w13_weight)
        self.assertIs(call.args[2][0], self.layer.deepinfer_w2_weight)
        self.assertIs(call.kwargs["shared_l1_weights"], self.layer.deepinfer_shared_weights[0])
        self.assertIs(call.kwargs["shared_l2_weights"], self.layer.deepinfer_shared_weights[1])
        self.assertTrue(call.kwargs["cann_compatible"])
        self.assertEqual(self.native.SymmBuffer.call_args.kwargs["num_shared_experts"], 1)
        self.assertEqual(self.native.SymmBuffer.call_args.kwargs["mma_type"], "fp8xfp8")
        torch.testing.assert_close(call.args[3].topk_weights[:2], self.inp.topk_weights * 2.5)
        torch.testing.assert_close(counts, torch.tensor([5, 1]))
        self.assertEqual(self.npu.npu_dynamic_mx_quant.call_args.kwargs["scale_alg"], 0)

    def test_loop_pass_reuses_shared_weights_and_registered_buffer(self):
        self.add_shared()
        self.adapter.run_megamoe(self.dispatcher, self.inp, self.weights)
        self.adapter.run_megamoe(self.dispatcher, self.inp, self.weights)
        self.native.transform_weights_for_mega_moe.assert_called_once()
        self.native.SymmBuffer.assert_called_once()
        self.assertEqual(self.native.fp8_fp4_mega_moe.call_count, 2)

    def test_without_shared_does_not_fold_runner_scaling_twice(self):
        self.adapter.run_megamoe(self.dispatcher, self.inp, self.weights)
        call = self.native.fp8_fp4_mega_moe.call_args
        self.assertIsNone(call.kwargs["shared_l1_weights"])
        torch.testing.assert_close(call.args[3].topk_weights[:2], self.inp.topk_weights)

    def test_empty_rank_still_processes_peer_tokens_in_collective(self):
        self.inp.hidden_states = self.inp.hidden_states[:0]
        self.inp.topk_ids = self.inp.topk_ids[:0]
        self.inp.topk_weights = self.inp.topk_weights[:0]
        output, counts = self.adapter.run_megamoe(self.dispatcher, self.inp, self.weights)
        self.assertEqual(output.shape, (0, 256))
        self.native.fp8_fp4_mega_moe.assert_called_once()
        self.npu.npu_dynamic_mx_quant.assert_not_called()
        torch.testing.assert_close(counts, torch.tensor([5, 1]))

    def test_dynamic_eplb_cannot_use_contiguous_expert_layout(self):
        self.inp.dynamic_eplb = True
        self.run_rejected(ValueError, "dynamic EPLB")

    def test_input_router_weighting_is_not_reinterpreted(self):
        self.inp.routing.apply_router_weight_on_input = True
        self.run_rejected(ValueError, "output router weighting")

    def test_untransformed_weights_never_reach_kernel(self):
        del self.layer.deepinfer_moe_shape
        self.run_rejected(RuntimeError, "transformed before inference")

    def test_capacity_checked_before_collective_allocation(self):
        self.inp.hidden_states = torch.empty((17, 256), dtype=torch.bfloat16)
        self.run_rejected(ValueError, "17 tokens; registered capacity is 16")
        self.native.SymmBuffer.assert_not_called()

    def test_cross_layer_configuration_change_is_rejected(self):
        self.dispatcher.deepinfer_symm_buffer = object()
        self.dispatcher.deepinfer_buffer_shape = (4, 16, 2, 256, 512, 0)
        self.run_rejected(ValueError, "same registered buffer configuration")

    def test_topk_must_fit_combine_valid_mask(self):
        self.inp.topk_ids = torch.zeros((2, 32), dtype=torch.int64)
        self.run_rejected(ValueError, "top-k below 32")

    def test_weight_transform_preserves_parameters_and_is_idempotent(self):
        layer = SimpleNamespace()
        for name, shape in (("w13", (2, 512, 256)), ("w2", (2, 256, 256))):
            setattr(layer, name + "_weight", torch.nn.Parameter(torch.zeros(shape, dtype=torch.float8_e4m3fn), False))
            setattr(
                layer,
                name + "_weight_scale",
                torch.nn.Parameter(torch.zeros((*shape[:2], 8), dtype=torch.uint8), False),
            )
        before = layer.w13_weight
        self.adapter.prepare_weights(layer)
        self.adapter.prepare_weights(layer)
        self.assertIs(layer.w13_weight, before)
        self.assertEqual(layer.deepinfer_moe_shape, (2, 256, 256))
        self.assertEqual(layer.deepinfer_w13_weight.data_ptr(), layer.w13_weight.data_ptr())
        self.native.transform_weights_for_mega_moe.assert_called_once()

    def test_fp4_weights_rejected_before_native_load(self):
        layer = SimpleNamespace(
            w13_weight=torch.zeros((2, 512, 256), dtype=torch.int8), w13_weight_scale=torch.zeros(1)
        )
        with self.assertRaisesRegex(ValueError, "MXFP8 routed weights"):
            self.adapter.prepare_weights(layer)
        self.loader.assert_not_called()


class TestDeepInferWeightLifecycle(unittest.TestCase):
    def setUp(self):
        path = ROOT / "vllm_ascend/quantization/methods/w8a8/w8a8_mxfp8.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        cls = next(
            n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "AscendW8A8MXFP8DynamicFusedMoEMethod"
        )
        methods = [
            n
            for n in cls.body
            if isinstance(n, ast.FunctionDef)
            and n.name in ("process_weights_after_loading", "restore_weights_for_rl_loading")
        ]
        self.enabled = True
        scope = {
            "get_ascend_config": lambda: SimpleNamespace(megamoe_backend="deepinfer"),
            "get_current_vllm_config": lambda: None,
            "use_cann_megamoe": lambda _: self.enabled,
            "DynamicMXQuantScaleAlg": SimpleNamespace(MAX_EXPONENT=0),
        }
        exec(compile(ast.Module(body=methods, type_ignores=[]), str(path), "exec"), scope)
        self.process = scope["process_weights_after_loading"]
        self.restore = scope["restore_weights_for_rl_loading"]
        self.scheme = SimpleNamespace(_dynamic_mx_quant_scale_alg=0, group_size=32)
        self.layer = SimpleNamespace(
            w13_weight=torch.empty((2, 512, 256)),
            w2_weight=torch.empty((2, 256, 256)),
            w13_weight_scale=torch.empty((2, 512, 8)),
            w2_weight_scale=torch.empty((2, 256, 8)),
        )
        self.prepare = MagicMock()

    def execute(self):
        with patch.dict(
            "sys.modules",
            {
                "vllm_ascend.ops.fused_moe.deepinfer_megamoe": SimpleNamespace(prepare_weights=self.prepare),
            },
        ):
            self.process(self.scheme, self.layer)

    def test_selected_backend_converts_once_for_reused_glm_layer(self):
        self.execute()
        self.execute()
        self.prepare.assert_called_once_with(self.layer)
        self.assertTrue(self.layer._already_called_process_weights_after_loading)

    def test_transformed_deepinfer_weights_reject_rl_reload(self):
        self.execute()
        self.layer.deepinfer_moe_shape = (2, 256, 256)
        with self.assertRaisesRegex(RuntimeError, "Reloading transformed DeepInfer"):
            self.restore(self.scheme, self.layer)

    def test_ceil_does_not_silently_change_quantization(self):
        self.scheme._dynamic_mx_quant_scale_alg = 1
        with self.assertRaisesRegex(ValueError, "CEIL"):
            self.execute()
        self.prepare.assert_not_called()

    def test_selected_backend_cannot_fall_back_with_transformed_weights(self):
        self.enabled = False
        with self.assertRaisesRegex(ValueError, "communication path"):
            self.execute()
        self.prepare.assert_not_called()


class TestDeepInferConfig(unittest.TestCase):
    def setUp(self):
        # Execute the real validation method without importing the NPU platform.
        tree = ast.parse((ROOT / "vllm_ascend/ascend_config.py").read_text(encoding="utf-8"))
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "AscendConfig")
        backend_field = next(n for n in cls.body if isinstance(n, ast.AnnAssign) and n.target.id == "megamoe_backend")
        self.default_backend = ast.literal_eval(backend_field.value)
        method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "_validate_deepinfer_megamoe")
        self.hardware = SimpleNamespace(supports=lambda cap: True)
        scope = {
            "VllmConfig": object,
            "HardwareCapability": SimpleNamespace(CANN_MEGAMOE_MXFP=1),
            "get_current_hardware_profile": lambda: self.hardware,
        }
        exec(compile(ast.Module(body=[method], type_ignores=[]), "ascend_config.py", "exec"), scope)
        self.validate = scope["_validate_deepinfer_megamoe"]
        self.config = SimpleNamespace(
            megamoe_backend="deepinfer",
            _megamoe_supported=True,
            megamoe_shared_expert_fusion=True,
            enable_shared_expert_dp=True,
            multistream_overlap_shared_expert=False,
        )
        self.vllm = SimpleNamespace(
            additional_config={"megamoe_backend": "deepinfer"},
            parallel_config=SimpleNamespace(enable_expert_parallel=True, tensor_parallel_size=1, enable_eplb=False),
            lora_config=None,
            model_config=SimpleNamespace(enforce_eager=True),
            kv_transfer_config=None,
        )

    def test_supported_config_and_explicit_cann_backend(self):
        self.validate(self.config, self.vllm)
        self.config.megamoe_backend = "cann"
        self.validate(self.config, None)

    def use_default_backend(self):
        self.config.megamoe_backend = self.default_backend
        self.vllm.additional_config = {}

    def test_omitted_backend_selects_deepinfer_for_shared_expert_prefill(self):
        self.use_default_backend()
        self.vllm.kv_transfer_config = SimpleNamespace(is_kv_consumer=False, is_kv_producer=True)
        self.validate(self.config, self.vllm)
        self.assertEqual(self.config.megamoe_backend, "deepinfer")

    def test_default_does_not_enable_megamoe_or_unfused_shared_experts(self):
        for supported in (False, True):
            with self.subTest(megamoe_supported=supported):
                self.use_default_backend()
                self.config._megamoe_supported = supported
                self.config.megamoe_shared_expert_fusion = False
                self.validate(self.config, self.vllm)
                self.assertEqual(self.config.megamoe_backend, "cann")

    def test_default_keeps_decode_only_on_cann(self):
        self.use_default_backend()
        self.vllm.kv_transfer_config = SimpleNamespace(is_kv_consumer=True, is_kv_producer=False)
        self.validate(self.config, self.vllm)
        self.assertEqual(self.config.megamoe_backend, "cann")

    def test_default_keeps_non_mxfp_hardware_on_cann(self):
        self.use_default_backend()
        self.hardware.supports = lambda cap: False
        self.validate(self.config, self.vllm)
        self.assertEqual(self.config.megamoe_backend, "cann")

    def test_default_still_rejects_missing_dependency_and_graph_mode(self):
        for obj, attr, value, error in (
            (self.config, "_megamoe_supported", False, "cann_ops_transformer"),
            (self.vllm.model_config, "enforce_eager", False, "enforce-eager"),
        ):
            with self.subTest(attr=attr), patch.object(obj, attr, value):
                self.use_default_backend()
                with self.assertRaisesRegex(ValueError, error):
                    self.validate(self.config, self.vllm)

    def test_explicit_deepinfer_still_rejects_non_mxfp_hardware(self):
        self.hardware.supports = lambda cap: False
        with self.assertRaisesRegex(ValueError, "Ascend 950"):
            self.validate(self.config, self.vllm)

    def test_tp1_accepts_normalized_shared_expert_dp_flag(self):
        # AscendConfig normalizes SEDP to false for TP=1, whose shared
        # expert weights are inherently complete on every rank.
        self.config.enable_shared_expert_dp = False
        self.validate(self.config, self.vllm)

    def test_unsupported_config_fails_before_weight_conversion(self):
        cases = [
            (self.config, "megamoe_shared_expert_fusion", False, "enable_fused_mc2=3"),
            (self.config, "multistream_overlap_shared_expert", True, "overlap"),
            (self.vllm.parallel_config, "enable_eplb", True, "EPLB"),
            (self.vllm.parallel_config, "tensor_parallel_size", 2, "TP=1"),
            (self.vllm.model_config, "enforce_eager", False, "enforce-eager"),
            (self.vllm, "kv_transfer_config", SimpleNamespace(is_kv_consumer=True, is_kv_producer=False), "prefill"),
        ]
        for obj, attr, value, error in cases:
            with self.subTest(attr=attr), patch.object(obj, attr, value), self.assertRaisesRegex(ValueError, error):
                self.validate(self.config, self.vllm)


if __name__ == "__main__":
    unittest.main()
