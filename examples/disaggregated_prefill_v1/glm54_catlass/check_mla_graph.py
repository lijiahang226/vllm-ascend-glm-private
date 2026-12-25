# SPDX-License-Identifier: Apache-2.0
"""Run with the pinned FlashInfer package, TASK_QUEUE_ENABLE=1 and a free Ascend 950."""

import os
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch
import torch_npu
from flashinfer.operators.attention.mla_prolog_opt import cases
from vllm.config.compilation import CUDAGraphMode as Mode

from vllm_ascend.attention import glm54_mla_graph as graph
from vllm_ascend.attention import glm54_sparse_decode as sparse
from vllm_ascend.attention.sfa_v1 import AscendSFAImpl, AscendW8A8MXFP8DynamicLinearMethod, PreprocessType
from vllm_ascend.model_executor.warmup.mla_graph import warmup_mla_graph


def worker_for(args, prefill, layout):
    config = NS(
        model_config=NS(hf_text_config=NS(model_type="glm_loop_text"), enforce_eager=prefill),
        parallel_config=NS(
            tensor_parallel_size=1, decode_context_parallel_size=1, prefill_context_parallel_size=8 if prefill else 1
        ),
        kv_transfer_config=NS(kv_role="kv_producer" if prefill else "kv_consumer"),
        compilation_config=NS(
            static_forward_context={}, cudagraph_mode=Mode.FULL_DECODE_ONLY, cudagraph_capture_sizes=[1, 4, 6, 8, 16]
        ),
    )
    fusion = NS(fusion_ops_catlass_mla_graph=True)
    runner = NS(ascend_config=NS(ascend_fusion_config=fusion), max_num_tokens=16384)
    worker = NS(vllm_config=config, model_runner=runner, rank=0)
    for i in range(2):
        impl = AscendSFAImpl.__new__(AscendSFAImpl)
        cache = torch.full_like(args[9].view(torch.uint8), 0x35).view(args[9].dtype)
        impl.vllm_config = config
        impl.weight_dq, impl.weight_uq_qr, impl.W_UK_T, impl.weight_dkv_kr = args[1:5]
        impl.q_a_layernorm = NS(weight=args[5], variance_epsilon=1e-5)
        impl.kv_a_layernorm = NS(weight=args[6], variance_epsilon=1e-5)
        impl.weight_dq_scale, impl.weight_uq_qr_scale, impl.weight_dkv_kr_scale = args[13:16]
        impl.use_rope = impl.enable_sparse_sfa_c8 = impl.has_indexer = True
        impl.layerwise_kv_cache_hook = impl.sfa_qsfa_k_nope_clip_alpha = None
        impl.sfa_qsfa_tile_size = 128
        impl.sfa_qsfa_kr_cache_dummy = args[10]
        impl.local_num_heads, impl.qk_rope_head_dim = 64, 64
        impl.kv_lora_rank, impl.q_lora_rank = 512, 2048
        impl.preprocess_type = PreprocessType.PROLOG_V3
        impl._quant_type = AscendW8A8MXFP8DynamicLinearMethod
        impl.pcp_enabled = prefill
        impl.rl_weight_update_enabled = False
        impl._prolog_v3_op = lambda **kw: (_ for _ in ()).throw(AssertionError("unexpected native route"))
        if not layout:
            impl.hisparse_cache = NS(
                view=NS(cache=cache.squeeze(2), attention_cache=cache.squeeze(2)), prolog_slots=args[11]
            )
        config.compilation_config.static_forward_context[str(i)] = NS(impl=impl, kv_cache=(cache,))
    return worker


def forward(layer, hidden, sin, cos, slots, cache):
    meta = NS(
        num_prefills=1,
        num_decode_tokens=0,
        num_input_tokens=len(hidden),
        num_actual_tokens=len(hidden),
        pcp_prolog_local_slots=slots,
    )
    target = (cache, slots) if hasattr(layer.impl, "hisparse_cache") else None
    _, q, r, (norm, scale) = layer.impl._sfa_preprocess_prolog_v3(
        hidden, (cache,), cos, sin, slots, attn_metadata=meta, catlass_target=target
    )
    return q, r, norm, scale, cache


def snapshot(values):
    return [v.contiguous().view(torch.uint8).cpu() for v in values]


def check(worker, ctx, args, layout, prefill):
    session = warmup_mla_graph(worker)
    assert len(worker._flashinfer_mla_session.layers) == 2
    layers = worker.vllm_config.compilation_config.static_forward_context.values()
    for rows in [2048] if prefill else [1, 4, 6, 8, 16]:
        for dtype in (torch.int32, torch.int64):
            hidden = torch.randn(rows, 6144, dtype=torch.bfloat16).npu()
            sin, cos = [t[:rows].clone() for t in args[7:9]]
            slots = torch.arange(rows, dtype=dtype).npu()
            captures = []
            for layer in layers:
                cache = layer.kv_cache[0]
                if prefill:
                    captures.append((layer, None, None))
                else:
                    # V2 presents NONE even while recording. V1 uses FULL.
                    ctx.cudagraph_runtime_mode = Mode.NONE if dtype == torch.int32 else Mode.FULL
                    g = torch.npu.NPUGraph()
                    with graph.mla_capture(session):
                        forward(layer, hidden, sin, cos, slots, cache)
                        with torch.npu.graph(g):
                            outputs = forward(layer, hidden, sin, cos, slots, cache)
                    ctx.cudagraph_runtime_mode = Mode.NONE
                    captures.append((layer, g, outputs))
            for step in range(3):
                hidden.copy_(torch.randn(rows, 6144, dtype=torch.bfloat16))
                angles = torch.randn(rows, 64)
                sin.copy_(angles.sin().bfloat16())
                cos.copy_(angles.cos().bfloat16())
                indices = torch.roll(torch.arange(rows, dtype=dtype), step)
                if step:
                    indices[-step:] = -1
                slots.copy_(indices)
                for layer, g, outputs in captures:
                    cache = layer.kv_cache[0]
                    cache.view(torch.uint8).fill_(0x35)
                    if prefill:
                        outputs = forward(layer, hidden, sin, cos, slots, cache)
                        assert outputs[0].data_ptr() == layer.impl._flashinfer_mla_graph.segment.outputs[0].data_ptr()
                    else:
                        g.replay()
                    torch.npu.synchronize()
                    actual = snapshot(outputs)
                    baseline = torch.full_like(cache.view(torch.uint8), 0x35).view(cache.dtype)
                    expected = snapshot(forward(layer, hidden, sin, cos, slots, baseline))
                    for i, (a, b) in enumerate(zip(actual, expected, strict=True)):
                        assert torch.equal(a, b), (layout, rows, dtype, step, i, (a != b).sum())
                    live = torch.zeros(cache.numel() // 656, dtype=torch.bool)
                    live[indices[indices >= 0].long()] = True
                    assert (actual[-1].view(-1, 656)[~live] == 0x35).all()
                    assert (actual[-1].view(-1, 656)[live] != 0x35).any(dim=1).all()
            print("PASS", "P" if prefill else "D", layout, rows, dtype, "2 layers x 3 replays", flush=True)
    if prefill:
        assert all(layer.impl._flashinfer_mla_graph.segment.replays == 6 for layer in layers)
    else:
        assert (
            sum(
                count
                for (rows, recording, _, backend), count in session.routes.items()
                if recording and backend == "flashinfer"
            )
            == 20
        )
    graph.retire_mla_session(worker)


@torch.inference_mode()
def main():
    torch.npu.set_device(int(os.environ.get("FLASHINFER_TEST_NPU_DEVICE", 0)))
    torch.manual_seed(20261225)
    args = [a.npu() for a in cases._inputs(torch, "h6144", 2048)]
    for i in (1, 2, 4):
        args[i] = torch_npu.npu_format_cast(args[i], 29)
    ctx = NS(cudagraph_runtime_mode=Mode.NONE)
    with (
        patch.object(graph, "get_forward_context", return_value=ctx),
        patch.object(sparse, "get_forward_context", return_value=ctx),
    ):
        for prefill, layout in ((True, 1), (False, 1), (False, 0)):
            check(worker_for(args, prefill, layout), ctx, args, layout, prefill)


if __name__ == "__main__":
    main()
