# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import pytest
import torch
import torch_npu

from vllm_ascend.attention.glm54_sparse_decode import try_catlass_qli
from vllm_ascend.attention.indexer import QLIMetadataBuffers, QLIMetadataConfig
from vllm_ascend.device.device_op import A5DeviceAdaptor, DeviceOperator


def _mx_quant(shape):
    tensor = torch.randn(shape, dtype=torch.bfloat16, device="npu")
    data, scales = torch_npu.npu_dynamic_mx_quant(tensor.view(-1, 128), dst_type=torch.float8_e4m3fn)
    return data.view(shape), scales.view(torch.float8_e8m0fnu).view(*shape[:-1], 2, 2)


@pytest.mark.parametrize("query_len", [1, 8])
@pytest.mark.parametrize("quant_mode", [1, 5])
@pytest.mark.parametrize("full_graph", [False, True])
@torch.inference_mode()
def test_qli_metadata_rebuild_matches_inline_selection(quant_mode, full_graph, query_len):
    if DeviceOperator is not A5DeviceAdaptor:
        pytest.skip("requires A5 CANN V2 indexer")
    pytest.importorskip("cann_ops_transformer.ops")
    torch.npu.set_device(0)
    metadata_op, select_op = A5DeviceAdaptor._load_cann_quant_lightning_indexer_ops()
    config = QLIMetadataConfig(32, 128, quant_mode)
    buffers = QLIMetadataBuffers(config, 2)
    torch.manual_seed(7)
    num_layers = 4
    num_tokens = 2 * query_len
    if quant_mode == 5:
        query, query_scale = [], []
        for _ in range(num_layers):
            packed, scale = torch_npu.npu_dynamic_mx_quant(
                torch.randn(num_tokens * 32, 128, dtype=torch.bfloat16, device="npu"),
                dst_type=torch_npu.float4_e2m1fn_x2,
            )
            query.append(packed.view(num_tokens, 32, 64))
            query_scale.append(scale.view(torch.float8_e8m0fnu).view(num_tokens, 32, 2, 2))
        key, key_scale = torch_npu.npu_dynamic_mx_quant(
            torch.randn(64 * 128, 128, dtype=torch.bfloat16, device="npu"),
            dst_type=torch_npu.float4_e2m1fn_x2,
        )
        key = key.view(64, 128, 1, 64)
        key_scale = key_scale.view(torch.float8_e8m0fnu).view(64, 128, 1, 2, 2)
    else:
        query = [
            torch.randn(num_tokens, 32, 128, device="npu").mul_(4).to(torch.float8_e4m3fn) for _ in range(num_layers)
        ]
        key = torch.randn(64, 128, 1, 128, device="npu").mul_(4).to(torch.float8_e4m3fn)
        query_scale = [torch.ones(num_tokens, 32, dtype=torch.float32, device="npu") for _ in range(num_layers)]
        key_scale = torch.ones(64, 128, 1, dtype=torch.float32, device="npu")
    # Both FP8 C8 and MXFP4 C4 require FP32 weights, independent of scale dtype.
    weights = [torch.rand(num_tokens, 32, dtype=torch.float32, device="npu") for _ in range(num_layers)]
    block_table = torch.arange(64, dtype=torch.int32, device="npu").view(2, 32)
    queries = torch.tensor([0, query_len, 2 * query_len], dtype=torch.int32, device="npu")
    lengths = torch.tensor([128, 256], dtype=torch.int32, device="npu")
    stream = torch.npu.Stream()
    graph = torch.npu.NPUGraph() if full_graph else None

    def select(inputs, layer):
        return select_op(
            query=query[layer],
            key=key,
            weights=weights[layer],
            query_dequant_scale=query_scale[layer],
            key_dequant_scale=key_scale,
            topk=config.topk,
            quant_mode=quant_mode,
            cu_seqlens_q=inputs.query_start_loc,
            seqused_k=inputs.seq_lens,
            block_table=block_table,
            metadata=inputs.metadata,
            max_seqlen_q=-1,
            layout_q="TND",
            layout_k="PA_BBND",
            mask_mode=3,
            cmp_ratio=1,
            return_value=0,
        )[0]

    with torch.npu.stream(stream):
        stream.wait_stream(torch.npu.default_stream())
        captured = buffers.build("target", queries, lengths, metadata_op)
        for _ in range(2):
            for layer in range(num_layers):
                select(captured, layer)
    stream.synchronize()
    with torch.npu.stream(stream):
        if graph is not None:
            with torch.npu.graph(graph, stream=stream):
                graph_outputs = [select(captured, layer) for layer in range(num_layers)]
        for first, second in [(129, 257), (2049, 3073), (4096, 4096), (64, 96)]:
            lengths.copy_(torch.tensor([first, second], dtype=torch.int32))
            prepared = buffers.build("target", queries, lengths, metadata_op)
            assert prepared.metadata.data_ptr() == captured.metadata.data_ptr()
            if graph is not None:
                graph.replay()
                actual = [output.clone() for output in graph_outputs]
            else:
                actual = [select(prepared, layer) for layer in range(num_layers)]
            # The kernel updates execution state within metadata. Compare the
            # selections after several consumers, rather than mutable scratch
            # bytes, against a fresh producer for every reference layer.
            expected = []
            for layer in range(num_layers):
                fresh = QLIMetadataBuffers(config, 2).build("reference", queries, lengths, metadata_op)
                expected.append(select(fresh, layer))
            stream.synchronize()
            for result, reference in zip(actual, expected):
                torch.testing.assert_close(result.cpu(), reference.cpu(), rtol=0, atol=0)


@pytest.mark.parametrize("initial_length", [8192, 131072])
@torch.inference_mode()
def test_catlass_qli_graph_replays_with_fresh_lengths_and_pages(initial_length):
    if DeviceOperator is not A5DeviceAdaptor:
        pytest.skip("requires Ascend 950")
    pytest.importorskip("catlass.tla")
    torch.npu.set_device(0)
    torch.manual_seed(17)
    rows, topk = 6, 2048
    pages = initial_length // 128 + 1

    query, query_scale = _mx_quant((rows, 32, 128))
    key, key_scale = _mx_quant((pages, 128, 1, 128))
    weights = torch.rand(rows, 32, dtype=torch.float32, device="npu")
    table = torch.arange(pages, dtype=torch.int32, device="npu").view(1, -1)
    offsets = torch.tensor([0, rows], dtype=torch.int32, device="npu")
    lengths = torch.tensor([initial_length], dtype=torch.int32, device="npu")
    stream = torch.npu.Stream()
    graph = torch.npu.NPUGraph()

    def select():
        result = try_catlass_qli(query, query_scale, weights, key, key_scale, table, offsets, lengths, topk)
        assert result is not None
        return result

    with torch.npu.stream(stream):
        stream.wait_stream(torch.npu.default_stream())
        select()
    stream.synchronize()
    with torch.npu.stream(stream):
        with torch.npu.graph(graph, stream=stream):
            captured = select()
        for length in (initial_length, 253, initial_length + 12):
            lengths.fill_(length)
            table.copy_(table.flip(1))
            graph.replay()
            expected = select()
            stream.synchronize()
            actual = captured.cpu()
            torch.testing.assert_close(actual, expected.cpu(), rtol=0, atol=0)
            if length < topk:
                for row in range(rows):
                    selected = actual[row, 0]
                    visible = length - rows + 1 + row
                    assert (selected < 0).sum().item() == topk - visible
                    torch.testing.assert_close(
                        selected[selected >= 0].sort().values, torch.arange(visible, dtype=torch.int32)
                    )


@pytest.mark.parametrize("query_len,batches", [(3, (1, 2)), (4, (1, 2)), (4, (11, 12)), (6, (1, 2)), (6, (11, 12))])
@torch.inference_mode()
def test_catlass_pa128_replays_across_batch_sizes(query_len, batches):
    if DeviceOperator is not A5DeviceAdaptor:
        pytest.skip("requires Ascend 950")
    pytest.importorskip("catlass.tla")
    torch.npu.set_device(0)
    torch.manual_seed(17)
    pages, topk = 32, 2048
    rows = query_len * max(batches)
    query, query_scale = _mx_quant((rows, 32, 128))
    key, key_scale = _mx_quant((pages, 128, 1, 128))
    weights = torch.rand(rows, 32, dtype=torch.float32, device="npu")
    table = torch.arange(pages, dtype=torch.int32, device="npu").repeat(max(batches), 1)
    lengths = torch.full((max(batches),), 3968, dtype=torch.int32, device="npu")
    stream = torch.npu.Stream()
    graphs = {batch: torch.npu.NPUGraph() for batch in batches}
    outputs = {}

    def select(batch):
        count = query_len * batch
        result = try_catlass_qli(
            query[:count],
            query_scale[:count],
            weights[:count],
            key,
            key_scale,
            table[:batch],
            None,
            lengths[:batch],
            topk,
            pa128_graph_decode=True,
            allow_device_lengths=False,
        )
        assert result is not None
        return result

    with torch.npu.stream(stream):
        stream.wait_stream(torch.npu.default_stream())
        for batch in batches:
            select(batch)
    stream.synchronize()
    with torch.npu.stream(stream):
        for batch in batches:
            with torch.npu.graph(graphs[batch], stream=stream):
                outputs[batch] = select(batch)
        for length in (3968, query_len, 253, 4096):
            live_lengths = (length + torch.arange(max(batches), dtype=torch.int32)).clamp_max(pages * 128)
            lengths.copy_(live_lengths)
            table.copy_(table.flip(1))
            for batch in reversed(batches):
                graphs[batch].replay()
                actual = outputs[batch].cpu()
                assert actual.shape == (query_len * batch, 1, topk)
                torch.testing.assert_close(actual, select(batch).cpu(), rtol=0, atol=0)
                if length < topk:
                    visible = (live_lengths[:batch, None] - query_len + 1 + torch.arange(query_len)).view(-1, 1, 1)
                    assert torch.equal((actual >= 0).sum(-1, keepdim=True), visible)
