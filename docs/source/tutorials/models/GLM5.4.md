# GLM-5.4

GLM-5.4 checkpoints with the `GlmLoopForConditionalGeneration` architecture use 78 physical decoder layers. The 28-layer recurrent region executes twice, so the runtime schedules 106 decoder layers. Each iteration shares trained projections and owns a separate KV cache.

## Colocated prefill and decode

The target configuration uses eight Ascend 950DT devices on each of two nodes. Tensor parallelism runs within a node and pipeline parallelism connects the nodes. The first stage executes the 26 prelude layers. The second stage executes the two recurrent passes and the coda. Set the existing `VLLM_PP_LAYER_PARTITION` to `26,80` on **both nodes**.

CPU tests cover gate arithmetic, recurrence, weight mapping and partitioned execution. Device validation of the 950DT deployment, TPOT and the full GPQA Diamond score is pending.

Install the same vLLM and vLLM Ascend build on both nodes. Mount the complete native block-FP8 checkpoint at the same local path on both. Keep the activation and KV cache dtype at BF16. Start the following command on each node using its rank and the same rendezvous address and port. Rank 0 serves the API.

```bash
model_dir=/path/to/GLM-5-1119-Provider
master_addr=NODE0_ADDRESS
node_rank=0   # Set to 1 on the second node.
api_args=(--host 127.0.0.1 --port 18454)
if [[ "$node_rank" == 1 ]]; then
    api_args=(--headless)
fi

VLLM_PP_LAYER_PARTITION=26,80 vllm serve "$model_dir" \
    --served-model-name glm5.4 \
    --tensor-parallel-size 8 --pipeline-parallel-size 2 \
    --distributed-executor-backend mp --nnodes 2 --node-rank "$node_rank" \
    --master-addr "$master_addr" --master-port 29654 \
    --dtype bfloat16 --kv-cache-dtype auto --block-size 128 \
    --max-model-len 2048 --enforce-eager --no-enable-prefix-caching \
    --tokenizer-mode hf --reasoning-parser glm47 \
    --tool-call-parser glm47 --enable-auto-tool-choice "${api_args[@]}"
```

The short 2,048-token context is intended for the initial eager check. Longer context and concurrency require a capacity check for each pipeline stage. The checkpoint advertises a larger maximum context.

## Test the service

Run the service regression from node 0 with the server running.

```bash
python -m pytest tests/e2e/models/test_glm_loop_generation.py \
    --config tests/e2e/models/configs/GLM-5.4.yaml
```

The test verifies the served model ID, requests multiple output tokens and compares streaming with non-streaming greedy decoding. Use the AISBench GPQA Diamond evaluation with all 198 questions for the dataset score. Measure TPOT on the same deployed configuration and record the request lengths, concurrency, sample count and aggregation alongside the result. The requested threshold is strictly below 20 ms.
