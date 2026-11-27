# GLM-5.4（Ascend，dummy 验证版）

## Introduction

本适配基于提供的 `vllm-glm-5.4-1124.patch`，实现独立的 `glm_loop` 模型目录，复用 `glm5next` 的视觉塔和原生处理器，以及 DeepSeek 的 MLA/MoE 基础组件。不要把原 NVIDIA 补丁整包叠加到本次验证使用的 vLLM 上。

物理层数为 `P + L + C`，实际执行槽位为 `P + K×L + C`。默认结构 `P=26, L=28, K=2, C=24`，即 78 物理层、106 执行槽位。循环层共享投影、MoE 和归一化权重，各执行槽位独立保存 KV。后续轮次使用第一轮的 Top-K KV 与本轮 128-token 因果窗口，以 softmax 统计量合并成一次注意力归一化；两份缓存中的重复位置保留各自贡献。

循环边界使用参数无关 RMSNorm 计算阻尼门，并实现物理层权重、coda 层及门参数的显式映射。注意力和索引器均采用 GLM 的交错 MRoPE；视觉塔不截断 SwiGLU，原 `glm5next` 默认行为保持不变。

## Supported Features

以下结论仅针对 2026-11-27 的 Ascend 950DT、BF16 缩小宽度 dummy 模型。

| 功能 | 结果 |
| --- | --- |
| 文本 prefill/decode、分块 prefill | 通过短输入和 2200/2300-token 输入生成测试 |
| TP2 + EP | 通过实际请求 |
| ACLGraph | PIECEWISE/FULL 捕获及实际回放通过 |
| 图片聊天 | 通过 112×112 PNG 请求；生成 8 token |
| 16 路并发 | 16 条 256～271-token 请求全部 HTTP 200 |
| 128K 上下文 | 单条 131000-token 输入 + 8-token 输出通过 |
| 78 物理层 / 106 槽位 | 缩小宽度配置通过 TP2/EP、ACLGraph 及长短输入生成 |
| MTP、FlashComm1/SP | 尚未实现，实际启动尝试触发明确错误 |
| PP、PCP/DCP、DBO、EPLB、KV transfer | 配置显式拒绝 |
| 真实权重、量化、视频、其他硬件 | 未验证 |

16 路并发与 128K 输入分别验证，并非 16 条 128K 输入同时运行。完整参数规模的容量、精度和吞吐不能由这些结果推断。

## Environment Preparation

已使用用户提供的容器 `vllm_a5_1126_30055003`，无需新建容器或升级 Transformers。

| 项目 | 验证环境 |
| --- | --- |
| NPU | Ascend 950DT，8 卡；服务主要使用其中 2 卡 |
| vLLM | 0.34.0，`62d4bc3c7e33b1b6c906e233e6af2d3506c482ca` |
| vllm-ascend 运行基线 | `07fb73958c3f85e246bc825292adf6363b2f5360` |
| 本地交付基线 | `9915d8acf49d7e9ca995391203f7a8b4c456269d` |
| Python / Transformers | 3.12.13 / 5.19.0 |
| 运行源码 | `/vllm-workspace/vllm`、`/vllm-workspace/vllm-ascend` |

用户允许 dummy 权重。本次 tokenizer 和 processor 取自已有 GLM-5.3-Flash 目录；dummy 配置与测试脚本保存在 `/workspace/codex-glm54-1127/`。真实 GLM-5.4 应使用自己的配置、tokenizer 和 processor。默认配置对应的大模型 BF16 参数显存约为 TB 量级，不能用缩小宽度的测试代替完整模型部署验证。

## Deployment

在容器中启动已验证的图文 dummy 配置：

```bash
cd /workspace
export ASCEND_RT_VISIBLE_DEVICES=0,1
export HCCL_OP_EXPANSION_MODE=AIV
/workspace/codex-glm54-1127/.venv/bin/python -m vllm.entrypoints.cli.main serve \
  /workspace/codex-glm54-1127/models/glm-loop-vision \
  --served-model-name glm-loop-dummy --host 127.0.0.1 --port 8000 \
  --load-format dummy --dtype bfloat16 \
  --tensor-parallel-size 2 --enable-expert-parallel \
  --max-model-len 131072 --max-num-seqs 16 \
  --max-num-batched-tokens 256 --gpu-memory-utilization 0.25 \
  --no-enable-prefix-caching --limit-mm-per-prompt '{"image":1,"video":0}' \
  --compilation-config '{"cudagraph_capture_sizes":[1,2,4,8,16]}'
```

该版本会提示 `cudagraph_capture_sizes` 已弃用，但此处保留实际验证过的参数。调试 eager 路径时，删除 `--compilation-config` 并添加 `--enforce-eager`。文本专用配置使用同目录的 `glm-loop-tiny`，并删除多模态限制参数。完整层数结构测试使用 `glm-loop-78` 和 `--gpu-memory-utilization 0.5`，其隐藏维度仍为 1024。

## Functional Verification

```bash
curl -sS http://127.0.0.1:8000/v1/models
curl -sS http://127.0.0.1:8000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"glm-loop-dummy","prompt":"Hello","max_tokens":8,"temperature":0,"ignore_eos":true}'

# 图文、长输入和并发回归
/workspace/codex-glm54-1127/.venv/bin/python \
  /workspace/codex-glm54-1127/smoke.py --image \
  --output /workspace/codex-glm54-1127/manual-smoke.json
```

HTTP 200 和非零生成 token 证明请求链路完成；dummy 输出内容没有语言质量意义。

## Accuracy Evaluation

没有真实权重精度结果，不提供 GSM8K 等指标或虚构阈值。`tests/e2e/models/configs/GLM-5.4.yaml` 仅记录 dummy 运行参数，`tasks` 为空，也未加入精度回归列表。

数值验证独立于随机模型输出：分页双 KV 注意力与 CPU FP32 的单次 softmax 对比，覆盖序列开头、不同请求长度及 8/16/64 个 query heads。3 项 NPU 测试通过；16-head 参考脚本测得最大绝对误差约 0.013344、RMS 误差约 0.001038。11 项模型单元测试与 157 项既有视觉回归共 168 项通过；另有 83 项 SFA 与既有模型路由回归通过。

代码经过 Ruff 和差异空白检查。仓库要求的 `bash format.sh ci` 已尝试，但本地 `nodeenv` 解析 Node 预发布版本 `0-alpha` 时失败；容器中的同一检查则因无法访问 GitHub 安装 hook 依赖而失败。因此不宣称全量 pre-commit 检查通过。

```bash
cd /vllm-workspace/vllm-ascend
TORCH_DEVICE_BACKEND_AUTOLOAD=0 /workspace/codex-glm54-1127/.venv/bin/python -m pytest -q \
  tests/ut/models/test_glm_loop.py \
  tests/ut/models/test_glm5next_input_norm.py \
  tests/ut/models/test_glm5next_vision_nz.py
ASCEND_RT_VISIBLE_DEVICES=7 /workspace/codex-glm54-1127/.venv/bin/python -m pytest -q \
  tests/e2e/nightly/single_node/ops/singlecard_ops/test_glm_loop_attention.py
```

## Performance

本次没有真实权重性能结论。缩小模型的图文服务中，131000-token 输入加 8-token 输出单次耗时约 6.47 秒；这只是运行证据，不是完整 GLM-5.4 吞吐指标。

初版后续循环槽位执行两次稀疏注意力，再在 FP32 合并，尚未实现专用融合算子。每个第一轮索引锚点保留自己的 Top-K buffer，KV cache 按执行槽位分配；循环共享参数并不意味着共享 KV 显存。

运行日志与 JSON 结果位于 `/workspace/codex-glm54-1127/`，重点文件为 `unit-final.log`、`npu-tests.log`、`vision.log`、`vision-results.json`、`capacity-results.json`、`full-layout.log`、`mtp.log` 和 `flashcomm.log`。

完整层数配置每卡加载约 1.81 GiB dummy 参数、图捕获约 0.47 GiB，缓存报告约 321792 token 容量；此处仍是缩小宽度模型。验证结束后已停止本次服务，释放测试卡，重新运行上述命令即可复现。
