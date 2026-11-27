# GLM-5.4 Ascend 适配

以私仓 `glm54` 为基线，对照 `glm54-1127` 的 [config](../../../patches/config.json) 和 [vLLM patch](https://github.com/lijiahang226/vllm-ascend-glm-private/blob/86973813ef6ef60fa7a34fa56e0850a370ff92c8/patches/vllm-glm-5.4-1124.patch) 实现。原补丁中的 CUDA 算子不直接用于 Ascend；本实现复用 GLM-5.3/DeepSeek 的模型组件、Ascend SFA 和 GLM 视觉处理器。

## 层与权重

config 描述 26 层 prelude、28 层 loop、2 轮循环、24 层 coda，共 78 个物理层、106 个执行位置。

| 区域 | 执行位置 | checkpoint 物理层 | KV 职责 |
| --- | --- | --- | --- |
| Prelude | 0–25 | 0–25 | Full |
| Loop 第一轮 | 26–53 | 26–53 | Full，供第二轮读取 |
| Loop 第二轮 | 54–81 | 共享 26–53 的参数 | Window128 |
| Coda | 82–105 | 54–77 | Full |

每个执行位置拥有固定的 attention 名字。第二轮通过 `loop_source_name` 读取对应第一轮的 KV 和 metadata，复用第一轮 Top-K；forward 无需修改轮次状态。MLP、投影与归一化参数共享，attention/cache 实例独立。Indexer 的 full/shared 配置也展开到执行位置，避免 coda 错建 indexer。

物理层 54–77 的权重在加载时移到执行位置 82–105；loop 参数只加载一次。`loop_region_gate_1_{cycle}.{weight,bias}` 映射到对应循环门，缺少任何一个门参数都会报错。门控使用无参数 `F.rms_norm` 和带 bias 的 `Linear(hidden_size, 1)`，采用 PyTorch 的 dtype 默认 epsilon。

## 双路 attention 与 cache

```mermaid
flowchart LR
    Q[当前轮 Q] --> A[第一轮 Top-K attention]
    Q --> B[当前轮 Window128 attention]
    F[Full 组：78 MLA + 21 owner indexer] --> A
    I[第一轮保留的 Top-K] --> A
    W[Window128 组：28 MLA] --> B
    A --> M[FP32 softmax 统计量合并]
    B --> M
    M --> O[输出投影]
```

分组依据保留职责：所有 Full MLA 与所属 indexer 一组，相同保留窗口的 loop cache 一组，不按层数或最大公约数拆组。完整 config 只有上述两组。

两路 SFA 返回各自的输出、softmax max/sum，再用 FP32 合并，等价于对两个 KV bank 拼接后做一次 softmax。同一 token 位置在两个 bank 中代表不同轮的 KV，保留两份。

block size 为 128、BF16 时，每个 MLA 页为 144 KiB，indexer 页为 32 KiB，不把 indexer 页补齐为 MLA 页。同一物理 loop 层的 Full/Window 可以共享底层存储，但两个组的活跃 block ID 互不重叠；同一组内部不共享槽位。第二轮写入不会覆盖仍在使用的第一轮页。

当前 vLLM 使用一个全局 BlockPool。每个全局 ID 的底层成本为 `78 × 144 + 21 × 32 = 11904 KiB`；Window ID 使用其中 28 个 MLA 槽，其他槽仍会空置。此方案消除了页字节补齐和层数分组填充，尚未消除全局池在不同职责间的槽位空置。

## 验证范围

dummy 由上述 config 生成，保留完整 78/106 层、64 attention heads、MLA 的 512+64 维 KV、2048 Top-K、交错 MRoPE、Window128、两个循环门及 24 层视觉塔。为降低容量，文本隐藏维度缩为 1024、Q rank 为 128、MoE 为 16 experts / intermediate 128，视觉隐藏维度为 128；移除量化声明和 MTP，生成 BF16 随机权重。共 3,528,566,578 个参数、80 个 safetensors 分片。tokenizer、chat template 和视觉预处理参数复用 GLM-5.3-Flash 配套文件。

随机权重验证覆盖架构、物理权重加载和执行路径，不证明训练权重精度。真实权重、FP8 量化尚未验证；MTP、FlashComm1 序列并行、PP、PCP/DCP、DBO、EPLB、KV transfer 当前显式拒绝。

2026-11-27 已在 Ascend 950DT 验证：BF16 dummy 的实际 safetensors 加载、TP8/EP、decode graph 捕获与回放、图片聊天、16 路短请求，以及单条 131000-token 输入。逐 rank 检查了参数共享、两组原生页、活跃 block ID 隔离和第一轮 KV 未被覆盖。功能请求固定生成 6 token，按预期以 `length` 结束，不作为完整答案精度验证。
