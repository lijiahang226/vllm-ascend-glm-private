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

dummy 仅压缩层数：选择原物理层 `0,1,2,26,27,28,29,54,55`，组成 3 层 prelude、4 层 loop、2 层 coda；循环次数仍为 2，共 9 个物理层、13 个执行位置。层类型列表与量化排除项按该映射重编号。

单层字段沿用原 config：hidden 6144、Q rank 2048、64 heads、MLA KV 512+64、dense intermediate 12288、MoE intermediate 2048、256 routed experts、每 token 选择 8 experts。Top-K 2048、Window128、MRoPE 参数、两个循环门及完整 24 层视觉塔也保持原值。保留原 block-FP8 `[128,128]` 配方和 `num_nextn_predict_layers=1`，生成配对的 FP8 权重与 FP32 block scale。tokenizer、chat template 和 processor 原样复用 GLM-5.3-Flash 配套文件。

配置差异检查只允许层数及上述重编号派生项，其余文本字段和全部视觉字段必须一致。运行时允许使用主线 Ascend block-FP8 适配器加载后转换的 MXFP8 算子，不宣称与 CUDA bitwise 一致。

该 dummy 已完成 TP8/EP8 混部的 eager 与 `FULL_DECODE_ONLY` 功能验证，包括图像输入和 16 并发请求；8 个 worker 均完成图捕获，日志确认实际 graph replay。131000-token 输入请求完成了 6-token 输出，按预设输出上限结束。这些是功能检查，不是完整答案精度验证。

8 个 rank 的配置与 cache 检查通过：Full 组含 9 个 MLA 和 5 个 owner indexer，Window128 组含 4 个 MLA，无页字节补齐；循环参数及 cache 底层存储按设计共享，活跃 block ID 不重叠，第二轮未改写第一轮存活页。相关模型、cache 和 FP8 单元测试共 140 项通过。部分 batch/solo 输出存在 token 差异，尚未通过逐 token 一致性验证。

随机权重验证覆盖架构、物理权重加载和执行路径，不证明训练权重精度。MTP 的原始配置及 dummy 参数保留，执行路径尚未适配；MTP、FlashComm1 序列并行、PP、PCP/DCP、DBO、EPLB、KV transfer 当前显式拒绝。此前缩小隐藏维度和专家数的 dummy 仅作为历史 smoke 证据。
