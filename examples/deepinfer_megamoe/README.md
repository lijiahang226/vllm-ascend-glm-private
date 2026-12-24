# GLM-5.4 的 DeepInfer W8A8 MegaMoE 接入

本改动为 `glm54` 分支增加默认使用的 DeepInfer MegaMoE 后端。目标是 Ascend 950
上的 GLM-5.4 MXFP8/W8A8 prefill：路由专家和共享专家在同一个 kernel 中执行，
启用共享专家融合的 prefill 默认使用 DeepInfer，可显式选择 CANN。
GLM-5.4 的 attention、KV cache、循环层映射和 MTP 权重映射沿用现有实现。

## 两个上游 PR 如何组合

| 来源 | 采用的代码 | 本分支的调整 |
| --- | --- | --- |
| [vllm-ascend #24151](https://github.com/vllm-project/vllm-ascend/pull/24151) | 固定 DeepGEMM 源码、CMake 构建、wheel/editable 安装、A5 Docker 与 CI 缓存 | 采用依赖交付流程；不移植 DeepSeek V4.1 的 MegaMHC 模型改动 |
| [vllm-ascend #24450](https://github.com/vllm-project/vllm-ascend/pull/24450) | W8A8 权重布局、共享专家融合、MegaMoE 调用和 CANN 数值兼容补丁 | 使用内置包，自动应用补丁；增加配置检查、循环层幂等处理和空 rank 测试 |

依赖固定为 `deepseek-ai/DeepGEMM-Ascend` 的
`fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7`（v0.1.6），并获取
`third-party/deep-jit`、`third-party/magic_enum`。构建时复制源码到临时目录，
应用 [`w8a8.patch`](../../cmake/deepgemm/w8a8.patch)，调用原生 `setup.py build`。
扩展、Python 包、许可证和设备 JIT 头文件一起安装到
`vllm_ascend/third_party/deep_gemm/`。原始下载目录保持不变。

补丁来自 #24450 的提交 `78e67ecd6694f726a915b38f80d79e6718478368`。
其中固定为 P257 的 SYRK 参数改动由 #24151 的兼容头替代，兼容两种 SDK 函数签名。
补丁和构建脚本均进入 CMake 依赖及 CI 缓存键。
后续应在 DeepGEMM 上游提供相同 W8A8/CANN 语义后更新固定版本并移除补丁。

## 执行路径

1. GLM-5.4 的 MXFP8 量化配置使用现有 `AscendW8A8MXFP8DynamicFusedMoEMethod`。
2. 权重加载后，`prepare_weights()` 将路由权重转换为 MegaMoE 布局；同一物理层在循环中复用，不重复转换。
3. 现有共享专家融合通路把共享权重附加到 `MoEWeights`。首次调用时转换并缓存共享权重。
4. `run_megamoe()` 先量化输入，再通过一次 `fp8_fp4_mega_moe()` 调用执行 dispatch、GMM1、SwiGLU/量化、GMM2、共享专家和 combine。
5. `shared_l1_weights` 和 `shared_l2_weights` 与路由权重同时传入；runner 跳过独立共享专家 forward。

函数名保留上游的 `fp8_fp4_mega_moe`，实际选择 `mma_type="fp8xfp8"`。
共享专家融合时，路由缩放系数折入 top-k 权重，避免额外缩放共享专家输出。
默认 MXFP8 `scale_alg=0`、BF16 SwiGLU 舍入和输出侧路由加权保持 #24450 的 CANN 兼容语义。
CEIL 量化、动态 EPLB、FP4/INT8 权重和运行时权重重载不能进入该 W8A8 路径。

没有本地 token 的 rank 仍调用 kernel；其他 rank 可能向其专家发送 token。
对称缓冲区容量来自跨 rank 一致的调度上限，不根据当前本地 token 数调整。

## 构建与安装

在匹配的 Linux ARM64、Ascend 950、Torch/TorchNPU/CANN 环境中，从仓库根目录执行：

```bash
bash tools/deepgemm/install_build_deps.sh
python -m pip install -r tools/deepgemm/requirements-build.txt
SOC_VERSION=ascend950 python -m pip install -e . --no-build-isolation
python tools/deepgemm/verify_install.py
python -c 'from vllm_ascend.third_party.deepgemm import load_deepgemm; m = load_deepgemm(); print(m.__version__, m.__file__)'
```

`--no-build-isolation` 要求环境已满足本仓库的其余构建依赖。
A5 Dockerfile 安装编译器及 elfutils 开发库，A5 wheel/CI 缓存包含内置包。
无需另外安装 DeepInfer 引擎，也无需把外部 DeepGEMM 目录加到 `PYTHONPATH`。
MegaMoE 本身不依赖 TileLang；`[deepgemm]` 可选依赖组保留给其他需要 TileLang 的算子。
加载器检查 Python wrapper 和原生 binding 均含 `cann_compatible`，拒绝旧扩展或混用外部 `deep_gemm`。

主机扩展在构建时编译；设备 kernel 首次调用时仍需 CANN JIT 编译器、链接器和头文件。
默认 JIT 缓存位于 `$VLLM_CACHE_ROOT/deep_gemm/ascend`。
本 PR 未生成或验证新的 Docker 镜像，也不提供设备 AOT 产物。

## 启用与回退

保留已经可工作的 GLM-5.4 prefill 启动命令、模型路径、PD 通信及其他配置。
使用 `--enforce-eager`、TP=1 和 `--enable-expert-parallel`，把以下字段合入已有
`--additional-config` JSON：

```json
{
  "enable_fused_mc2": 3,
  "enable_shared_expert_dp": true,
  "multistream_overlap_shared_expert": false
}
```

需要 Ascend 950、MXFP8/W8A8 权重和受支持的 MegaMoE EP 规模。
保持 `cann_ops_transformer` 安装，因为本分支仍复用其已有配置及共享专家准备通路。
`megamoe_backend` 可省略，上述配置默认使用 DeepInfer。
省略该字段时，未启用共享专家融合、非 MXFP 硬件和 decode-only 节点仍选择 CANN；
不会自动开启 `enable_fused_mc2=3`。显式设置 `megamoe_backend="deepinfer"` 时仍严格检查全部前提。
本实验后端拒绝 ACLGraph、EPLB、LoRA、sleep mode 和 communicator replacement。
如需回退，改回 `"megamoe_backend":"cann"` 并重启加载原始 checkpoint；不能在已转换权重的进程内热切换。

## 按设备选择 AI Core 数量

更新后按“构建与安装”重新构建一次原生扩展和 JIT 头文件，重启所有 worker。
同一个安装包可以匹配不同核数。保持上面的 prefill 配置，可以显式指定
`"megamoe_backend":"deepinfer"`。核数开关只影响 DeepInfer W8A8 MegaMoE。

```bash
# 默认自动探测。省略该变量效果相同。
export VLLM_ASCEND_DEEPINFER_NUM_AICORES=auto

# 可选，在有足够资源的机器上限制核数，便于对照测试。
# export VLLM_ASCEND_DEEPINFER_NUM_AICORES=28
```

worker 绑定设备后读取当前卡的 `cube_core_num`。原生上限取 DeepGEMM 可用 AI Core 数、
ACL Cube 核数、Vector 核数的一半和 255 的最小值。混合内核使用 1 个 Cube 和
2 个 Vector，元数据到达计数占 8 位。Torch 未提供 Cube 核数时以原生查询为准。
非正整数、非法值和超出本卡上限的手动配置会报错。空值等价于 `auto`。

首次注册对称缓冲区时，EP 组用一次 MIN 归约统一核数。若各 rank 分别可用 28 和 32 核，
整组使用 28 核。日志中的 `DeepInfer MegaMoE EP group AI cores=` 显示最终值。
偶数核使用两个等宽调度域，奇数核使用一个调度域。核数参与缓冲区布局、JIT 缓存键和
实际启动的 block 数，保持调度、数据搬运和同步计数一致。不会因核数切换到 CANN。

动态核数属于实验支持。调度逻辑可表示的核数范围不等于已验证的硬件范围。
在目标设备上运行下方对照测试，覆盖自动探测、指定核数、奇数核、空 rank 和大批次。

## 验证与待完成项

CPU 测试仅验证适配层、配置、打包与失败路径，不验证 NPU 数值或性能：

```bash
python tests/ut/ops/test_deepinfer_megamoe.py
python -m pytest --noconftest tests/ut/ops/test_deepgemm_delivery.py
```

在硬件上先运行小尺寸、尾部 token、共享专家和空 rank 算子对照：

```bash
torchrun --standalone --nproc-per-node=8 tests/e2e/nightly/single_node/ops/test_deepinfer_megamoe.py --shared --tokens 17
torchrun --standalone --nproc-per-node=8 tests/e2e/nightly/single_node/ops/test_deepinfer_megamoe.py --shared --tokens 17 --empty-rank 0
torchrun --standalone --nproc-per-node=8 tests/e2e/nightly/single_node/ops/test_deepinfer_megamoe.py --shared --tokens 17 --pattern zero
# 在至少有 28 个可用 AI Core 的 A5 上，验证同一个安装包的不同调度域和跨块尾行。
for cores in auto 28 27; do
    VLLM_ASCEND_DEEPINFER_NUM_AICORES=$cores torchrun --standalone --nproc-per-node=8 \
        tests/e2e/nightly/single_node/ops/test_deepinfer_megamoe.py --shared --tokens 257 --pattern hot
done
```

随后根据实际 GLM-5.4 checkpoint 的 `hidden_size`、`moe_intermediate_size`、
`n_routed_experts` 和 `num_experts_per_tok`，传入 `--hidden`、`--intermediate`、
`--experts`、`--topk`。`--real-shape` 仅保留 #24450 的历史 GLM-5.3 尺寸，不能作为 GLM-5.4 真实模型验证。

| 检查 | 当前交付范围 |
| --- | --- |
| CPU 适配层、配置与构建产物检查 | 运行命令和结果见 PR 验证记录 |
| ARM64/CANN 原生扩展构建、首次 JIT | 待 A5 CI/硬件验证 |
| EP8/EP16 共享专家和空 rank 数值 | 提供设备对照脚本，待执行 |
| GLM-5.4 dummy / 真实权重启动和请求 | 均未执行；本机无 NPU、模型及服务环境 |
| GSM8K、吞吐、TTFT、显存与 128k/bs16 容量 | 待相同配置下进行 CANN/DeepInfer A/B；不引用 GLM-5.3 的历史结果作为本模型证据 |
| MTP、flashcomm1、图像输入 | 保留现有模型接入，尚未进行本后端端到端验证 |
| ACLGraph | 本实验路径明确拒绝 |

真实权重必须完成 `/v1/models`、文本请求以及模型支持时的图像请求，并检查非空输出后才能确认模型适配通过。
共享权重转换会保留额外缓存，需在设备验收中检查对 KV 容量的影响。
