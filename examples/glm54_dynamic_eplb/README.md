# GLM-5.4 Dynamic EPLB：双机混部 A/B 与 P/D 分离负例

**混部验证目标**：在同一组 Ascend 950DT（2 台 × 8 卡）上，让同一个 GLM-5.4 实例执行 prefill 和 decode。先留存 EPLB 关闭时的确定性输出，再开启 EPLB，取得**实际跨节点专家搬迁**证据后重测。下述是用户上机步骤，不是已有的 NPU 验收结果。

| 模式 | 拓扑 | 预期 |
| --- | --- | --- |
| `off` | 两机一个 TP16/EP16 实例 | 服务就绪；记录基线 token IDs 与 selected logprobs |
| `on` | 同上，只追加 EPLB 参数 | 迁移周期提交且跨机搬迁数 > 0；搬迁后数值与基线一致（容差预先约定） |
| `producer` / `consumer` | 两个独立单机 TP8 配置，各自执行一次 | 两侧都明确拒绝 KV transfer；不拉代理，不测交接，不是一组正向服务 |

## 混部：启动、取证、停止

1. 两节点安装相同的目标分支插件和兼容的 vLLM、torch_npu、CANN、HIXL（所有 rank 可用同类 binding），使用同一完整 native block-FP8 权重与 tokenizer。原始 `727fb10e` 阻断 EPLB；需包含父仓 [fdcf39da](https://github.com/lijiahang226/vllm-ascend-glm-private/commit/fdcf39da) 配置改动及本分支 FP8 专家迁移改动。留存两机插件/核心 SHA、镜像、权重版本和实际模型加载日志；检查可用 HBM（特别是冗余专家和加载峰值）和端口 29500、8000。OOM 不是功能结论。
2. 本例固定 MRv2、BF16 activation、自动 KV dtype、文本、eager、DP=PP=PCP=DCP=1、Shared Expert DP 开、FlashComm1 关，不配置 MTP、DBO 或 KV connector。ON 使用异步 STAIR / HIXL，窗口与检查间隔各 300 步、16 个冗余 routed experts（EP16 每卡额外 1 个槽）。这是设备试验参数，并非最优配置；可核对[同仓 EPLB 参数示例](../../docs/source/tutorials/models/GLM5.3-Flash.md)和[平台校验](../../vllm_ascend/platform.py)。先在目标镜像用 `vllm serve --help=all` 核对 MP 多机、headless、EPLB 等开关，确认 HCCL/Gloo/HIXL 网络互通；缺失时不要退成两个独立实例。
3. 两机在本目录分别打开前台终端，初始化对应 CANN 环境，替换示例路径/IP/NIC。另在节点 0 打开客户端终端，设置相同 `run` 并切到本目录。每轮使用新的日志目录；推荐两节点都能看到同一共享目录，否则将本轮 rank1 日志复制到节点 0 后再检查。

```bash
# 两机均设置，run 对两机是同一轮次；示例中的网络地址和网卡务必替换
model=/models/GLM-5.4-native-fp8
run=/shared/eplb/glm54-run-001
export MASTER_ADDR=10.0.0.10 ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export GLOO_SOCKET_IFNAME=eth0 HCCL_SOCKET_IFNAME=eth0 VLLM_LOGGING_LEVEL=INFO
# 节点 0：
export NODE_RANK=0 VLLM_HOST_IP=10.0.0.10 HCCL_IF_IP=10.0.0.10
# 节点 1 用下行替代上行：
# export NODE_RANK=1 VLLM_HOST_IP=10.0.0.11 HCCL_IF_IP=10.0.0.11
bash launch.sh --dry-run off "$model" "$run"   # 只打印，不起服务、不写日志
bash launch.sh off "$model" "$run"             # 两机同时启动；仅节点 0 监听 HTTP
```

节点 0 客户端执行（两次启动均先确认 `/v1/models` 返回 `glm54`；就绪不代表迁移成功）：

```bash
curl -fsS http://127.0.0.1:8000/v1/models
python probe.py capture --mode off --output "$run/off.json"
```

在两机启动终端各按 **Ctrl-C**；确认本次 API/workers 退出、端口和 NPU 已释放，再在两机原样执行 `bash launch.sh on "$model" "$run"`。不要对共享主机一键杀所有 vLLM 进程。等新服务就绪后在节点 0 执行：

```bash
curl -fsS http://127.0.0.1:8000/v1/models
python probe.py traffic --requests 32 --concurrency 2 --max-tokens 128
python probe.py evidence --require-cross-node "$run/on-rank0.log" "$run/on-rank1.log"
# 只在上一步成功后执行；ATOL 是试验前选定的绝对 logprob 容差
python probe.py capture --mode on --output "$run/on.json"
python probe.py compare --off "$run/off.json" --on "$run/on.json" --atol "${ATOL:?set pre-agreed tolerance}"
```

[探针](probe.py) 默认访问 `http://127.0.0.1:8000/v1`，别名 `glm54`。只使用本轮 ON 的 worker 日志；可用 `--log-model` 匹配实际日志模型标识（不一定是服务别名）。需要已提交周期的 `changed_layers`、`rank_transfers`、`cross_node_transfers` 正值，不能用计划、空周期或单个 rank 的负载统计代替。没有证据时检查 worker INFO、HIXL、负载偏斜和有效步数，可继续发请求后重新检查；仍无搬迁记为未证实，不调整数值阈值掩盖失败。归档四份 rank 日志和两份 capture；按同样步骤停止 ON。

## 分离：当前只做两端独立 KV 门禁

在停完混部服务后，节点 0 运行 producer，节点 1 运行 consumer。每个角色是本机独立的完整 CLI 配置，MTP/EPLB 关闭；不需要另一个角色先上线。添加 `--dry-run` 可先核对参数。使用带 GNU timeout 的 Linux 环境。

```bash
# 节点 0
bash launch.sh producer "$model" "$run"
# 节点 1
bash launch.sh consumer "$model" "$run"
```

只有**两个命令均成功识别预期拒绝**才算负例通过：各自的全新日志记录 role、非零启动退出码、`GLM-5.4 does not yet support KV transfer` 的 ValueError（含 Pydantic 包装形式）。超时、OOM、缺包、端口错误、服务启动成功都不是通过。两侧日志不证明发送或接收过任何 KV。

### 何时可以测分离正向？

2026-11-28 按 SHA 核查：父仓 `glm54` 从 `fdcf39da` 推进至 [11761735 的模型校验](https://github.com/lijiahang226/vllm-ascend-glm-private/blob/11761735189c5c5e33da53264149fc382f6e20cd/vllm_ascend/models/glm54/config.py)，仍拒绝非空 `kv_transfer_config`。[父仓 #9](https://github.com/lijiahang226/vllm-ascend-glm-private/pull/9) 是混部 DCP，[#10](https://github.com/lijiahang226/vllm-ascend-glm-private/pull/10) 是 PCP/DP/MTP；这些不提供 P→D 交接证据。核对父仓分支与 PR 以及公开 [vllm-ascend](https://github.com/vllm-project/vllm-ascend/tree/ad8a075a29eafd22d4cd3dd08387f4f71de22a83) 分支名和 [GLM-5.4 PR](https://github.com/vllm-project/vllm-ascend/pulls?q=is%3Apr+%22GLM-5.4%22)：检索命中包括 loop profiling、QSFA benchmark，未发现可据以开启正向验收的 GLM-5.4 真实 P/D 传输记录。此结论限于已查范围；其他模型的 Mooncake 配方也不是 GLM-5.4 适配。

未来固定有适配的新 SHA，先验证两端 GLM-5.4 主 KV、第二轮窗口 KV 及所需索引状态均有兼容的注册、传输、接收布局。用已验证的 P/D 启动和代理命令，在 **off/off** 下关联同一请求的发送、接收与 D 续推，排除回退至完整 prefill；token IDs/logprobs 应与混部对齐。仅删 guard、单端 ready 或 HTTP 200 不解锁分离。

保留该基线的代理、connector、权重、拓扑和输入不变。独立重启四组 **P/D = off/off、on/off、off/on、on/on**，仅向启用角色追加本例 ON 的 EPLB 开关与配置（按角色 EP 大小核查冗余槽可整除）。每组都留存三类证据：同一请求的 KV 交接/命中；启用角色各自的已提交专家搬迁日志（两端都开就两端分别取证）；迁移后经代理返回的固定输入 token IDs 与 selected logprobs 对 off/off 的差异。缺一项不报分离正向通过。
