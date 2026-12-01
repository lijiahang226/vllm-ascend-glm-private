# GLM-5.4 Dynamic EPLB：双机混部 A/B 与 P/D 分离验收

**混部验证目标**：在同一组 Ascend 950DT（2 台 × 8 卡）上，让同一个 GLM-5.4 实例执行 prefill 和 decode。先留存 EPLB 关闭时的确定性输出，再开启 EPLB，取得**实际跨节点专家搬迁**证据后重测。下述是用户上机步骤，不是已有的 NPU 验收结果。

| 模式 | 拓扑 | 预期 |
| --- | --- | --- |
| `off` | 两机一个 TP16/EP16 实例 | 服务就绪；记录基线 token IDs 与 selected logprobs |
| `on` | 同上，只追加 EPLB 参数 | 迁移周期提交且跨机搬迁数 > 0；搬迁后数值与基线一致（容差预先约定） |
| P/D 四组 | P、D 各在一台 8 卡主机上运行 TP8/EP8 | 通过同一个代理验证 Mooncake KV 交接；启用 EPLB 的角色各自证明跨 rank 搬迁 |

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
curl -fsS http://127.0.0.1:8000/v1/models &&
python probe.py capture --mode off --output "$run/off.json"
```

在两机启动终端各按 **Ctrl-C**；确认本次 API/workers 退出、端口和 NPU 已释放，再在两机原样执行 `bash launch.sh on "$model" "$run"`。不要对共享主机一键杀所有 vLLM 进程。等新服务就绪后在节点 0 执行：

```bash
curl -fsS http://127.0.0.1:8000/v1/models &&
python probe.py traffic --requests 32 --concurrency 2 --max-tokens 128 > "$run/traffic.json" &&
python probe.py evidence --require-cross-node "$run/on-rank0.log" "$run/on-rank1.log" > "$run/evidence.json" &&
python probe.py capture --mode on --output "$run/on.json" &&
python probe.py compare --off "$run/off.json" --on "$run/on.json" --atol "${ATOL:?set pre-agreed tolerance}" > "$run/compare.json"
```

[探针](probe.py) 默认访问 `http://127.0.0.1:8000/v1`，别名 `glm54`。只使用本轮 ON 的 worker 日志；可用 `--log-model` 匹配实际日志模型标识（不一定是服务别名）。需要已提交周期的 `changed_layers`、`rank_transfers`、`cross_node_transfers` 正值，不能用计划、空周期或单个 rank 的负载统计代替。没有证据时检查 worker INFO、HIXL、负载偏斜和有效步数，可继续发请求后重新检查；仍无搬迁记为未证实，不调整数值阈值掩盖失败。归档四份 rank 日志、实际 communicator 初始化记录（commit 行本身不证明 HIXL）、两份 capture 和上述 JSON；按同样步骤停止 ON。

## 分离：P/D 各一个单机实例，经代理访问

本例固定使用 `MooncakePullConnector`、`bfloat16` KV，每个实例仅指定一个 P 或 D 角色。上游 [GLM-5.4 模型校验](../../vllm_ascend/models/glm54/config.py)还允许其他组合，本例不验证那些组合。配置能过不等于硬件验收。使用同一套 native block-FP8 权重、BF16 activation、MRv2 和混部通用参数；每个角色单机 TP8（开 EPLB 的每卡增加 2 个冗余专家槽）。**每台机器都必须装得下一个完整模型**，不能把两机显存相加。检查目标镜像含 Mooncake NPU transfer engine、HIXL 及[代理](../disaggregated_prefill_v1/load_balance_proxy_server_example.py)依赖，并按[多机部署指南](../../docs/source/tutorials/features/pd_disaggregation_mooncake_multi_node.md)确认容器设备和跨机数据网络；仅在可信测试网络开放后端。

按表顺序，每轮重新启动 P、D、代理；第一组是其余三组唯一的分离数值基线。每个终端从本目录执行，使用相同的 `model`、共享 `run` 和本轮 `pair`（无共享盘时将本轮原始日志同步到客户端）。

| `pair`（P-D） | 节点 0 | 节点 1 | 额外迁移证据 |
| --- | --- | --- | --- |
| `off-off` | producer-off | consumer-off | 无；先确认 KV 真正交接 |
| `on-off` | producer-on | consumer-off | P |
| `off-on` | producer-off | consumer-on | D |
| `on-on` | producer-on | consumer-on | P、D 分别通过 |

```bash
# 四个终端（P、D、代理、客户端）的公共设置。替换 IP、模型和全新试验目录。
p=10.0.0.10 d=10.0.0.11
model=/models/GLM-5.4-native-fp8
run=/shared/eplb/glm54-run-001
pair=off-off                     # 下一轮改为 on-off、off-on 或 on-on
r="$run/pd-$pair"
export no_proxy="$p,$d,127.0.0.1,localhost" NO_PROXY="$p,$d,127.0.0.1,localhost"
```

P、D 各使用**本机**独占的 8 张卡（下例为设备 0–7），保持前述 NIC、CANN 和 INFO 日志设置。两台主机各用本机 29500；HTTP 为 P:8001、D:8002；[Mooncake 握手/控制端口](../../vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/base_scheduler.py) 本例分别预留 P:36680–36688、D:36580–36588，另需互通 transfer engine 实际分配的 RPC 端口。不要将回环地址或通配监听地址当作对端地址。每个启动命令可先在 `launch.sh` 后加 `--dry-run` 查看参数，不启动、也不写日志。

```bash
# P 终端（节点 0）
export VLLM_HOST_IP="$p" HCCL_IF_IP="$p" ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
bash launch.sh "producer-${pair%-*}" "$model" "$r"
```

```bash
# D 终端（节点 1）
export VLLM_HOST_IP="$d" HCCL_IF_IP="$d" ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
bash launch.sh "consumer-${pair#*-}" "$model" "$r"
```

```bash
# 代理终端（节点 0）：等两份 models 均返回 glm54 后，保持代理前台运行。
set -C
curl -fsS "http://$p:8001/v1/models" && curl -fsS "http://$d:8002/v1/models" &&
python ../disaggregated_prefill_v1/load_balance_proxy_server_example.py \
  --host 127.0.0.1 --port 9000 --prefiller-hosts "$p" --prefiller-ports 8001 \
  --decoder-hosts "$d" --decoder-ports 8002 > "$r/proxy.log" 2>&1
```

**每轮先验 KV，再验 EPLB 和数值**。在节点 0 客户端发送带唯一 ID 的请求；原始响应和两份角色日志保存在本轮目录。下面只向代理发推理请求，不直接请求 D。

```bash
api=http://127.0.0.1:9000/v1
req="glm54-$pair-$(date +%s)"
set -C
printf '%s\n' "$req" > "$r/request-id.txt" &&
curl -fsS -H "X-Request-Id: $req" -H 'Content-Type: application/json' \
  -d '{"model":"glm54","prompt":"Explain how a decoder reuses the attention keys and values from a long prompt.","max_tokens":8,"temperature":0}' \
  "$api/completions" > "$r/handoff-response.json" &&
grep -F "$req" "$r/producer-${pair%-*}-rank0.log" > "$r/p-request.log" &&
grep -F "$req" "$r/consumer-${pair#*-}-rank0.log" > "$r/d-request.log"
```

**人工门禁**：对照同一请求 ID，检查 P 的 `Delaying free of … blocks`（非零）和 D 的 [Pull 完成行](../../vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/pull_worker.py) `KV cache transfer for requests …`（ranges、bytes 正数且 remote session 指向 P），以及响应中 D 实际续推的 token。排除失败、重算/完整 prefill 回退；HTTP 200、就绪、grep 命中或虚拟 receive 均不能替代这一步。若目标镜像请求 ID 另有前后缀，保留映射；无法关联则停止，不用别的请求顶替。将这三项的文件/行号与判断写入本轮 `handoff-review.txt`；只在已确认交接后继续。

```bash
# off-off：没有 EPLB 迁移要求；只在上述人工门禁通过后保存基线。
test "$pair" = off-off && test -s "$r/handoff-review.txt" &&
python probe.py capture --base-url "$api" --mode off --output "$r/off.json"
```

其余三轮：按表重启并完成同样的 KV 门禁，再执行以下命令。`ATOL` 为试验前约定值；不要根据结果放宽。单机 TP8 仅要求跨 rank，不加混部的 `--require-cross-node`。P 主要随 prefill 请求推进，请求数不等于调度步数；下列负载不保证产生迁移；不足时继续通过代理施加偏斜负载，再在新文件中重取证，不能改读另一角色的日志。

```bash
check_moves() {
    case "$pair" in
        on-off) python probe.py evidence "$r/producer-on-rank0.log" > "$r/p-evidence.json" ;;
        off-on) python probe.py evidence "$r/consumer-on-rank0.log" > "$r/d-evidence.json" ;;
        on-on)  python probe.py evidence "$r/producer-on-rank0.log" > "$r/p-evidence.json" &&
                python probe.py evidence "$r/consumer-on-rank0.log" > "$r/d-evidence.json" ;;
        *) return 2 ;;
    esac
}
test -s "$r/handoff-review.txt" &&
python probe.py traffic --base-url "$api" --requests 640 --concurrency 2 --max-tokens 16 > "$r/traffic.json" &&
check_moves &&
python probe.py capture --base-url "$api" --mode on --output "$r/on.json" &&
python probe.py compare --off "$run/pd-off-off/off.json" --on "$r/on.json" \
  --atol "${ATOL:?set pre-agreed tolerance}" > "$r/compare.json"
```

不要将 P、D 或不同轮次的日志合并传给一个无角色参数的 `evidence`。若需单份双角色报告，可另外执行 `python probe.py evidence --producer-log "$r/producer-on-rank0.log" --consumer-log "$r/consumer-on-rank0.log" > "$r/pd-evidence.json"`（仅 on-on）。任一开启角色没有正数已提交搬迁，即使 A/B 输出完全相同也不通过。每轮结束：在代理、P、D 三个终端依次 Ctrl-C，确认各自 workers、设备和端口已释放；归档该轮整个 `$r`（包括原始角色与代理日志、交接记录、实际 EPLB communicator 初始化记录及数值 JSON），再换 `pair`。不要将这些待执行步骤当作 GLM-5.4 的设备验证结果。
