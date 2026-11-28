# GLM 5.4 BF16 双机混部

两台 A3 各提供 16 路 NPU。容器使用相同的 B060 镜像、`glm54` 分支、
分支固定的 vLLM 版本和同一份 BF16 权重。在容器内的可写目录执行启动命令。

每台设置自己的通信 IP 和网卡。`master_addr` 填主节点的通信 IP，
`model_path` 填当前容器中挂载的完整权重目录。

```bash
export VLLM_HOST_IP="本节点通信 IP"
export HCCL_IF_IP="$VLLM_HOST_IP"
export HCCL_SOCKET_IFNAME="本节点通信网卡"
export GLOO_SOCKET_IFNAME="$HCCL_SOCKET_IFNAME"
```

```bash
# 主节点
bash examples/glm54_colocated/serve.sh 0 "$model_path" "$master_addr"

# 工作节点
bash examples/glm54_colocated/serve.sh 1 "$model_path" "$master_addr"
```

文本主干使用 TP32 和 EP32，视觉编码器使用数据并行。Prefill 和 Decode
共用一组 NPU。示例按 1,024 tokens 上下文和单并发启动，主节点 API 默认端口为
`8000`。需要指定监听地址或端口时，在主节点命令末尾传入 `--host` 和 `--port`。

旧版 AArch64 Docker 若报 `can't start new thread`，在对应节点的启动命令前
加上 `python3 examples/glm54_colocated/clone3_fallback.py`。
此方式保留 Docker 默认 seccomp，并让 glibc 使用 `clone` 创建线程。
