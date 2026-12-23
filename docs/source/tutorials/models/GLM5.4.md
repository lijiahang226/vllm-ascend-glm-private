# GLM-5.4

## 1 Introduction

This guide covers Prefill-Decode (PD) disaggregation for GLM-5.4 on
Ascend 950DT products and A3 series. Each deployment uses two Prefill nodes, two Decode
nodes and a separate proxy. Use one hardware tab and the same context
length throughout a deployment.

| Platform | Configuration | Maximum model length | Prefill | Decode |
| --- | --- | ---: | --- | --- |
| 950DT products | [135K](#glm54-135k-950dt) | 135,000 | Mooncake | Mooncake |
| 950DT products | [1M](#glm54-1m-950dt) | 1,048,576 | Mooncake and MemCache | HiSparse and Mooncake |
| A3 | [135K](#glm54-135k-a3) | 135,000 | Mooncake | Mooncake |
| A3 | [1M](#glm54-1m-a3) | 1,048,576 | Mooncake and MemCache | HiSparse and Mooncake |

## 2 Supported Features

All four configurations use expert parallelism and multi-token prediction
(MTP). The two platforms use different KV cache and indexer data types.

| Platform | Role | DP | TP | PP | PCP | DCP | KV / indexer | Execution mode | Batched tokens |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: |
| 950DT products | Prefill | 2 | 1 | 1 | 8 | 1 | FP8 / MXFP8 | Eager | 16,384 |
| 950DT products | Decode | 16 | 1 | 1 | 1 | 1 | FP8 / MXFP8 | `FULL_DECODE_ONLY` | 360 |
| A3 | Prefill | 2 | 1 | 1 | 16 | 1 | INT8 / INT8 | Eager | 16,384 |
| A3 | Decode | 32 | 1 | 1 | 1 | 1 | INT8 / INT8 | `FULL_DECODE_ONLY` | 144 |

## 3 Prerequisites

### 3.1 Model Weight

Place the checkpoint for your platform under `/root/.cache` on every host.
Section 4 mounts this directory at the same path inside the container.

| Platform | Devices per node | Example checkpoint directory | Served model name |
| --- | ---: | --- | --- |
| 950DT products | 8 | `/root/.cache/GLM-5.4-OPD-MXFP8` | `glm54` |
| A3 | 16 | `/root/.cache/GLM-5-1119-Provider-int8` | `glm5.4` |

### 3.2 Verify Multi-node Communication (Optional)

Use `ifconfig -a` and `route -n` to identify the local address and interface
for communication between nodes.

Before starting Decode containers on 950DT products, check the huge page size and
available memory on D0 and D1. Reserve at least 255,000 huge pages on
each host and configure the container runtime with an unlimited hard
memlock limit. The Decode scripts expect these resources at startup.

## 4 Installation

{% include "getting_started/installation/ascend_docker_runtime.inc.md" %}

Select an image for your hardware and start a container on each node.
Refer to [Using Docker](../../getting_started/installation.md#installation-prebuilt-image) for details.

For 950DT products PD deployment, prepare the platform-generated HCCL/HIXL configuration at `/etc/hccl_rootinfo.json` and `/etc/hixlep/` before mounting it into the containers.

=== "950DT products"

    Start the Docker container on each node.

    ```shell
    export IMAGE=quay.io/ascend/vllm-ascend:{{ vllm_ascend_version }}-a5
    export NAME=vllm-ascend

    docker run --rm \
    -e ASCEND_VISIBLE_DEVICES=0-7 \
    --name $NAME \
    --net=host \
    --shm-size=1g \
    -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
    -v /etc/hccl_rootinfo.json:/etc/hccl_rootinfo.json \
    -v /etc/hixlep/:/etc/hixlep/ \
    -v /root/.cache:/root/.cache \
    -v /usr/local/sbin:/usr/local/sbin \
    -v /lib/route.conf:/lib/route.conf \
    -itd $IMAGE bash
    ```

    **Prepare the Runtime Environment**

    Enter the container with `docker exec -it vllm-ascend bash`. Install the
    following versions in the container before starting the role scripts.

    | Component | Version |
    | --- | --- |
    | vLLM | `65ada0c40e18d1100deee9c3deb351326a309e82` |
    | vLLM Ascend | `glm54-day0` branch |
    | `memcache` | `1.5.0.dev20261128` or later |
    | `memfabric_hybrid` | `1.5.0.dev20261128` or later |

    If `libmf_hybm_accoffload.so` is missing, build the kernel for 950DT products in the container.

    ```shell
    mfcli kernel install --soc-version A5
    ```

    If the platform launcher uses SSH, configure key-based access inside the
    container on port `2288` using the credentials assigned to the deployment.

=== "A3 series"

    Start the Docker container on each node.

    ```shell

    export IMAGE=quay.io/ascend/vllm-ascend:{{ vllm_ascend_version }}-a3
    export NAME=vllm-ascend

    # Run the container using the defined variables
    # If you use Docker bridge networking, expose the required ports for multi-node communication in advance.
    docker run --rm \
    -e ASCEND_VISIBLE_DEVICES=0-15 \
    --name $NAME \
    --net=host \
    --shm-size=1g \
    -v /usr/local/Ascend/driver/tools/hccn_tool:/usr/local/Ascend/driver/tools/hccn_tool \
    -v /root/.cache:/root/.cache \
    -it $IMAGE bash
    ```

    **Prepare the Runtime Environment**

    Install the `glm54-day0` branch of vLLM Ascend and its matching
    GLM-5.4 vLLM runtime in the container. For 1M KV offload with HiSparse,
    use `memcache` and `memfabric_hybrid` version `1.5.0.dev20261128`
    or later. If `libmf_hybm_accoffload.so` is missing, run the following
    command inside the A3 container.

    ```shell
    mfcli kernel install --soc-version A3
    ```

## 5 Online Service Deployment {: #5-online-service-deployment }

Choose [135K PD](#513-prefill-decode-disaggregation) or [1M PD with MemCache](#52-1m-context-configuration).
Run one configuration at a time. The proxy uses port `8000` in all examples.

**A3 series**

Use vLLM's built-in DP launcher. P0 and D0 expose the two APIs. P1
and D1 join their respective groups in headless mode. The A3 scripts
and commands are in the A3 tabs for [135K](#glm54-135k-a3) and [1M](#glm54-1m-a3).

**950DT products**

Use the Decode launcher in Section 5.1.3. The following table and IP
settings apply to the scripts for 950DT products.

| Node | Global DP ranks | Local devices | HTTP ports | DP master |
| --- | --- | --- | --- | --- |
| P0 | 0 | 0–7 | 8000 | P0, port 29564 |
| P1 | 1 | 0–7 | Headless | P0, port 29564 |
| D0 | 0–7 | 0–7 | 8000–8007 | D0, port 16600 |
| D1 | 8–15 | 0–7 | 8000–8007 | D0, port 16600 |

Replace `<P0_IP>`, `<P1_IP>`, `<D0_IP>`, `<D1_IP>` and `<PROXY_IP>` with
the corresponding communication addresses. On each node, set `NIC_NAME`
to the interface identified in Section 3.2 if it differs from `data0.3001`.
The proxy and Decode launcher use the source tree from `glm54-day0`.

### 5.1 Context Below 1M

#### 5.1.1 Single-Node Deployment {: #511-single-node-deployment }

The examples for A3 and 950DT products use separate Prefill and Decode nodes.

#### 5.1.2 Multi-node Deployment {: #512-multi-node-deployment }

For multi-node serving, use the [four-node PD configuration](#513-prefill-decode-disaggregation).
This guide does not cover colocated multi-node serving.

#### 5.1.3 Prefill-Decode Disaggregation {: #513-prefill-decode-disaggregation }

=== "950DT products"

    ##### 950DT products {: #glm54-135k-950dt }

    ###### Topology and Prerequisites

    Use two eight-device Prefill nodes and two eight-device Decode nodes.
    P0 and P1 form one DP2/PCP8 group. D0 and D1 form one DP16 group.
    Both roles set `--max-model-len 135000` and use layerwise KV transfer
    through `MooncakeConnectorV2`. Make `/home/profiling/glm54` writable on
    all four nodes if you use the profiler.

    ###### Prepare the Scripts

    <a id="glm54-dp-launcher"></a>

    1. Save `launch_online_dp.py` on each Decode node.

        The launcher below is the repository's `examples/external_online_dp/launch_online_dp.py`.
        It starts one process per local rank and passes nine arguments to the
        Decode script in order: visible devices, HTTP port, global DP size,
        global DP rank, DP master IP, DP RPC port, TP size, PCP size and PP size.

        ```python
        #!/usr/bin/env python3
        """Launch one shell template per local DP rank."""

        import argparse
        import os
        import signal
        import subprocess
        import sys
        import time

        POLL_INTERVAL = 0.1


        def parse_args():
            parser = argparse.ArgumentParser()
            parser.add_argument("--dp-size", type=int, required=True, help="Global data parallel size.")
            parser.add_argument("--tp-size", type=int, default=1, help="Tensor parallel size.")
            parser.add_argument("--pcp-size", type=int, default=1, help="Prefill context parallel size (default: 1).")
            parser.add_argument("--pp-size", type=int, default=1, help="Pipeline parallel size (default: 1).")
            parser.add_argument("--dp-size-local", type=int, default=-1, help="Local DP size; defaults to --dp-size.")
            parser.add_argument("--dp-rank-start", type=int, default=0, help="First global DP rank on this node.")
            parser.add_argument("--dp-address", required=True, help="IP address of the DP master node.")
            parser.add_argument("--dp-rpc-port", type=int, default=12345, help="DP RPC port.")
            parser.add_argument("--vllm-start-port", type=int, default=9000, help="First API port on this node.")
            parser.add_argument("--template", "--script", default="./run_dp_template.sh", help="Shell template path.")
            args = parser.parse_args()

            if args.dp_size_local == -1:
                args.dp_size_local = args.dp_size
            if min(args.dp_size, args.dp_size_local, args.tp_size, args.pcp_size, args.pp_size) < 1:
                parser.error("Parallel sizes must be positive.")
            if args.dp_rank_start < 0 or args.dp_rank_start + args.dp_size_local > args.dp_size:
                parser.error("Local DP ranks exceed the global DP range.")
            if not os.path.isfile(args.template):
                parser.error(f"Template does not exist: {args.template}")
            return args


        def handle_sigterm(signum, frame):
            raise SystemExit()


        def main():
            args = parse_args()
            devices_per_rank = args.tp_size * args.pcp_size * args.pp_size
            processes = []
            try:
                signal.signal(signal.SIGTERM, handle_sigterm)
                for i in range(args.dp_size_local):
                    dp_rank = args.dp_rank_start + i
                    port = args.vllm_start_port + i
                    devices = ",".join(str(x) for x in range(i * devices_per_rank, (i + 1) * devices_per_rank))
                    command = [
                        "bash",
                        "-o",
                        "pipefail",
                        args.template,
                        devices,  # $1: visible devices
                        str(port),  # $2: API port
                        str(args.dp_size),  # $3: global DP size
                        str(dp_rank),  # $4: global DP rank
                        args.dp_address,  # $5: DP address
                        str(args.dp_rpc_port),  # $6: DP RPC port
                        str(args.tp_size),  # $7: TP
                        str(args.pcp_size),  # $8: PCP
                        str(args.pp_size),  # $9: PP
                    ]

                    print(f"DP rank={dp_rank}, devices={devices}, API port={port}", flush=True)
                    # Start all local ranks before waiting; each rank owns a process group.
                    processes.append(subprocess.Popen(command, start_new_session=True))

                # Check every rank so a running rank cannot hide another rank's failure.
                while True:
                    running = False
                    for i, process in enumerate(processes):
                        code = process.poll()
                        if code is None:
                            running = True
                        elif code != 0:
                            raise RuntimeError(f"DP rank {args.dp_rank_start + i} exited with code {code}")
                    if not running:
                        return 0
                    time.sleep(POLL_INTERVAL)
            except BaseException:
                # Notify every recorded rank, including workers whose shell has exited.
                for process in processes:
                    try:
                        os.killpg(process.pid, signal.SIGTERM)
                    except ProcessLookupError:
                        continue
                for process in processes:
                    process.wait()
                raise


        if __name__ == "__main__":
            sys.exit(main())
        ```

    2. Prefill node 0 (DP rank 0). Save as `run_135k_p0.sh`.

        ```shell
        #!/usr/bin/env bash
        set -eo pipefail
        ulimit -n 65535

        local_ip="<P0_IP>"
        nic_name="${NIC_NAME:-data0.3001}"

        unset PYTHONPATH
        source /usr/local/Ascend/ascend-toolkit/set_env.sh
        source /usr/local/Ascend/cann-9.3.0/share/info/ascendnpu-ir/bin/set_env.sh
        source /usr/local/Ascend/nnal/atb/set_env.sh --cxx_abi=1

        custom_opp=/vllm-workspace/vllm-ascend/vllm_ascend/_cann_ops_custom/vendors/custom_transformer
        export ASCEND_CUSTOM_OPP_PATH="$custom_opp${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"

        pylib=$(/usr/local/python3.12.13/bin/python3 -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
        export LD_LIBRARY_PATH="$custom_opp/op_api/lib:$pylib/torch/lib:$pylib/torch_npu/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

        unset http_proxy https_proxy ftp_proxy all_proxy HTTP_PROXY HTTPS_PROXY FTP_PROXY ALL_PROXY
        unset VLLM_CACHE_ROOT VLLM_KV_CACHE_LAYOUT HCCL_INTRA_ROCE_ENABLE VLLM_PP_LAYER_PARTITION

        export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
        export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_USE_V2_MODEL_RUNNER=1
        export VLLM_HOST_IP="$local_ip" HCCL_IF_IP="$local_ip"
        export GLOO_SOCKET_IFNAME="$nic_name"
        export TP_SOCKET_IFNAME="$nic_name"
        export HCCL_SOCKET_IFNAME="$nic_name"
        export HCCL_OP_EXPANSION_MODE=AIV HCCL_BUFFSIZE=1024
        export HCCL_CONNECT_TIMEOUT=1800 HCCL_EXEC_TIMEOUT=3600
        export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=4200 OMP_NUM_THREADS=1
        export ASCEND_LOCAL_COMM_RES='{"version": "1.3"}'
        export PYTHONUNBUFFERED=1
        export VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT=1800
        export QLI_V2_S1_FP32_QK=1
        export GLM54_PD_PAGEABLE_STAGING=1

        export PROMETHEUS_MULTIPROC_DIR=/dev/shm/vllm_metrics
        mkdir -p "$PROMETHEUS_MULTIPROC_DIR"

        dir="$PWD/$(date +%Y%m%d_%H%M%S)/plog"
        mkdir -p "$dir"
        export ASCEND_PROCESS_LOG_PATH="$dir"

        vllm serve /root/.cache/GLM-5.4-OPD-MXFP8 \
          --served-model-name glm54 --api-server-count 1 --host 0.0.0.0 --port 8000 \
          --distributed-executor-backend mp --data-parallel-backend mp \
          --data-parallel-size 2 --data-parallel-size-local 1 \
          --data-parallel-address "$local_ip" --data-parallel-rpc-port 29564 \
          --tensor-parallel-size 1 --prefill-context-parallel-size 8 --decode-context-parallel-size 1 \
          --pipeline-parallel-size 1 --enable-expert-parallel \
          --block-size 128 --cp-kv-cache-interleave-size 128 \
          --quantization mxfp8 --kv-cache-dtype fp8 --attention_config.indexer_kv_dtype mxfp8 \
          --max-model-len 135000 --enable-chunked-prefill \
          --max-num-seqs 500 --max-num-batched-tokens 16384 --skip-mm-profiling --enforce-eager \
          --gpu-memory-utilization 0.95 --enable-prefix-caching \
          --enable-auto-tool-choice --tool-call-parser glm47 --reasoning-parser glm47 \
          --limit-mm-per-prompt '{"image": 1, "video": 0}' \
          --speculative-config '{
            "num_speculative_tokens": 1,
            "method": "deepseek_mtp",
            "enforce_eager": false,
            "quantization": "mxfp8"
          }' \
          --kv-transfer-config '{
            "kv_connector": "MooncakeConnectorV2",
            "kv_role": "kv_producer",
            "kv_port": 29100,
            "engine_id": "glm54-p-0",
            "kv_connector_extra_config": {
              "use_ascend_direct": true,
              "use_layerwise": true,
              "prefill": {"dp_size": 2, "pp_size": 1, "pcp_size": 8, "tp_size": 1},
              "decode": {"dp_size": 16, "pp_size": 1, "pcp_size": 1, "tp_size": 1}
            }
          }' \
          --profiler-config '{
            "profiler": "torch",
            "torch_profiler_dir": "/home/profiling/glm54",
            "torch_profiler_with_stack": false
          }' \
          --additional-config '{
            "ascend_fusion_config": {
              "fusion_ops_two_bank_mla": false,
              "fusion_ops_catlass_qsfa": true,
              "fusion_ops_catlass_qsmla_csa": true,
              "fusion_ops_catlass_qli": true
            },
            "weight_nz_mode": 0,
            "enable_cpu_binding": "True",
            "enable_flashcomm1": true,
            "enable_fused_mc2": 3,
            "multistream_overlap_shared_expert": false,
            "enable_shared_expert_dp": true,
            "megamoe_backend": "cann"
          }'
        ```

    3. Prefill node 1 (DP rank 1, headless). Save as `run_135k_p1.sh`.

        ```shell
        #!/usr/bin/env bash
        set -eo pipefail
        ulimit -n 65535

        local_ip="<P1_IP>"
        nic_name="${NIC_NAME:-data0.3001}"

        unset PYTHONPATH
        source /usr/local/Ascend/ascend-toolkit/set_env.sh
        source /usr/local/Ascend/cann-9.3.0/share/info/ascendnpu-ir/bin/set_env.sh
        source /usr/local/Ascend/nnal/atb/set_env.sh --cxx_abi=1

        custom_opp=/vllm-workspace/vllm-ascend/vllm_ascend/_cann_ops_custom/vendors/custom_transformer
        export ASCEND_CUSTOM_OPP_PATH="$custom_opp${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"

        pylib=$(/usr/local/python3.12.13/bin/python3 -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
        export LD_LIBRARY_PATH="$custom_opp/op_api/lib:$pylib/torch/lib:$pylib/torch_npu/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

        unset http_proxy https_proxy ftp_proxy all_proxy HTTP_PROXY HTTPS_PROXY FTP_PROXY ALL_PROXY
        unset VLLM_CACHE_ROOT VLLM_KV_CACHE_LAYOUT HCCL_INTRA_ROCE_ENABLE VLLM_PP_LAYER_PARTITION

        export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
        export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_USE_V2_MODEL_RUNNER=1
        export VLLM_HOST_IP="$local_ip" HCCL_IF_IP="$local_ip"
        export GLOO_SOCKET_IFNAME="$nic_name"
        export TP_SOCKET_IFNAME="$nic_name"
        export HCCL_SOCKET_IFNAME="$nic_name"
        export HCCL_OP_EXPANSION_MODE=AIV HCCL_BUFFSIZE=1024
        export HCCL_CONNECT_TIMEOUT=1800 HCCL_EXEC_TIMEOUT=3600
        export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=4200 OMP_NUM_THREADS=1
        export ASCEND_LOCAL_COMM_RES='{"version": "1.3"}'
        export PYTHONUNBUFFERED=1
        export VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT=1800
        export QLI_V2_S1_FP32_QK=1
        export GLM54_PD_PAGEABLE_STAGING=1

        export PROMETHEUS_MULTIPROC_DIR=/dev/shm/vllm_metrics
        mkdir -p "$PROMETHEUS_MULTIPROC_DIR"

        dir="$PWD/$(date +%Y%m%d_%H%M%S)/plog"
        mkdir -p "$dir"
        export ASCEND_PROCESS_LOG_PATH="$dir"

        vllm serve /root/.cache/GLM-5.4-OPD-MXFP8 \
          --served-model-name glm54 --headless --data-parallel-start-rank 1 --host 0.0.0.0 --port 8000 \
          --distributed-executor-backend mp --data-parallel-backend mp \
          --data-parallel-size 2 --data-parallel-size-local 1 \
          --data-parallel-address "<P0_IP>" --data-parallel-rpc-port 29564 \
          --tensor-parallel-size 1 --prefill-context-parallel-size 8 --decode-context-parallel-size 1 \
          --pipeline-parallel-size 1 --enable-expert-parallel \
          --block-size 128 --cp-kv-cache-interleave-size 128 \
          --quantization mxfp8 --kv-cache-dtype fp8 --attention_config.indexer_kv_dtype mxfp8 \
          --max-model-len 135000 --enable-chunked-prefill \
          --max-num-seqs 500 --max-num-batched-tokens 16384 --skip-mm-profiling --enforce-eager \
          --gpu-memory-utilization 0.95 --enable-prefix-caching \
          --enable-auto-tool-choice --tool-call-parser glm47 --reasoning-parser glm47 \
          --limit-mm-per-prompt '{"image": 1, "video": 0}' \
          --speculative-config '{
            "num_speculative_tokens": 1,
            "method": "deepseek_mtp",
            "enforce_eager": false,
            "quantization": "mxfp8"
          }' \
          --kv-transfer-config '{
            "kv_connector": "MooncakeConnectorV2",
            "kv_role": "kv_producer",
            "kv_port": 29100,
            "engine_id": "glm54-p-1",
            "kv_connector_extra_config": {
              "use_ascend_direct": true,
              "use_layerwise": true,
              "prefill": {"dp_size": 2, "pp_size": 1, "pcp_size": 8, "tp_size": 1},
              "decode": {"dp_size": 16, "pp_size": 1, "pcp_size": 1, "tp_size": 1}
            }
          }' \
          --profiler-config '{
            "profiler": "torch",
            "torch_profiler_dir": "/home/profiling/glm54",
            "torch_profiler_with_stack": false
          }' \
          --additional-config '{
            "ascend_fusion_config": {
              "fusion_ops_two_bank_mla": false,
              "fusion_ops_catlass_qsfa": true,
              "fusion_ops_catlass_qsmla_csa": true,
              "fusion_ops_catlass_qli": true
            },
            "weight_nz_mode": 0,
            "enable_cpu_binding": "True",
            "enable_flashcomm1": true,
            "enable_fused_mc2": 3,
            "multistream_overlap_shared_expert": false,
            "enable_shared_expert_dp": true,
            "megamoe_backend": "cann"
          }'
        ```

    4. Decode node 0 (DP ranks 0–7). Save as `run_135k_d0.sh`.

        ```shell
        #!/usr/bin/env bash

        source /root/.bashrc
        set -eo pipefail

        if (( $# != 9 )); then
          echo "Run this script with launch_online_dp.py." >&2
          exit 2
        fi
        if [[ "$3" != 16 || "$7" != 1 || "$8" != 1 || "$9" != 1 ]]; then
          echo "Decode requires DP16, TP1, PCP1 and PP1." >&2
          exit 2
        fi
        if (( $4 < 0 || $4 > 7 )); then
          echo "D0 requires global DP ranks 0-7." >&2
          exit 2
        fi

        ulimit -n 65535
        unset PYTHONPATH
        source /usr/local/Ascend/ascend-toolkit/set_env.sh
        source /usr/local/Ascend/cann-9.3.0/share/info/ascendnpu-ir/bin/set_env.sh
        source /usr/local/Ascend/nnal/atb/set_env.sh --cxx_abi=1

        custom_opp=/vllm-workspace/vllm-ascend/vllm_ascend/_cann_ops_custom/vendors/custom_transformer
        export ASCEND_CUSTOM_OPP_PATH="$custom_opp${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"

        pylib=$(/usr/local/python3.12.13/bin/python3 -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
        export LD_LIBRARY_PATH="$custom_opp/op_api/lib:$pylib/torch/lib:$pylib/torch_npu/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

        # Environment for 950DT products
        export PROMETHEUS_MULTIPROC_DIR=/dev/shm/vllm_metrics
        mkdir -p "$PROMETHEUS_MULTIPROC_DIR"

        export HCCL_DFS_CONFIG="task_exception:off,inconsistent_check:off"
        export VLLM_ASCEND_DP_ALLREDUCE_ON_NPU=1

        unset ftp_proxy https_proxy http_proxy all_proxy FTP_PROXY HTTPS_PROXY HTTP_PROXY ALL_PROXY
        unset HCCL_INTRA_ROCE_ENABLE

        nic_name="${NIC_NAME:-data0.3001}"
        local_ip="<D0_IP>"

        export HCCL_IF_IP="$local_ip"
        export GLOO_SOCKET_IFNAME="$nic_name"
        export TP_SOCKET_IFNAME="$nic_name"
        export HCCL_SOCKET_IFNAME="$nic_name"

        export HCCL_ALGO=level0:fullmesh

        export VLLM_RPC_TIMEOUT=3600000
        export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
        export HCCL_EXEC_TIMEOUT=1800
        export HCCL_CONNECT_TIMEOUT=1800
        export HCCL_BUFFSIZE=1800

        export OMP_PROC_BIND=false
        export OMP_NUM_THREADS=10
        export PYTORCH_NPU_ALLOC_CONF=pinned_mem_register:True

        export TASK_QUEUE_ENABLE=1

        run_id="$(date +%Y%m%d_%H%M%S)_dp$4"
        run="$PWD/$run_id"
        export ASCEND_PROCESS_LOG_PATH="$run/plog"
        mkdir -p "$ASCEND_PROCESS_LOG_PATH"

        export ASCEND_RT_VISIBLE_DEVICES="$1"
        export VLLM_USE_FASTOKENS=1
        export VLLM_DISABLE_COMPILE_CACHE=1
        export VLLM_USE_V2_MODEL_RUNNER=1
        export ASCEND_LOCAL_COMM_RES='{"version": "1.3"}'

        # GLM-5.4 Decode environment
        unset VLLM_CACHE_ROOT VLLM_PP_LAYER_PARTITION
        # Use the default KV cache layout.
        unset VLLM_KV_CACHE_LAYOUT

        export VLLM_WORKER_MULTIPROC_METHOD=spawn
        export VLLM_HOST_IP="$local_ip"
        export PYTHONUNBUFFERED=1
        export VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT=1800
        export QLI_V2_S1_FP32_QK=1
        export GLM54_PD_PAGEABLE_STAGING=1

        ulimit -l unlimited
        read -r nr_hugepages < /proc/sys/vm/nr_hugepages
        if (( nr_hugepages < 255000 )); then
          printf '255000\n' > /proc/sys/vm/nr_hugepages
        fi

        cd "$run"

        vllm serve /root/.cache/GLM-5.4-OPD-MXFP8 \
          --data-parallel-size 16 \
          --host 0.0.0.0 \
          --port "$2" \
          --data-parallel-rank "$4" \
          --data-parallel-address "$5" \
          --data-parallel-rpc-port "$6" \
          --tensor-parallel-size "$7" \
          --distributed-executor-backend mp \
          --data-parallel-backend mp \
          --prefill-context-parallel-size 1 \
          --decode-context-parallel-size 1 \
          --pipeline-parallel-size 1 \
          --served-model-name glm54 \
          --enable-expert-parallel \
          --block-size 128 \
          --cp-kv-cache-interleave-size 128 \
          --quantization mxfp8 \
          --kv-cache-dtype fp8 \
          --max-model-len 135000 \
          --enable-chunked-prefill \
          --max-num-seqs 60 \
          --max-num-batched-tokens 360 \
          --skip-mm-profiling \
          --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}' \
          --gpu-memory-utilization 0.92 \
          --enable-auto-tool-choice --tool-call-parser glm47 --reasoning-parser glm47 \
          --limit-mm-per-prompt '{"image": 1, "video": 0}' \
          --speculative-config '{
            "num_speculative_tokens": 3,
            "method": "deepseek_mtp",
            "enforce_eager": false,
            "quantization": "mxfp8"
          }' \
          --kv-transfer-config '{
            "kv_connector": "MooncakeConnectorV2",
            "kv_role": "kv_consumer",
            "kv_port": 30800,
            "kv_connector_extra_config": {
              "use_layerwise": true,
              "prefill": {"dp_size": 2, "tp_size": 1, "pp_size": 1, "pcp_size": 8, "dcp_size": 1},
              "decode": {"dp_size": 16, "tp_size": 1, "pp_size": 1, "pcp_size": 1, "dcp_size": 1}
            }
          }' \
          --attention-config '{"indexer_kv_dtype": "mxfp8"}' \
          --profiler-config '{
            "profiler": "torch",
            "torch_profiler_dir": "/home/profiling/glm54",
            "torch_profiler_with_stack": false
          }' \
          --additional-config '{
            "ascend_fusion_config": {
              "fusion_ops_two_bank_mla": false,
              "fusion_ops_catlass_qsfa": true,
              "fusion_ops_catlass_qsmla_csa": true,
              "fusion_ops_catlass_qli": true
            },
            "finegrained_tp_config": {"lmhead_tensor_parallel_size": 8},
            "weight_nz_mode": 1,
            "enable_cpu_binding": "True",
            "ascend_compilation_config": {
              "enable_npugraph_ex": true,
              "enable_static_kernel": false,
              "enable_super_kernel": false
            },
            "recompute_scheduler_enable": "True",
            "multistream_overlap_shared_expert": "True",
            "enable_mlapo": true,
            "enable_shared_expert_dp": true
          }'
        ```

    5. Decode node 1 (DP ranks 8–15). Save as `run_135k_d1.sh`.

        ```shell
        #!/usr/bin/env bash

        source /root/.bashrc
        set -eo pipefail

        if (( $# != 9 )); then
          echo "Run this script with launch_online_dp.py." >&2
          exit 2
        fi
        if [[ "$3" != 16 || "$7" != 1 || "$8" != 1 || "$9" != 1 ]]; then
          echo "Decode requires DP16, TP1, PCP1 and PP1." >&2
          exit 2
        fi
        if (( $4 < 8 || $4 > 15 )); then
          echo "D1 requires global DP ranks 8-15." >&2
          exit 2
        fi

        ulimit -n 65535
        unset PYTHONPATH
        source /usr/local/Ascend/ascend-toolkit/set_env.sh
        source /usr/local/Ascend/cann-9.3.0/share/info/ascendnpu-ir/bin/set_env.sh
        source /usr/local/Ascend/nnal/atb/set_env.sh --cxx_abi=1

        custom_opp=/vllm-workspace/vllm-ascend/vllm_ascend/_cann_ops_custom/vendors/custom_transformer
        export ASCEND_CUSTOM_OPP_PATH="$custom_opp${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"

        pylib=$(/usr/local/python3.12.13/bin/python3 -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
        export LD_LIBRARY_PATH="$custom_opp/op_api/lib:$pylib/torch/lib:$pylib/torch_npu/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

        # Environment for 950DT products
        export PROMETHEUS_MULTIPROC_DIR=/dev/shm/vllm_metrics
        mkdir -p "$PROMETHEUS_MULTIPROC_DIR"

        export HCCL_DFS_CONFIG="task_exception:off,inconsistent_check:off"
        export VLLM_ASCEND_DP_ALLREDUCE_ON_NPU=1

        unset ftp_proxy https_proxy http_proxy all_proxy FTP_PROXY HTTPS_PROXY HTTP_PROXY ALL_PROXY
        unset HCCL_INTRA_ROCE_ENABLE

        nic_name="${NIC_NAME:-data0.3001}"
        local_ip="<D1_IP>"

        export HCCL_IF_IP="$local_ip"
        export GLOO_SOCKET_IFNAME="$nic_name"
        export TP_SOCKET_IFNAME="$nic_name"
        export HCCL_SOCKET_IFNAME="$nic_name"

        export HCCL_ALGO=level0:fullmesh

        export VLLM_RPC_TIMEOUT=3600000
        export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
        export HCCL_EXEC_TIMEOUT=1800
        export HCCL_CONNECT_TIMEOUT=1800
        export HCCL_BUFFSIZE=1800

        export OMP_PROC_BIND=false
        export OMP_NUM_THREADS=10
        export PYTORCH_NPU_ALLOC_CONF=pinned_mem_register:True

        export TASK_QUEUE_ENABLE=1

        run_id="$(date +%Y%m%d_%H%M%S)_dp$4"
        run="$PWD/$run_id"
        export ASCEND_PROCESS_LOG_PATH="$run/plog"
        mkdir -p "$ASCEND_PROCESS_LOG_PATH"

        export ASCEND_RT_VISIBLE_DEVICES="$1"
        export VLLM_USE_FASTOKENS=1
        export VLLM_DISABLE_COMPILE_CACHE=1
        export VLLM_USE_V2_MODEL_RUNNER=1
        export ASCEND_LOCAL_COMM_RES='{"version": "1.3"}'

        # GLM-5.4 Decode environment
        unset VLLM_CACHE_ROOT VLLM_PP_LAYER_PARTITION
        # Use the default KV cache layout.
        unset VLLM_KV_CACHE_LAYOUT

        export VLLM_WORKER_MULTIPROC_METHOD=spawn
        export VLLM_HOST_IP="$local_ip"
        export PYTHONUNBUFFERED=1
        export VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT=1800
        export QLI_V2_S1_FP32_QK=1
        export GLM54_PD_PAGEABLE_STAGING=1

        ulimit -l unlimited
        read -r nr_hugepages < /proc/sys/vm/nr_hugepages
        if (( nr_hugepages < 255000 )); then
          printf '255000\n' > /proc/sys/vm/nr_hugepages
        fi

        cd "$run"

        vllm serve /root/.cache/GLM-5.4-OPD-MXFP8 \
          --data-parallel-size 16 \
          --host 0.0.0.0 \
          --port "$2" \
          --data-parallel-rank "$4" \
          --data-parallel-address "$5" \
          --data-parallel-rpc-port "$6" \
          --tensor-parallel-size "$7" \
          --distributed-executor-backend mp \
          --data-parallel-backend mp \
          --prefill-context-parallel-size 1 \
          --decode-context-parallel-size 1 \
          --pipeline-parallel-size 1 \
          --served-model-name glm54 \
          --enable-expert-parallel \
          --block-size 128 \
          --cp-kv-cache-interleave-size 128 \
          --quantization mxfp8 \
          --kv-cache-dtype fp8 \
          --max-model-len 135000 \
          --enable-chunked-prefill \
          --max-num-seqs 60 \
          --max-num-batched-tokens 360 \
          --skip-mm-profiling \
          --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}' \
          --gpu-memory-utilization 0.92 \
          --enable-auto-tool-choice --tool-call-parser glm47 --reasoning-parser glm47 \
          --limit-mm-per-prompt '{"image": 1, "video": 0}' \
          --speculative-config '{
            "num_speculative_tokens": 3,
            "method": "deepseek_mtp",
            "enforce_eager": false,
            "quantization": "mxfp8"
          }' \
          --kv-transfer-config '{
            "kv_connector": "MooncakeConnectorV2",
            "kv_role": "kv_consumer",
            "kv_port": 30800,
            "kv_connector_extra_config": {
              "use_layerwise": true,
              "prefill": {"dp_size": 2, "tp_size": 1, "pp_size": 1, "pcp_size": 8, "dcp_size": 1},
              "decode": {"dp_size": 16, "tp_size": 1, "pp_size": 1, "pcp_size": 1, "dcp_size": 1}
            }
          }' \
          --attention-config '{"indexer_kv_dtype": "mxfp8"}' \
          --profiler-config '{
            "profiler": "torch",
            "torch_profiler_dir": "/home/profiling/glm54",
            "torch_profiler_with_stack": false
          }' \
          --additional-config '{
            "ascend_fusion_config": {
              "fusion_ops_two_bank_mla": false,
              "fusion_ops_catlass_qsfa": true,
              "fusion_ops_catlass_qsmla_csa": true,
              "fusion_ops_catlass_qli": true
            },
            "finegrained_tp_config": {"lmhead_tensor_parallel_size": 8},
            "weight_nz_mode": 1,
            "enable_cpu_binding": "True",
            "ascend_compilation_config": {
              "enable_npugraph_ex": true,
              "enable_static_kernel": false,
              "enable_super_kernel": false
            },
            "recompute_scheduler_enable": "True",
            "multistream_overlap_shared_expert": "True",
            "enable_mlapo": true,
            "enable_shared_expert_dp": true
          }'
        ```

    ###### Start the Engines

    Run each command in its own node's container from the directory containing
    the scripts. Replace the IP placeholders in both the scripts and the
    commands. Start all four nodes before waiting for the APIs to become ready.

    1. Prefill node 0 (DP rank 0)

        ```shell
        bash run_135k_p0.sh
        ```

    2. Prefill node 1 (DP rank 1, headless)

        ```shell
        bash run_135k_p1.sh
        ```

    3. Decode node 0 (DP ranks 0–7)

        ```shell
        D0_IP="<D0_IP>"
        python launch_online_dp.py \
            --script ./run_135k_d0.sh \
            --dp-size 16 --dp-size-local 8 --dp-rank-start 0 \
            --dp-address "$D0_IP" --dp-rpc-port 16600 \
            --tp-size 1 --pcp-size 1 --pp-size 1 --vllm-start-port 8000
        ```

    4. Decode node 1 (DP ranks 8–15)

        ```shell
        D0_IP="<D0_IP>"
        python launch_online_dp.py \
            --script ./run_135k_d1.sh \
            --dp-size 16 --dp-size-local 8 --dp-rank-start 8 \
            --dp-address "$D0_IP" --dp-rpc-port 16600 \
            --tp-size 1 --pcp-size 1 --pp-size 1 --vllm-start-port 8000
        ```

    ###### Start the Proxy

    Run the layerwise proxy on a separate host after P0 and all 16 Decode
    APIs are healthy. Use a proxy IP that both Decode nodes can reach for
    callbacks to `/v1/metaserver`. The proxy rejects `0.0.0.0`.
    P1 is headless, so register only P0 for Prefill.

    ```shell
    PROXY_IP="<PROXY_IP>"
    P0_IP="<P0_IP>"
    D0_IP="<D0_IP>"
    D1_IP="<D1_IP>"

    python /vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1/load_balance_proxy_layerwise_server_example.py \
        --host "$PROXY_IP" --port 8000 \
        --prefiller-hosts "$P0_IP" --prefiller-ports 8000 \
        --decoder-hosts "$D0_IP" "$D0_IP" "$D0_IP" "$D0_IP" \
            "$D0_IP" "$D0_IP" "$D0_IP" "$D0_IP" \
            "$D1_IP" "$D1_IP" "$D1_IP" "$D1_IP" \
            "$D1_IP" "$D1_IP" "$D1_IP" "$D1_IP" \
        --decoder-ports 8000 8001 8002 8003 8004 8005 8006 8007 \
            8000 8001 8002 8003 8004 8005 8006 8007
    ```

    **Key Parameter Descriptions — 950DT products**

    - Prefill uses one MTP token and up to 500 sequences. Decode uses three MTP tokens and up to 60 sequences per rank.
    - The Mooncake base KV ports are `29100` on Prefill and `30800` on Decode.
    - P0 hosts the API and coordinates Prefill on port `29564`. D0 coordinates Decode on port `16600`.

=== "A3 series"

    ##### A3 series {: #glm54-135k-a3 }

    ###### Topology and Prerequisites

    Run the 135K configuration on four A3 nodes with 16 devices each.
    Prefill uses DP2/TP1/PCP16. Decode uses DP32/TP1 with 16 ranks per node.
    The two DP groups have separate masters. Both use RPC port `29557`
    on their respective hosts.

    | Node | DP ranks | DP master | API endpoint |
    | --- | --- | --- | --- |
    | P0 | 0 | P0 | `<P0_API_IP>:18056` |
    | P1 | 1 | P0 | Headless |
    | D0 | 0–15 | D0 | `<D0_API_IP>:18057` |
    | D1 | 16–31 | D0 | Headless |

    This configuration uses a 135,000-token limit and Mooncake pull
    transfer. Requests can contain up to seven images. Keep the requested
    length within the same model limit on both roles.

    ###### Prepare the Scripts

    Replace the IP and interface placeholders in each script. Use P0's
    communication address on both Prefill nodes and D0's on both Decode
    nodes. Set the two API addresses to interfaces reachable from the proxy.

    1. Prefill node 0 (P0). Save as `run_a3_135k_p0.sh`.

        ```shell
        #!/usr/bin/env bash
        set -eo pipefail

        : "${MODEL_PATH:?Set MODEL_PATH to the INT8 checkpoint directory}"

        nic_name="<P0_NIC>"
        local_ip="<P0_IP>"
        node0_ip="<P0_IP>"

        export HCCL_IF_IP="$local_ip"
        export VLLM_HOST_IP="$local_ip"
        export GLOO_SOCKET_IFNAME="$nic_name"
        export TP_SOCKET_IFNAME="$nic_name"
        export HCCL_SOCKET_IFNAME="$nic_name"
        export HCCL_OP_EXPANSION_MODE=AIV
        export HCCL_BUFFSIZE=1024
        export HCCL_CONNECT_TIMEOUT=120
        export HCCL_EXEC_TIMEOUT=1200

        export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
        export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
        export VLLM_USE_V2_MODEL_RUNNER=1 VLLM_BATCH_INVARIANT=0
        export USE_LIBUV=0 OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
        export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

        vllm serve "$MODEL_PATH" \
          --host "<P0_API_IP>" \
          --port 18056 \
          --api-server-count 1 \
          --data-parallel-size 2 \
          --data-parallel-size-local 1 \
          --data-parallel-address "$node0_ip" \
          --data-parallel-rpc-port "${DP_RPC_PORT:-29557}" \
          --data-parallel-backend mp \
          --tensor-parallel-size 1 \
          --prefill-context-parallel-size 16 \
          --decode-context-parallel-size 1 \
          --distributed-executor-backend mp \
          --enable-expert-parallel \
          --served-model-name glm5.4 \
          --dtype bfloat16 \
          --kv-cache-dtype int8 \
          --safetensors-load-strategy prefetch \
          --limit-mm-per-prompt '{"image": 7, "video": 0}' \
          --max-num-seqs "${MAX_NUM_SEQS:-32}" \
          --max-model-len "${MAX_MODEL_LEN:-135000}" \
          --max-num-batched-tokens 16384 \
          --gpu-memory-utilization 0.95 \
          --encoder-cache-size 8192 \
          --attention-config '{"indexer_kv_dtype": "int8"}' \
          --additional-config '{"enable_fused_mc2": 2}' \
          --block-size 128 \
          --cp-kv-cache-interleave-size 128 \
          --enable-chunked-prefill \
          --enable-prefix-caching \
          --mm-encoder-tp-mode data \
          --enforce-eager \
          --speculative-config '{
            "num_speculative_tokens": 1,
            "method": "mtp",
            "enforce_eager": true,
            "quantization": "ascend"
          }' \
          --kv-transfer-config '{
            "kv_connector": "MooncakeConnectorV2",
            "kv_role": "kv_producer",
            "engine_id": "0",
            "kv_port": "30100",
            "kv_connector_extra_config": {
              "prefill": {"dp_size": 2, "tp_size": 1, "pcp_size": 16},
              "decode": {"dp_size": 32, "tp_size": 1, "pcp_size": 1}
            }
          }'
        ```

    2. Prefill node 1 (P1). Save as `run_a3_135k_p1.sh`.

        ```shell
        #!/usr/bin/env bash
        set -eo pipefail

        : "${MODEL_PATH:?Set MODEL_PATH to the INT8 checkpoint directory}"

        nic_name="<P1_NIC>"
        local_ip="<P1_IP>"
        node0_ip="<P0_IP>"

        export HCCL_IF_IP="$local_ip"
        export VLLM_HOST_IP="$local_ip"
        export GLOO_SOCKET_IFNAME="$nic_name"
        export TP_SOCKET_IFNAME="$nic_name"
        export HCCL_SOCKET_IFNAME="$nic_name"
        export HCCL_OP_EXPANSION_MODE=AIV
        export HCCL_BUFFSIZE=1024
        export HCCL_CONNECT_TIMEOUT=120
        export HCCL_EXEC_TIMEOUT=1200

        export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
        export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
        export VLLM_USE_V2_MODEL_RUNNER=1 VLLM_BATCH_INVARIANT=0
        export USE_LIBUV=0 OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
        export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

        vllm serve "$MODEL_PATH" \
          --headless \
          --data-parallel-start-rank 1 \
          --data-parallel-size 2 \
          --data-parallel-size-local 1 \
          --data-parallel-address "$node0_ip" \
          --data-parallel-rpc-port "${DP_RPC_PORT:-29557}" \
          --data-parallel-backend mp \
          --tensor-parallel-size 1 \
          --prefill-context-parallel-size 16 \
          --decode-context-parallel-size 1 \
          --distributed-executor-backend mp \
          --enable-expert-parallel \
          --served-model-name glm5.4 \
          --dtype bfloat16 \
          --kv-cache-dtype int8 \
          --safetensors-load-strategy prefetch \
          --limit-mm-per-prompt '{"image": 7, "video": 0}' \
          --max-num-seqs "${MAX_NUM_SEQS:-32}" \
          --max-model-len "${MAX_MODEL_LEN:-135000}" \
          --max-num-batched-tokens 16384 \
          --gpu-memory-utilization 0.95 \
          --encoder-cache-size 8192 \
          --attention-config '{"indexer_kv_dtype": "int8"}' \
          --additional-config '{"enable_fused_mc2": 2}' \
          --block-size 128 \
          --cp-kv-cache-interleave-size 128 \
          --enable-chunked-prefill \
          --enable-prefix-caching \
          --mm-encoder-tp-mode data \
          --enforce-eager \
          --speculative-config '{
            "num_speculative_tokens": 1,
            "method": "mtp",
            "enforce_eager": true,
            "quantization": "ascend"
          }' \
          --kv-transfer-config '{
            "kv_connector": "MooncakeConnectorV2",
            "kv_role": "kv_producer",
            "engine_id": "0",
            "kv_port": "30100",
            "kv_connector_extra_config": {
              "prefill": {"dp_size": 2, "tp_size": 1, "pcp_size": 16},
              "decode": {"dp_size": 32, "tp_size": 1, "pcp_size": 1}
            }
          }'
        ```

    3. Decode node 0 (D0). Save as `run_a3_135k_d0.sh`.

        ```shell
        #!/usr/bin/env bash
        set -eo pipefail

        : "${MODEL_PATH:?Set MODEL_PATH to the INT8 checkpoint directory}"

        nic_name="<D0_NIC>"
        local_ip="<D0_IP>"
        node0_ip="<D0_IP>"

        export HCCL_IF_IP="$local_ip"
        export VLLM_HOST_IP="$local_ip"
        export GLOO_SOCKET_IFNAME="$nic_name"
        export TP_SOCKET_IFNAME="$nic_name"
        export HCCL_SOCKET_IFNAME="$nic_name"
        export HCCL_OP_EXPANSION_MODE=AIV
        export HCCL_BUFFSIZE=1024
        export HCCL_CONNECT_TIMEOUT=120
        export HCCL_EXEC_TIMEOUT=1200

        export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
        export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
        export VLLM_USE_V2_MODEL_RUNNER=1 VLLM_BATCH_INVARIANT=0
        export USE_LIBUV=0 OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
        export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

        vllm serve "$MODEL_PATH" \
          --host "<D0_API_IP>" \
          --port 18057 \
          --api-server-count 1 \
          --data-parallel-size 32 \
          --data-parallel-size-local 16 \
          --data-parallel-address "$node0_ip" \
          --data-parallel-rpc-port "${DP_RPC_PORT:-29557}" \
          --data-parallel-backend mp \
          --tensor-parallel-size 1 \
          --prefill-context-parallel-size 1 \
          --decode-context-parallel-size 1 \
          --distributed-executor-backend mp \
          --enable-expert-parallel \
          --served-model-name glm5.4 \
          --dtype bfloat16 \
          --kv-cache-dtype int8 \
          --safetensors-load-strategy prefetch \
          --limit-mm-per-prompt '{
            "image": 7,
            "video": {"count": 0, "allow_embeds": false}
          }' \
          --max-num-seqs "${MAX_NUM_SEQS:-24}" \
          --max-model-len "${MAX_MODEL_LEN:-135000}" \
          --max-num-batched-tokens 144 \
          --gpu-memory-utilization 0.94 \
          --block-size 128 \
          --cp-kv-cache-interleave-size 128 \
          --enable-chunked-prefill \
          --enable-prefix-caching \
          --mm-encoder-tp-mode data \
          --attention-config '{"indexer_kv_dtype": "int8"}' \
          --additional-config '{
            "scheduler_config": {"recompute_scheduler_enable": true},
            "finegrained_tp_config": {"lmhead_tensor_parallel_size": 8},
            "enable_fused_mc2": 0,
            "multistream_overlap_shared_expert": true
          }' \
          --compilation-config '{"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"}' \
          --speculative-config '{
            "num_speculative_tokens": 5,
            "method": "mtp",
            "enforce_eager": false,
            "quantization": "ascend"
          }' \
          --kv-transfer-config '{
            "kv_connector": "MooncakeConnectorV2",
            "kv_role": "kv_consumer",
            "engine_id": "1",
            "kv_port": "30800",
            "kv_connector_extra_config": {
              "prefill": {"dp_size": 2, "tp_size": 1, "pcp_size": 16},
              "decode": {"dp_size": 32, "tp_size": 1, "pcp_size": 1}
            }
          }'
        ```

    4. Decode node 1 (D1). Save as `run_a3_135k_d1.sh`.

        ```shell
        #!/usr/bin/env bash
        set -eo pipefail

        : "${MODEL_PATH:?Set MODEL_PATH to the INT8 checkpoint directory}"

        nic_name="<D1_NIC>"
        local_ip="<D1_IP>"
        node0_ip="<D0_IP>"

        export HCCL_IF_IP="$local_ip"
        export VLLM_HOST_IP="$local_ip"
        export GLOO_SOCKET_IFNAME="$nic_name"
        export TP_SOCKET_IFNAME="$nic_name"
        export HCCL_SOCKET_IFNAME="$nic_name"
        export HCCL_OP_EXPANSION_MODE=AIV
        export HCCL_BUFFSIZE=1024
        export HCCL_CONNECT_TIMEOUT=120
        export HCCL_EXEC_TIMEOUT=1200

        export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
        export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
        export VLLM_USE_V2_MODEL_RUNNER=1 VLLM_BATCH_INVARIANT=0
        export USE_LIBUV=0 OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
        export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

        vllm serve "$MODEL_PATH" \
          --headless \
          --data-parallel-start-rank 16 \
          --data-parallel-size 32 \
          --data-parallel-size-local 16 \
          --data-parallel-address "$node0_ip" \
          --data-parallel-rpc-port "${DP_RPC_PORT:-29557}" \
          --data-parallel-backend mp \
          --tensor-parallel-size 1 \
          --prefill-context-parallel-size 1 \
          --decode-context-parallel-size 1 \
          --distributed-executor-backend mp \
          --enable-expert-parallel \
          --served-model-name glm5.4 \
          --dtype bfloat16 \
          --kv-cache-dtype int8 \
          --safetensors-load-strategy prefetch \
          --limit-mm-per-prompt '{
            "image": 7,
            "video": {"count": 0, "allow_embeds": false}
          }' \
          --max-num-seqs "${MAX_NUM_SEQS:-24}" \
          --max-model-len "${MAX_MODEL_LEN:-135000}" \
          --max-num-batched-tokens 144 \
          --gpu-memory-utilization 0.94 \
          --block-size 128 \
          --cp-kv-cache-interleave-size 128 \
          --enable-chunked-prefill \
          --enable-prefix-caching \
          --mm-encoder-tp-mode data \
          --attention-config '{"indexer_kv_dtype": "int8"}' \
          --additional-config '{
            "scheduler_config": {"recompute_scheduler_enable": true},
            "finegrained_tp_config": {"lmhead_tensor_parallel_size": 8},
            "enable_fused_mc2": 0,
            "multistream_overlap_shared_expert": true
          }' \
          --compilation-config '{"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"}' \
          --speculative-config '{
            "num_speculative_tokens": 5,
            "method": "mtp",
            "enforce_eager": false,
            "quantization": "ascend"
          }' \
          --kv-transfer-config '{
            "kv_connector": "MooncakeConnectorV2",
            "kv_role": "kv_consumer",
            "engine_id": "1",
            "kv_port": "30800",
            "kv_connector_extra_config": {
              "prefill": {"dp_size": 2, "tp_size": 1, "pcp_size": 16},
              "decode": {"dp_size": 32, "tp_size": 1, "pcp_size": 1}
            }
          }'
        ```

    ###### Start the Engines

    Run one command per node in separate containers. The built-in vLLM
    launcher starts all local ranks via `--data-parallel-size-local`.
    Start all four nodes before waiting for P0 and D0 to become healthy.

    1. Prefill node 0 (P0)

        ```shell
        export MODEL_PATH=/root/.cache/GLM-5-1119-Provider-int8
        bash run_a3_135k_p0.sh
        ```

    2. Prefill node 1 (P1)

        ```shell
        export MODEL_PATH=/root/.cache/GLM-5-1119-Provider-int8
        bash run_a3_135k_p1.sh
        ```

    3. Decode node 0 (D0)

        ```shell
        export MODEL_PATH=/root/.cache/GLM-5-1119-Provider-int8
        bash run_a3_135k_d0.sh
        ```

    4. Decode node 1 (D1)

        ```shell
        export MODEL_PATH=/root/.cache/GLM-5-1119-Provider-int8
        bash run_a3_135k_d1.sh
        ```

    ###### Start the Proxy

    Run the pull-mode proxy on a separate host. Register the P0 and D0 APIs only.

    ```shell
    PROXY_IP="<PROXY_IP>"
    P0_API_IP="<P0_API_IP>"
    D0_API_IP="<D0_API_IP>"

    python /vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py \
        --host "$PROXY_IP" --port 8000 \
        --prefiller-hosts "$P0_API_IP" --prefiller-ports 18056 \
        --decoder-hosts "$D0_API_IP" --decoder-ports 18057
    ```

    **Key Parameter Descriptions — A3 series**

    - Prefill uses one MTP token and up to 32 sequences. Decode uses five MTP tokens and up to 24 sequences per engine.
    - The Mooncake base KV ports are `30100` on Prefill and `30800` on Decode.
    - Each role uses INT8 KV cache and an INT8 indexer.

#### 5.1.4 MemCache KV Cache Pool Deployment {: #514-memcache-kv-cache-pool-deployment }

The 135K configuration transfers KV cache directly between Prefill and
Decode. The [1M configuration](#52-1m-context-configuration) includes
the MemCache setup and pooled Prefill scripts.

### 5.2 1M Context Configuration {: #52-1m-context-configuration }

=== "950DT products"

    #### 950DT products {: #glm54-1m-950dt }

    ##### Topology and Prerequisites

    The 1M configuration spans four eight-device nodes. P0 and P1 form one
    DP2/PCP8 Prefill group. D0 and D1 form one DP16 Decode group. Each role
    uses a maximum model length of 1,048,576 tokens.

    Prefill combines `MooncakeConnectorV2` with `AscendStoreConnector` for
    layerwise transfer and MemCache storage. Decode places `HiSparseConnector`
    before `MooncakeConnectorV2` and allocates a 60 GiB host pool per rank.
    Budget 480 GiB per Decode node for these eight pools alone.

    ##### Prepare MemCache

    Replace `<META_SERVICE_IP>` in both files with the address of the metadata
    host. Use the same metadata and configuration store endpoints on every
    node. Start the metadata service and the MemCache pool before Prefill.

    Use the following `mmc-local.conf` for the local service.

    ```ini
    ock.mmc.log_level = info

    ock.mmc.meta_service_url = tcp://<META_SERVICE_IP>:39100
    ock.mmc.local_service.config_store_url = tcp://<META_SERVICE_IP>:39101

    ock.mmc.local_service.world_size = 256
    ock.mmc.local_service.protocol = device_urma
    ock.mmc.local_service.dram.size = 64GB
    ock.mmc.local_service.max.dram.size = 1024GB
    ock.mmc.local_service.storage.enabled = false
    ```

    Use the following `mmc-meta.conf` for the metadata service.

    ```ini
    ock.mmc.meta_service_url = tcp://<META_SERVICE_IP>:39100
    ock.mmc.meta_service.config_store_url = tcp://<META_SERVICE_IP>:39101
    ock.mmc.meta_service.metrics_url = http://<META_SERVICE_IP>:39102
    ock.mmc.meta.ha.enable = false
    ock.mmc.log_level = info
    ```

    On P0 and P1, set `MMC_LOCAL_CONFIG_PATH` to the absolute path of
    `mmc-local.conf` inside the container. Both nodes use `device_urma`.

    ##### Prepare the Scripts

    1. Save the [Decode launcher](#glm54-dp-launcher) from Section 5.1.3 as `launch_online_dp.py` on D0 and D1.

    2. Prefill node 0 (DP rank 0). Save as `run_1m_p0.sh`.

        ```shell
        #!/usr/bin/env bash
        set -eo pipefail
        ulimit -n 65535

        local_ip="<P0_IP>"
        nic_name="${NIC_NAME:-data0.3001}"

        export MMC_LOCAL_CONFIG_PATH="${MMC_LOCAL_CONFIG_PATH:?Set the absolute path to mmc-local.conf}"
        unset PYTHONPATH
        source /usr/local/Ascend/ascend-toolkit/set_env.sh
        source /usr/local/Ascend/cann-9.3.0/share/info/ascendnpu-ir/bin/set_env.sh
        source /usr/local/Ascend/nnal/atb/set_env.sh --cxx_abi=1

        custom_opp=/vllm-workspace/vllm-ascend/vllm_ascend/_cann_ops_custom/vendors/custom_transformer
        export ASCEND_CUSTOM_OPP_PATH="$custom_opp${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"

        pylib=$(/usr/local/python3.12.13/bin/python3 -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
        export LD_LIBRARY_PATH="$custom_opp/op_api/lib:$pylib/torch/lib:$pylib/torch_npu/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

        unset http_proxy https_proxy ftp_proxy all_proxy HTTP_PROXY HTTPS_PROXY FTP_PROXY ALL_PROXY
        unset VLLM_CACHE_ROOT VLLM_KV_CACHE_LAYOUT HCCL_INTRA_ROCE_ENABLE VLLM_PP_LAYER_PARTITION

        export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
        export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_USE_V2_MODEL_RUNNER=1
        export VLLM_HOST_IP="$local_ip" HCCL_IF_IP="$local_ip"
        export GLOO_SOCKET_IFNAME="$nic_name"
        export TP_SOCKET_IFNAME="$nic_name"
        export HCCL_SOCKET_IFNAME="$nic_name"
        export HCCL_OP_EXPANSION_MODE=AIV HCCL_BUFFSIZE=1024
        export HCCL_CONNECT_TIMEOUT=1800 HCCL_EXEC_TIMEOUT=3600
        export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=4200 OMP_NUM_THREADS=1
        export ASCEND_LOCAL_COMM_RES='{"version": "1.3"}'
        export PYTHONUNBUFFERED=1
        export VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT=1800
        export QLI_V2_S1_FP32_QK=1
        export GLM54_PD_PAGEABLE_STAGING=1

        export PROMETHEUS_MULTIPROC_DIR=/dev/shm/vllm_metrics
        mkdir -p "$PROMETHEUS_MULTIPROC_DIR"

        dir="$PWD/$(date +%Y%m%d_%H%M%S)/plog"
        mkdir -p "$dir"
        export ASCEND_PROCESS_LOG_PATH="$dir"

        vllm serve /root/.cache/GLM-5.4-OPD-MXFP8 \
          --served-model-name glm54 --api-server-count 1 --host 0.0.0.0 --port 8000 \
          --distributed-executor-backend mp --data-parallel-backend mp \
          --data-parallel-size 2 --data-parallel-size-local 1 \
          --data-parallel-address "$local_ip" --data-parallel-rpc-port 29564 \
          --tensor-parallel-size 1 --prefill-context-parallel-size 8 --decode-context-parallel-size 1 \
          --pipeline-parallel-size 1 --enable-expert-parallel \
          --block-size 128 --cp-kv-cache-interleave-size 128 \
          --quantization mxfp8 --kv-cache-dtype fp8 --attention_config.indexer_kv_dtype mxfp8 \
          --max-model-len 1048576 --enable-chunked-prefill \
          --max-num-seqs 32 --max-num-batched-tokens 16384 --skip-mm-profiling --enforce-eager \
          --gpu-memory-utilization 0.9 --enable-prefix-caching \
          --enable-auto-tool-choice --tool-call-parser glm47 --reasoning-parser glm47 \
          --limit-mm-per-prompt '{"image": 1, "video": 0}' \
          --speculative-config '{
            "num_speculative_tokens": 1,
            "method": "deepseek_mtp",
            "enforce_eager": false,
            "quantization": "mxfp8"
          }' \
          --kv-transfer-config '{
            "kv_connector": "MultiConnector",
            "kv_role": "kv_producer",
            "engine_id": "glm54-1m-p0",
            "kv_port": 30100,
            "kv_load_failure_policy": "fail",
            "kv_connector_extra_config": {
              "connectors": [
                {
                  "kv_connector": "MooncakeConnectorV2",
                  "kv_role": "kv_producer",
                  "kv_port": 29100,
                  "kv_connector_extra_config": {
                    "transfer_backend": "memfabric",
                    "memfabric_transfer_protocol": "device_urma",
                    "use_layerwise": true,
                    "prefill": {"dp_size": 2, "pp_size": 1, "pcp_size": 8, "dcp_size": 1, "tp_size": 1},
                    "decode": {"dp_size": 16, "pp_size": 1, "pcp_size": 1, "dcp_size": 1, "tp_size": 1}
                  }
                },
                {
                  "kv_connector": "AscendStoreConnector",
                  "kv_role": "kv_producer",
                  "kv_connector_extra_config": {
                    "backend": "memcache",
                    "lookup_rpc_port": "1550",
                    "use_layerwise": true,
                    "layerwise_num_shared_buffers": 4,
                    "layerwise_prefetch_layers": 3,
                    "layerwise_independent_layers": [0]
                  }
                }
              ]
            }
          }' \
          --additional-config '{
            "ascend_fusion_config": {
              "fusion_ops_two_bank_mla": false,
              "fusion_ops_catlass_qsfa": true,
              "fusion_ops_catlass_qsmla_csa": true,
              "fusion_ops_catlass_qli": true
            },
            "enable_cpu_binding": "True",
            "enable_flashcomm1": true,
            "enable_fused_mc2": 3,
            "megamoe_backend": "cann",
            "enable_pcp_o_proj_weight_sharding": false,
            "multistream_overlap_shared_expert": false,
            "enable_shared_expert_dp": true
          }'
        ```

    3. Prefill node 1 (DP rank 1, headless). Save as `run_1m_p1.sh`.

        ```shell
        #!/usr/bin/env bash
        set -eo pipefail
        ulimit -n 65535

        local_ip="<P1_IP>"
        nic_name="${NIC_NAME:-data0.3001}"

        export MMC_LOCAL_CONFIG_PATH="${MMC_LOCAL_CONFIG_PATH:?Set the absolute path to mmc-local.conf}"
        unset PYTHONPATH
        source /usr/local/Ascend/ascend-toolkit/set_env.sh
        source /usr/local/Ascend/cann-9.3.0/share/info/ascendnpu-ir/bin/set_env.sh
        source /usr/local/Ascend/nnal/atb/set_env.sh --cxx_abi=1

        custom_opp=/vllm-workspace/vllm-ascend/vllm_ascend/_cann_ops_custom/vendors/custom_transformer
        export ASCEND_CUSTOM_OPP_PATH="$custom_opp${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"

        pylib=$(/usr/local/python3.12.13/bin/python3 -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
        export LD_LIBRARY_PATH="$custom_opp/op_api/lib:$pylib/torch/lib:$pylib/torch_npu/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

        unset http_proxy https_proxy ftp_proxy all_proxy HTTP_PROXY HTTPS_PROXY FTP_PROXY ALL_PROXY
        unset VLLM_CACHE_ROOT VLLM_KV_CACHE_LAYOUT HCCL_INTRA_ROCE_ENABLE VLLM_PP_LAYER_PARTITION

        export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
        export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_USE_V2_MODEL_RUNNER=1
        export VLLM_HOST_IP="$local_ip" HCCL_IF_IP="$local_ip"
        export GLOO_SOCKET_IFNAME="$nic_name"
        export TP_SOCKET_IFNAME="$nic_name"
        export HCCL_SOCKET_IFNAME="$nic_name"
        export HCCL_OP_EXPANSION_MODE=AIV HCCL_BUFFSIZE=1024
        export HCCL_CONNECT_TIMEOUT=1800 HCCL_EXEC_TIMEOUT=3600
        export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=4200 OMP_NUM_THREADS=1
        export ASCEND_LOCAL_COMM_RES='{"version": "1.3"}'
        export PYTHONUNBUFFERED=1
        export VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT=1800
        export QLI_V2_S1_FP32_QK=1
        export GLM54_PD_PAGEABLE_STAGING=1

        export PROMETHEUS_MULTIPROC_DIR=/dev/shm/vllm_metrics
        mkdir -p "$PROMETHEUS_MULTIPROC_DIR"

        dir="$PWD/$(date +%Y%m%d_%H%M%S)/plog"
        mkdir -p "$dir"
        export ASCEND_PROCESS_LOG_PATH="$dir"

        vllm serve /root/.cache/GLM-5.4-OPD-MXFP8 \
          --served-model-name glm54 --headless --data-parallel-start-rank 1 --host 0.0.0.0 --port 8000 \
          --distributed-executor-backend mp --data-parallel-backend mp \
          --data-parallel-size 2 --data-parallel-size-local 1 \
          --data-parallel-address "<P0_IP>" --data-parallel-rpc-port 29564 \
          --tensor-parallel-size 1 --prefill-context-parallel-size 8 --decode-context-parallel-size 1 \
          --pipeline-parallel-size 1 --enable-expert-parallel \
          --block-size 128 --cp-kv-cache-interleave-size 128 \
          --quantization mxfp8 --kv-cache-dtype fp8 --attention_config.indexer_kv_dtype mxfp8 \
          --max-model-len 1048576 --enable-chunked-prefill \
          --max-num-seqs 32 --max-num-batched-tokens 16384 --skip-mm-profiling --enforce-eager \
          --gpu-memory-utilization 0.9 --enable-prefix-caching \
          --enable-auto-tool-choice --tool-call-parser glm47 --reasoning-parser glm47 \
          --limit-mm-per-prompt '{"image": 1, "video": 0}' \
          --speculative-config '{
            "num_speculative_tokens": 1,
            "method": "deepseek_mtp",
            "enforce_eager": false,
            "quantization": "mxfp8"
          }' \
          --kv-transfer-config '{
            "kv_connector": "MultiConnector",
            "kv_role": "kv_producer",
            "engine_id": "glm54-1m-p1",
            "kv_port": 30100,
            "kv_load_failure_policy": "fail",
            "kv_connector_extra_config": {
              "connectors": [
                {
                  "kv_connector": "MooncakeConnectorV2",
                  "kv_role": "kv_producer",
                  "kv_port": 29100,
                  "kv_connector_extra_config": {
                    "transfer_backend": "memfabric",
                    "memfabric_transfer_protocol": "device_urma",
                    "use_layerwise": true,
                    "prefill": {"dp_size": 2, "pp_size": 1, "pcp_size": 8, "dcp_size": 1, "tp_size": 1},
                    "decode": {"dp_size": 16, "pp_size": 1, "pcp_size": 1, "dcp_size": 1, "tp_size": 1}
                  }
                },
                {
                  "kv_connector": "AscendStoreConnector",
                  "kv_role": "kv_producer",
                  "kv_connector_extra_config": {
                    "backend": "memcache",
                    "lookup_rpc_port": "1550",
                    "use_layerwise": true,
                    "layerwise_num_shared_buffers": 4,
                    "layerwise_prefetch_layers": 3,
                    "layerwise_independent_layers": [0]
                  }
                }
              ]
            }
          }' \
          --additional-config '{
            "ascend_fusion_config": {
              "fusion_ops_two_bank_mla": false,
              "fusion_ops_catlass_qsfa": true,
              "fusion_ops_catlass_qsmla_csa": true,
              "fusion_ops_catlass_qli": true
            },
            "enable_cpu_binding": "True",
            "enable_flashcomm1": true,
            "enable_fused_mc2": 3,
            "megamoe_backend": "cann",
            "enable_pcp_o_proj_weight_sharding": false,
            "multistream_overlap_shared_expert": false,
            "enable_shared_expert_dp": true
          }'
        ```

    4. Decode node 0 (DP ranks 0–7). Save as `run_1m_d0.sh`.

        ```shell
        #!/usr/bin/env bash

        source /root/.bashrc
        set -eo pipefail

        if (( $# != 9 )); then
          echo "Run this script with launch_online_dp.py." >&2
          exit 2
        fi
        if [[ "$3" != 16 || "$7" != 1 || "$8" != 1 || "$9" != 1 ]]; then
          echo "Decode requires DP16, TP1, PCP1 and PP1." >&2
          exit 2
        fi
        if (( $4 < 0 || $4 > 7 )); then
          echo "D0 requires global DP ranks 0-7." >&2
          exit 2
        fi

        ulimit -n 65535
        unset PYTHONPATH
        source /usr/local/Ascend/ascend-toolkit/set_env.sh
        source /usr/local/Ascend/cann-9.3.0/share/info/ascendnpu-ir/bin/set_env.sh
        source /usr/local/Ascend/nnal/atb/set_env.sh --cxx_abi=1

        custom_opp=/vllm-workspace/vllm-ascend/vllm_ascend/_cann_ops_custom/vendors/custom_transformer
        export ASCEND_CUSTOM_OPP_PATH="$custom_opp${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"

        pylib=$(/usr/local/python3.12.13/bin/python3 -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
        export LD_LIBRARY_PATH="$custom_opp/op_api/lib:$pylib/torch/lib:$pylib/torch_npu/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

        # Environment for 950DT products
        export PROMETHEUS_MULTIPROC_DIR=/dev/shm/vllm_metrics
        mkdir -p "$PROMETHEUS_MULTIPROC_DIR"

        export HCCL_DFS_CONFIG="task_exception:off,inconsistent_check:off"
        export VLLM_ASCEND_DP_ALLREDUCE_ON_NPU=1

        unset ftp_proxy https_proxy http_proxy all_proxy FTP_PROXY HTTPS_PROXY HTTP_PROXY ALL_PROXY
        unset HCCL_INTRA_ROCE_ENABLE

        nic_name="${NIC_NAME:-data0.3001}"
        local_ip="<D0_IP>"

        export HCCL_IF_IP="$local_ip"
        export GLOO_SOCKET_IFNAME="$nic_name"
        export TP_SOCKET_IFNAME="$nic_name"
        export HCCL_SOCKET_IFNAME="$nic_name"

        export HCCL_ALGO=level0:fullmesh

        export VLLM_RPC_TIMEOUT=3600000
        export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
        export HCCL_EXEC_TIMEOUT=1800
        export HCCL_CONNECT_TIMEOUT=1800
        export HCCL_BUFFSIZE=1800

        export OMP_PROC_BIND=false
        export OMP_NUM_THREADS=10
        export PYTORCH_NPU_ALLOC_CONF=pinned_mem_register:True

        export TASK_QUEUE_ENABLE=1

        run_id="$(date +%Y%m%d_%H%M%S)_dp$4"
        run="$PWD/$run_id"
        export ASCEND_PROCESS_LOG_PATH="$run/plog"
        mkdir -p "$ASCEND_PROCESS_LOG_PATH"

        export ASCEND_RT_VISIBLE_DEVICES="$1"
        export VLLM_USE_FASTOKENS=1
        export VLLM_DISABLE_COMPILE_CACHE=1
        export VLLM_USE_V2_MODEL_RUNNER=1
        export ASCEND_LOCAL_COMM_RES='{"version": "1.3"}'

        # GLM-5.4 Decode environment
        unset VLLM_CACHE_ROOT VLLM_PP_LAYER_PARTITION
        # Use the default KV cache layout.
        unset VLLM_KV_CACHE_LAYOUT

        export VLLM_WORKER_MULTIPROC_METHOD=spawn
        export VLLM_HOST_IP="$local_ip"
        export PYTHONUNBUFFERED=1
        export VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT=1800
        export QLI_V2_S1_FP32_QK=1
        export GLM54_PD_PAGEABLE_STAGING=1

        ulimit -l unlimited
        read -r nr_hugepages < /proc/sys/vm/nr_hugepages
        if (( nr_hugepages < 255000 )); then
          printf '255000\n' > /proc/sys/vm/nr_hugepages
        fi

        cd "$run"

        vllm serve /root/.cache/GLM-5.4-OPD-MXFP8 \
          --data-parallel-size 16 \
          --host 0.0.0.0 \
          --port "$2" \
          --data-parallel-rank "$4" \
          --data-parallel-address "$5" \
          --data-parallel-rpc-port "$6" \
          --tensor-parallel-size "$7" \
          --distributed-executor-backend mp \
          --data-parallel-backend mp \
          --prefill-context-parallel-size 1 \
          --decode-context-parallel-size 1 \
          --pipeline-parallel-size 1 \
          --served-model-name glm54 \
          --enable-expert-parallel \
          --block-size 128 \
          --cp-kv-cache-interleave-size 128 \
          --quantization mxfp8 \
          --kv-cache-dtype fp8 \
          --max-model-len 1048576 \
          --enable-chunked-prefill \
          --max-num-seqs 60 \
          --max-num-batched-tokens 360 \
          --skip-mm-profiling \
          --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}' \
          --gpu-memory-utilization 0.92 \
          --enable-auto-tool-choice --tool-call-parser glm47 --reasoning-parser glm47 \
          --limit-mm-per-prompt '{"image": 1, "video": 0}' \
          --speculative-config '{
            "num_speculative_tokens": 5,
            "method": "deepseek_mtp",
            "enforce_eager": false,
            "quantization": "mxfp8"
          }' \
          --kv-transfer-config '{
            "kv_connector": "MultiConnector",
            "kv_role": "kv_consumer",
            "kv_port": 30800,
            "kv_connector_extra_config": {
              "connectors": [
                {
                  "kv_connector": "HiSparseConnector",
                  "kv_role": "kv_consumer",
                  "kv_connector_extra_config": {"host_pool_gib": 60, "tp_shared_pool": false}
                },
                {
                  "kv_connector": "MooncakeConnectorV2",
                  "kv_role": "kv_consumer",
                  "kv_port": 30800,
                  "kv_connector_extra_config": {
                    "transfer_backend": "memfabric",
                    "memfabric_transfer_protocol": "device_urma",
                    "use_layerwise": true,
                    "prefill": {"dp_size": 2, "tp_size": 1, "pp_size": 1, "pcp_size": 8, "dcp_size": 1},
                    "decode": {"dp_size": 16, "tp_size": 1, "pp_size": 1, "pcp_size": 1, "dcp_size": 1}
                  }
                }
              ]
            }
          }' \
          --attention-config '{
            "indexer_kv_dtype": "mxfp8",
            "hisparse_config": {"eager_host_mirror": true}
          }' \
          --additional-config '{
            "ascend_fusion_config": {
              "fusion_ops_two_bank_mla": false,
              "fusion_ops_catlass_qsfa": true,
              "fusion_ops_catlass_qsmla_csa": true,
              "fusion_ops_catlass_qli": true
            },
            "finegrained_tp_config": {"lmhead_tensor_parallel_size": 8},
            "weight_nz_mode": 1,
            "enable_cpu_binding": "True",
            "ascend_compilation_config": {
              "enable_npugraph_ex": true,
              "enable_static_kernel": false,
              "enable_super_kernel": false
            },
            "recompute_scheduler_enable": "True",
            "multistream_overlap_shared_expert": "True",
            "enable_mlapo": true,
            "enable_shared_expert_dp": true
          }'
        ```

    5. Decode node 1 (DP ranks 8–15). Save as `run_1m_d1.sh`.

        ```shell
        #!/usr/bin/env bash

        source /root/.bashrc
        set -eo pipefail

        if (( $# != 9 )); then
          echo "Run this script with launch_online_dp.py." >&2
          exit 2
        fi
        if [[ "$3" != 16 || "$7" != 1 || "$8" != 1 || "$9" != 1 ]]; then
          echo "Decode requires DP16, TP1, PCP1 and PP1." >&2
          exit 2
        fi
        if (( $4 < 8 || $4 > 15 )); then
          echo "D1 requires global DP ranks 8-15." >&2
          exit 2
        fi

        ulimit -n 65535
        unset PYTHONPATH
        source /usr/local/Ascend/ascend-toolkit/set_env.sh
        source /usr/local/Ascend/cann-9.3.0/share/info/ascendnpu-ir/bin/set_env.sh
        source /usr/local/Ascend/nnal/atb/set_env.sh --cxx_abi=1

        custom_opp=/vllm-workspace/vllm-ascend/vllm_ascend/_cann_ops_custom/vendors/custom_transformer
        export ASCEND_CUSTOM_OPP_PATH="$custom_opp${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"

        pylib=$(/usr/local/python3.12.13/bin/python3 -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
        export LD_LIBRARY_PATH="$custom_opp/op_api/lib:$pylib/torch/lib:$pylib/torch_npu/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

        # Environment for 950DT products
        export PROMETHEUS_MULTIPROC_DIR=/dev/shm/vllm_metrics
        mkdir -p "$PROMETHEUS_MULTIPROC_DIR"

        export HCCL_DFS_CONFIG="task_exception:off,inconsistent_check:off"
        export VLLM_ASCEND_DP_ALLREDUCE_ON_NPU=1

        unset ftp_proxy https_proxy http_proxy all_proxy FTP_PROXY HTTPS_PROXY HTTP_PROXY ALL_PROXY
        unset HCCL_INTRA_ROCE_ENABLE

        nic_name="${NIC_NAME:-data0.3001}"
        local_ip="<D1_IP>"

        export HCCL_IF_IP="$local_ip"
        export GLOO_SOCKET_IFNAME="$nic_name"
        export TP_SOCKET_IFNAME="$nic_name"
        export HCCL_SOCKET_IFNAME="$nic_name"

        export HCCL_ALGO=level0:fullmesh

        export VLLM_RPC_TIMEOUT=3600000
        export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
        export HCCL_EXEC_TIMEOUT=1800
        export HCCL_CONNECT_TIMEOUT=1800
        export HCCL_BUFFSIZE=1800

        export OMP_PROC_BIND=false
        export OMP_NUM_THREADS=10
        export PYTORCH_NPU_ALLOC_CONF=pinned_mem_register:True

        export TASK_QUEUE_ENABLE=1

        run_id="$(date +%Y%m%d_%H%M%S)_dp$4"
        run="$PWD/$run_id"
        export ASCEND_PROCESS_LOG_PATH="$run/plog"
        mkdir -p "$ASCEND_PROCESS_LOG_PATH"

        export ASCEND_RT_VISIBLE_DEVICES="$1"
        export VLLM_USE_FASTOKENS=1
        export VLLM_DISABLE_COMPILE_CACHE=1
        export VLLM_USE_V2_MODEL_RUNNER=1
        export ASCEND_LOCAL_COMM_RES='{"version": "1.3"}'

        # GLM-5.4 Decode environment
        unset VLLM_CACHE_ROOT VLLM_PP_LAYER_PARTITION
        # Use the default KV cache layout.
        unset VLLM_KV_CACHE_LAYOUT

        export VLLM_WORKER_MULTIPROC_METHOD=spawn
        export VLLM_HOST_IP="$local_ip"
        export PYTHONUNBUFFERED=1
        export VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT=1800
        export QLI_V2_S1_FP32_QK=1
        export GLM54_PD_PAGEABLE_STAGING=1

        ulimit -l unlimited
        read -r nr_hugepages < /proc/sys/vm/nr_hugepages
        if (( nr_hugepages < 255000 )); then
          printf '255000\n' > /proc/sys/vm/nr_hugepages
        fi

        cd "$run"

        vllm serve /root/.cache/GLM-5.4-OPD-MXFP8 \
          --data-parallel-size 16 \
          --host 0.0.0.0 \
          --port "$2" \
          --data-parallel-rank "$4" \
          --data-parallel-address "$5" \
          --data-parallel-rpc-port "$6" \
          --tensor-parallel-size "$7" \
          --distributed-executor-backend mp \
          --data-parallel-backend mp \
          --prefill-context-parallel-size 1 \
          --decode-context-parallel-size 1 \
          --pipeline-parallel-size 1 \
          --served-model-name glm54 \
          --enable-expert-parallel \
          --block-size 128 \
          --cp-kv-cache-interleave-size 128 \
          --quantization mxfp8 \
          --kv-cache-dtype fp8 \
          --max-model-len 1048576 \
          --enable-chunked-prefill \
          --max-num-seqs 60 \
          --max-num-batched-tokens 360 \
          --skip-mm-profiling \
          --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}' \
          --gpu-memory-utilization 0.92 \
          --enable-auto-tool-choice --tool-call-parser glm47 --reasoning-parser glm47 \
          --limit-mm-per-prompt '{"image": 1, "video": 0}' \
          --speculative-config '{
            "num_speculative_tokens": 5,
            "method": "deepseek_mtp",
            "enforce_eager": false,
            "quantization": "mxfp8"
          }' \
          --kv-transfer-config '{
            "kv_connector": "MultiConnector",
            "kv_role": "kv_consumer",
            "kv_port": 30800,
            "kv_connector_extra_config": {
              "connectors": [
                {
                  "kv_connector": "HiSparseConnector",
                  "kv_role": "kv_consumer",
                  "kv_connector_extra_config": {"host_pool_gib": 60, "tp_shared_pool": false}
                },
                {
                  "kv_connector": "MooncakeConnectorV2",
                  "kv_role": "kv_consumer",
                  "kv_port": 30800,
                  "kv_connector_extra_config": {
                    "transfer_backend": "memfabric",
                    "memfabric_transfer_protocol": "device_urma",
                    "use_layerwise": true,
                    "prefill": {"dp_size": 2, "tp_size": 1, "pp_size": 1, "pcp_size": 8, "dcp_size": 1},
                    "decode": {"dp_size": 16, "tp_size": 1, "pp_size": 1, "pcp_size": 1, "dcp_size": 1}
                  }
                }
              ]
            }
          }' \
          --attention-config '{
            "indexer_kv_dtype": "mxfp8",
            "hisparse_config": {"eager_host_mirror": true}
          }' \
          --additional-config '{
            "ascend_fusion_config": {
              "fusion_ops_two_bank_mla": false,
              "fusion_ops_catlass_qsfa": true,
              "fusion_ops_catlass_qsmla_csa": true,
              "fusion_ops_catlass_qli": true
            },
            "finegrained_tp_config": {"lmhead_tensor_parallel_size": 8},
            "weight_nz_mode": 1,
            "enable_cpu_binding": "True",
            "ascend_compilation_config": {
              "enable_npugraph_ex": true,
              "enable_static_kernel": false,
              "enable_super_kernel": false
            },
            "recompute_scheduler_enable": "True",
            "multistream_overlap_shared_expert": "True",
            "enable_mlapo": true,
            "enable_shared_expert_dp": true
          }'
        ```

    ##### Start the Engines

    Run each command in its own node's container from the directory containing
    the scripts. Replace the IP placeholders in both the scripts and the
    commands. Start all four nodes before waiting for the APIs to become ready.

    1. Prefill node 0 (DP rank 0)

        ```shell
        export MMC_LOCAL_CONFIG_PATH="<ABSOLUTE_PATH_TO_MMC_LOCAL_CONF>"
        bash run_1m_p0.sh
        ```

    2. Prefill node 1 (DP rank 1, headless)

        ```shell
        export MMC_LOCAL_CONFIG_PATH="<ABSOLUTE_PATH_TO_MMC_LOCAL_CONF>"
        bash run_1m_p1.sh
        ```

    3. Decode node 0 (DP ranks 0–7)

        ```shell
        D0_IP="<D0_IP>"
        python launch_online_dp.py \
            --script ./run_1m_d0.sh \
            --dp-size 16 --dp-size-local 8 --dp-rank-start 0 \
            --dp-address "$D0_IP" --dp-rpc-port 16600 \
            --tp-size 1 --pcp-size 1 --pp-size 1 --vllm-start-port 8000
        ```

    4. Decode node 1 (DP ranks 8–15)

        ```shell
        D0_IP="<D0_IP>"
        python launch_online_dp.py \
            --script ./run_1m_d1.sh \
            --dp-size 16 --dp-size-local 8 --dp-rank-start 8 \
            --dp-address "$D0_IP" --dp-rpc-port 16600 \
            --tp-size 1 --pcp-size 1 --pp-size 1 --vllm-start-port 8000
        ```

    ##### Start the Proxy

    Run the layerwise proxy on a separate host after P0 and all 16 Decode
    APIs are healthy. Use a proxy IP that both Decode nodes can reach for
    callbacks to `/v1/metaserver`. The proxy rejects `0.0.0.0`.
    P1 is headless, so register only P0 for Prefill.

    ```shell
    PROXY_IP="<PROXY_IP>"
    P0_IP="<P0_IP>"
    D0_IP="<D0_IP>"
    D1_IP="<D1_IP>"

    python /vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1/load_balance_proxy_layerwise_server_example.py \
        --host "$PROXY_IP" --port 8000 \
        --prefiller-hosts "$P0_IP" --prefiller-ports 8000 \
        --decoder-hosts "$D0_IP" "$D0_IP" "$D0_IP" "$D0_IP" \
            "$D0_IP" "$D0_IP" "$D0_IP" "$D0_IP" \
            "$D1_IP" "$D1_IP" "$D1_IP" "$D1_IP" \
            "$D1_IP" "$D1_IP" "$D1_IP" "$D1_IP" \
        --decoder-ports 8000 8001 8002 8003 8004 8005 8006 8007 \
            8000 8001 8002 8003 8004 8005 8006 8007
    ```

    **Key Parameter Descriptions — 950DT products**

    - Prefill uses one MTP token and up to 32 sequences. Decode uses five MTP tokens and up to 60 sequences per rank.
    - The Mooncake base KV ports are `29100` on Prefill and `30800` on Decode. The outer Prefill `MultiConnector` uses `30100`.
    - MemCache uses port `39100` for metadata, `39101` for the configuration store and `39102` for metrics. The Prefill lookup RPC port is `1550`.

=== "A3 series"

    #### A3 series {: #glm54-1m-a3 }

    ##### Topology and Prerequisites

    Run the 1M configuration on four A3 nodes with 16 devices each.
    Prefill uses DP2/TP1/PCP16. Decode uses DP32/TP1 with 16 ranks per node.
    The two DP groups have separate masters. Both use RPC port `29557`
    on their respective hosts.

    | Node | DP ranks | DP master | API endpoint |
    | --- | --- | --- | --- |
    | P0 | 0 | P0 | `<P0_API_IP>:18056` |
    | P1 | 1 | P0 | Headless |
    | D0 | 0–15 | D0 | `<D0_API_IP>:18057` |
    | D1 | 16–31 | D0 | Headless |

    This text-only configuration uses a 1,048,576-token limit. Prefill
    combines Mooncake and Ascend Store. Decode places HiSparse before
    Mooncake. Both roles use MemFabric `sdma` for layerwise KV transfer.

    The Decode scripts enable profiling and `VLLM_SERVER_DEV_MODE`.
    Use an isolated test network and make each node's profiler directory
    writable before startup.

    ##### Prepare MemCache

    Follow the [A3 MemCache setup](../../user_guide/feature_guide/kv_cache_pool_ascend_store.md#scenario-2-memcache-backend).
    Start the metadata service and pool. On P0 and P1, point
    `MMC_LOCAL_CONFIG_PATH` at the local client configuration for the same
    pool. Use the A3 client configuration for this deployment. The
    `device_urma` example applies only to 950DT products.

    ##### Prepare the Scripts

    Replace the IP and interface placeholders in each script. Use P0's
    communication address on both Prefill nodes and D0's on both Decode
    nodes. Set the two API addresses to interfaces reachable from the proxy.

    1. Prefill node 0 (P0). Save as `run_a3_1m_p0.sh`.

        ```shell
        #!/usr/bin/env bash
        set -eo pipefail

        : "${MODEL_PATH:?Set MODEL_PATH to the INT8 checkpoint directory}"
        : "${MMC_LOCAL_CONFIG_PATH:?Set the path to mmc-local.conf}"
        if [[ ! -r "$MMC_LOCAL_CONFIG_PATH" ]]; then
          echo "Cannot read $MMC_LOCAL_CONFIG_PATH" >&2
          exit 1
        fi

        nic_name="<P0_NIC>"
        local_ip="<P0_IP>"
        node0_ip="<P0_IP>"

        export HCCL_IF_IP="$local_ip" VLLM_HOST_IP="$local_ip"
        export GLOO_SOCKET_IFNAME="$nic_name" TP_SOCKET_IFNAME="$nic_name" HCCL_SOCKET_IFNAME="$nic_name"
        export ASCEND_ENABLE_USE_FABRIC_MEM=1 GLM54_PD_PAGEABLE_STAGING=1
        export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True,pin_memory_expandable_segments:True
        export VLLM_ENGINE_READY_TIMEOUT_S=1800 VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=4200
        export VLLM_USE_V2_MODEL_RUNNER=1
        export HCCL_OP_EXPANSION_MODE=AIV HCCL_BUFFSIZE=1024 HCCL_CONNECT_TIMEOUT=120 HCCL_EXEC_TIMEOUT=1200
        export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
        export OMP_NUM_THREADS=1

        vllm serve "$MODEL_PATH" \
          --host "<P0_API_IP>" \
          --port 18056 \
          --api-server-count 1 \
          --data-parallel-size 2 \
          --data-parallel-size-local 1 \
          --data-parallel-address "$node0_ip" \
          --data-parallel-rpc-port 29557 \
          --data-parallel-backend mp \
          --tensor-parallel-size 1 \
          --prefill-context-parallel-size 16 \
          --decode-context-parallel-size 1 \
          --distributed-executor-backend mp \
          --enable-expert-parallel \
          --served-model-name glm5.4 \
          --dtype bfloat16 \
          --kv-cache-dtype int8 \
          --attention-config '{"indexer_kv_dtype": "int8"}' \
          --safetensors-load-strategy prefetch \
          --language-model-only \
          --max-num-seqs 32 \
          --max-model-len 1048576 \
          --max-num-batched-tokens 16384 \
          --gpu-memory-utilization 0.95 \
          --additional-config '{"enable_fused_mc2": 2}' \
          --block-size 128 \
          --cp-kv-cache-interleave-size 128 \
          --enable-chunked-prefill \
          --enable-prefix-caching \
          --enforce-eager \
          --speculative-config '{
            "num_speculative_tokens": 1,
            "method": "mtp",
            "enforce_eager": true,
            "quantization": "ascend"
          }' \
          --kv-transfer-config '{
            "kv_connector": "MultiConnector",
            "kv_role": "kv_producer",
            "engine_id": "0",
            "kv_port": "30100",
            "kv_load_failure_policy": "fail",
            "kv_connector_extra_config": {
              "connectors": [
                {
                  "kv_connector": "MooncakeConnectorV2",
                  "kv_role": "kv_producer",
                  "kv_port": "30100",
                  "kv_connector_extra_config": {
                    "prefill": {"dp_size": 2, "tp_size": 1, "pcp_size": 16},
                    "decode": {"dp_size": 32, "tp_size": 1, "pcp_size": 1},
                    "transfer_backend": "memfabric",
                    "memfabric_transfer_protocol": "sdma",
                    "use_layerwise": true
                  }
                },
                {
                  "kv_connector": "AscendStoreConnector",
                  "kv_role": "kv_producer",
                  "kv_connector_extra_config": {
                    "backend": "memcache",
                    "use_layerwise": true,
                    "enable_lookup": true,
                    "lookup_rpc_port": "0",
                    "layerwise_num_shared_buffers": 4,
                    "layerwise_independent_layers": [0],
                    "layerwise_prefetch_layers": 3
                  }
                }
              ]
            }
          }'
        ```

    2. Prefill node 1 (P1). Save as `run_a3_1m_p1.sh`.

        ```shell
        #!/usr/bin/env bash
        set -eo pipefail

        : "${MODEL_PATH:?Set MODEL_PATH to the INT8 checkpoint directory}"
        : "${MMC_LOCAL_CONFIG_PATH:?Set the path to mmc-local.conf}"
        if [[ ! -r "$MMC_LOCAL_CONFIG_PATH" ]]; then
          echo "Cannot read $MMC_LOCAL_CONFIG_PATH" >&2
          exit 1
        fi

        nic_name="<P1_NIC>"
        local_ip="<P1_IP>"
        node0_ip="<P0_IP>"

        export HCCL_IF_IP="$local_ip" VLLM_HOST_IP="$local_ip"
        export GLOO_SOCKET_IFNAME="$nic_name" TP_SOCKET_IFNAME="$nic_name" HCCL_SOCKET_IFNAME="$nic_name"
        export ASCEND_ENABLE_USE_FABRIC_MEM=1 GLM54_PD_PAGEABLE_STAGING=1
        export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True,pin_memory_expandable_segments:True
        export VLLM_ENGINE_READY_TIMEOUT_S=1800 VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=4200
        export VLLM_USE_V2_MODEL_RUNNER=1
        export HCCL_OP_EXPANSION_MODE=AIV HCCL_BUFFSIZE=1024 HCCL_CONNECT_TIMEOUT=120 HCCL_EXEC_TIMEOUT=1200
        export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
        export OMP_NUM_THREADS=1

        vllm serve "$MODEL_PATH" \
          --headless \
          --data-parallel-start-rank 1 \
          --data-parallel-size 2 \
          --data-parallel-size-local 1 \
          --data-parallel-address "$node0_ip" \
          --data-parallel-rpc-port 29557 \
          --data-parallel-backend mp \
          --tensor-parallel-size 1 \
          --prefill-context-parallel-size 16 \
          --decode-context-parallel-size 1 \
          --distributed-executor-backend mp \
          --enable-expert-parallel \
          --served-model-name glm5.4 \
          --dtype bfloat16 \
          --kv-cache-dtype int8 \
          --attention-config '{"indexer_kv_dtype": "int8"}' \
          --safetensors-load-strategy prefetch \
          --language-model-only \
          --max-num-seqs 32 \
          --max-model-len 1048576 \
          --max-num-batched-tokens 16384 \
          --gpu-memory-utilization 0.95 \
          --additional-config '{"enable_fused_mc2": 2}' \
          --block-size 128 \
          --cp-kv-cache-interleave-size 128 \
          --enable-chunked-prefill \
          --enable-prefix-caching \
          --enforce-eager \
          --speculative-config '{
            "num_speculative_tokens": 1,
            "method": "mtp",
            "enforce_eager": true,
            "quantization": "ascend"
          }' \
          --kv-transfer-config '{
            "kv_connector": "MultiConnector",
            "kv_role": "kv_producer",
            "engine_id": "0",
            "kv_port": "30100",
            "kv_load_failure_policy": "fail",
            "kv_connector_extra_config": {
              "connectors": [
                {
                  "kv_connector": "MooncakeConnectorV2",
                  "kv_role": "kv_producer",
                  "kv_port": "30100",
                  "kv_connector_extra_config": {
                    "prefill": {"dp_size": 2, "tp_size": 1, "pcp_size": 16},
                    "decode": {"dp_size": 32, "tp_size": 1, "pcp_size": 1},
                    "transfer_backend": "memfabric",
                    "memfabric_transfer_protocol": "sdma",
                    "use_layerwise": true
                  }
                },
                {
                  "kv_connector": "AscendStoreConnector",
                  "kv_role": "kv_producer",
                  "kv_connector_extra_config": {
                    "backend": "memcache",
                    "use_layerwise": true,
                    "enable_lookup": true,
                    "lookup_rpc_port": "0",
                    "layerwise_num_shared_buffers": 4,
                    "layerwise_independent_layers": [0],
                    "layerwise_prefetch_layers": 3
                  }
                }
              ]
            }
          }'
        ```

    3. Decode node 0 (D0). Save as `run_a3_1m_d0.sh`.

        ```shell
        #!/usr/bin/env bash
        set -eo pipefail

        : "${MODEL_PATH:?Set MODEL_PATH to the INT8 checkpoint directory}"

        nic_name="<D0_NIC>"
        local_ip="<D0_IP>"
        node0_ip="<D0_IP>"

        export HCCL_IF_IP="$local_ip" VLLM_HOST_IP="$local_ip"
        export GLOO_SOCKET_IFNAME="$nic_name" TP_SOCKET_IFNAME="$nic_name" HCCL_SOCKET_IFNAME="$nic_name"
        export ASCEND_ENABLE_USE_FABRIC_MEM=1 GLM54_PD_PAGEABLE_STAGING=1
        export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True,pin_memory_expandable_segments:True
        export VLLM_ENGINE_READY_TIMEOUT_S=1800 VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=4200
        export VLLM_USE_V2_MODEL_RUNNER=1
        export HCCL_OP_EXPANSION_MODE=AIV HCCL_BUFFSIZE=1024 HCCL_CONNECT_TIMEOUT=120 HCCL_EXEC_TIMEOUT=1200
        export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
        export OMP_NUM_THREADS=1
        export VLLM_ASCEND_HISPARSE_QSMLA_LOGICAL_INDICES=1
        export VLLM_SERVER_DEV_MODE=1

        vllm serve "$MODEL_PATH" \
          --host "<D0_API_IP>" \
          --port 18057 \
          --api-server-count 1 \
          --data-parallel-size 32 \
          --data-parallel-size-local 16 \
          --data-parallel-address "$node0_ip" \
          --data-parallel-rpc-port 29557 \
          --data-parallel-backend mp \
          --tensor-parallel-size 1 \
          --prefill-context-parallel-size 1 \
          --decode-context-parallel-size 1 \
          --distributed-executor-backend mp \
          --enable-expert-parallel \
          --served-model-name glm5.4 \
          --dtype bfloat16 \
          --kv-cache-dtype int8 \
          --safetensors-load-strategy prefetch \
          --language-model-only \
          --max-num-seqs 24 \
          --max-model-len 1048576 \
          --max-num-batched-tokens 144 \
          --gpu-memory-utilization 0.94 \
          --block-size 128 \
          --cp-kv-cache-interleave-size 128 \
          --enable-chunked-prefill \
          --enable-prefix-caching \
          --enable-auto-tool-choice \
          --tool-call-parser glm47 \
          --reasoning-parser glm47 \
          --compilation-config '{"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"}' \
          --per-request-spec-decode-metrics detailed \
          --speculative-config '{
            "num_speculative_tokens": 5,
            "method": "mtp",
            "enforce_eager": false,
            "quantization": "ascend"
          }' \
          --additional-config '{
            "scheduler_config": {"recompute_scheduler_enable": true},
            "finegrained_tp_config": {"lmhead_tensor_parallel_size": 8},
            "enable_fused_mc2": 0,
            "multistream_overlap_shared_expert": true
          }' \
          --attention-config '{
            "indexer_kv_dtype": "int8",
            "hisparse_config": {"device_buffer_size": 14336, "eager_host_mirror": true}
          }' \
          --profiler-config '{
            "profiler": "torch",
            "torch_profiler_dir": "/opt/hisparse-qsmla/runs/1m-kvoffload-hisparse/d0/profile",
            "torch_profiler_with_stack": false,
            "ignore_frontend": true
          }' \
          --kv-transfer-config '{
            "kv_connector": "MultiConnector",
            "kv_role": "kv_consumer",
            "engine_id": "1",
            "kv_port": "30800",
            "kv_connector_extra_config": {
              "connectors": [
                {
                  "kv_connector": "HiSparseConnector",
                  "kv_role": "kv_consumer",
                  "kv_connector_extra_config": {"transfer_backend": "memfabric", "host_pool_gib": 56, "tp_shared_pool": true}
                },
                {
                  "kv_connector": "MooncakeConnectorV2",
                  "kv_role": "kv_consumer",
                  "kv_port": "30800",
                  "kv_connector_extra_config": {
                    "prefill": {"dp_size": 2, "tp_size": 1, "pcp_size": 16},
                    "decode": {"dp_size": 32, "tp_size": 1, "pcp_size": 1},
                    "transfer_backend": "memfabric",
                    "memfabric_transfer_protocol": "sdma",
                    "use_layerwise": true
                  }
                }
              ]
            }
          }'
        ```

    4. Decode node 1 (D1). Save as `run_a3_1m_d1.sh`.

        ```shell
        #!/usr/bin/env bash
        set -eo pipefail

        : "${MODEL_PATH:?Set MODEL_PATH to the INT8 checkpoint directory}"

        nic_name="<D1_NIC>"
        local_ip="<D1_IP>"
        node0_ip="<D0_IP>"

        export HCCL_IF_IP="$local_ip" VLLM_HOST_IP="$local_ip"
        export GLOO_SOCKET_IFNAME="$nic_name" TP_SOCKET_IFNAME="$nic_name" HCCL_SOCKET_IFNAME="$nic_name"
        export ASCEND_ENABLE_USE_FABRIC_MEM=1 GLM54_PD_PAGEABLE_STAGING=1
        export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True,pin_memory_expandable_segments:True
        export VLLM_ENGINE_READY_TIMEOUT_S=1800 VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=4200
        export VLLM_USE_V2_MODEL_RUNNER=1
        export HCCL_OP_EXPANSION_MODE=AIV HCCL_BUFFSIZE=1024 HCCL_CONNECT_TIMEOUT=120 HCCL_EXEC_TIMEOUT=1200
        export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
        export OMP_NUM_THREADS=1
        export VLLM_ASCEND_HISPARSE_QSMLA_LOGICAL_INDICES=1
        export VLLM_SERVER_DEV_MODE=1

        vllm serve "$MODEL_PATH" \
          --headless \
          --data-parallel-start-rank 16 \
          --data-parallel-size 32 \
          --data-parallel-size-local 16 \
          --data-parallel-address "$node0_ip" \
          --data-parallel-rpc-port 29557 \
          --data-parallel-backend mp \
          --tensor-parallel-size 1 \
          --prefill-context-parallel-size 1 \
          --decode-context-parallel-size 1 \
          --distributed-executor-backend mp \
          --enable-expert-parallel \
          --served-model-name glm5.4 \
          --dtype bfloat16 \
          --kv-cache-dtype int8 \
          --safetensors-load-strategy prefetch \
          --language-model-only \
          --max-num-seqs 24 \
          --max-model-len 1048576 \
          --max-num-batched-tokens 144 \
          --gpu-memory-utilization 0.94 \
          --block-size 128 \
          --cp-kv-cache-interleave-size 128 \
          --enable-chunked-prefill \
          --enable-prefix-caching \
          --enable-auto-tool-choice \
          --tool-call-parser glm47 \
          --reasoning-parser glm47 \
          --compilation-config '{"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"}' \
          --per-request-spec-decode-metrics detailed \
          --speculative-config '{
            "num_speculative_tokens": 5,
            "method": "mtp",
            "enforce_eager": false,
            "quantization": "ascend"
          }' \
          --additional-config '{
            "scheduler_config": {"recompute_scheduler_enable": true},
            "finegrained_tp_config": {"lmhead_tensor_parallel_size": 8},
            "enable_fused_mc2": 0,
            "multistream_overlap_shared_expert": true
          }' \
          --attention-config '{
            "indexer_kv_dtype": "int8",
            "hisparse_config": {"device_buffer_size": 14336, "eager_host_mirror": true}
          }' \
          --profiler-config '{
            "profiler": "torch",
            "torch_profiler_dir": "/opt/hisparse-qsmla/runs/1m-kvoffload-hisparse/d1/profile",
            "torch_profiler_with_stack": false,
            "ignore_frontend": true
          }' \
          --kv-transfer-config '{
            "kv_connector": "MultiConnector",
            "kv_role": "kv_consumer",
            "engine_id": "1",
            "kv_port": "30800",
            "kv_connector_extra_config": {
              "connectors": [
                {
                  "kv_connector": "HiSparseConnector",
                  "kv_role": "kv_consumer",
                  "kv_connector_extra_config": {"transfer_backend": "memfabric", "host_pool_gib": 56, "tp_shared_pool": true}
                },
                {
                  "kv_connector": "MooncakeConnectorV2",
                  "kv_role": "kv_consumer",
                  "kv_port": "30800",
                  "kv_connector_extra_config": {
                    "prefill": {"dp_size": 2, "tp_size": 1, "pcp_size": 16},
                    "decode": {"dp_size": 32, "tp_size": 1, "pcp_size": 1},
                    "transfer_backend": "memfabric",
                    "memfabric_transfer_protocol": "sdma",
                    "use_layerwise": true
                  }
                }
              ]
            }
          }'
        ```

    ##### Start the Engines

    Run one command per node in separate containers. The built-in vLLM
    launcher starts all local ranks via `--data-parallel-size-local`.
    Start all four nodes before waiting for P0 and D0 to become healthy.

    1. Prefill node 0 (P0)

        ```shell
        export MODEL_PATH=/root/.cache/GLM-5-1119-Provider-int8
        export MMC_LOCAL_CONFIG_PATH="<ABSOLUTE_PATH_TO_MMC_LOCAL_CONF>"
        bash run_a3_1m_p0.sh
        ```

    2. Prefill node 1 (P1)

        ```shell
        export MODEL_PATH=/root/.cache/GLM-5-1119-Provider-int8
        export MMC_LOCAL_CONFIG_PATH="<ABSOLUTE_PATH_TO_MMC_LOCAL_CONF>"
        bash run_a3_1m_p1.sh
        ```

    3. Decode node 0 (D0)

        ```shell
        export MODEL_PATH=/root/.cache/GLM-5-1119-Provider-int8
        bash run_a3_1m_d0.sh
        ```

    4. Decode node 1 (D1)

        ```shell
        export MODEL_PATH=/root/.cache/GLM-5-1119-Provider-int8
        bash run_a3_1m_d1.sh
        ```

    ##### Start the Proxy

    Run the layerwise proxy on a separate host. D0 and D1 must be able to
    reach `<PROXY_IP>:8000/v1/metaserver`. Register the P0 and D0 APIs only.

    ```shell
    PROXY_IP="<PROXY_IP>"
    P0_API_IP="<P0_API_IP>"
    D0_API_IP="<D0_API_IP>"

    python /vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1/load_balance_proxy_layerwise_server_example.py \
        --host "$PROXY_IP" --port 8000 \
        --prefiller-hosts "$P0_API_IP" --prefiller-ports 18056 \
        --decoder-hosts "$D0_API_IP" --decoder-ports 18057
    ```

    **Key Parameter Descriptions — A3 series**

    - Prefill uses one MTP token and up to 32 sequences. Decode uses five MTP tokens and up to 24 sequences per engine.
    - The Mooncake base KV ports are `30100` on Prefill and `30800` on Decode.
    - Each role uses INT8 KV cache and an INT8 indexer. Decode sets `device_buffer_size` to `14336` and `host_pool_gib` to `56`.

## 6 Functional Verification {: #6-functional-verification }

Send a completion request to the proxy for your platform.

=== "950DT products"

    ```shell
    BASE_URL="http://<PROXY_IP>:8000"
    curl --fail-with-body -sS -i "$BASE_URL/v1/completions" \
        -H "Content-Type: application/json" \
        -d '{
            "model": "glm54",
            "prompt": "The future of AI is",
            "max_tokens": 50,
            "temperature": 0
        }'
    ```

=== "A3 series"

    ```shell
    BASE_URL="http://<PROXY_IP>:8000"
    curl --fail-with-body -sS -i "$BASE_URL/v1/completions" \
        -H "Content-Type: application/json" \
        -d '{
            "model": "glm5.4",
            "prompt": "The future of AI is",
            "max_tokens": 50,
            "temperature": 0
        }'
    ```

Check for HTTP 200, generated text in `choices[0].text` and token counts
in `usage`. Check the Prefill and Decode logs for successful KV transfer.
For 1M pooling on either platform, repeat a prompt with the same prefix and inspect the
MemCache write and subsequent lookup results separately.

## 7 Accuracy Evaluation

### 7.1 Using AISBench

Follow [Using AISBench](../../developer_guide/evaluation/using_ais_bench.md)
and point the client at the proxy. Use `glm5.4` on A3 and `glm54` on 950DT products.

### 7.2 GLM-5.4 PD Reference

Evaluate the 135K and 1M deployments separately. Keep the dataset split,
sample count and generation settings fixed when comparing runs.
No GLM-5.4 accuracy scores are reported for these configurations.

### 7.3 Validation Records for A3 and 950DT products

Record the platform, checkpoint revision, image digest, vLLM and vLLM Ascend commits,
context length, dataset, sample count and score for each run. Include the
MemCache and HiSparse settings for the 1M case.

## 8 Performance Evaluation

### 8.1 Using AISBench

Use the [AISBench performance evaluation procedure](../../developer_guide/evaluation/using_ais_bench.md#execute-performance-evaluation).
Record input length, output length, concurrency and prefix reuse for each run.

### 8.2 Using vLLM Benchmark

Run `vllm bench serve` against the proxy on port `8000`. Set the served
model name to `glm5.4` on A3 or `glm54` on 950DT products. Use the same
request distribution across runs and report time to first token,
inter-token latency and throughput separately for each configuration.

## 9 Performance Tuning

### 9.1 Recommended Configurations {: #91-detailed-node-configuration }

The table summarizes the [deployment scripts](#5-online-service-deployment).
Sequence and batched-token limits apply to each engine.

| Platform | Context | Role | DP | PCP | Max sequences | Batched tokens | Memory utilization | MTP tokens |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 950DT products | 135K | Prefill | 2 | 8 | 500 | 16,384 | 0.95 | 1 |
| 950DT products | 135K | Decode | 16 | 1 | 60 | 360 | 0.92 | 3 |
| 950DT products | 1M | Prefill | 2 | 8 | 32 | 16,384 | 0.90 | 1 |
| 950DT products | 1M | Decode | 16 | 1 | 60 | 360 | 0.92 | 5 |
| A3 | 135K | Prefill | 2 | 16 | 32 | 16,384 | 0.95 | 1 |
| A3 | 135K | Decode | 32 | 1 | 24 | 144 | 0.94 | 5 |
| A3 | 1M | Prefill | 2 | 16 | 32 | 16,384 | 0.95 | 1 |
| A3 | 1M | Decode | 32 | 1 | 24 | 144 | 0.94 | 5 |

### 9.2 Tuning Guidelines {: #92-performance-workloads }

Reserve room for generated tokens within the 135,000 or 1,048,576 token
limit. Measure cold and repeated prefixes separately. For the 1M
configuration, monitor host memory on D0 and D1 alongside device memory.

### 9.3 TurboQuant KV Cache for GLM-5.4

Both configurations for 950DT products use `--kv-cache-dtype fp8` and an MXFP8
indexer. The A3 examples use INT8 for both. None of these configurations uses TurboQuant.

## 10 FAQ

For common installation issues, see the [public FAQs](../../faqs.md).

### Q: Which BIOS version does HiSparse require on A3?

The [A3 1M HiSparse configuration](#glm54-1m-a3) requires a BIOS version
later than 32.85. On BIOS 32.85 or earlier, use Decode Context Parallelism
(DCP) without HiSparse to support a 1M context.

### Q: How do I enable function calling for GLM-5.4?

The scripts for 950DT products and the A3 1M Decode scripts set
`--enable-auto-tool-choice`, `--tool-call-parser glm47` and
`--reasoning-parser glm47`.

### Q: Which quantization settings match the GLM-5.4 checkpoint?

On A3, use the INT8 checkpoint with INT8 KV cache and indexer. On 950DT products,
use `--quantization mxfp8` for the GLM-5.4-OPD-MXFP8 checkpoint. The KV
cache uses FP8 and the indexer uses MXFP8 on both Prefill and Decode.

### Q: Can thinking be disabled for GLM-5.4?

The examples do not establish whether the checkpoints support disabling thinking.
