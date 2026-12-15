# GLM-5.4

## 1 Introduction

This guide describes Prefill-Decode (PD) disaggregation for GLM-5.4 on the
Jiguang (极光) A5 platform. Both configurations use the GLM-5.4-OPD-MXFP8
checkpoint. Choose the same context length for Prefill and Decode.

| Configuration | Maximum model length | Prefill | Decode |
| --- | ---: | --- | --- |
| [135K](#glm54-135k) | 135,000 | Mooncake | Mooncake |
| [1M](#glm54-1m) | 1,048,576 | Mooncake and MemCache | HiSparse and Mooncake |

## 2 Supported Features

Both configurations use MXFP8 weights, FP8 KV cache, an MXFP8 indexer,
expert parallelism and multi-token prediction (MTP). The tool call and
reasoning parsers both use `glm47`.

| Role | DP | TP | PP | PCP | DCP | Execution mode | Batched tokens |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| Prefill | 2 | 1 | 1 | 8 | 1 | Eager | 16,384 |
| Decode | 16 | 1 | 1 | 1 | 1 | `FULL_DECODE_ONLY` | 360 |

## 3 Prerequisites

### 3.1 Model Weight

Make the checkpoint available at `/mnt/weight/GLM-5.4-OPD-MXFP8` on every
node. If you use another path, update the container mount and the
`vllm serve` command in each role script.

### 3.2 Multi-node Communication

Use `ifconfig -a` and `route -n` to identify the local address and interface
for communication between nodes. Prepare `/etc/hccl_rootinfo.json` and
`/etc/hixlep/` on the hosts before starting the containers.

The Decode scripts raise the locked memory limit and request at least
255,000 huge pages. Check the host's huge page size and available memory
before running them. The huge page setting applies to the whole host.

## 4 Installation

### 4.1 Start the Container

Run the following command on each Jiguang node. Set `ASCEND_VISIBLE_DEVICES`
to the assigned device IDs if the container should use a subset of the
host's NPUs.

```shell
export IMAGE="harbor.computing.lab.rnd.huawei.com/hisecr/vllm-ascend:nightly-ci-main-a5-openeuler-cann9.3.0_20261113161300-20261127-r195"

if [ -z "$ASCEND_VISIBLE_DEVICES" ]; then
    ASCEND_VISIBLE_DEVICES=$(ls /dev/davinci[0-9]* 2>/dev/null | sed 's/[^0-9]//g' | paste -sd "," -)
fi
ASCEND_DEVICES="--device=/dev/davinci_manager --device=/dev/hisi_hdc --device=/dev/ummu --device=/dev/uburma"
IFS=',' read -ra ADDR <<< "$ASCEND_VISIBLE_DEVICES"
for i in "${ADDR[@]}"; do
    ASCEND_DEVICES="$ASCEND_DEVICES --device=/dev/davinci$i"
done

docker run -u root -it -d --name glm54_jiguang --net=host --privileged=true --shm-size=80g \
    $ASCEND_DEVICES \
    -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
    -v /etc/ascend_install.info:/etc/ascend_install.info \
    -v /etc/hccl_rootinfo.json:/etc/hccl_rootinfo.json \
    -v /etc/hixlep/:/etc/hixlep/ \
    -v /root/host:/root/host \
    -v /usr/local/sbin:/usr/local/sbin \
    -v /usr/local/dcmi:/usr/local/dcmi \
    -v /var/log/npu/:/usr/slog \
    -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
    -v /usr/local/sbin/npu-smi:/usr/local/sbin/npu-smi \
    -v /home/:/home/ \
    -v /usr/lib64:/usr/lib64 \
    -v /mnt/share:/mnt/share \
    -v /mnt/weight:/mnt/weight \
    --runtime=runc \
    "$IMAGE" /usr/sbin/init
```

### 4.2 Prepare the Runtime Environment

Enter the container with `docker exec -it glm54_jiguang bash`. Install the
following versions in the container before starting the role scripts.

| Component | Version |
| --- | --- |
| vLLM | `65ada0c40e18d1100deee9c3deb351326a309e82` |
| vLLM Ascend | `glm54-day0` branch |
| `memcache` | `1.5.0.dev20261128` or later |
| `memfabric_hybrid` | `1.5.0.dev20261128` or later |

If `libmf_hybm_accoffload.so` is missing, build the A5 kernel in the container.

```shell
mfcli kernel install --soc-version A5
```

If the platform launcher uses SSH, configure key-based access inside the
container on port `2288` using the credentials assigned to the deployment.

## 5 Online Service Deployment {: #5-online-service-deployment }

The following scripts are role templates for the Jiguang launcher. Save the
Prefill and Decode scripts for the selected context length separately.

| Argument | Prefill | Decode |
| --- | --- | --- |
| `$1` | Devices 0–7 are set in the script | Visible device ID for this rank |
| `$2` | HTTP port | HTTP port for this rank |
| `$3` | Unused | Global DP size (16) |
| `$4` | Unused | Global DP rank (0–15) |
| `$5` | Unused | Decode DP master IP |
| `$6` | Unused | Decode DP RPC port |
| `$7` | Unused | TP size (1) |
| `$8` | Local Prefill IP | PP size (1) |

The Prefill template runs the DP master with one local rank and uses its
own IP as the DP address. The other Prefill rank must join the same group
at that address on port `29564`. Use the platform launcher to assign the
second rank and a distinct engine ID.

On each Decode node, export `LOCAL_IP` and set `NIC_NAME` to the matching
interface if it differs from `data0.3001`. Assign one device and a separate
HTTP port to each local rank. All 16 ranks share the same Decode DP master
address and RPC port.

### 5.1 Context Below 1M {: #glm54-135k }

#### 5.1.1 135K Prefill-Decode Disaggregation

The 135K configuration uses layerwise KV transfer through
`MooncakeConnectorV2`. Prefill allows up to 500 sequences and uses one MTP
token. Decode allows up to 60 sequences and uses three MTP tokens.
Set the profiler output directory to a writable path on both roles.

##### Prefill

Save the following script as `prefill_135k.sh`. Replace `<NODE_ID>` with
the Prefill node identifier.

```shell
#!/usr/bin/env bash
set -eo pipefail
ulimit -n 65535

local_ip=$8
nic_name=$(ifconfig | grep -B1 "inet.*$local_ip" | head -1 | awk '{print $1}' | sed 's/://')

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

vllm serve /mnt/weight/GLM-5.4-OPD-MXFP8 \
  --served-model-name glm54 --api-server-count 1 --host 0.0.0.0 --port "${2}" \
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
    "engine_id": "glm54-p-<NODE_ID>",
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

##### Decode

Save the following script as `decode_135k.sh`.

```shell
#!/usr/bin/env bash

source /root/.bashrc
set -eo pipefail

if (( $# != 8 )); then
  printf 'Usage: bash %s <devices> <port> <dp_size> <dp_rank> <dp_address> <dp_rpc_port> <tp_size> <pp_size>\n' "$0" >&2
  exit 2
fi

if [[ "$7" != 1 ]]; then
  printf 'Decode requires TP size 1.\n' >&2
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

# Jiguang environment
export PROMETHEUS_MULTIPROC_DIR=/dev/shm/vllm_metrics
mkdir -p "$PROMETHEUS_MULTIPROC_DIR"

export HCCL_DFS_CONFIG="task_exception:off,inconsistent_check:off"
export VLLM_ASCEND_DP_ALLREDUCE_ON_NPU=1

unset ftp_proxy https_proxy http_proxy all_proxy FTP_PROXY HTTPS_PROXY HTTP_PROXY ALL_PROXY
unset HCCL_INTRA_ROCE_ENABLE

nic_name="${NIC_NAME:-data0.3001}"
local_ip="${LOCAL_IP:-}"

if [[ -z "$local_ip" ]]; then
  printf 'Set LOCAL_IP to the communication IP of this node.\n' >&2
  exit 2
fi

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

vllm serve /mnt/weight/GLM-5.4-OPD-MXFP8 \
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

### 5.2 1M Context Configuration {: #glm54-1m }

#### 5.2.1 MemCache KV Cache Pool Deployment

Prefill combines `MooncakeConnectorV2` and `AscendStoreConnector` for
layerwise KV transfer and MemCache storage. Decode uses `HiSparseConnector`
before `MooncakeConnectorV2` with a 60 GiB host pool per rank. Prefill
allows 32 sequences and uses one MTP token. Decode allows 60 sequences
and uses five MTP tokens.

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

##### Prefill

Save the following script as `prefill_1m.sh`. The engine ID `glm54-1m-p0`
identifies the first Prefill rank.

```shell
#!/usr/bin/env bash
set -eo pipefail
ulimit -n 65535

local_ip=$8
nic_name=$(ifconfig | grep -B1 "inet.*$local_ip" | head -1 | awk '{print $1}' | sed 's/://')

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

vllm serve /mnt/weight/GLM-5.4-OPD-MXFP8 \
  --served-model-name glm54 --api-server-count 1 --host 0.0.0.0 --port "${2}" \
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

##### Decode

Save the following script as `decode_1m.sh`.

```shell
#!/usr/bin/env bash

source /root/.bashrc
set -eo pipefail

ulimit -n 65535
unset PYTHONPATH
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/cann-9.3.0/share/info/ascendnpu-ir/bin/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh --cxx_abi=1

custom_opp=/vllm-workspace/vllm-ascend/vllm_ascend/_cann_ops_custom/vendors/custom_transformer
export ASCEND_CUSTOM_OPP_PATH="$custom_opp${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"

pylib=$(/usr/local/python3.12.13/bin/python3 -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
export LD_LIBRARY_PATH="$custom_opp/op_api/lib:$pylib/torch/lib:$pylib/torch_npu/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# Jiguang environment
export PROMETHEUS_MULTIPROC_DIR=/dev/shm/vllm_metrics
mkdir -p "$PROMETHEUS_MULTIPROC_DIR"

export HCCL_DFS_CONFIG="task_exception:off,inconsistent_check:off"
export VLLM_ASCEND_DP_ALLREDUCE_ON_NPU=1

unset ftp_proxy https_proxy http_proxy all_proxy FTP_PROXY HTTPS_PROXY HTTP_PROXY ALL_PROXY
unset HCCL_INTRA_ROCE_ENABLE

nic_name="${NIC_NAME:-data0.3001}"
local_ip="${LOCAL_IP:-}"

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

vllm serve /mnt/weight/GLM-5.4-OPD-MXFP8 \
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
