#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Run from a foreground terminal on each assigned host. See README.md.
set -euo pipefail
die() { printf '%s\n' "$*" >&2; exit 2; }
usage='bash launch.sh [--dry-run] {off|on|producer-off|producer-on|consumer-off|consumer-on} MODEL LOG_DIR'
dry_run=false
if [[ ${1:-} == --dry-run ]]; then dry_run=true; shift; fi
[[ $# == 3 ]] || die "$usage"
mode=$1 model=$2 log_dir=$3
: "${VLLM_HOST_IP:?set the reachable IP of this host}"
export VLLM_USE_V2_MODEL_RUNNER=1 VLLM_ASCEND_ENABLE_FLASHCOMM1=0
api_host=127.0.0.1 api_port=8000 kv_dtype=auto
case $mode in
    off|on)
        : "${MASTER_ADDR:?set rank 0 address}" "${NODE_RANK:?0 or 1}"
        [[ $NODE_RANK == 0 || $NODE_RANK == 1 ]] || die 'NODE_RANK must be 0 or 1'
        nnodes=2 rank=$NODE_RANK master=$MASTER_ADDR tp=16 ;;
    producer-off|producer-on|consumer-off|consumer-on)
        # Independent TP8 engines, each on its own host; D pulls KV from P.
        case $VLLM_HOST_IP in 0.0.0.0|127.*|localhost|::|::1) die 'P/D needs a peer-reachable host IP' ;; esac
        nnodes=1 rank=0 master=$VLLM_HOST_IP tp=8 kv_dtype=bfloat16 api_host=$VLLM_HOST_IP
        if [[ $mode == producer-* ]]; then api_port=8001; else api_port=8002; fi ;;
    *) die "$usage" ;;
esac
args=(serve "$model" --served-model-name glm54 --distributed-executor-backend mp --data-parallel-backend mp
      --nnodes "$nnodes" --node-rank "$rank" --master-addr "$master" --master-port 29500
      --tensor-parallel-size "$tp" --enable-expert-parallel --data-parallel-size 1 --pipeline-parallel-size 1
      --prefill-context-parallel-size 1 --decode-context-parallel-size 1 --enforce-eager --seed 0
      --quantization fp8 --dtype bfloat16 --kv-cache-dtype "$kv_dtype" --no-enable-prefix-caching
      --mm-encoder-tp-mode data --limit-mm-per-prompt '{"image":0,"video":0}'
      --max-model-len 2048 --max-num-batched-tokens 2048 --max-num-seqs 4 --gpu-memory-utilization 0.90
      --additional-config '{"enable_shared_expert_dp":true,"enable_flashcomm1":false}')
if [[ $mode == on || $mode == *-on ]]; then
    args+=(--enable-eplb --eplb-config '{"window_size":300,"step_interval":300,"num_redundant_experts":16,"use_async":true,"policy":"stair","communicator":"hixl"}')
fi
case $mode in
    producer-*) args+=(--kv-transfer-config '{"kv_connector":"MooncakePullConnector","kv_buffer_device":"npu","kv_role":"kv_producer","engine_id":"0","kv_port":36680}') ;;
    consumer-*) args+=(--kv-transfer-config '{"kv_connector":"MooncakePullConnector","kv_buffer_device":"npu","kv_role":"kv_consumer","engine_id":"1","kv_port":36580}') ;;
esac
if [[ $rank == 0 ]]; then args+=(--host "$api_host" --port "$api_port"); else args+=(--headless); fi
cmd=(vllm "${args[@]}")
show_cmd() { printf 'VLLM_USE_V2_MODEL_RUNNER=1 VLLM_ASCEND_ENABLE_FLASHCOMM1=0 VLLM_HOST_IP=%q ' "$VLLM_HOST_IP"; printf '%q ' "${cmd[@]}"; printf '\n'; }
show_cmd
if $dry_run; then exit 0; fi
[[ -r $model/config.json ]] || die "unreadable: $model/config.json"
mkdir -p -- "$log_dir"
log=$log_dir/$mode-rank$rank.log
# Atomic no-overwrite: never accept stale logs as proof of a transfer or move.
set -C
exec 3>"$log"
show_cmd >&3
printf 'Logging to %s (Ctrl-C in each foreground terminal to stop)\n' "$log"
exec "${cmd[@]}" >&3 2>&1
