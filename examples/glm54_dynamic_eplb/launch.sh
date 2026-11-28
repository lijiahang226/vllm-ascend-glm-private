#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Run from a foreground terminal on each assigned host. See README.md.
set -euo pipefail
die() { printf '%s\n' "$*" >&2; exit 2; }
usage='bash launch.sh [--dry-run] {off|on|producer|consumer} MODEL LOG_DIR'
dry_run=false
if [[ ${1:-} == --dry-run ]]; then dry_run=true; shift; fi
[[ $# == 3 ]] || die "$usage"
mode=$1 model=$2 log_dir=$3
: "${VLLM_HOST_IP:?set the reachable IP of this host}"
export VLLM_USE_V2_MODEL_RUNNER=1 VLLM_ASCEND_ENABLE_FLASHCOMM1=0
case $mode in
    off|on)
        : "${MASTER_ADDR:?set rank 0 address}" "${NODE_RANK:?0 or 1}"
        [[ $NODE_RANK == 0 || $NODE_RANK == 1 ]] || die 'NODE_RANK must be 0 or 1'
        nnodes=2 rank=$NODE_RANK master=$MASTER_ADDR tp=16 ;;
    producer|consumer)
        # One independent model config per role. Do not connect the two engines.
        nnodes=1 rank=0 master=$VLLM_HOST_IP tp=8 ;;
    *) die "$usage" ;;
esac
args=(serve "$model" --served-model-name glm54 --distributed-executor-backend mp --data-parallel-backend mp
      --nnodes "$nnodes" --node-rank "$rank" --master-addr "$master" --master-port 29500
      --tensor-parallel-size "$tp" --enable-expert-parallel --data-parallel-size 1 --pipeline-parallel-size 1
      --prefill-context-parallel-size 1 --decode-context-parallel-size 1 --enforce-eager --seed 0
      --quantization fp8 --dtype bfloat16 --kv-cache-dtype auto --no-enable-prefix-caching
      --mm-encoder-tp-mode data --limit-mm-per-prompt '{"image":0,"video":0}'
      --max-model-len 2048 --max-num-batched-tokens 2048 --max-num-seqs 4 --gpu-memory-utilization 0.90
      --additional-config '{"enable_shared_expert_dp":true,"enable_flashcomm1":false}')
case $mode in
    on) args+=(--enable-eplb --eplb-config '{"window_size":300,"step_interval":300,"num_redundant_experts":16,"use_async":true,"policy":"stair","communicator":"hixl"}') ;;
    producer) args+=(--kv-transfer-config '{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_producer","engine_id":"0","kv_port":36680}') ;;
    consumer) args+=(--kv-transfer-config '{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","engine_id":"1","kv_port":36580}') ;;
esac
if [[ $rank == 0 ]]; then args+=(--host 127.0.0.1 --port 8000); else args+=(--headless); fi
cmd=(vllm "${args[@]}")
if [[ $mode == producer || $mode == consumer ]]; then cmd=(timeout -k 30 300 "${cmd[@]}"); fi
show_cmd() { printf 'VLLM_USE_V2_MODEL_RUNNER=1 VLLM_ASCEND_ENABLE_FLASHCOMM1=0 VLLM_HOST_IP=%q ' "$VLLM_HOST_IP"; printf '%q ' "${cmd[@]}"; printf '\n'; }
show_cmd
if $dry_run; then exit 0; fi
[[ -r $model/config.json ]] || die "unreadable: $model/config.json"
mkdir -p -- "$log_dir"
log=$log_dir/$mode-rank$rank.log
# Atomic no-overwrite: never accept stale logs as proof of a rejection or move.
set -C
exec 3>"$log"
show_cmd >&3
printf 'Logging to %s (Ctrl-C in each foreground terminal to stop)\n' "$log"
if [[ $mode == off || $mode == on ]]; then exec "${cmd[@]}" >&3 2>&1; fi
rc=0
"${cmd[@]}" >&3 2>&1 || rc=$?
printf 'exit=%s\n' "$rc" >&3
if (( rc > 0 && rc < 124 )) && grep -Eq '(ValueError:|Value error,) GLM-5\.4 does not yet support KV transfer([[:space:]]|$)' "$log"; then
    printf 'Expected model guard: %s (startup exit %s); not a KV transfer test.\n' "$mode" "$rc"
else
    die "No confirmed model guard for $mode (exit $rc); inspect $log"
fi
