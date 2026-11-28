#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

if [[ $# -lt 3 ]]; then
    printf 'Usage: %s RANK MODEL_PATH MASTER_ADDR [vllm serve options...]\n' "$0" >&2
    exit 2
fi

rank=$1
model_path=$2
master_addr=$3
shift 3

role_args=()
case "$rank" in
    0) ;;
    1) role_args=(--headless) ;;
    *) printf 'RANK must be 0 or 1\n' >&2; exit 2 ;;
esac

exec vllm serve "$model_path" \
    --served-model-name glm5.4 \
    --nnodes 2 --node-rank "$rank" --master-addr "$master_addr" \
    --distributed-executor-backend mp --tensor-parallel-size 32 \
    --enable-expert-parallel --mm-encoder-tp-mode data \
    --dtype bfloat16 --enforce-eager --no-enable-prefix-caching \
    --max-model-len 1024 --max-num-batched-tokens 1024 --max-num-seqs 1 \
    "${role_args[@]}" "$@"
