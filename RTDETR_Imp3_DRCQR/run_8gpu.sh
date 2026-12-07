#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1

GPU_LIST="${1:-0,1,2,3,4,5,6,7}"
DATA_YAML="${2:-dataset/DUT-Anti-UAV.yaml}"
PRESET="${3:-main_all}"
SAVE_ROOT="${4:-Final_Lishun_muchuan_model}"

IFS=, read -r -a gpus <<< "$GPU_LIST"
if [[ ! -f "$DATA_YAML" ]] || ((${#gpus[@]} == 0)); then
    printf '[ERROR] Supply distinct GPU IDs and an existing dataset YAML. Got GPUs=%s, YAML=%s\n' "$GPU_LIST" "$DATA_YAML" >&2
    exit 1
fi

declare -A seen
for gpu in "${gpus[@]}"; do
    if [[ ! "$gpu" =~ ^(0|[1-9][0-9]*)$ ]] || [[ ${seen[$gpu]+duplicate} ]]; then
        printf '[ERROR] Invalid or duplicate GPU ID in list: %s\n' "$GPU_LIST" >&2
        exit 1
    fi
    seen[$gpu]=1
done

mkdir -p "$SAVE_ROOT" || exit 1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export PYTHONUNBUFFERED=1

printf '[START] Launching DR-CQR dynamic queue | GPUs=%s | Data=%s | Preset=%s | SaveRoot=%s/%s\n' \
    "$GPU_LIST" "$DATA_YAML" "$PRESET" "$PWD" "$SAVE_ROOT"

python -u RTDETR_Imp3_DRCQR/train_drcqr.py \
    --dataset DUT-Anti-UAV \
    --data "$DATA_YAML" \
    --save-root "$SAVE_ROOT" \
    --gpus "$GPU_LIST" \
    --preset "$PRESET" \
    --recipe auto \
    --resume \
    --execute
