#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1

IFS=, read -r -a gpus <<< "${1:-0,1,2,3,4,5,6,7}"
data=${2:-dataset/DUT-Anti-UAV.yaml}
if [[ ! -f "$data" ]]; then
    printf 'Dataset YAML missing: %s\n' "$data" >&2
    exit 1
fi
declare -A seen
for gpu in "${gpus[@]}"; do
    if [[ ! "$gpu" =~ ^(0|[1-9][0-9]*)$ ]] || [[ ${seen[$gpu]+duplicate} ]]; then
        printf 'Supply distinct GPU IDs such as 0,1,2,3\n' >&2
        exit 1
    fi
    seen[$gpu]=1
done
if ((${#gpus[@]} == 0)); then
    printf 'Supply at least one GPU ID\n' >&2
    exit 1
fi

models=(
    Baseline_R18 Baseline_HRNet Exp31_NeckN51 Exp32_NeckN51
    R18_NeckN51_NativePreserving R18_NeckN55_LatentContext
    HRNet_NeckN51_NativePreserving HRNet_NeckN55_LatentContext
)
output_root=muchuan_model/rerun_n51_n55
mkdir -p "$output_root" || exit 1
output=$(mktemp -d "$output_root/$(date +%Y%m%d_%H%M%S)_XXXXXX") || exit 1
mkdir "$output/logs" || exit 1
printf '[OUTPUT] %s/%s\n' "$PWD" "$output"

failed=0
for ((start=0; start<${#models[@]}; start+=${#gpus[@]})); do
    pids=()
    for ((slot=0; slot<${#gpus[@]} && start+slot<${#models[@]}; slot++)); do
        gpu=${gpus[slot]}
        model=${models[start+slot]}
        printf '[START] GPU %s %s\n' "$gpu" "$model"
        CUDA_VISIBLE_DEVICES="$gpu" python -u RTDETR_Final_Paper_Suite/train_final_suite.py \
            --dataset DUT-Anti-UAV --data "$data" --model "$model" --device "$gpu" \
            --save-root "$output" --execute > "$output/logs/$model.log" 2>&1 &
        pids+=("$!")
    done
    for slot in "${!pids[@]}"; do
        model=${models[start+slot]}
        if wait "${pids[slot]}"; then
            printf '[DONE] %s\n' "$model"
        else
            printf '[FAILED] %s (exit=%s). See %s/logs/%s.log\n' "$model" "$?" "$output" "$model"
            failed=1
        fi
    done
done
exit "$failed"
