#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

models=(Exp32_NeckN51 Exp32_Band_N51 Exp32_NativeResidual Exp32_Band_NativeResidual)
mkdir -p muchuan_final_model
run=$(mktemp -d "muchuan_final_model/exp32_$(date +%Y%m%d_%H%M%S)_XXXXXX")
printf '[OUTPUT] %s/%s\n' "$PWD" "$run"
mkdir "$run/logs"
exec > "$run/master.log" 2>&1
echo "$$" > "$run/master.pid"

# Resolve once before starting concurrent workers.
data=$(python -c 'import sys
from RTDETR_Final_Paper_Suite.train_final_suite import resolve_dataset_yaml
print(resolve_dataset_yaml("DUT-Anti-UAV", save_root=sys.argv[1]))' "$run")
[[ -f "$data" ]] || { echo "Missing dataset YAML: $data"; exit 1; }
echo "[DATA] $data"

pids=()
for gpu in "${!models[@]}"; do
    model=${models[gpu]}
    CUDA_VISIBLE_DEVICES="$gpu" python -u RTDETR_Final_Paper_Suite/train_final_suite.py \
        --dataset DUT-Anti-UAV --data "$data" --model "$model" --device "$gpu" \
        --recipe exp31_legacy --save-root "$run" --execute > "$run/logs/$model.log" 2>&1 &
    pids+=("$!")
    echo "[START] GPU=$gpu PID=${pids[gpu]} $model"
done

failed=0
for gpu in "${!models[@]}"; do
    if wait "${pids[gpu]}"; then
        echo "[DONE] ${models[gpu]}"
    else
        echo "[FAILED] ${models[gpu]} exit=$? See logs/${models[gpu]}.log"
        failed=1
    fi
done
exit "$failed"
