#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

band=(Exp32_NeckN51 Exp32_Band_N51 Exp32_NativeResidual Exp32_Band_NativeResidual)
controls=(Exp32_CCFM Exp32_N55 Exp32_Band_CCFM Exp32_Band_N55)
n58=(Exp32_N58_Control Exp32_N58 Exp32_Band_N58_Control Exp32_Band_N58)
case "${1:-band}" in
    band) models=("${band[@]}") ;;
    controls) models=("${controls[@]}") ;;
    n58) models=("${n58[@]}") ;;
    all) models=("${controls[@]}" "${n58[@]}") ;;
    *) echo "Usage: $0 [band|controls|n58|all]" >&2; exit 2 ;;
esac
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

failed=0
for ((start=0; start<${#models[@]}; start+=4)); do
    pids=()
    for gpu in 0 1 2 3; do
        model=${models[start+gpu]}
        CUDA_VISIBLE_DEVICES="$gpu" python -u RTDETR_Final_Paper_Suite/train_final_suite.py \
            --dataset DUT-Anti-UAV --data "$data" --model "$model" --device "$gpu" \
            --recipe exp31_legacy --save-root "$run" --execute > "$run/logs/$model.log" 2>&1 &
        pids+=("$!")
        echo "[START] GPU=$gpu PID=${pids[gpu]} $model"
    done
    for gpu in 0 1 2 3; do
        model=${models[start+gpu]}
        if wait "${pids[gpu]}"; then
            echo "[DONE] $model"
        else
            echo "[FAILED] $model exit=$? See logs/$model.log"
            failed=1
        fi
    done
done
echo "[FINISHED] exit=$failed"
exit "$failed"
