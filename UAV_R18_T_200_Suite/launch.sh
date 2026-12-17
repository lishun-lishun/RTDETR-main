#!/usr/bin/env bash
# Run from an activated Linux RT-DETR environment. Only --execute starts the 200-epoch jobs.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
cd "$here/.."
export PYTHONHASHSEED=0 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export CUBLAS_WORKSPACE_CONFIG=:4096:8 NVIDIA_TF32_OVERRIDE=0 MPLBACKEND=Agg
export DATA="${DATA:-dataset/DUT-Anti-UAV.yaml}"
models=(R18 T1 T8)
gpus=(0 1 2)
suite=UAV_R18_T_200_Suite
root="$PWD/runs/R18_T1_T8_200/DUT-Anti-UAV"

if [[ "${1:-}" == --worker && $# -eq 2 ]]; then
    run=$2
    [[ "$run" == "$root/"* && -d "$run" ]] || exit 2
    mkdir "$run/_logs"  # exclusive, do not reuse a run
    pids=()
    trap 'for pid in "${pids[@]}"; do kill -TERM "$pid" 2>/dev/null || true; done; exit 130' INT TERM
    for i in "${!models[@]}"; do
        model=${models[i]}
        g=${gpus[i]}
        CUDA_VISIBLE_DEVICES="$g" python -u -m "$suite.train" --model "$model" --run "$run" \
            --data "$DATA" --device "$g" --execute >"$run/_logs/$model.log" 2>&1 &
        pids+=("$!")
        echo "[START] $model GPU=$g PID=$! LOG=$run/_logs/$model.log"
    done
    rc=0
    for i in "${!pids[@]}"; do
        if wait "${pids[i]}"; then
            echo "[DONE] ${models[i]}"
        else
            echo "[FAILED] ${models[i]} exit=$? see $run/_logs/${models[i]}.log"
            rc=1
        fi
    done
    trap - INT TERM
    if (( rc )); then echo "[ABORT] Incomplete jobs. No test evaluation."; exit 1; fi
    echo "[EVAL] All three jobs completed. Sequential evaluation on GPU 0."
    CUDA_VISIBLE_DEVICES=0 python -u -m "$suite.evaluate" --run "$run" --device 0 \
        >"$run/_logs/evaluation.log" 2>&1 || { echo "[FAILED] see $run/_logs/evaluation.log"; exit 1; }
    echo "[DONE] $run/_report/comparison.md"
    exit 0
fi

mode=${1:---dry-run}
if [[ $# -gt 1 || ( "$mode" != --dry-run && "$mode" != --execute ) ]]; then
    echo "Usage: bash $suite/launch.sh [--dry-run|--execute]" >&2
    exit 2
fi
echo "[PLAN] GPU 0 R18, GPU 1 T1_ContextReturn, GPU 2 T8_MeanDetail. Then 9 evaluations on GPU 0."
if [[ "$mode" != --execute ]]; then
    python -m "$suite.train" --data "$DATA"
    echo "[DRY RUN] No jobs launched."
    exit 0
fi
if [[ -n ${CUDA_VISIBLE_DEVICES+x} ]]; then
    for g in "${gpus[@]}"; do
        [[ ",${CUDA_VISIBLE_DEVICES}," == *",$g,"* ]] || { echo "GPU $g outside CUDA_VISIBLE_DEVICES"; exit 1; }
    done
fi
CUDA_VISIBLE_DEVICES=0,1,2 python -m "$suite.train" --check-gpus --data "$DATA"
mkdir -p "$root"
run="$(mktemp -d "$root/$(date +%Y%m%d_%H%M%S)_XXXXXX")"
nohup bash "$here/launch.sh" --worker "$run" >"$run/master.log" 2>&1 </dev/null &
pid=$!
echo "$pid" >"$run/master.pid"
echo "PID=$pid RUN=$run"
echo "tail -f '$run/master.log'"
