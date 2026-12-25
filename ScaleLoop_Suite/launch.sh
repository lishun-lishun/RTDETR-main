#!/usr/bin/env bash
# ScaleLoop batch launcher. Every selection is checked (dry run) before any worker starts; native augmentation only.
# JOBS = comma list of GPU:EXPERIMENT, two jobs may share a GPU, e.g. JOBS=4:FS_s8,4:FS_s9
# RESUME=1 goes on with interrupted runs of the same names (finished ones are left alone). SMOKE=1 two epochs on a few images.
# Set APPROVE_RUN=1 to train. PROJECT, DATA as usual.
set -euo pipefail
SUITE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$SUITE")"
cd "$ROOT"
PY="${PY:-python}"
[[ -n "${JOBS:-}" ]] || { echo "Set JOBS, e.g. JOBS=4:FS_s8,4:FS_s9"; exit 2; }
PROJECT="${PROJECT:-$ROOT/runs/ScaleLoop/round_main}"
DATA="${DATA:-dataset/DUT-Anti-UAV.yaml}"
export PYTHONHASHSEED=0 PYTHONUNBUFFERED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 NVIDIA_TF32_OVERRIDE=0
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
extra=()
if [[ "${SMOKE:-0}" == 1 ]]; then extra+=(--smoke); fi
if [[ "${RESUME:-0}" == 1 ]]; then extra+=(--resume); fi
[[ $# -eq 0 ]] || { echo 'Use JOBS, DATA, PROJECT, SMOKE, RESUME, PY or APPROVE_RUN environment variables'; exit 2; }
[[ "$JOBS" =~ ^(0|[1-9][0-9]*):[A-Za-z0-9_]+(,(0|[1-9][0-9]*):[A-Za-z0-9_]+)*$ ]] || { echo "Invalid JOBS: $JOBS"; exit 2; }
IFS=, read -ra jobs <<< "$JOBS"
declare -A per_gpu=() used_exp=()
gpu=(); exp=()
for j in "${jobs[@]}"; do
  g=${j%%:*}; e=${j#*:}
  if [[ -n "${used_exp[$e]:-}" ]]; then echo "Duplicate experiment $e"; exit 2; fi
  per_gpu[$g]=$(( ${per_gpu[$g]:-0} + 1 ))
  if (( per_gpu[$g] > 2 )); then echo "More than two jobs on GPU $g"; exit 2; fi
  used_exp[$e]=1; gpu+=("$g"); exp+=("$e")
done
job=("$PY" -u "$SUITE/tools/train_one.py" --project "$PROJECT" --data "$DATA" "${extra[@]}")
for i in "${!exp[@]}"; do
  echo "[PLAN] ${exp[i]} GPU=${gpu[i]}"
  "${job[@]}" --exp "${exp[i]}" --device "${gpu[i]}"
done
if [[ "${APPROVE_RUN:-0}" != 1 ]]; then echo 'Dry run. Set APPROVE_RUN=1 to train.'; exit 0; fi
mkdir -p "$PROJECT/_logs"
log="$(mktemp -d "$PROJECT/_logs/batch_XXXXXXXX")"
pids=()
status=0
trap 'for pid in "${pids[@]}"; do kill "$pid" 2>/dev/null || true; done; exit 130' INT TERM
for i in "${!exp[@]}"; do
  g=${gpu[i]}; e=${exp[i]}
  CUDA_VISIBLE_DEVICES="$g" "${job[@]}" --exp "$e" --device "$g" --execute > "$log/$e.log" 2>&1 &
  pids+=("$!")
  echo "[START] $e GPU=$g PID=$! log=$log/$e.log"
  sleep 20  # the label caches are built under a lock; staggering keeps the first epochs apart
done
for i in "${!pids[@]}"; do
  if wait "${pids[i]}"; then echo "[DONE] ${exp[i]}"; else echo "[FAILED] ${exp[i]} exit=$?"; status=1; fi
done
exit "$status"
