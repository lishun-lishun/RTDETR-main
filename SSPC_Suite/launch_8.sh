#!/usr/bin/env bash
# One physical GPU per job. Every selection is checked (dry run) before any worker starts.
# Generic runner. launch.sh selects the requested host and sets ONLY and GPUS together.
set -euo pipefail
SUITE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$SUITE")"
cd "$ROOT"
GPUS="${GPUS:-3,4,5}"
ONLY="${ONLY:-A2,A4,A5}"
PROJECT="${PROJECT:-$ROOT/runs/SSPC}"
DATA="${DATA:-dataset/DUT-Anti-UAV.yaml}"
SEED="${SEED:-0}"
export PYTHONHASHSEED="$SEED" PYTHONUNBUFFERED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 NVIDIA_TF32_OVERRIDE=0
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
extra=()
if [[ "${SMOKE:-0}" == 1 ]]; then extra+=(--smoke); fi
[[ $# -eq 0 ]] || { echo 'Use ONLY, GPUS, DATA, PROJECT, SEED, SMOKE or APPROVE_RUN environment variables'; exit 2; }
[[ "$GPUS" =~ ^(0|[1-9][0-9]*)(,(0|[1-9][0-9]*))*$ && "$ONLY" =~ ^A([0-9]|10)(,A([0-9]|10))*$ ]] || { echo 'Invalid GPU or experiment list'; exit 2; }
IFS=, read -ra gpu <<< "$GPUS"
IFS=, read -ra exp <<< "$ONLY"
[[ ${#gpu[@]} -eq ${#exp[@]} ]] || { echo 'Need exactly one GPU per selected experiment'; exit 2; }
declare -A used_gpu=() used_exp=()
for i in "${!exp[@]}"; do
  g=${gpu[i]}; e=${exp[i]}
  if [[ -n "${used_gpu[$g]:-}" || -n "${used_exp[$e]:-}" ]]; then echo 'Duplicate GPU or experiment'; exit 2; fi
  used_gpu[$g]=1; used_exp[$e]=1
done
python "$SUITE/tools/generate.py" --check
job=(python -u "$SUITE/tools/train_one.py" --project "$PROJECT" --data "$DATA" --seed "$SEED" --batch "${BATCH:-8}" "${extra[@]}")
for i in "${!exp[@]}"; do
  echo "[PLAN] ${exp[i]} GPU=${gpu[i]}"
  "${job[@]}" --exp "${exp[i]}" --device "${gpu[i]}"
done
if [[ "${APPROVE_RUN:-0}" != 1 ]]; then echo 'Dry run. No training processes started.'; exit 0; fi
CUDA_VISIBLE_DEVICES="$GPUS" python - "${#gpu[@]}" <<'PY'
import os
import sys
import torch

mask = os.environ["CUDA_VISIBLE_DEVICES"]
if torch.cuda.device_count() != int(sys.argv[1]):
    raise SystemExit(f"Could not see all requested devices ({mask}). No jobs started.")
for logical, physical in enumerate(mask.split(",")):
    print(f"[GPU] {physical} {torch.cuda.get_device_name(logical)}")
PY
mkdir -p "$PROJECT/_logs"
log="$(mktemp -d "$PROJECT/_logs/seed${SEED}_XXXXXXXX")"
pids=()
status=0
trap 'for pid in "${pids[@]}"; do kill "$pid" 2>/dev/null || true; done; exit 130' INT TERM
for i in "${!exp[@]}"; do
  g=${gpu[i]}; e=${exp[i]}
  if [[ "${SSPC_BACKGROUND:-0}" == 1 ]]; then
    CUDA_VISIBLE_DEVICES="$g" nohup "${job[@]}" --exp "$e" --device "$g" --execute > "$log/$e.log" 2>&1 </dev/null &
  else
    CUDA_VISIBLE_DEVICES="$g" "${job[@]}" --exp "$e" --device "$g" --execute > "$log/$e.log" 2>&1 &
  fi
  pids+=("$!")
  echo "$!" > "$log/$e.pid"
  echo "[START] $e GPU=$g PID=$! log=$log/$e.log" | tee -a "$log/launch.log"
done
if [[ "${SSPC_BACKGROUND:-0}" == 1 ]]; then exit 0; fi
for i in "${!pids[@]}"; do
  if wait "${pids[i]}"; then echo "[DONE] ${exp[i]}"; else echo "[FAILED] ${exp[i]} exit=$?"; status=1; fi
done
exit "$status"
