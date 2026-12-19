#!/usr/bin/env bash
# One physical GPU per job. Every selection is validated (dry run) before any worker starts.
# AUG=onewarp|native chooses the baseline training pipeline. ROUND=2x2|2x2_s23|bb|neck|full picks a registered batch.
# 2x2 runs 8 jobs (B, R, O, RO x seeds 0, 1 -> GPUS=0,1,2,3,4,5,6,7); bb/neck/full run 4 jobs. Set APPROVE_RUN=1 to train.
set -euo pipefail
SUITE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$SUITE")"
cd "$ROOT"
ROUND="${ROUND:-2x2}"
GPUS="${GPUS:-0,1,2,3,4,5,6,7}"
AUG="${AUG:?Set AUG=onewarp or AUG=native}"
ONLY="${ONLY:-$(python -c "import sys; from RGC_ODP_Suite.specs import members; print(','.join(members(sys.argv[1])))" "$ROUND")}"
PROJECT="${PROJECT:-$ROOT/runs/RGC_ODP/round_$ROUND}"
DATA="${DATA:-dataset/DUT-Anti-UAV.yaml}"
export PYTHONHASHSEED=0 PYTHONUNBUFFERED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 NVIDIA_TF32_OVERRIDE=0
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
extra=()
if [[ "${SMOKE:-0}" == 1 ]]; then extra+=(--smoke); fi
[[ $# -eq 0 ]] || { echo 'Use ROUND, AUG, ONLY, GPUS, DATA, PROJECT, SMOKE or APPROVE_RUN environment variables'; exit 2; }
[[ "$GPUS" =~ ^(0|[1-9][0-9]*)(,(0|[1-9][0-9]*))*$ && "$ONLY" =~ ^[A-Za-z0-9_]+(,[A-Za-z0-9_]+)*$ ]] || { echo 'Invalid GPU or experiment list'; exit 2; }
IFS=, read -ra gpu <<< "$GPUS"
IFS=, read -ra exp <<< "$ONLY"
[[ ${#gpu[@]} -ge ${#exp[@]} ]] || { echo 'Need one GPU per selected experiment'; exit 2; }
declare -A used_gpu=() used_exp=()
for i in "${!exp[@]}"; do
  g=${gpu[i]}; e=${exp[i]}
  if [[ -n "${used_gpu[$g]:-}" || -n "${used_exp[$e]:-}" ]]; then echo 'Duplicate GPU or experiment'; exit 2; fi
  used_gpu[$g]=1; used_exp[$e]=1
done
job=(python -u "$SUITE/tools/train_one.py" --project "$PROJECT" --data "$DATA" --aug "$AUG" "${extra[@]}")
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
done
for i in "${!pids[@]}"; do
  if wait "${pids[i]}"; then echo "[DONE] ${exp[i]}"; else echo "[FAILED] ${exp[i]} exit=$?"; status=1; fi
done
exit "$status"
