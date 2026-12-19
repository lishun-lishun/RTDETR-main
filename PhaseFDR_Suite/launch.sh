#!/usr/bin/env bash
# One physical GPU per job. Every selection is checked (dry run) before any worker starts.
# AUG=native|onewarp is the training augmentation W0-W3 selected for baseline B. ROUND=1|2|2b|2x2|tdn_P|tdn_FL|tdn_PFL|tdn_B|ablation picks a registered
# batch (specs.py); ONLY=B_s0,P_s0 a subset. Round 1 has four runs, round 2 six, 2x2 and tdn_* eight (GPUS=0,1,2,3,4,5,6,7). Set APPROVE_RUN=1 to train.
set -euo pipefail
SUITE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$SUITE")"
cd "$ROOT"
GPUS="${GPUS:-0,1,2,3}"
ROUND="${ROUND:-1}"
AUG="${AUG:?Set AUG=native or AUG=onewarp (the result of W0-W3)}"
ONLY="${ONLY:-$(python -c "import sys; from PhaseFDR_Suite.specs import members; print(','.join(members(sys.argv[1])))" "$ROUND")}"
PROJECT="${PROJECT:-$ROOT/runs/PhaseFDR/round$ROUND}"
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
