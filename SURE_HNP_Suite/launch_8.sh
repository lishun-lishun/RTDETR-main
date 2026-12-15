#!/usr/bin/env bash
# One physical GPU per job. Check all selections before spawning any workers.
set -euo pipefail
SUITE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$SUITE")"
cd "$ROOT"
GPUS="${GPUS:-0,1,2,3,4,5,6,7}"
ONLY="${ONLY:-E0,E1,E2,E3,E4,E5,E6,E7}"
PROJECT="${PROJECT:-$ROOT/runs/SURE_HNP}"
DATA="${DATA:-dataset/DUT-Anti-UAV.yaml}"
EPOCHS="${EPOCHS:-150}"
SEED="${SEED:-0}"
export PYTHONHASHSEED="$SEED" PYTHONUNBUFFERED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 NVIDIA_TF32_OVERRIDE=0
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
extra=()
if [[ "${SMOKE:-0}" == 1 ]]; then extra+=(--smoke); fi
[[ $# -eq 0 ]] || { echo 'Use ONLY, GPUS, DATA, PROJECT, SEED, EPOCHS or SMOKE environment variables'; exit 2; }
[[ "$GPUS" =~ ^(0|[1-9][0-9]*)(,(0|[1-9][0-9]*))*$ && "$ONLY" =~ ^E([0-9]|1[0-3])(,E([0-9]|1[0-3]))*$ ]] || { echo 'Invalid GPU or experiment list'; exit 2; }
IFS=, read -ra gpu <<< "$GPUS"
IFS=, read -ra exp <<< "$ONLY"
[[ ${#gpu[@]} -ge ${#exp[@]} ]] || { echo 'Need one GPU per selected experiment'; exit 2; }
declare -A used_gpu=() used_exp=()
for i in "${!exp[@]}"; do
  g=${gpu[i]}; e=${exp[i]}
  if [[ -n "${used_gpu[$g]:-}" || -n "${used_exp[$e]:-}" ]]; then echo 'Duplicate GPU or experiment'; exit 2; fi
  used_gpu[$g]=1; used_exp[$e]=1
done
python "$SUITE/tools/install.py" --repo "$ROOT"
python "$SUITE/tools/generate.py" --check
job=(python -u "$SUITE/tools/train_one.py" --project "$PROJECT" --data "$DATA" --seed "$SEED" --epochs "$EPOCHS" --batch "${BATCH:-8}" "${extra[@]}")
for i in "${!exp[@]}"; do
  echo "[PLAN] ${exp[i]} GPU=${gpu[i]}"
  "${job[@]}" --exp "${exp[i]}" --device "${gpu[i]}"
done
if [[ "${APPROVE_RUN:-0}" != 1 ]]; then echo 'Dry run. Set APPROVE_RUN=1 to train.'; exit 0; fi
mkdir -p "$PROJECT/_logs"
log="$(mktemp -d "$PROJECT/_logs/seed${SEED}_XXXXXXXX")"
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
