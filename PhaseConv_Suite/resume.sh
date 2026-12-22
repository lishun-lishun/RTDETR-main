#!/usr/bin/env bash
# Resume interrupted runs of a round in place, one physical GPU per run. Finished runs are skipped.
# ONLY=D_DualPhase_s8,C_PhaseConv_s9 a subset (default: every unfinished run of the round), GPUS=0,1,... one GPU per run.
# Every run is checked (dry run) first. Set APPROVE_RUN=1 to train.
set -euo pipefail
SUITE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$SUITE")"
cd "$ROOT"
GPUS="${GPUS:-0,1,2,3,4,5,6,7}"
ROUND="${ROUND:-main}"
AUG="${AUG:-native}"
PROJECT="${PROJECT:-$ROOT/runs/PhaseConv/round_$ROUND}"
export PYTHONHASHSEED=0 PYTHONUNBUFFERED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 NVIDIA_TF32_OVERRIDE=0
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
[[ $# -eq 0 ]] || { echo 'Use ROUND, AUG, ONLY, GPUS, PROJECT or APPROVE_RUN environment variables'; exit 2; }
job=(python -u "$SUITE/tools/resume_one.py")
runs=()
if [[ -n "${ONLY:-}" ]]; then
  IFS=, read -ra names <<< "$ONLY"
  for n in "${names[@]}"; do runs+=("$PROJECT/${n}_${AUG}_e200"); done
else
  for d in "$PROJECT"/*_"${AUG}"_e200; do [[ -d "$d" ]] && runs+=("$d"); done
fi
todo=()
for r in "${runs[@]}"; do
  out="$("${job[@]}" --run "$r")"; echo "$out"
  [[ "$out" == *"[PLAN]"* ]] && todo+=("$r")
done
[[ ${#todo[@]} -gt 0 ]] || { echo 'Nothing to resume.'; exit 0; }
IFS=, read -ra gpu <<< "$GPUS"
[[ ${#gpu[@]} -ge ${#todo[@]} ]] || { echo "Need one GPU per run: ${#todo[@]} runs, ${#gpu[@]} GPUs"; exit 2; }
for i in "${!todo[@]}"; do echo "[GPU ${gpu[i]}] $(basename "${todo[i]}")"; done
if [[ "${APPROVE_RUN:-0}" != 1 ]]; then echo 'Dry run. Set APPROVE_RUN=1 to train.'; exit 0; fi
mkdir -p "$PROJECT/_logs"
log="$(mktemp -d "$PROJECT/_logs/resume_XXXXXXXX")"
pids=()
status=0
trap 'for pid in "${pids[@]}"; do kill "$pid" 2>/dev/null || true; done; exit 130' INT TERM
for i in "${!todo[@]}"; do
  g=${gpu[i]}; n=$(basename "${todo[i]}")
  CUDA_VISIBLE_DEVICES="$g" "${job[@]}" --run "${todo[i]}" --device "$g" --execute > "$log/$n.log" 2>&1 &
  pids+=("$!")
  echo "[START] $n GPU=$g PID=$! log=$log/$n.log"
done
for i in "${!pids[@]}"; do
  if wait "${pids[i]}"; then echo "[DONE] $(basename "${todo[i]}")"; else echo "[FAILED] $(basename "${todo[i]}") exit=$?"; status=1; fi
done
exit "$status"
