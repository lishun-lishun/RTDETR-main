#!/usr/bin/env bash
# Six tdn_FL runs with OneWarp. Default: preflight only. SMOKE=1 uses two epochs.
set -euo pipefail
SUITE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$SUITE")"
cd "$ROOT"
[[ $# == 0 ]] || { echo 'Use APPROVE_RUN, SMOKE, PROJECT or DATA environment variables.' >&2; exit 2; }
PROJECT="${PROJECT:-$ROOT/runs/PhaseFDR/roundtdn_FL}"
DATA="${DATA:-dataset/DUT-Anti-UAV.yaml}"
export PYTHONHASHSEED=0 PYTHONUNBUFFERED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 NVIDIA_TF32_OVERRIDE=0
export CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"

exp=(T_TDN_s4 FL_FDR_LQE_s4 FL_FDR_LQE_s5 FLT_FDR_LQE_TDN_s4 FLT_FDR_LQE_TDN_s5 T_TDN_s5)
gpu=(0 1 1 2 2 0)
job=(python -u "$SUITE/tools/train_one.py" --project "$PROJECT" --data "$DATA" --aug onewarp)
case "${SMOKE:-0}" in
  0) ;;
  1) job+=(--smoke) ;;
  *) echo 'SMOKE must be 0 or 1' >&2; exit 2 ;;
esac

# Validate all six selections, including the deferred one, before starting any worker.
for i in "${!exp[@]}"; do
  echo "[PLAN] ${exp[i]} GPU=${gpu[i]}"
  CUDA_VISIBLE_DEVICES="${gpu[i]}" "${job[@]}" --exp "${exp[i]}" --device "${gpu[i]}"
done
echo "[QUEUE] GPU=0 ${exp[0]} -> ${exp[5]} (on success only)"
if [[ "${APPROVE_RUN:-0}" != 1 ]]; then
  echo 'Dry run. Set APPROVE_RUN=1 to train.'
  exit 0
fi

mkdir -p "$PROJECT/_logs"
logs="$(mktemp -d "$PROJECT/_logs/tdn3_XXXXXXXX")"
echo "[LOGS] $logs"
pids=()
stop_workers() {
  trap - INT TERM
  for pid in "${pids[@]}"; do kill -TERM "$pid" 2>/dev/null || true; done
  wait || true
  exit 130
}
trap stop_workers INT TERM

start_job() {
  local idx=$1 name="${exp[$1]}" card="${gpu[$1]}"
  CUDA_VISIBLE_DEVICES="$card" "${job[@]}" --exp "$name" --device "$card" --execute >"$logs/$name.log" 2>&1 &
  pids[idx]=$!
  echo "[START] $name GPU=$card PID=${pids[idx]} log=$logs/$name.log"
}

wait_job() {
  local idx=$1 rc=0
  wait "${pids[idx]}" || rc=$?
  unset "pids[$idx]"
  if (( rc )); then
    echo "[FAILED] ${exp[idx]} exit=$rc log=$logs/${exp[idx]}.log"
    return "$rc"
  fi
  echo "[DONE] ${exp[idx]}"
}

for i in 0 1 2 3 4; do start_job "$i"; done
status=0
# Only GPU 0 has a dependency. Never wait for GPUs 1/2 before dispatching s5.
if wait_job 0; then
  start_job 5
else
  echo "[SKIPPED] ${exp[5]} because ${exp[0]} failed"
  status=1
fi
for i in "${!pids[@]}"; do wait_job "$i" || status=1; done
echo "[FINISH] status=$status logs=$logs"
exit "$status"
