#!/usr/bin/env bash
# DUT, seed 9, both on GPU 7:  FNG_s9 = full model without the detail gain,  G_s9 = native R18 with the detail gain
#   bash ScaleLoop_Suite/run_gpu7_s9.sh smoke    two epochs on a few images
#   bash ScaleLoop_Suite/run_gpu7_s9.sh          start in the background; an interrupted run goes on after its last checkpoint
#   bash ScaleLoop_Suite/run_gpu7_s9.sh status   epochs and last results
set -eu
MODE=${1:-start}; GPU=${GPU:-7}; EXPS=${EXPS:-"FNG_s9 G_s9"}; PY=${PY:-python}; NEED=7500
[ -f ScaleLoop_Suite/specs.py ] || { echo "Run this in the RTDETR-main folder"; exit 1; }
grep -q FNG_FullNoGain ScaleLoop_Suite/specs.py || { echo "FNG is missing here: git pull first"; exit 1; }
DATA=$(realpath "${DATA:-dataset/DUT-Anti-UAV.yaml}"); OUT=$(realpath -m "${OUT:-runs}"); EXTRA=()
if [ "$MODE" = smoke ]; then OUT=$(mktemp -d "$PWD/runs/gpu7_smoke_XXXXXX"); EXTRA=(--smoke); fi

info() {  # suite, experiment, state, epoch, folder
  "$PY" - "$1" "$OUT" <<'P'
import sys
from pathlib import Path
sys.path.insert(0, ".")
from ScaleLoop_Suite.tools.relay import Run, locked
r = Run(sys.argv[1], Path(sys.argv[2]))
print(r.suite, r.exp, "running" if locked(r.project, r.name) else r.state(), r.epoch(), r.dir)
P
}

if [ "$MODE" = status ]; then
  for e in $EXPS; do
    read -r suite exp state epoch dir <<< "$(info "$e")"; echo "$e: $state, epoch $epoch/200"
    if [ "$epoch" -gt 0 ]; then tail -n 1 "$dir/results.csv" | awk -F, '{printf "   mAP50 %.2f   mAP50:95 %.2f\n", 100*$7, 100*$8}'; fi
  done
  exit
fi
[ "$MODE" = start ] || [ "$MODE" = smoke ] || { echo "Use: smoke, status or nothing"; exit 1; }

TODO=(); LINES=()
for e in $EXPS; do
  line=$(info "$e"); read -r suite exp state epoch dir <<< "$line"
  case $state in
    running|finished) echo "$e: already $state, epoch $epoch, left alone";;
    empty) echo "$e: $dir has no checkpoint; move that folder away and start again"; exit 1;;
    *) TODO+=("$e"); LINES+=("$line");;
  esac
done
[ ${#TODO[@]} -gt 0 ] || exit 0
free=$(nvidia-smi -i "$GPU" --query-gpu=memory.free --format=csv,noheader,nounits); want=$((NEED * ${#TODO[@]}))
[ "$free" -ge "$want" ] || { echo "GPU $GPU has $free MiB free, $want are needed. Nothing was started. On the card now:"; nvidia-smi -i "$GPU" --query-compute-apps=pid,used_memory --format=csv; exit 1; }

export CUDA_VISIBLE_DEVICES=$GPU PYTHONHASHSEED=0 PYTHONUNBUFFERED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 NVIDIA_TF32_OVERRIDE=0 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
mkdir -p "$OUT/gpu7_logs"; PIDS=(); LOGS=()
for i in "${!TODO[@]}"; do
  read -r suite exp state epoch dir <<< "${LINES[$i]}"
  project=$OUT/$suite/round_main; log=$OUT/gpu7_logs/${TODO[$i]}_$(date +%m%d_%H%M%S).log
  cmd=("$PY" -u "${suite}_Suite/tools/train_one.py" --exp "$exp" --project "$project" --data "$DATA" --device "$GPU" --execute "${EXTRA[@]}")
  if [ "$state" = stopped ]; then
    if [ "$suite" = BalanceConv ]; then cmd=(env PROJECT="$project" "$PY" -u BalanceConv_Suite/tools/resume.py --one "$exp"); else cmd+=(--resume); fi
  fi
  setsid nohup "${cmd[@]}" > "$log" 2>&1 < /dev/null &
  PIDS+=($!); LOGS+=("$log"); echo "${TODO[$i]}: started on GPU $GPU$([ "$state" = stopped ] && echo ", goes on after epoch $epoch"), log $log"
  [ "$i" -eq $((${#TODO[@]} - 1)) ] || sleep 20
done

if [ "$MODE" = smoke ]; then
  bad=0; for i in "${!PIDS[@]}"; do if wait "${PIDS[$i]}"; then echo "${TODO[$i]}: OK"; else bad=1; echo "${TODO[$i]}: FAILED"; tail -n 5 "${LOGS[$i]}"; fi; done
  if [ $bad = 0 ]; then rm -r "$OUT"; echo "[SMOKE OK]"; fi
  exit $bad
fi
sleep 45; bad=0
for i in "${!PIDS[@]}"; do
  if kill -0 "${PIDS[$i]}" 2>/dev/null; then echo "${TODO[$i]}: training"; else bad=1; echo "${TODO[$i]}: STOPPED"; tail -n 5 "${LOGS[$i]}"; fi
done
[ $bad = 0 ] && echo "Logging out does not matter. Progress: bash $0 status"
exit $bad
