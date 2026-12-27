#!/usr/bin/env bash
# DUT, seed 9, the two models with the deeper recurrent backbone, one run per card:
#   A1NGD_s9 = innovation 1 alone (backbone),  FNGD_s9 = the full model (backbone, neck, decoder);  both without the detail gain
#   bash ScaleLoop_Suite/run_deeper_s9.sh smoke    two epochs on a few images
#   bash ScaleLoop_Suite/run_deeper_s9.sh          start in the background; an interrupted run goes on after its last checkpoint
#   bash ScaleLoop_Suite/run_deeper_s9.sh status   epochs and last results
# Cards 4 and 5 (GPUS="..." for others). A card with another program, or one that a running relay fills, is left out: one program per card.
set -eu
MODE=${1:-start}; GPUS=${GPUS:-"4 5"}; EXPS=${EXPS:-"A1NGD_s9 FNGD_s9"}; PY=${PY:-python}; IDLE=${IDLE:-1000}
[ -f ScaleLoop_Suite/specs.py ] || { echo "Run this in the RTDETR-main folder"; exit 1; }
grep -q A1NGD_ ScaleLoop_Suite/specs.py || { echo "A1NGD is missing here: git pull first"; exit 1; }
DATA=$(realpath "${DATA:-dataset/DUT-Anti-UAV.yaml}"); OUT=$(realpath -m "${OUT:-runs}"); REAL=$OUT; EXTRA=()
if [ "$MODE" = smoke ]; then mkdir -p "$PWD/runs"; OUT=$(mktemp -d "$PWD/runs/deeper_smoke_XXXXXX"); EXTRA=(--smoke); fi

info() {  # experiment, state, epoch, folder
  "$PY" - "$1" "$OUT" <<'P'
import sys
from pathlib import Path
sys.path.insert(0, ".")
from ScaleLoop_Suite.tools.relay import Run, locked
r = Run(sys.argv[1], Path(sys.argv[2]))
print(r.exp, "running" if locked(r.project, r.name) else r.state(), r.epoch(), r.dir)
P
}

relay_cards() {  # cards of a relay that is still running
  "$PY" - "$REAL" <<'P'
import sys
from pathlib import Path
sys.path.insert(0, ".")
from ScaleLoop_Suite.tools.relay import locked, read
folder = Path(sys.argv[1]) / "ScaleLoop/relay"
print(*(read(folder / "state.json").get("gpus", []) if folder.is_dir() and locked(folder, "relay") else []))
P
}

if [ "$MODE" = status ]; then
  for e in $EXPS; do
    read -r exp state epoch dir <<< "$(info "$e")"; echo "$e: $state, epoch $epoch/200"
    if [ "$epoch" -gt 0 ]; then tail -n 1 "$dir/results.csv" | awk -F, '{printf "   mAP50 %.2f   mAP50:95 %.2f\n", 100*$7, 100*$8}'; fi
  done
  exit
fi
[ "$MODE" = start ] || [ "$MODE" = smoke ] || { echo "Use: smoke, status or nothing"; exit 1; }

TODO=(); FOUND=()
for e in $EXPS; do
  line=$(info "$e"); read -r exp state epoch dir <<< "$line"
  case $state in
    running|finished) echo "$e: already $state, epoch $epoch, left alone";;
    empty) echo "$e: $dir has no checkpoint; move that folder away and start again"; exit 1;;
    *) TODO+=("$e"); FOUND+=("$line");;
  esac
done
[ ${#TODO[@]} -gt 0 ] || exit 0

FREE=(); RELAY=" $(relay_cards) "
for g in $GPUS; do
  used=$(nvidia-smi -i "$g" --query-gpu=memory.used --format=csv,noheader,nounits)
  if [[ $RELAY == *" $g "* ]]; then echo "GPU $g: left out, the relay fills it"
  elif [ "$used" -gt "$IDLE" ]; then echo "GPU $g: left out, $used MiB are in use"
  else FREE+=("$g"); fi
done
[ ${#FREE[@]} -gt 0 ] || { echo "No empty card among $GPUS. Nothing was started."; [ "$MODE" = smoke ] && rm -r "$OUT"; exit 1; }

export PYTHONHASHSEED=0 PYTHONUNBUFFERED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 NVIDIA_TF32_OVERRIDE=0 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
mkdir -p "$OUT/deeper_logs"; PIDS=(); LOGS=(); LEFT=0
for i in "${!TODO[@]}"; do
  if [ "$i" -ge ${#FREE[@]} ]; then echo "${TODO[$i]}: NOT started, no empty card; run this script again when one is empty"; LEFT=1; continue; fi
  read -r exp state epoch dir <<< "${FOUND[$i]}"; g=${FREE[$i]}
  log=$OUT/deeper_logs/${TODO[$i]}_$(date +%m%d_%H%M%S).log
  cmd=("$PY" -u ScaleLoop_Suite/tools/train_one.py --exp "$exp" --project "$OUT/ScaleLoop/round_main" --data "$DATA" --device "$g" --execute "${EXTRA[@]}")
  if [ "$state" = stopped ]; then cmd+=(--resume); fi
  CUDA_VISIBLE_DEVICES=$g setsid nohup "${cmd[@]}" > "$log" 2>&1 < /dev/null &
  PIDS+=($!); LOGS+=("$log"); echo "${TODO[$i]}: started on GPU $g$([ "$state" = stopped ] && echo ", goes on after epoch $epoch"), log $log"
done

if [ "$MODE" = smoke ]; then
  bad=0; for i in "${!PIDS[@]}"; do if wait "${PIDS[$i]}"; then echo "${TODO[$i]}: OK"; else bad=1; echo "${TODO[$i]}: FAILED"; tail -n 5 "${LOGS[$i]}"; fi; done
  if [ $bad = 0 ]; then rm -r "$OUT"; [ $LEFT = 1 ] || echo "[SMOKE OK]"; fi
  exit $bad
fi
sleep 45; bad=0
for i in "${!PIDS[@]}"; do
  if kill -0 "${PIDS[$i]}" 2>/dev/null; then echo "${TODO[$i]}: training"; else bad=1; echo "${TODO[$i]}: STOPPED"; tail -n 5 "${LOGS[$i]}"; fi
done
[ $bad = 0 ] && echo "Logging out does not matter. Progress: bash $0 status"
exit $bad
