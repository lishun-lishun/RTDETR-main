#!/usr/bin/env bash
# T1-T8 get the first eight slots. R18 starts on the first slot that frees up.
# ONLY=full also queues the three T4 controls. ONLY=controls runs those three alone.
set -euo pipefail
cd "$(dirname "$0")/.."

gpus=${GPUS-0,1,2,3,4,5,6,7}
cmd=(python -u UAV_R18_T_Suite/train_queue.py --dataset DUT-Anti-UAV
     --data dataset/DUT-Anti-UAV.yaml --only "${ONLY-all}" --gpus "$gpus")
if [[ $# -gt 1 || ( $# -eq 1 && "$1" != --dry-run && "$1" != --force-restart ) ]]; then
    echo "Usage: [GPUS=0,1,...] [ONLY=all] bash UAV_R18_T_Suite/launch_8.sh [--dry-run | --force-restart]" >&2
    exit 2
fi
if [[ ${1-} == --force-restart ]]; then
    cmd+=(--force-restart)  # The shared scratch trainer archives prior output under _previous.
fi

# Validate the inherited device mask, experiment IDs, dataset, recipe and output paths first.
"${cmd[@]}"
if [[ ${1-} == --dry-run ]]; then
    exit 0
fi

# Check the requested *physical* IDs even on hosts with a non-contiguous mask.
CUDA_VISIBLE_DEVICES="${gpus//[[:space:]]/}" python - <<'PY'
import os
import torch

gpus = os.environ["CUDA_VISIBLE_DEVICES"]
found = torch.cuda.device_count()
if not torch.cuda.is_available() or found != len(gpus.split(",")):
    raise SystemExit(f"Requested GPUs {gpus}, CUDA sees {found}. Check GPUS and CUDA_VISIBLE_DEVICES.")
print(f"[CUDA] GPUs={gpus} count={found}")
PY

logs=Final_UAV_R18_T/DUT-Anti-UAV/_logs
mkdir -p "$logs"
master=$(mktemp "$logs/master_$(date +%Y%m%d_%H%M%S)_XXXXXX.log")
nohup env OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "${cmd[@]}" --execute >"$master" 2>&1 </dev/null &
pid=$!
echo "QUEUE_PID=$pid MASTER=$master"
sleep 3
tail -n 12 "$master"
if ! kill -0 "$pid" 2>/dev/null; then
    wait "$pid"
fi
