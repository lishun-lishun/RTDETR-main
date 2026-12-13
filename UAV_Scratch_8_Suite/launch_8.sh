#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $# -gt 1 || ( $# -eq 1 && "${1-}" != "--force-restart" ) ]]; then
    echo "Usage: bash UAV_Scratch_8_Suite/launch_8.sh [--force-restart]" >&2
    exit 2
fi
cmd=(python -u UAV_Scratch_8_Suite/train_queue.py --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --only all --gpus 0,1,2,3,4,5,6,7 "$@")
"${cmd[@]}"
python -c 'import torch; n=torch.cuda.device_count(); print("Visible GPUs:", n); raise SystemExit(0 if n >= 8 else "Eight GPUs required for this launcher")'
logs=Final_UAV_Scratch_8/DUT-Anti-UAV/_logs
mkdir -p "$logs"
master=$(mktemp "$logs/master_$(date +%Y%m%d_%H%M%S)_XXXXXX.log")
nohup env OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "${cmd[@]}" --execute >"$master" 2>&1 </dev/null &
pid=$!
echo "QUEUE_PID=$pid MASTER=$master"
sleep 3
tail -n 10 "$master"
if ! kill -0 "$pid" 2>/dev/null; then
    wait "$pid"
fi
