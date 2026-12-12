#!/usr/bin/env bash
# Example: bash UAV_B4_Neck_Suite/launch_8.sh --gpus 0,2,3,4,5,6,7 --share-gpu 7 --force-restart
set -euo pipefail
cd "$(dirname "$0")/.."
usage() {
    echo 'Usage: bash UAV_B4_Neck_Suite/launch_8.sh [--gpus ID,...] [--share-gpu ID] [--force-restart]' >&2
    exit 2
}
cmd=(python -u UAV_B4_Neck_Suite/train_queue.py --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --only all)
while (( $# )); do
    case "$1" in
        --gpus|--share-gpu)
            [[ $# -ge 2 && "$2" =~ ^[0-9,]+$ ]] || usage
            cmd+=("$1" "$2")
            shift 2 ;;
        --force-restart) cmd+=("$1"); shift ;;
        *) usage ;;
    esac
done
"${cmd[@]}"
logs=Final_UAV_B4_Necks/DUT-Anti-UAV/_logs
mkdir -p "$logs"
master=$(mktemp "$logs/master_$(date +%Y%m%d_%H%M%S)_XXXXXX.log")
nohup env OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "${cmd[@]}" --execute >"$master" 2>&1 </dev/null &
pid=$!
echo "QUEUE_PID=$pid MASTER=$master"
sleep 3
tail -n 12 "$master"
if ! kill -0 "$pid" 2>/dev/null; then
    wait "$pid"
fi
