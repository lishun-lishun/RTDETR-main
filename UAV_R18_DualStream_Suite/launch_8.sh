#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

GPUS="${GPUS:-0,1,2,3,4,5,6,7}"
EPOCHS="${EPOCHS:-200}"
DATASET="${DATASET:-DUT-Anti-UAV}"
ONLY="${ONLY:-all}"
PROJECT="${PROJECT:-$ROOT/Final_UAV_R18_DualStream}"
DATA_ARGS=()
if [[ -n "${DATA:-}" ]]; then
  DATA_ARGS=(--data "$DATA")
fi
EXTRA_ARGS=("$@")

export PYTHONHASHSEED=0
export PYTHONUTF8=1
export PYTHONUNBUFFERED=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export NVIDIA_TF32_OVERRIDE=0
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

python UAV_R18_DualStream_Suite/install.py --apply
python -m UAV_R18_DualStream_Suite.specs

python -u UAV_R18_DualStream_Suite/train_queue.py \
  --dataset "$DATASET" \
  --project "$PROJECT" \
  --gpus "$GPUS" \
  --epochs "$EPOCHS" \
  --only "$ONLY" \
  "${DATA_ARGS[@]}" \
  "${EXTRA_ARGS[@]}"

LOG_DIR="$PROJECT/$DATASET/_logs"
mkdir -p "$LOG_DIR"
STAMP="$(date +%Y%m%d_%H%M%S)"
MASTER="$LOG_DIR/master_${STAMP}.log"

nohup python -u UAV_R18_DualStream_Suite/train_queue.py \
  --dataset "$DATASET" \
  --project "$PROJECT" \
  --gpus "$GPUS" \
  --epochs "$EPOCHS" \
  --only "$ONLY" \
  "${DATA_ARGS[@]}" \
  "${EXTRA_ARGS[@]}" \
  --execute >"$MASTER" 2>&1 </dev/null &

PID=$!
echo "QUEUE_PID=$PID"
echo "MASTER=$MASTER"
sleep 2
cat "$MASTER" || true
