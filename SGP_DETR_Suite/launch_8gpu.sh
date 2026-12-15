#!/usr/bin/env bash
set -euo pipefail

GPUS="${GPUS:-0,1,2,3,4,5,6,7}"
ONLY="${ONLY:-main8}"
TRACK="${TRACK:-imagenet}"
DATASET="${DATASET:-DUT-Anti-UAV}"
DATA="${DATA:-dataset/${DATASET}.yaml}"
EPOCHS="${EPOCHS:-200}"
BATCH="${BATCH:-8}"
SEED="${SEED:-0}"

python -u -m SGP_DETR_Suite.train_queue \
  --gpus "${GPUS}" \
  --only "${ONLY}" \
  --track "${TRACK}" \
  --dataset "${DATASET}" \
  --data "${DATA}" \
  --epochs "${EPOCHS}" \
  --batch "${BATCH}" \
  --seed "${SEED}" \
  "$@"
