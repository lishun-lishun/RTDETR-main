#!/usr/bin/env bash
set -euo pipefail
SUITE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${REPO:-$(dirname "$SUITE")}"; cd "$ROOT"
GPUS="${GPUS:-0,1,2,3,4,5,6,7}"; EPOCHS="${EPOCHS:-150}"; DATA="${DATA:-dataset/DUT-Anti-UAV.yaml}"; PROJECT="${PROJECT:-$ROOT/runs/CDG_DETR}"; SEED="${SEED:-0}"; ONLY="${ONLY:-E0,E1,E2,E3,E4,E5,E6,E7}"; BATCH="${BATCH:-8}"
export PYTHONHASHSEED="$SEED" PYTHONUNBUFFERED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
[[ -f "$DATA" ]] || { echo "Missing data: $DATA"; exit 1; }
python "$SUITE/tools/install.py" --repo "$ROOT" --apply
python "$SUITE/tools/generate.py" --base "$ROOT/ultralytics/cfg/models/rt-detr/rtdetr-r18.yaml" --out "$SUITE/configs/generated"
IFS=, read -ra gpu <<< "$GPUS"; IFS=, read -ra exp <<< "$ONLY"
[[ ${#gpu[@]} -ge ${#exp[@]} ]] || { echo 'Need one GPU per selected experiment; no silent queue'; exit 1; }
mkdir -p "$PROJECT/_logs"
pids=(); status=0; trap 'for pid in "${pids[@]}"; do kill "$pid" 2>/dev/null || true; done; exit 130' INT TERM
for i in "${!exp[@]}"; do
  files=("$SUITE/configs/generated/${exp[$i]}_"*.yaml); [[ ${#files[@]} == 1 && -f "${files[0]}" ]] || { echo "Unknown or ambiguous experiment ${exp[$i]}"; exit 1; }
  CUDA_VISIBLE_DEVICES="${gpu[$i]}" python -u "$SUITE/tools/train_one.py" --repo "$ROOT" --model "${files[0]}" --data "$DATA" --project "$PROJECT" --epochs "$EPOCHS" --seed "$SEED" --batch "$BATCH" "$@" >"$PROJECT/_logs/${exp[$i]}_seed${SEED}_$(date +%Y%m%d_%H%M%S).log" 2>&1 & pids+=("$!")
  echo "${exp[$i]} GPU=${gpu[$i]} PID=${pids[-1]}"
done
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
exit "$status"
