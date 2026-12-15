#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$HERE")"
cd "$ROOT"
# 8 GPU defaults: repeat V1 E6/E7 in separate project, plus 6 V2 variants.
export GPUS="${GPUS:-0,1,2,3,4,5,6,7}"
export ONLY="${ONLY:-E6,E7,E8,E9,E10,E11,E12,E13}"
export PROJECT="${PROJECT:-$ROOT/runs/SURE_MUG_V2}"
exec bash SURE_HNP_Suite/launch_8.sh "$@"
