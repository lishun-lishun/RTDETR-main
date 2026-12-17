#!/usr/bin/env bash
# Preflight a single assignment or all three on one server. --execute uses nohup for each job.
set -euo pipefail
suite="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="$(dirname "$suite")"
usage() {
  echo 'Usage: bash SSPC_Suite/launch.sh 4090 {A2|A4|A5|all} [--execute]' >&2
  echo '       bash SSPC_Suite/launch.sh A30  {A8|A9|A10|all} [--execute]' >&2
  exit 2
}
[[ $# == 2 || ( $# == 3 && $3 == --execute ) ]] || usage
host=${1^^}
case "$host" in
  4090) experiments=(A2 A4 A5); devices=(3 4 5) ;;
  A30)  experiments=(A8 A9 A10); devices=(0 1 2) ;;
  *) usage ;;
esac
selected=()
gpus=()
for i in "${!experiments[@]}"; do
  if [[ ${2^^} == ALL || ${2^^} == "${experiments[i]}" ]]; then
    selected+=("${experiments[i]}")
    gpus+=("${devices[i]}")
  fi
done
[[ ${#selected[@]} -gt 0 ]] || usage
export ONLY="$(IFS=,; echo "${selected[*]}")" GPUS="$(IFS=,; echo "${gpus[*]}")"
export PROJECT="${SSPC_ROOT:-$root/runs/SSPC}/$host"
export DATA="${SSPC_DATA:-dataset/DUT-Anti-UAV.yaml}"
export SEED=0 BATCH=8 SMOKE=0 SSPC_BACKGROUND=1 APPROVE_RUN=0
if [[ $# == 3 ]]; then export APPROVE_RUN=1; fi
exec bash "$suite/launch_8.sh"
