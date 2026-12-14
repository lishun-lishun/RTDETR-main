#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
suite=UAVDETR_Official_Suite
py="$suite/.runtime/venv/bin/python"
if [[ ! -x "$py" ]]; then
    bash "$suite/prepare.sh"
fi
cmd=("$py" -u "$suite/train_uavdetr.py" "$@")
for arg in "$@"; do
    if [[ "$arg" == --execute ]]; then
        echo "launch.sh starts training itself. Omit --execute." >&2
        exit 2
    fi
done
"${cmd[@]}"
mkdir -p Final_UAVDETR_Official
log=$(mktemp Final_UAVDETR_Official/launch_XXXXXX.log)
nohup "${cmd[@]}" --execute >"$log" 2>&1 </dev/null &
pid=$!
echo "PID=$pid LOG=$log"
sleep 4
tail -n 12 "$log"
if ! kill -0 "$pid" 2>/dev/null; then wait "$pid"; fi
