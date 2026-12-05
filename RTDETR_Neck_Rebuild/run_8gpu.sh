#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1
data_yaml=${1:-dataset/DUT-Anti-UAV.yaml}
trainer=RTDETR_Neck_Rebuild/train.py

if [[ ! -f "$trainer" || ! -f "$data_yaml" ]]; then
    printf '[ERROR] Missing training entry or dataset YAML: %s / %s\n' "$trainer" "$data_yaml" >&2
    exit 1
fi
if ! grep -q 'NECK_REBUILD_BEGIN' ultralytics/nn/tasks.py; then
    printf '%s\n' '[ERROR] Run python RTDETR_Neck_Rebuild/install.py --apply first.' >&2
    exit 1
fi

jobs=(
    exp31:n51 exp31:n52 exp31:n53 exp31:n54 exp31:n55 exp31:n56 exp31:n57
    exp32:n51 exp32:n52 exp32:n53 exp32:n54 exp32:n55 exp32:n56 exp32:n57
    exp31:n51_96 exp31:n51_control exp31:n52_control exp31:n53_control exp31:n53_aux0
)
for job in "${jobs[@]}"; do
    IFS=: read -r backbone variant <<< "$job"
    [[ "$variant" == n53_aux0 ]] && variant=n53
    config="RTDETR_Neck_Rebuild/configs/${backbone}_${variant}.yaml"
    if [[ ! -f "$config" ]]; then
        printf '[ERROR] Missing configuration: %s\n' "$config" >&2
        exit 1
    fi
done

# Each Exp31/Exp32 worker inherits exp31_legacy from train.py.
log_root=runs/neck_rebuild_exp31_legacy_queue
mkdir -p "$log_root" || exit 1
log_dir=$(mktemp -d "$log_root/$(date +%Y%m%d_%H%M%S)_XXXXXX") || exit 1
printf '[LOG DIR] %s\n' "$log_dir"
failed=0
for ((start=0; start<${#jobs[@]}; start+=8)); do
    pids=()
    names=()
    for ((gpu=0; gpu<8 && start+gpu<${#jobs[@]}; gpu++)); do
        IFS=: read -r backbone variant <<< "${jobs[start+gpu]}"
        name="$backbone-$variant"
        extra=()
        case "$variant" in
            n52|n52_control) extra=(--diag-n52) ;;
            n53_aux0) variant=n53; extra=(--aux-weight=0.0) ;;
        esac
        printf '[START] GPU %s %s\n' "$gpu" "$name"
        CUDA_VISIBLE_DEVICES="$gpu" python -u "$trainer" \
            --backbone="$backbone" --variant="$variant" --dataset=DUT-Anti-UAV \
            --data="$data_yaml" --device="$gpu" "${extra[@]}" --execute \
            > "$log_dir/$name.log" 2>&1 &
        pids+=("$!")
        names+=("$name")
    done
    for i in "${!pids[@]}"; do
        if wait "${pids[i]}"; then
            printf '[DONE] %s\n' "${names[i]}"
        else
            printf '[FAILED] %s (exit=%s); see %s/%s.log\n' "${names[i]}" "$?" "$log_dir" "${names[i]}"
            failed=1
        fi
    done
done
exit "$failed"
