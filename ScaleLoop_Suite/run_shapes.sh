#!/usr/bin/env bash
# Six experiments, one per card: two structures on three datasets, 200 epochs, seed 6. One command for each half of an eight-card server:
#   bash ScaleLoop_Suite/run_shapes.sh lock     FNG with learned shapes, sharpness locked:        card 0 DUT, card 1 TIB-Net, card 2 Det-Fly
#   bash ScaleLoop_Suite/run_shapes.sh norm     FNG with learned shapes, detail normalisation:    card 4 DUT, card 5 TIB-Net, card 6 Det-Fly
# A second word does something else than starting:  check (starts nothing) | smoke (two epochs on a few images) | stop
# After a break the same command goes on from the last checkpoints. Remaining time: python ScaleLoop_Suite/tools/remaining.py
# A dataset that is not next to this folder:  TIB=/path/to/TIB-Net DET=/path/to/Det-Fly bash ScaleLoop_Suite/run_shapes.sh lock
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
case "$1" in
  lock) arm=${LOCK:-FSL}; card=0 ;;
  norm) arm=FSN; card=4 ;;
  *) sed -n '2,8p' "$0"; exit 2 ;;
esac
do=${2:-start}; logs=$(mktemp -d); pids=(); names=(); bad=0
[ "$do" = start ] && echo "正在启动三个训练，大约要等两三分钟……"
[ "$do" = smoke ] && echo "正在试跑，要等几分钟……"
for data in DUT "${TIB:-TIB-Net}" "${DET:-Det-Fly}"; do
  python ScaleLoop_Suite/tools/base_fng.py "$do" --data "$data" --gpu "$card:1" --seeds "${SEED:-6}" --arms "$arm" > "$logs/$card" 2>&1 &
  pids+=($!); names+=("$card"); card=$((card + 1))
done
for i in 0 1 2; do
  wait "${pids[$i]}"; code=$?
  echo; echo "===== 卡 ${names[$i]} ====="; cat "$logs/${names[$i]}"
  [ $code = 0 ] || { bad=1; echo "卡 ${names[$i]}：没有成功（见上面的说明），其他卡不受影响"; }
done
rm -r "$logs"
exit $bad
