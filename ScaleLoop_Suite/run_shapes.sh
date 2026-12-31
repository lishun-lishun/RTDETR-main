#!/usr/bin/env bash
# Six experiments, one per card: two structures on three datasets, 200 epochs, seed 6, in two batches with one command each:
#   bash ScaleLoop_Suite/run_shapes.sh 1     cards 0 1 2: sharpness locked on DUT, TIB-Net, Det-Fly;  card 3: detail normalisation on DUT
#   bash ScaleLoop_Suite/run_shapes.sh 2     cards 4 5:   detail normalisation on TIB-Net, Det-Fly
# A second word does something else than starting:  check (starts nothing) | smoke (two epochs on a few images) | stop
# After a break the same command goes on from the last checkpoints. Remaining time: python ScaleLoop_Suite/tools/remaining.py
# A dataset that is not next to this folder:  TIB=/path/to/TIB-Net DET=/path/to/Det-Fly bash ScaleLoop_Suite/run_shapes.sh 1
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
lock=${LOCK:-FSL}; tib=${TIB:-TIB-Net}; det=${DET:-Det-Fly}
case "$1" in  # card, structure, dataset
  1) cards=(0 1 2 3); arms=("$lock" "$lock" "$lock" FSN); sets=(DUT "$tib" "$det" DUT) ;;
  2) cards=(4 5); arms=(FSN FSN); sets=("$tib" "$det") ;;
  *) sed -n '2,8p' "$0"; exit 2 ;;
esac
do=${2:-start}; logs=$(mktemp -d); pids=(); bad=0
[ "$do" = start ] && echo "正在启动 ${#cards[@]} 个训练，大约要等两三分钟……"
[ "$do" = smoke ] && echo "正在试跑，要等几分钟……"
for i in "${!cards[@]}"; do
  python ScaleLoop_Suite/tools/base_fng.py "$do" --data "${sets[$i]}" --gpu "${cards[$i]}:1" --seeds "${SEED:-6}" --arms "${arms[$i]}" > "$logs/$i" 2>&1 &
  pids+=($!)
done
for i in "${!cards[@]}"; do
  wait "${pids[$i]}"; code=$?
  echo; echo "===== 卡 ${cards[$i]} ====="; cat "$logs/$i"
  [ $code = 0 ] || { bad=1; echo "卡 ${cards[$i]}：没有成功（见上面的说明），其他卡不受影响"; }
done
rm -r "$logs"
exit $bad
