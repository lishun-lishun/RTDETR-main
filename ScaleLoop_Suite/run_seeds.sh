#!/usr/bin/env bash
# One structure (FSA) with the seeds 6-10 on DUT, TIB-Net and Det-Fly: 15 runs of 200 epochs, all at the same time, at most two on a card, in two batches:
#   bash ScaleLoop_Suite/run_seeds.sh 1     cards 0 1 2: Det-Fly + TIB-Net, seeds 6 7 8;   card 3: DUT, seeds 6 7
#   bash ScaleLoop_Suite/run_seeds.sh 2     cards 4 5:   Det-Fly + TIB-Net, seeds 9 10;    card 6: DUT, seeds 8 9;   card 7: DUT, seed 10
# A second word does something else than starting:  check (starts nothing) | smoke (two epochs on a few images) | stop
# After a break the same command goes on from the last checkpoints. Remaining time: python ScaleLoop_Suite/tools/remaining.py
# Det-Fly takes longest, so each of its runs shares the card with a short one of TIB-Net. Another structure: ARM=FNN bash ScaleLoop_Suite/run_seeds.sh 1
# A dataset that is not next to this folder:  TIB=/path/to/TIB-Net DET=/path/to/Det-Fly bash ScaleLoop_Suite/run_seeds.sh 1
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
tib=${TIB:-TIB-Net}; det=${DET:-Det-Fly}
case "$1" in  # dataset, cards with the number of runs, seeds
  1) sets=("$det" "$tib" DUT); cards=(0:1,1:1,2:1 0:1,1:1,2:1 3:2); seeds=(6,7,8 6,7,8 6,7) ;;
  2) sets=("$det" "$tib" DUT); cards=(4:1,5:1 4:1,5:1 6:2,7:1); seeds=(9,10 9,10 8,9,10) ;;
  *) sed -n '2,9p' "$0"; exit 2 ;;
esac
do=${2:-start}; logs=$(mktemp -d); pids=(); bad=0
[ "$do" = start ] && echo "正在启动，大约要等两三分钟……"
[ "$do" = smoke ] && echo "正在试跑，要等几分钟……"
for i in "${!sets[@]}"; do
  python ScaleLoop_Suite/tools/base_fng.py "$do" --data "${sets[$i]}" --gpu "${cards[$i]}" --seeds "${seeds[$i]}" --arms "${ARM:-FSA}" > "$logs/$i" 2>&1 &
  pids+=($!)
done
for i in "${!sets[@]}"; do
  wait "${pids[$i]}"; code=$?
  echo; echo "===== ${sets[$i]}，卡 ${cards[$i]}，种子 ${seeds[$i]} ====="; cat "$logs/$i"
  [ $code = 0 ] || { bad=1; echo "${sets[$i]}：没有成功（见上面的说明），其他数据集不受影响"; }
done
rm -r "$logs"
exit $bad
