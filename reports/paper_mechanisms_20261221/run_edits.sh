#!/usr/bin/env bash
# usage: run_edits.sh <py wrapper> <out dir>
X="X3:b3 X3:b3:gt X3:b3:own X3:b5:gt X3:cs S3:b3 S3:b3:gt S3:cs S2:b3:gt dec:L0 dec:L1 dec:q100"; D=reports/paper_mechanisms_20261221
bash "$1" $D/predict.py E0=runs/uav_ablation/e0_baseline/seed0/weights/best.pt "$2" $X </dev/null >"$2/e0.log" 2>&1 &
bash "$1" $D/predict.py B1=runs/DEMO/01_Baseline_R18/weights/best.pt "$2" $X </dev/null >"$2/b1.log" 2>&1 & wait
bash "$1" $D/residual.py "$2" </dev/null 2>&1 | tail -10 >$D/residual.txt
bash "$1" $D/score.py "$2" edits </dev/null 2>&1 | tail -30 | tee $D/edits.txt
