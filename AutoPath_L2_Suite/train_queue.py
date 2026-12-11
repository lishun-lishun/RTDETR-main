#!/usr/bin/env python3
"""Multi-GPU non-DDP queue launcher for AutoPath-L2 V1 (01, 02) & V2 (03, 04)."""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

SUITE_DIR = Path(__file__).resolve().parent
REPO_ROOT = SUITE_DIR.parent

V1_EXPS = ["01_AutoPathL2_Exp32", "02_AutoPathL2_HRNet"]
V2_EXPS = ["03_AutoPathL2V2_Exp32", "04_AutoPathL2V2_HRNet"]
ALL_EXPS = V1_EXPS + V2_EXPS


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gpus", type=str, required=True, help="Comma-separated idle GPU IDs, e.g. '0,1,2,3' or '0,1'.")
    p.add_argument("--data", type=str, default="dataset/DUT-Anti-UAV.yaml")
    p.add_argument("--project", type=str, default="Final_AutoPath_L2/DUT-Anti-UAV")
    p.add_argument("--only", type=str, default="all", help="'all' (01..04), 'v1' (01,02), 'v2' (03,04), or comma-separated exp names.")
    p.add_argument("--execute", action="store_true", help="Actually launch training (without this flag, dry-run).")
    args = p.parse_args()

    gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]
    if args.only == "all":
        selected = list(ALL_EXPS)
    elif args.only == "v1":
        selected = list(V1_EXPS)
    elif args.only == "v2":
        selected = list(V2_EXPS)
    else:
        selected = [x.strip() for x in args.only.split(",") if x.strip()]

    out_root = (REPO_ROOT / args.project).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    print(f"[QUEUE] Targets: {selected} | GPUs: {gpus} | Project: {out_root}")
    if not args.execute:
        for idx, exp in enumerate(selected):
            g = gpus[idx % len(gpus)]
            print(f"  [DRY-RUN] GPU {g}: python AutoPath_L2_Suite/train_single_exp.py --exp {exp} --data {args.data} --project {args.project} --device {g}")
        print("Add --execute to launch.")
        return

    queue = list(selected)
    running = {}

    try:
        while queue or running:
            for g in list(running.keys()):
                exp, proc, fh = running[g]
                rc = proc.poll()
                if rc is not None:
                    fh.close()
                    print(f"[DONE] {exp} on GPU {g} exited with code {rc}", flush=True)
                    del running[g]

            for g in gpus:
                if g not in running and queue:
                    exp = queue.pop(0)
                    log_path = out_root / f"_{exp}.log"
                    fh = open(log_path, "a", encoding="utf-8")
                    env = os.environ.copy()
                    env["CUDA_VISIBLE_DEVICES"] = g
                    existing_pp = env.get("PYTHONPATH", "")
                    env["PYTHONPATH"] = f"{REPO_ROOT}{os.pathsep}{existing_pp}" if existing_pp else str(REPO_ROOT)
                    env.setdefault("OMP_NUM_THREADS", "4")
                    env.setdefault("MKL_NUM_THREADS", "4")
                    env.setdefault("YOLO_CONFIG_DIR", str(REPO_ROOT / ".yolo"))
                    env.setdefault("MPLCONFIGDIR", str(REPO_ROOT / ".yolo"))
                    env["PYTHONUNBUFFERED"] = "1"
                    cmd = [
                        sys.executable, "-u",
                        str(SUITE_DIR / "train_single_exp.py"),
                        "--exp", exp,
                        "--data", args.data,
                        "--project", args.project,
                        "--device", g,
                    ]
                    proc = subprocess.Popen(cmd, cwd=str(REPO_ROOT), env=env, stdout=fh, stderr=subprocess.STDOUT)
                    running[g] = (exp, proc, fh)
                    print(f"[LAUNCH] {exp} -> GPU {g} (PID {proc.pid}) | log: {log_path}", flush=True)
            if running:
                time.sleep(10)
    except KeyboardInterrupt:
        print("\n[INTERRUPT] Stopping child processes...")
        for g, (exp, proc, fh) in running.items():
            proc.terminate()
            fh.close()


if __name__ == "__main__":
    main()
