#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Non-DDP Multi-GPU (1 GPU = 1 Process) Queue Scheduler for UAV_Q2_8Backbones_Suite."""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

SUITE_DIR = Path(__file__).resolve().parent
REPO_ROOT = SUITE_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
TRAIN_SCRIPT = SUITE_DIR / "train_single_exp.py"

from UAV_Q2_8Backbones_Suite.train_single_exp import ANTI_DETR_RECIPE, format_recipe_summary

EIGHT_Q2 = [
    "01_Q1_SHFNet",
    "02_Q2_SPDWaveNet",
    "03_Q3_IsoDoGNet",
    "04_Q4_RepHMSKNet",
    "05_Q5_AsymTDGNet",
    "06_Q6_DualMacroMicroNet",
    "07_Q7_SubGridCoordNet",
    "08_Q8_AeroApexNet",
]

SHORT_MAP = {
    "r18": "00_Baseline_R18",
    "hrnet": "00_Baseline_HRNet",
    "q1": "01_Q1_SHFNet",
    "q2": "02_Q2_SPDWaveNet",
    "q3": "03_Q3_IsoDoGNet",
    "q4": "04_Q4_RepHMSKNet",
    "q5": "05_Q5_AsymTDGNet",
    "q6": "06_Q6_DualMacroMicroNet",
    "q7": "07_Q7_SubGridCoordNet",
    "q8": "08_Q8_AeroApexNet",
}

PRESETS = {
    "all": list(EIGHT_Q2),
    "q2_8": list(EIGHT_Q2),
    "all_with_baselines": [*EIGHT_Q2, "00_Baseline_R18", "00_Baseline_HRNet"],
    "top4": ["08_Q8_AeroApexNet", "01_Q1_SHFNet", "03_Q3_IsoDoGNet", "06_Q6_DualMacroMicroNet"],
}


def parse_only(spec: str) -> list[str]:
    key = spec.strip().lower()
    if key in PRESETS:
        return PRESETS[key]
    valid_full = set(PRESETS["all_with_baselines"])
    out: list[str] = []
    for tok in spec.split(","):
        t = tok.strip()
        if not t:
            continue
        if t.lower() in SHORT_MAP:
            out.append(SHORT_MAP[t.lower()])
        elif t in valid_full:
            out.append(t)
        else:
            raise ValueError(f"Unknown target '{t}'. Valid: all, all_with_baselines, top4, q1..q8, r18, hrnet.")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="DUT-Anti-UAV")
    ap.add_argument("--data", default="dataset/DUT-Anti-UAV.yaml")
    ap.add_argument("--project", default="")
    ap.add_argument("--gpus", default="0,1,2,3,4,5,6,7", help="Comma-separated physical GPU IDs (1 GPU = 1 job)")
    ap.add_argument("--only", default="all", help="all | all_with_baselines | top4 | q1,q2,...")
    ap.add_argument("--delay-minutes", type=float, default=0.0, help="Optional delay in minutes before launching")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--force-restart", action="store_true")
    ap.add_argument("--execute", action="store_true", help="Actually launch training jobs (omit for dry-run preview)")
    args = ap.parse_args()

    project_rel = args.project.strip() or f"Final_UAV_Q2_8Backbones/{args.dataset}"
    out_root = (REPO_ROOT / project_rel).resolve()
    log_dir = out_root / "_logs"
    targets = parse_only(args.only)
    gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]
    if not gpus:
        raise ValueError("No GPUs provided in --gpus")

    print(f"[PLAN] Suite   : UAV_Q2_8Backbones_Suite ({len(targets)} experiments)")
    print(f"[PLAN] Targets : {targets}")
    print(f"[PLAN] GPUs    : {gpus} (1 physical GPU = 1 standalone process, non-DDP)")
    print(f"[PLAN] Data    : {args.data}")
    print(f"[PLAN] OutRoot : {out_root}")
    print(f"[PLAN] Recipe  : anti_detr_default ({format_recipe_summary(ANTI_DETR_RECIPE)})")
    if not args.execute:
        print("[DRY-RUN] Add `--execute` to start the multi-GPU queue.")
        return

    log_dir.mkdir(parents=True, exist_ok=True)
    if args.delay_minutes > 0:
        sec = int(round(args.delay_minutes * 60))
        print(f"[DELAY] Sleeping {args.delay_minutes:.1f} min ({sec}s) before launching...", flush=True)
        time.sleep(sec)

    queue = list(targets)
    running: dict[str, tuple[str, subprocess.Popen, object]] = {}
    failed: list[tuple[str, int]] = []

    try:
        while queue or running:
            for g in list(running.keys()):
                exp, proc, fh = running[g]
                rc = proc.poll()
                if rc is not None:
                    fh.close()
                    print(f"[DONE] {exp} on GPU {g} exited with code {rc}", flush=True)
                    if rc != 0:
                        failed.append((exp, rc))
                    del running[g]

            for g in gpus:
                if g not in running and queue:
                    exp = queue.pop(0)
                    log_path = log_dir / f"{exp}.log"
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
                        sys.executable,
                        "-u",
                        str(TRAIN_SCRIPT),
                        "--exp",
                        exp,
                        "--data",
                        args.data,
                        "--project",
                        project_rel,
                        "--device",
                        g,
                    ]
                    if args.smoke:
                        cmd.append("--smoke")
                    if args.force_restart:
                        cmd.append("--force-restart")
                    proc = subprocess.Popen(cmd, cwd=str(REPO_ROOT), env=env, stdout=fh, stderr=subprocess.STDOUT)
                    running[g] = (exp, proc, fh)
                    print(f"[LAUNCH] {exp} -> GPU {g} (PID {proc.pid}) | log: {log_path}", flush=True)

            if running:
                time.sleep(10)
    except KeyboardInterrupt:
        for _, (_, proc, fh) in running.items():
            proc.terminate()
            fh.close()
        raise

    if failed:
        raise SystemExit(f"[ERROR] Failed experiments: {failed}")
    print(f"[ALL DONE] Completed all {len(targets)} UAV_Q2_8Backbones experiments -> {out_root}", flush=True)


if __name__ == "__main__":
    main()
