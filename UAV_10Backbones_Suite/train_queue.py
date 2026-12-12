#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Multi-GPU non-DDP parallel scheduler for all 12 experiments (2 Baselines + 10 Backbones)."""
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

from UAV_10Backbones_Suite import ALL_12_EXPS

PRESETS = {
    "all": list(ALL_12_EXPS),
    "s_group": [
        "00_Baseline_R18",
        "00_Baseline_HRNet",
        "01_S1_DenseBase",
        "02_S2_DirectP2Fold",
        "03_S3_SemGateP2Fold",
    ],
    "new10": [x for x in ALL_12_EXPS if not x.startswith("00_")],
    "baselines": ["00_Baseline_R18", "00_Baseline_HRNet"],
}


def resolve_exps(only_arg: str) -> list[str]:
    if only_arg in PRESETS:
        return list(PRESETS[only_arg])
    chosen = [x.strip() for x in only_arg.split(",") if x.strip()]
    bad = [x for x in chosen if x not in ALL_12_EXPS]
    if bad:
        raise ValueError(f"Unknown experiments: {bad}. Valid: {ALL_12_EXPS}")
    return chosen


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="DUT-Anti-UAV")
    ap.add_argument("--data", default="dataset/DUT-Anti-UAV.yaml")
    ap.add_argument("--project", default="")
    ap.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    ap.add_argument("--only", default="all", help="all | s_group | new10 | baselines | comma-separated names")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--force-restart", action="store_true")
    ap.add_argument("--execute", action="store_true", help="Actually launch training (without this, prints dry-run)")
    args = ap.parse_args()

    gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]
    exps = resolve_exps(args.only)
    project = args.project.strip() or f"Final_UAV_10Backbones/{args.dataset}"
    log_dir = (REPO_ROOT / (f"{project}_smoke" if args.smoke else project) / "_logs").resolve()
    log_dir.mkdir(parents=True, exist_ok=True)

    print(f"[QUEUE] Project={project} | GPUs={gpus} | Count={len(exps)} | Smoke={args.smoke} | ForceRestart={args.force_restart}", flush=True)
    for i, e in enumerate(exps, 1):
        print(f"  {i:2d}. {e}", flush=True)

    if not args.execute:
        print("\n[DRY-RUN] Add `--execute` to launch training.", flush=True)
        return

    pending = list(exps)
    active: dict[str, tuple[str, subprocess.Popen, object]] = {}
    failed: list[tuple[str, int]] = []

    while pending or active:
        # Launch on free GPUs
        for g in gpus:
            if g not in active and pending:
                exp = pending.pop(0)
                cmd = [
                    sys.executable,
                    "-u",
                    str(SUITE_DIR / "train_single_exp.py"),
                    "--exp",
                    exp,
                    "--data",
                    args.data,
                    "--project",
                    project,
                    "--device",
                    "0",
                ]
                if args.smoke:
                    cmd.append("--smoke")
                if args.force_restart:
                    cmd.append("--force-restart")
                env = os.environ.copy()
                env["CUDA_VISIBLE_DEVICES"] = g
                env.setdefault("OMP_NUM_THREADS", "4")
                env.setdefault("MKL_NUM_THREADS", "4")
                env["PYTHONUNBUFFERED"] = "1"
                log_f = (log_dir / f"{exp}.log").open("w", encoding="utf-8")
                proc = subprocess.Popen(cmd, cwd=str(REPO_ROOT), env=env, stdout=log_f, stderr=subprocess.STDOUT)
                active[g] = (exp, proc, log_f)
                print(f"[LAUNCH] GPU {g} -> {exp} (PID={proc.pid}) | log={log_dir / f'{exp}.log'}", flush=True)

        time.sleep(5)
        for g in list(active.keys()):
            exp, proc, log_f = active[g]
            rc = proc.poll()
            if rc is not None:
                log_f.close()
                del active[g]
                status = "OK" if rc == 0 else f"FAIL(rc={rc})"
                print(f"[DONE] GPU {g} <- {exp}: {status}", flush=True)
                if rc != 0:
                    failed.append((exp, rc))

    if failed:
        print(f"\n[SUMMARY] Finished with {len(failed)} failures: {failed}", flush=True)
        sys.exit(1)
    print(f"\n[SUMMARY] All {len(exps)} experiments completed cleanly!", flush=True)


if __name__ == "__main__":
    main()
