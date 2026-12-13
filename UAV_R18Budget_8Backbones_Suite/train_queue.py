#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""8-GPU non-DDP parallel scheduler for UAV_R18Budget_8Backbones_Suite (8 R18-budget scratch backbones)."""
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

from UAV_R18Budget_8Backbones_Suite import ALL_8_R18BUDGET_EXPS, ALL_WITH_R18_EXPS
from UAV_R18Budget_8Backbones_Suite.train_single_exp import ANTI_DETR_SCRATCH_RECIPE

PRESETS = {
    "all": list(ALL_8_R18BUDGET_EXPS),  # Default: 8 new backbones -> 8 GPUs (1 GPU per model!)
    "all_with_r18": list(ALL_WITH_R18_EXPS),
}


def resolve_exps(only_arg: str) -> list[str]:
    if only_arg in PRESETS:
        return list(PRESETS[only_arg])
    chosen = [x.strip() for x in only_arg.split(",") if x.strip()]
    bad = [x for x in chosen if x not in ALL_WITH_R18_EXPS]
    if bad:
        raise ValueError(f"Unknown experiments: {bad}. Valid: {ALL_WITH_R18_EXPS}")
    return chosen


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="DUT-Anti-UAV")
    ap.add_argument("--data", default="dataset/DUT-Anti-UAV.yaml")
    ap.add_argument("--project", default="")
    ap.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    ap.add_argument("--only", default="all", help="all (8 new backbones) | all_with_r18 | comma-separated names")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--force-restart", action="store_true")
    ap.add_argument("--execute", action="store_true", help="Actually launch training (omit for dry-run preview)")
    args = ap.parse_args()

    gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]
    exps = resolve_exps(args.only)
    project = args.project.strip() or f"Final_UAV_R18Budget8/{args.dataset}"
    log_dir = (REPO_ROOT / (f"{project}_smoke" if args.smoke else project) / "_logs").resolve()
    log_dir.mkdir(parents=True, exist_ok=True)

    r = ANTI_DETR_SCRATCH_RECIPE
    print(
        f"[QUEUE-R18BUDGET8] Project={project} | GPUs={gpus} | Count={len(exps)} | "
        f"ZeroPretrain=True | amp={r['amp']} cos_lr={r['cos_lr']} lrf={r['lrf']} "
        f"warmup={r['warmup_epochs']} deterministic={r['deterministic']} epochs={r['epochs']} batch={r['batch']}",
        flush=True,
    )
    for i, e in enumerate(exps, 1):
        print(f"  {i:2d}. {e}", flush=True)

    if not args.execute:
        print("\n[DRY-RUN] Add `--execute` to launch training.", flush=True)
        return

    pending = list(exps)
    active: dict[str, tuple[str, subprocess.Popen, object]] = {}
    failed: list[tuple[str, int]] = []

    while pending or active:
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
                existing_pp = env.get("PYTHONPATH", "")
                env["PYTHONPATH"] = f"{REPO_ROOT}{os.pathsep}{existing_pp}" if existing_pp else str(REPO_ROOT)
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
    print(f"\n[SUMMARY] All {len(exps)} R18-budget pure-scratch experiments completed cleanly!", flush=True)


if __name__ == "__main__":
    main()
