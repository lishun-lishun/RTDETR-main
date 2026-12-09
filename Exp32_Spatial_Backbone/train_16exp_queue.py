#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Non-DDP Multi-GPU Queue Launcher for the Unified 16-Experiment `Exp32_Spatial_Backbone` Suite:
  - Strictly runs 1 standalone `train.py` process per physical GPU (`CUDA_VISIBLE_DEVICES=<g>`, `--device 0`).
  - Zero multi-GPU DDP! Each GPU runs independently and pulls the next unfinished experiment on completion.
  - Default is dry-run; pass `--execute` to start training.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from prepare_configs import ALL_16_EXPS, EXP_SPECS, FGBG_EXPS, SPATIAL_EXPS, build, resolve_exp_id
from train import LEGACY_RECIPE, pin_hrnet_weights


def parse_target_exps(only_arg: str) -> list[str]:
    raw = (only_arg or "all").strip()
    low = raw.lower()
    if low == "all":
        return list(ALL_16_EXPS)
    if low == "spatial":
        return list(SPATIAL_EXPS)
    if low == "fgbg":
        return list(FGBG_EXPS)
    out = []
    seen = set()
    for tok in raw.split(","):
        tok = tok.strip()
        if not tok:
            continue
        eid = resolve_exp_id(tok)
        if eid not in seen:
            out.append(eid)
            seen.add(eid)
    return out


def is_completed(run_dir: Path, target_epochs: int) -> bool:
    best_pt = run_dir / "weights" / "best.pt"
    res_csv = run_dir / "results.csv"
    if not (best_pt.is_file() and res_csv.is_file()):
        return False
    lines = [ln for ln in res_csv.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
    return (len(lines) - 1) >= int(target_epochs)


def main() -> None:
    p = argparse.ArgumentParser(description="Non-DDP Multi-GPU Queue for Unified 16-Exp Backbone Suite")
    p.add_argument("--dataset", type=str, default="DUT-Anti-UAV")
    p.add_argument("--data", type=str, default="dataset/DUT-Anti-UAV.yaml")
    p.add_argument("--project", type=Path, default=REPO_ROOT / "Final_Exp32_Backbone_All")
    p.add_argument("--gpus", type=str, default="0,1,2,3,4,5,6,7", help="Comma-separated idle physical GPU IDs")
    p.add_argument("--only", type=str, default="all", help="`all` (16), `spatial` (8), `fgbg` (8), or comma list e.g. `B1,F1`")
    p.add_argument("--epochs", type=int, default=LEGACY_RECIPE["epochs"])
    p.add_argument("--batch", type=int, default=LEGACY_RECIPE["batch"])
    p.add_argument("--workers", type=int, default=LEGACY_RECIPE["workers"])
    p.add_argument("--seed", type=int, default=LEGACY_RECIPE["seed"])
    p.add_argument("--resume", action="store_true", help="Resume existing weights/last.pt when available")
    p.add_argument("--no-skip-completed", dest="skip_completed", action="store_false", default=True)
    p.add_argument("--execute", action="store_true", help="Launch actual queue execution (default is dry-run)")
    args = p.parse_args()

    if not (HERE / "configs" / "B0.yaml").is_file() or not (HERE / "configs" / "F8.yaml").is_file():
        build()

    gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]
    if not gpus or not all(g.isdigit() for g in gpus):
        p.error(f"Expected comma-separated GPU IDs, got `{args.gpus}`")

    targets = parse_target_exps(args.only)
    proj_root = (args.project if args.project.is_absolute() else (REPO_ROOT / args.project)).resolve()
    dataset_root = proj_root / args.dataset
    log_root = dataset_root / "_logs"

    print(f"[INFO] Output dir : {dataset_root}")
    print(f"[INFO] Log dir    : {log_root}")
    print(f"[INFO] GPUs (1 GPU = 1 standalone proc, NO DDP): {gpus}")
    print(f"[INFO] Queue ({len(targets)}): {[EXP_SPECS[k][1] for k in targets]}", flush=True)

    if not args.execute:
        for idx, eid in enumerate(targets):
            g = gpus[idx % len(gpus)]
            run_name = EXP_SPECS[eid][1] if int(args.seed) == 0 else f"{EXP_SPECS[eid][1]}_seed{args.seed}"
            res_flag = " --resume" if args.resume else ""
            print(
                f"[DRY-RUN] CUDA_VISIBLE_DEVICES={g} python -u Exp32_Spatial_Backbone/train.py "
                f"--exp {eid} --dataset {args.dataset} --data {args.data} --project {proj_root} "
                f"--device 0 --epochs {args.epochs} --batch {args.batch} --workers {args.workers} "
                f"--seed {args.seed}{res_flag} --execute  # -> {run_name}",
                flush=True,
            )
        print("[DRY-RUN] Add `--execute` to start queue execution.", flush=True)
        return

    log_root.mkdir(parents=True, exist_ok=True)
    pin_hrnet_weights()

    queue = list(targets)
    running = {}
    failed = []
    while queue or running:
        for g in list(running.keys()):
            eid, run_name, proc, fp = running[g]
            ret = proc.poll()
            if ret is not None:
                fp.close()
                print(f"[FINISH] GPU {g} | {run_name} ({eid}) | exit_code={ret}", flush=True)
                if ret != 0:
                    failed.append((run_name, ret))
                del running[g]

        for g in gpus:
            while g not in running and queue:
                eid = queue.pop(0)
                run_name = EXP_SPECS[eid][1] if int(args.seed) == 0 else f"{EXP_SPECS[eid][1]}_seed{args.seed}"
                run_dir = dataset_root / run_name
                if args.skip_completed and is_completed(run_dir, args.epochs):
                    print(f"[SKIP] `{run_name}` already completed {args.epochs} epochs.", flush=True)
                    continue
                log_path = log_root / f"{run_name}.log"
                fp = open(log_path, "a", encoding="utf-8")
                cmd = [
                    sys.executable,
                    "-u",
                    str(HERE / "train.py"),
                    "--exp",
                    eid,
                    "--dataset",
                    args.dataset,
                    "--data",
                    args.data,
                    "--project",
                    str(proj_root),
                    "--device",
                    "0",
                    "--epochs",
                    str(args.epochs),
                    "--batch",
                    str(args.batch),
                    "--workers",
                    str(args.workers),
                    "--seed",
                    str(args.seed),
                    "--execute",
                ]
                if args.resume:
                    cmd.append("--resume")
                env = os.environ.copy()
                env["CUDA_VISIBLE_DEVICES"] = str(g)
                env.setdefault("OMP_NUM_THREADS", "4")
                env.setdefault("MKL_NUM_THREADS", "4")
                print(f"[START] GPU {g} | {run_name} ({eid}) -> {log_path}", flush=True)
                proc = subprocess.Popen(cmd, cwd=str(REPO_ROOT), env=env, stdout=fp, stderr=subprocess.STDOUT)
                running[g] = (eid, run_name, proc, fp)

        if running:
            time.sleep(10)

    if failed:
        raise SystemExit(f"[ERROR] Failed experiments: {failed}")
    print(f"[ALL DONE] Completed all {len(targets)} single-GPU experiments under `{dataset_root}`.", flush=True)


if __name__ == "__main__":
    main()
