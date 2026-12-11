#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Non-DDP Multi-GPU Queue Launcher for `Exp32_Cooperative_Neck`:
  - Strictly 1 physical GPU runs 1 standalone `python -u -m Exp32_Cooperative_Neck.train` process (NO DDP).
  - Unsets `CUDA_VISIBLE_DEVICES` per worker and passes `--device <physical_gpu_id>` to match `train.py`.
  - Default `--only batch1` runs the 8 priority experiments: NR1, NR2, NL3, NL2, ND1, ND2, NC2, NC3.
  - Default is dry-run; pass `--execute` to start training.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from Exp32_Cooperative_Neck.prepare_configs import config_id
from Exp32_Cooperative_Neck.specs import EXPS, PLAN_REQUIRED

BATCH1_8EXPS = ["NR1", "NR2", "NL3", "NL2", "ND1", "ND2", "NC2", "NC3"]
REST_MAIN_EXPS = ["NR3", "ND3", "NC1"]
CONTROL_EXPS = [
    "L2_NR1",
    "L2_NR2",
    "D3_NR1",
    "D3_NR2",
    "C3_NR1",
    "C3_NR2",
    "NR3_noaux",
    "ND1_noprior",
    "NC1_noaux",
]
ALL_NOPLAN_EXPS = [e for e in EXPS if e not in PLAN_REQUIRED]


def parse_targets(only_arg: str) -> list[str]:
    raw = (only_arg or "batch1").strip()
    low = raw.lower()
    if low in ("batch1", "8", "priority"):
        return list(BATCH1_8EXPS)
    if low in ("rest", "rest_main"):
        return list(REST_MAIN_EXPS)
    if low in ("controls", "cross"):
        return list(CONTROL_EXPS)
    if low in ("all20", "all"):
        return list(ALL_NOPLAN_EXPS)
    out = []
    seen = set()
    for tok in raw.split(","):
        tok = tok.strip()
        if not tok:
            continue
        if tok not in EXPS:
            raise ValueError(f"Unknown experiment `{tok}`. Valid choices: {sorted(EXPS)}")
        if tok in PLAN_REQUIRED:
            raise ValueError(f"`{tok}` requires a real L2 --plan JSON; run `Exp32_Cooperative_Neck.train` with `--plan`.")
        if tok not in seen:
            out.append(tok)
            seen.add(tok)
    if not out:
        raise ValueError("No valid experiments selected.")
    return out


def is_completed(run_dir: Path, target_epochs: int) -> bool:
    done = run_dir / "complete.json"
    if not done.is_file():
        return False
    try:
        info = json.loads(done.read_text(encoding="utf-8"))
        return int(info.get("epochs", 0)) == int(target_epochs) and (run_dir / "weights" / "best.pt").is_file()
    except Exception:
        return False


def main() -> None:
    p = argparse.ArgumentParser(description="Non-DDP Multi-GPU Queue for Exp32_Cooperative_Neck")
    p.add_argument("--dataset", type=str, default="DUT-Anti-UAV")
    p.add_argument("--data", type=str, default="dataset/DUT-Anti-UAV.yaml")
    p.add_argument("--gpus", type=str, default="0,1,2,3,4,5,6,7", help="Comma-separated physical GPU IDs")
    p.add_argument(
        "--only",
        type=str,
        default="batch1",
        help="`batch1` (8 priority exps: NR1,NR2,NL3,NL2,ND1,ND2,NC2,NC3), `rest_main`, `controls`, `all20`, or comma list",
    )
    p.add_argument("--budget-fraction", type=float, default=0.5, help="NL2 global MAC budget fraction (default 0.5)")
    p.add_argument("--epochs", type=int, default=150)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--delay-seconds", type=int, default=0, help="Optional delay in seconds before launching")
    p.add_argument("--execute", action="store_true", help="Launch actual queue execution (default is dry-run)")
    args = p.parse_args()

    gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]
    if not gpus or not all(g.isdigit() for g in gpus):
        p.error(f"Expected comma-separated physical GPU IDs, got `{args.gpus}`")

    targets = parse_targets(args.only)
    dataset_root = REPO_ROOT / "Final_Exp32_Cooperative_Neck" / "slim_exp32" / args.dataset
    log_root = dataset_root / "_logs"

    print(f"[INFO] Output dir : {dataset_root}")
    print(f"[INFO] Log dir    : {log_root}")
    print(f"[INFO] GPUs (1 physical GPU = 1 standalone proc, NO DDP): {gpus}")
    print(f"[INFO] Queue ({len(targets)}): {targets}", flush=True)

    if not args.execute:
        for idx, exp in enumerate(targets):
            g = gpus[idx % len(gpus)]
            extra = f" --budget-fraction {args.budget_fraction}" if exp == "NL2" else ""
            run_name = f"{config_id(exp, None, args.budget_fraction if exp == 'NL2' else 0.5)}_seed{args.seed}_e{args.epochs}"
            print(
                f"[DRY-RUN] python -u -m Exp32_Cooperative_Neck.train --exp {exp}{extra} "
                f"--dataset {args.dataset} --data {args.data} --device {g} "
                f"--epochs {args.epochs} --seed {args.seed} --workers {args.workers} --execute  # -> {run_name}",
                flush=True,
            )
        print("[DRY-RUN] Add `--execute` to start queue execution.", flush=True)
        return

    if args.delay_seconds > 0:
        print(f"[DELAY] Sleeping {args.delay_seconds}s before launching queue...", flush=True)
        time.sleep(args.delay_seconds)

    log_root.mkdir(parents=True, exist_ok=True)
    # Pre-locate HRNet-W18 pretrained weights once before fanning out workers
    from ultralytics.nn.modules.hrnet_lite_suite import _locate_or_download_hrnet_w18

    ckpt = _locate_or_download_hrnet_w18().resolve()
    os.environ["RTHRNET_PRETRAINED"] = str(ckpt)
    print(f"[INFO] Pretrained HRNet-W18 pinned: {ckpt}", flush=True)

    queue = list(targets)
    running = {}
    failed = []
    while queue or running:
        for g in list(running.keys()):
            exp, run_name, proc, fp = running[g]
            ret = proc.poll()
            if ret is not None:
                fp.close()
                print(f"[FINISH] GPU {g} | {run_name} ({exp}) | exit_code={ret}", flush=True)
                if ret != 0:
                    failed.append((run_name, ret))
                del running[g]

        for g in gpus:
            while g not in running and queue:
                exp = queue.pop(0)
                frac = args.budget_fraction if exp == "NL2" else 0.5
                run_name = f"{config_id(exp, None, frac)}_seed{args.seed}_e{args.epochs}"
                run_dir = dataset_root / run_name
                if is_completed(run_dir, args.epochs):
                    print(f"[SKIP] `{run_name}` already completed {args.epochs} epochs.", flush=True)
                    continue
                if run_dir.exists():
                    print(
                        f"[ERROR] Refusing to overwrite existing incomplete run dir `{run_dir}`. "
                        f"Remove or archive it before re-running.",
                        flush=True,
                    )
                    failed.append((run_name, -1))
                    continue

                log_path = log_root / f"{run_name}.log"
                fp = open(log_path, "a", encoding="utf-8")
                cmd = [
                    sys.executable,
                    "-u",
                    "-m",
                    "Exp32_Cooperative_Neck.train",
                    "--exp",
                    exp,
                    "--dataset",
                    args.dataset,
                    "--data",
                    args.data,
                    "--device",
                    str(g),
                    "--epochs",
                    str(args.epochs),
                    "--seed",
                    str(args.seed),
                    "--workers",
                    str(args.workers),
                    "--execute",
                ]
                if exp == "NL2":
                    cmd.extend(["--budget-fraction", str(args.budget_fraction)])

                env = os.environ.copy()
                # train.py requires physical GPU index without conflicting CUDA_VISIBLE_DEVICES
                env.pop("CUDA_VISIBLE_DEVICES", None)
                existing_pp = env.get("PYTHONPATH", "")
                env["PYTHONPATH"] = f"{REPO_ROOT}{os.pathsep}{existing_pp}" if existing_pp else str(REPO_ROOT)
                env.setdefault("OMP_NUM_THREADS", "4")
                env.setdefault("MKL_NUM_THREADS", "4")
                env.setdefault("YOLO_CONFIG_DIR", str(REPO_ROOT / ".yolo"))
                env.setdefault("MPLCONFIGDIR", str(REPO_ROOT / ".yolo"))
                print(f"[START] GPU {g} | {run_name} ({exp}) -> {log_path}", flush=True)
                proc = subprocess.Popen(cmd, cwd=str(REPO_ROOT), env=env, stdout=fp, stderr=subprocess.STDOUT)
                running[g] = (exp, run_name, proc, fp)

        if running:
            time.sleep(10)

    if failed:
        raise SystemExit(f"[ERROR] Failed experiments: {failed}")
    print(f"[ALL DONE] Completed all {len(targets)} Cooperative Neck experiments under `{dataset_root}`.", flush=True)


if __name__ == "__main__":
    main()
