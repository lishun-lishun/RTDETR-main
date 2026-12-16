#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Dynamic Multi-GPU Queue Launcher for the 9-experiment full-factorial ablation.
All weights, per-model logs, resolved dataset YAML, and master logs are saved
strictly under `Final_Last_Model/DUT-Anti-UAV/`.
"""

from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("YOLO_CONFIG_DIR", str(REPO_ROOT / ".yolo"))
os.environ.setdefault("MPLCONFIGDIR", str(REPO_ROOT / ".yolo"))
if (REPO_ROOT / "ultralytics").is_dir():
    sys.path.insert(0, str(REPO_ROOT))
if (REPO_ROOT / ".pypkg").is_dir():
    sys.path.insert(0, str(REPO_ROOT / ".pypkg"))
for _fb in (
    r"E:\envs\my_env\Lib\site-packages",
    r"E:\envs\isaaclab\Lib\site-packages",
    r"E:\envs\RareCLIP\Lib\site-packages",
):
    if os.path.isdir(_fb) and _fb not in sys.path:
        sys.path.append(_fb)

from RTDETR_Exp31_32_Ablation.train_8exp import resolve_abs_dataset_yaml

SUITE_DIR = Path(__file__).resolve().parent
CFG_DIR = SUITE_DIR / "configs"

EXP_NAMES = [
    "01_Baseline_R18",
    "02_Baseline_HRNet",
    "03_Imp1_Exp32_HRNetRepStarFast",
    "04_Imp2_R18_NeckN55",
    "05_Imp3_R18_AmbiguityCost",
    "06_Imp1_Imp2_Exp32_NeckN55",
    "07_Imp1_Imp3_Exp32_AmbiguityCost",
    "08_Imp2_Imp3_R18_NeckN55_AmbiguityCost",
    "09_Final_Ours_Full_Exp32_NeckN55_AmbiguityCost",
]


def is_exp_completed(exp_dir: Path, target_epochs: int) -> bool:
    best_pt = exp_dir / "weights" / "best.pt"
    csv_file = exp_dir / "results.csv"
    if not best_pt.is_file() or not csv_file.is_file():
        return False
    try:
        with open(csv_file, "r", encoding="utf-8") as f:
            rows = [r for r in csv.reader(f) if any(cell.strip() for cell in r)]
        if len(rows) < 2:
            return False
        last_epoch = int(float(rows[-1][0].strip()))
        return last_epoch >= int(target_epochs)
    except Exception:
        return False


def resolve_dut_yaml(dataset: str, raw_data: str, out_root: Path) -> Path:
    custom = raw_data.strip()
    if custom and not (Path(custom).is_file() or (REPO_ROOT / custom).is_file()):
        # Fall back to auto-discovery if default `final_model/_yamls/DUT-Anti-UAV.yaml` does not exist yet
        custom = ""
    return resolve_abs_dataset_yaml(dataset, custom_data=custom, out_root=out_root)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=("original", "hrnet_factorial"), default="original")
    parser.add_argument("--dataset", type=str, default="DUT-Anti-UAV")
    parser.add_argument("--data", type=str, default="dataset/DUT-Anti-UAV.yaml")
    parser.add_argument("--gpus", type=str, default="0,1,2,3")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--only", type=str, default="", help="Comma-separated experiment names to run")
    parser.add_argument("--no-resume", dest="resume", action="store_false", default=True)
    parser.add_argument("--execute", action="store_true", help="Actually launch training (default is dry-run)")
    args = parser.parse_args()

    if args.suite == "hrnet_factorial":
        from Final_Last_Model_Suite.hrnet_factorial import FACTORS, output_dir, prepare_configs

        names = list(FACTORS)
        out_root = output_dir(args.dataset, args.seed)
        cfg_dir = out_root / "_configs"
        prepare_configs(cfg_dir)
    else:
        names = EXP_NAMES
        out_root = (REPO_ROOT / "Final_Last_Model" / args.dataset).resolve()
        cfg_dir = CFG_DIR
        if any(not (cfg_dir / f"{n}.yaml").is_file() for n in names):
            from Final_Last_Model_Suite.prepare_configs import build_all_configs

            build_all_configs()
    log_dir = out_root / "_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    data_yaml = resolve_dut_yaml(args.dataset, args.data, out_root=out_root)
    gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]
    if not gpus:
        parser.error("--gpus must specify at least one GPU ID")

    selected = list(names)
    if args.only:
        want = {x.strip() for x in args.only.split(",") if x.strip()}
        unknown = want - set(names)
        if unknown:
            parser.error(f"Unknown experiment name(s): {sorted(unknown)}")
        selected = [n for n in names if n in want]

    queue = []
    for name in selected:
        yml = cfg_dir / f"{name}.yaml"
        if not yml.is_file():
            raise FileNotFoundError(f"Missing config {yml}. Run prepare_configs.py first.")
        if is_exp_completed(out_root / name, args.epochs):
            print(f"[DONE - SKIP] {name} already completed {args.epochs} epochs at `{out_root / name}`.", flush=True)
            continue
        queue.append((name, yml))

    print(f"[INFO] Save root : {out_root}", flush=True)
    print(f"[INFO] Logs dir  : {log_dir}", flush=True)
    print(f"[INFO] Data YAML : {data_yaml}", flush=True)
    print(f"[INFO] GPUs      : {gpus}", flush=True)
    print(f"[INFO] Pending ({len(queue)}): {[n for n, _ in queue]}", flush=True)

    if not args.execute:
        for i, (name, yml) in enumerate(queue):
            g_preview = gpus[i % len(gpus)]
            print(
                f"[DRY-RUN] CUDA_VISIBLE_DEVICES={g_preview} python -u Final_Last_Model_Suite/train_single_exp.py "
                f"--name {name} --model-yaml {yml} --data-yaml {data_yaml} --project {out_root} "
                f"--device {g_preview} --epochs {args.epochs} --batch {args.batch} --workers {args.workers} --seed {args.seed}",
                flush=True,
            )
        print("[DRY-RUN] Pass --execute to start training.", flush=True)
        return

    if not queue:
        print("[ALL DONE] All requested experiments have already completed.", flush=True)
        return

    hr_w = REPO_ROOT / "weights" / "hrnetv2_w18-8cb57bb9.pth"
    if hr_w.is_file() and not os.environ.get("RTHRNET_PRETRAINED"):
        os.environ["RTHRNET_PRETRAINED"] = str(hr_w)

    running = {}  # gpu -> (name, Popen, log_fp, t0)
    failed = []

    try:
        while queue or running:
            for g in list(running.keys()):
                name, proc, fp, t0 = running[g]
                ret = proc.poll()
                if ret is not None:
                    fp.close()
                    mins = (time.time() - t0) / 60.0
                    print(f"[FINISH] GPU {g} | {name} | exit_code={ret} | {mins:.1f} min", flush=True)
                    if ret != 0:
                        failed.append((name, ret))
                    del running[g]

            for g in gpus:
                if g not in running and queue:
                    name, yml = queue.pop(0)
                    log_path = log_dir / f"{name}.train.log"
                    fp = open(log_path, "a", encoding="utf-8")
                    cmd = [
                        sys.executable,
                        "-u",
                        str(SUITE_DIR / "train_single_exp.py"),
                        "--name",
                        name,
                        "--model-yaml",
                        str(yml),
                        "--data-yaml",
                        str(data_yaml),
                        "--project",
                        str(out_root),
                        "--device",
                        str(g),
                        "--epochs",
                        str(args.epochs),
                        "--batch",
                        str(args.batch),
                        "--workers",
                        str(args.workers),
                        "--seed",
                        str(args.seed),
                    ]
                    if not args.resume:
                        cmd.append("--no-resume")

                    env = os.environ.copy()
                    env["CUDA_VISIBLE_DEVICES"] = str(g)
                    env.setdefault("OMP_NUM_THREADS", "4")
                    env.setdefault("MKL_NUM_THREADS", "4")
                    env["PYTHONUNBUFFERED"] = "1"

                    print(f"[START]  GPU {g} | {name} -> {log_path}", flush=True)
                    proc = subprocess.Popen(cmd, cwd=str(REPO_ROOT), env=env, stdout=fp, stderr=subprocess.STDOUT)
                    running[g] = (name, proc, fp, time.time())

            if running:
                time.sleep(5.0)
    except KeyboardInterrupt:
        print("\n[INTERRUPTED] Terminating active training subprocesses...", flush=True)
        for _, (_, proc, fp, _) in running.items():
            proc.terminate()
            fp.close()
        sys.exit(130)

    if failed:
        raise SystemExit(f"[ERROR] Failed experiments: {failed}")
    print("[ALL DONE] All 9 experiments finished successfully.", flush=True)


if __name__ == "__main__":
    main()
