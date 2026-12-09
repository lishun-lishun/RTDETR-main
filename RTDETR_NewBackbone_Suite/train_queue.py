#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Dynamic Multi-GPU Queue Launcher for `RTDETR_NewBackbone_Suite` (7 experiments: 2 baselines + 1 Exp32 ref + 4 novel backbones).
Saves all checkpoints, training logs, and resolved absolute-path dataset YAML strictly under
`Final_NewBackbone_Imp1/DUT-Anti-UAV/`.
"""

from __future__ import annotations

import argparse
import csv
import json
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
if str(SUITE_DIR) not in sys.path:
    sys.path.insert(0, str(SUITE_DIR))

MANIFEST_PATH = SUITE_DIR / "manifest.json"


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
    custom = (raw_data or "").strip()
    if custom and not (Path(custom).is_file() or (REPO_ROOT / custom).is_file()):
        custom = ""
    return resolve_abs_dataset_yaml(dataset, custom_data=custom, out_root=out_root)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="DUT-Anti-UAV")
    parser.add_argument("--data", type=str, default="dataset/DUT-Anti-UAV.yaml")
    parser.add_argument("--save-root", type=str, default="Final_NewBackbone_Imp1")
    parser.add_argument("--gpus", type=str, default="0,1,2,3,4,5,6,7")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--only", type=str, default="", help="Comma-separated experiment names to run (preserves given order)")
    parser.add_argument(
        "--defer-baselines",
        action="store_true",
        help="Wait until all non-baseline models (03..07) finish before launching 01_Baseline_R18 and 02_Baseline_HRNet",
    )
    parser.add_argument("--no-resume", dest="resume", action="store_false", default=True)
    parser.add_argument("--execute", action="store_true", help="Actually launch training (default is dry-run)")
    args = parser.parse_args()

    if not MANIFEST_PATH.is_file():
        from prepare_configs import build_all_configs

        build_all_configs()
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    for it in manifest["experiments"]:
        if not (REPO_ROOT / it["yaml"]).is_file():
            from prepare_configs import build_all_configs

            manifest = build_all_configs()
            break

    out_root = (REPO_ROOT / args.save_root / args.dataset).resolve()
    log_dir = out_root / "_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    data_yaml = resolve_dut_yaml(args.dataset, args.data, out_root=out_root)
    gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]
    if not gpus:
        parser.error("--gpus must specify at least one GPU ID")

    BASELINE_NAMES = {"01_Baseline_R18", "02_Baseline_HRNet"}
    items = list(manifest["experiments"])
    # Enforce default priority: non-baselines (03..07) first, baselines (01, 02) last
    items = [it for it in items if it["name"] not in BASELINE_NAMES] + [
        it for it in items if it["name"] in BASELINE_NAMES
    ]
    if args.only:
        ordered_want = [x.strip() for x in args.only.split(",") if x.strip()]
        item_map = {it["name"]: it for it in items}
        unknown = [x for x in ordered_want if x not in item_map]
        if unknown:
            parser.error(f"Unknown experiment name(s): {unknown}")
        items = [item_map[x] for x in ordered_want]

    queue = []
    for it in items:
        name = it["name"]
        if is_exp_completed(out_root / name, args.epochs):
            print(f"[DONE - SKIP] {name} already completed {args.epochs} epochs at `{out_root / name}`.", flush=True)
            continue
        queue.append(it)

    print(f"[INFO] Save root : {out_root}", flush=True)
    print(f"[INFO] Logs dir  : {log_dir}", flush=True)
    print(f"[INFO] Data YAML : {data_yaml}", flush=True)
    print(f"[INFO] GPUs      : {gpus}", flush=True)
    print(f"[INFO] Pending ({len(queue)}): {[it['name'] for it in queue]}", flush=True)

    if not args.execute:
        base_slot = 0
        for idx, it in enumerate(queue):
            is_base = it["name"] in BASELINE_NAMES
            if args.defer_baselines and is_base:
                g_prev = gpus[base_slot % len(gpus)]
                base_slot += 1
                tag = "[DRY-RUN][DEFERRED-LAST]"
            else:
                g_prev = gpus[idx % len(gpus)]
                tag = "[DRY-RUN]"
            yml_abs = (REPO_ROOT / it["yaml"]).resolve()
            print(
                f"{tag} CUDA_VISIBLE_DEVICES={g_prev} python -u RTDETR_NewBackbone_Suite/train_single_exp.py "
                f"--name {it['name']} --model-yaml {yml_abs} --data-yaml {data_yaml} "
                f"--project {out_root} --device {g_prev} --epochs {args.epochs} --batch {args.batch} "
                f"--workers {args.workers} --seed {args.seed}",
                flush=True,
            )
        print("[DRY-RUN] Pass --execute to start training.", flush=True)
        return

    if not queue:
        print("[ALL DONE] All requested experiments have already completed.", flush=True)
        return

    from train_single_exp import pin_hrnet_pretrained

    pin_hrnet_pretrained()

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
                    if (
                        args.defer_baselines
                        and queue[0]["name"] in BASELINE_NAMES
                        and any(r_name not in BASELINE_NAMES for r_name, _, _, _ in running.values())
                    ):
                        break
                    it = queue.pop(0)
                    name = it["name"]
                    yml_abs = (REPO_ROOT / it["yaml"]).resolve()
                    log_path = log_dir / f"{name}.train.log"
                    fp = open(log_path, "a", encoding="utf-8")
                    cmd = [
                        sys.executable,
                        "-u",
                        str(SUITE_DIR / "train_single_exp.py"),
                        "--name",
                        name,
                        "--model-yaml",
                        str(yml_abs),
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

                    print(f"[START]  GPU {g} | {name} ({it['backbone']}) -> {log_path}", flush=True)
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
    print("[ALL DONE] All 7 New-Backbone ablation experiments finished successfully.", flush=True)


if __name__ == "__main__":
    main()
