#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Lightweight launcher for custom / from-scratch ablation configs in UAV_10Backbones_Suite.

Reuses 100% of `load_base_cfg_overrides()` and `register_uav_10_backbones()` from
`UAV_10Backbones_Suite/train_single_exp.py` without modifying `train_single_exp.py`.
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

SUITE_DIR = Path(__file__).resolve().parent
REPO_ROOT = SUITE_DIR.parent
os.environ.setdefault("YOLO_CONFIG_DIR", str(REPO_ROOT / ".yolo"))
os.environ.setdefault("MPLCONFIGDIR", str(REPO_ROOT / ".yolo"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)

from ultralytics.models.rtdetr.train import RTDETRTrainer

from UAV_10Backbones_Suite import register_uav_10_backbones
from UAV_10Backbones_Suite.train_single_exp import (
    ANTI_DETR_RECIPE,
    completed_epochs,
    load_base_cfg_overrides,
    resolve_effective_device,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True, help="Experiment output name (e.g., 04_B4_FullStage1_S3_Scratch)")
    ap.add_argument("--cfg", required=True, help="Path to model YAML config")
    ap.add_argument("--data", default="dataset/DUT-Anti-UAV.yaml")
    ap.add_argument("--project", default="Final_UAV_10Backbones/DUT-Anti-UAV")
    ap.add_argument("--device", default="", help='Pass "" when CUDA_VISIBLE_DEVICES selects a single GPU')
    ap.add_argument("--smoke", action="store_true", help="Run 2-epoch quick sanity check")
    ap.add_argument("--force-restart", action="store_true", help="Wipe stale run dir and start cleanly from Epoch 0")
    args = ap.parse_args()

    register_uav_10_backbones()

    cfg_path = Path(args.cfg)
    if not cfg_path.is_absolute():
        cfg_path = (REPO_ROOT / cfg_path).resolve()
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing model YAML: {cfg_path}")

    target_epochs = 2 if args.smoke else int(ANTI_DETR_RECIPE["epochs"])
    proj_dir = Path(args.project if not args.smoke else f"{args.project}_smoke")
    save_dir = (REPO_ROOT / proj_dir / args.exp).resolve()

    if args.force_restart and save_dir.exists():
        print(f"[CLEAN] --force-restart wiping stale directory: {save_dir}", flush=True)
        shutil.rmtree(save_dir, ignore_errors=True)
    save_dir.mkdir(parents=True, exist_ok=True)

    best_pt = save_dir / "weights" / "best.pt"
    last_pt = save_dir / "weights" / "last.pt"
    done_ep = completed_epochs(save_dir)

    if not args.force_restart and best_pt.is_file() and done_ep >= target_epochs:
        print(f"[SKIP] {args.exp} already completed {done_ep}/{target_epochs} epochs at {best_pt}", flush=True)
        return

    data_arg = args.data
    try:
        from RTDETR_Exp31_32_Ablation.train_8exp import resolve_abs_dataset_yaml

        dp = Path(data_arg)
        if not dp.is_absolute():
            dp = (REPO_ROOT / dp).resolve()
        ds_name = dp.stem if dp.suffix in (".yaml", ".yml") else "DUT-Anti-UAV"
        data_arg = str(resolve_abs_dataset_yaml(ds_name, custom_data=str(dp) if dp.is_file() else "", out_root=save_dir))
    except Exception:
        dp = Path(data_arg)
        if not dp.is_absolute():
            data_arg = str((REPO_ROOT / dp).resolve())

    overrides = load_base_cfg_overrides()
    overrides.update(
        model=str(cfg_path),
        data=data_arg,
        project=str((REPO_ROOT / proj_dir).resolve()),
        name=args.exp,
        exist_ok=True,
        device=resolve_effective_device(args.device) if args.device != "" else "",
    )
    if args.smoke:
        overrides["epochs"] = 2

    resume_mode = (not args.force_restart) and last_pt.is_file() and (0 < done_ep < target_epochs)
    if resume_mode:
        print(f"[RESUME] {args.exp} from {last_pt} ({done_ep}/{target_epochs} epochs done)", flush=True)
        overrides["model"] = str(last_pt)
        overrides["resume"] = True
    else:
        print(
            f"[TRAIN-SCRATCH] {args.exp} | cfg={cfg_path.name} | "
            f"amp={overrides['amp']} cos_lr={overrides['cos_lr']} lrf={overrides['lrf']} "
            f"lr0={overrides['lr0']} warmup_epochs={overrides['warmup_epochs']} "
            f"deterministic={overrides['deterministic']} seed={overrides['seed']} "
            f"epochs={overrides['epochs']} batch={overrides['batch']} workers={overrides['workers']}",
            flush=True,
        )

    trainer = RTDETRTrainer(overrides=overrides)
    trainer.train()


if __name__ == "__main__":
    main()
