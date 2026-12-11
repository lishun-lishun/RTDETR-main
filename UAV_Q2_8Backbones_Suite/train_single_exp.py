#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Single-experiment trainer for UAV_Q2_8Backbones_Suite under 100% locked anti_detr_default protocol."""
from __future__ import annotations

import argparse
import csv
import os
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

from UAV_Q2_8Backbones_Suite import Q2_EXP_SPECS, register_uav_q2_backbones

VALID_EXPS = (
    "00_Baseline_R18",
    "00_Baseline_HRNet",
    *tuple(Q2_EXP_SPECS.keys()),
)

# 100% Locked High-Precision Protocol aligned with ultralytics/cfg/anti_detr_default.yaml
# Note: non-Ultralytics keys in anti_detr_default.yaml (micro_batch, test_batch) are intentionally excluded
# so RTDETRTrainer(overrides=...) never raises invalid-argument errors.
ANTI_DETR_RECIPE = dict(
    epochs=150,
    patience=0,
    batch=8,
    imgsz=640,
    cache=False,
    workers=4,
    pretrained=False,
    optimizer="AdamW",
    seed=0,
    deterministic=True,
    cos_lr=False,
    close_mosaic=0,
    amp=False,
    lr0=0.0001,
    lrf=1.0,
    momentum=0.9,
    weight_decay=0.0001,
    warmup_epochs=2000,
    warmup_momentum=0.8,
    warmup_bias_lr=0.0,
    max_det=300,
    mosaic=0.0,
    mixup=0.0,
    copy_paste=0.0,
    plots=True,
)

FORBIDDEN_OVERRIDE_KEYS = ("micro_batch", "test_batch")


def format_recipe_summary(recipe: dict) -> str:
    keys = (
        "epochs",
        "batch",
        "imgsz",
        "workers",
        "cache",
        "optimizer",
        "lr0",
        "lrf",
        "cos_lr",
        "amp",
        "warmup_epochs",
        "warmup_momentum",
        "warmup_bias_lr",
        "deterministic",
        "seed",
        "max_det",
        "mosaic",
        "close_mosaic",
        "pretrained",
    )
    return ", ".join(f"{k}={recipe[k]}" for k in keys if k in recipe)


def resolve_effective_device(device_arg: str) -> str:
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if cvd:
        vis = [x.strip() for x in cvd.split(",") if x.strip()]
        if len(vis) == 1:
            return ""
    return str(device_arg)


def completed_epochs(run_dir: Path) -> int:
    csv_p = run_dir / "results.csv"
    if not csv_p.is_file():
        return 0
    with csv_p.open("r", encoding="utf-8") as f:
        rows = [r for r in csv.reader(f) if r and any(c.strip() for c in r)]
    return max(len(rows) - 1, 0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True, choices=VALID_EXPS)
    ap.add_argument("--data", default="dataset/DUT-Anti-UAV.yaml")
    ap.add_argument("--project", default="Final_UAV_Q2_8Backbones/DUT-Anti-UAV")
    ap.add_argument("--device", default="0")
    ap.add_argument("--smoke", action="store_true", help="Run 1-epoch quick training smoke to verify trainer & args.yaml")
    ap.add_argument("--smoke-epochs", type=int, default=1, help="Number of epochs when --smoke is enabled")
    ap.add_argument("--force-restart", action="store_true", help="Ignore existing checkpoints and train from Epoch 0")
    args = ap.parse_args()

    register_uav_q2_backbones()

    cfg_path = SUITE_DIR / "configs" / f"{args.exp}.yaml"
    if not cfg_path.is_file():
        from UAV_Q2_8Backbones_Suite.prepare_configs import generate_configs

        generate_configs()
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing config {cfg_path}")

    target_epochs = int(args.smoke_epochs) if args.smoke else int(ANTI_DETR_RECIPE["epochs"])
    proj_dir = Path(args.project if not args.smoke else f"{args.project}_smoke")
    save_dir = (REPO_ROOT / proj_dir / args.exp).resolve()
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
        pass

    overrides = dict(ANTI_DETR_RECIPE)
    overrides.update(
        model=str(cfg_path),
        data=data_arg,
        project=str((REPO_ROOT / proj_dir).resolve()),
        name=args.exp,
        exist_ok=True,
        device=resolve_effective_device(args.device),
    )
    if args.smoke:
        overrides["epochs"] = target_epochs

    for bad_k in FORBIDDEN_OVERRIDE_KEYS:
        if bad_k in overrides:
            raise RuntimeError(f"Forbidden non-Ultralytics key '{bad_k}' found in overrides!")

    print(f"[RECIPE] anti_detr_default locked: {format_recipe_summary(overrides)}", flush=True)

    if not args.force_restart and last_pt.is_file() and 0 < done_ep < target_epochs:
        print(f"[RESUME] Resuming {args.exp} from {last_pt} (completed {done_ep}/{target_epochs} epochs)", flush=True)
        overrides["model"] = str(last_pt)
        overrides["resume"] = True

    trainer = RTDETRTrainer(overrides=overrides)
    trainer.train()


if __name__ == "__main__":
    main()
