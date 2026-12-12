#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Single-experiment trainer for UAV_10Backbones_Suite under 100% locked
`ultralytics/cfg/anti_detr_default.yaml` (0.707 pure-FP32 high-precision recipe).
"""
from __future__ import annotations

import argparse
import csv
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

import yaml
from ultralytics.models.rtdetr.train import RTDETRTrainer

from UAV_10Backbones_Suite import ALL_12_EXPS, register_uav_10_backbones
from UAV_10Backbones_Suite.prepare_configs import generate_configs

# 100% Locked `0.707` Pure-FP32 Recipe (`ultralytics/cfg/anti_detr_default.yaml`)
ANTI_DETR_RECIPE = dict(
    epochs=150,
    patience=0,
    batch=8,
    imgsz=640,
    workers=4,
    cache=False,
    pretrained=False,
    optimizer="AdamW",
    lr0=0.0001,
    lrf=1.0,
    momentum=0.9,
    weight_decay=0.0001,
    warmup_epochs=2000,
    warmup_momentum=0.8,
    warmup_bias_lr=0.0,
    cos_lr=False,
    amp=False,
    mosaic=0.0,
    close_mosaic=0,
    mixup=0.0,
    copy_paste=0.0,
    max_det=300,
    deterministic=True,
    seed=0,
    plots=True,
)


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


def _native_cfg_keys() -> set:
    """Keys accepted by Ultralytics `get_cfg()` (from `ultralytics/cfg/default.yaml`)."""
    p = REPO_ROOT / "ultralytics" / "cfg" / "default.yaml"
    return set((yaml.safe_load(p.read_text(encoding="utf-8")) or {}).keys())


def load_base_cfg_overrides() -> dict:
    """Loads `ultralytics/cfg/anti_detr_default.yaml`, keeps only native Ultralytics keys
    (drops `micro_batch`, `test_batch`, ...), then enforces ANTI_DETR_RECIPE on top."""
    merged = {}
    native = _native_cfg_keys()
    skip = {"model", "data", "project", "name", "device", "resume", "exist_ok", "mode", "task"}
    cfg_p = REPO_ROOT / "ultralytics" / "cfg" / "anti_detr_default.yaml"
    if cfg_p.is_file():
        raw = yaml.safe_load(cfg_p.read_text(encoding="utf-8")) or {}
        dropped = [k for k in raw if k not in native]
        if dropped:
            print(f"[RECIPE] Ignoring non-Ultralytics keys from anti_detr_default.yaml: {dropped}", flush=True)
        for k, v in raw.items():
            if k in native and k not in skip:
                merged[k] = v
    merged.update(ANTI_DETR_RECIPE)
    return merged


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True, choices=ALL_12_EXPS)
    ap.add_argument("--data", default="dataset/DUT-Anti-UAV.yaml")
    ap.add_argument("--project", default="Final_UAV_10Backbones/DUT-Anti-UAV")
    ap.add_argument("--device", default="0")
    ap.add_argument("--smoke", action="store_true", help="Run 2-epoch quick sanity check")
    ap.add_argument("--force-restart", action="store_true", help="Wipe old run dir and train cleanly from Epoch 0")
    args = ap.parse_args()

    register_uav_10_backbones()

    cfg_path = SUITE_DIR / "configs" / f"{args.exp}.yaml"
    if not cfg_path.is_file():
        generate_configs()
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing config {cfg_path}")

    target_epochs = 2 if args.smoke else int(ANTI_DETR_RECIPE["epochs"])
    proj_dir = Path(args.project if not args.smoke else f"{args.project}_smoke")
    save_dir = (REPO_ROOT / proj_dir / args.exp).resolve()

    # Clean restart prevents stale results.csv / weights accumulation (e.g., 279-epoch bug)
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
        device=resolve_effective_device(args.device),
    )
    if args.smoke:
        # Only the epoch count changes in smoke mode; every other recipe value (incl. warmup_epochs=2000) stays locked.
        overrides["epochs"] = 2

    resume_mode = (not args.force_restart) and last_pt.is_file() and (0 < done_ep < target_epochs)
    if resume_mode:
        print(f"[RESUME] {args.exp} from {last_pt} ({done_ep}/{target_epochs} epochs done)", flush=True)
        overrides["model"] = str(last_pt)
        overrides["resume"] = True
    else:
        print(
            f"[TRAIN] {args.exp} | recipe=anti_detr_default(FP32, amp=False, cos_lr=False, lrf=1.0, "
            f"warmup=2000, epochs={overrides['epochs']}, batch=8, seed=0)",
            flush=True,
        )

    trainer = RTDETRTrainer(overrides=overrides)
    trainer.train()


if __name__ == "__main__":
    main()
