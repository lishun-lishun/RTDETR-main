#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Single-experiment trainer for `RTDETR_NewBackbone_Suite`, locked 100% to the project's
unified `exp31_legacy` hyperparameters and native GIoU loss (strict single-factor Backbone ablation).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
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

import RTDETR_NewBackbone_Suite  # noqa: F401  (activates non-invasive backbone registration)
from ultralytics import RTDETR
from ultralytics.models.rtdetr.train import RTDETRTrainer

# Exact locked hyperparameters (100% unchanged)
LEGACY_RECIPE = dict(
    epochs=150,
    patience=0,
    batch=8,
    imgsz=640,
    optimizer="AdamW",
    lr0=0.0001,
    lrf=0.1,
    momentum=0.9,
    weight_decay=0.0001,
    warmup_epochs=5.0,
    cos_lr=True,
    amp=True,
    mosaic=0.0,
    close_mosaic=0,
    mixup=0.0,
    copy_paste=0.0,
    deterministic=False,
    seed=0,
    workers=8,
    plots=True,
    pretrained=False,
)


def resolve_effective_device(device_arg: str) -> str:
    """Prevent Ultralytics `select_device('0')` from overwriting `CUDA_VISIBLE_DEVICES=X` onto GPU 0."""
    dev = str(device_arg).strip()
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if vis and "," not in vis and dev == "0" and vis not in ("0", "-1"):
        return vis
    return dev


def pin_hrnet_pretrained() -> None:
    if os.environ.get("RTHRNET_PRETRAINED", "").strip():
        return
    local_w = REPO_ROOT / "weights" / "hrnetv2_w18-8cb57bb9.pth"
    if local_w.is_file():
        os.environ["RTHRNET_PRETRAINED"] = str(local_w.resolve())
        return
    try:
        from ultralytics.nn.modules.hrnet_lite_suite import _locate_or_download_hrnet_w18

        os.environ["RTHRNET_PRETRAINED"] = str(_locate_or_download_hrnet_w18().resolve())
    except Exception:
        pass


class SafeResumeRTDETRTrainer(RTDETRTrainer):
    """Preserves exact run directory and newly assigned GPU ID when resuming an interrupted checkpoint."""

    _forced_device: str | None = None

    def check_resume(self, overrides):
        super().check_resume(overrides)
        if getattr(self, "resume", False):
            self.args.exist_ok = True
            if self._forced_device is not None:
                self.args.device = self._forced_device
            if isinstance(overrides, dict) and overrides.get("resume"):
                res_path = Path(str(overrides["resume"]))
                if res_path.is_file() and res_path.parent.name == "weights":
                    self.args.save_dir = str(res_path.parents[1])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", type=str, required=True)
    parser.add_argument("--model-yaml", type=str, required=True)
    parser.add_argument("--data-yaml", type=str, required=True)
    parser.add_argument("--project", type=str, required=True)
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--epochs", type=int, default=LEGACY_RECIPE["epochs"])
    parser.add_argument("--batch", type=int, default=LEGACY_RECIPE["batch"])
    parser.add_argument("--workers", type=int, default=LEGACY_RECIPE["workers"])
    parser.add_argument("--seed", type=int, default=LEGACY_RECIPE["seed"])
    parser.add_argument("--resume", dest="resume", action="store_true", default=True)
    parser.add_argument("--no-resume", dest="resume", action="store_false")
    args = parser.parse_args()

    os.environ["PYTHONHASHSEED"] = str(args.seed)
    pin_hrnet_pretrained()
    eff_device = resolve_effective_device(args.device)

    train_kwargs = dict(LEGACY_RECIPE)
    train_kwargs.update(
        data=str(Path(args.data_yaml).resolve()),
        epochs=int(args.epochs),
        batch=int(args.batch),
        workers=int(args.workers),
        seed=int(args.seed),
        device=eff_device,
        project=str(Path(args.project).resolve()),
        name=args.name,
        exist_ok=True,
    )

    det = RTDETR(args.model_yaml)
    crit = det.model.init_criterion()
    crit_name = type(crit).__name__
    bb_type = type(det.model.model[0]).__name__

    out_dir = Path(args.project).resolve() / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    last_pt = out_dir / "weights" / "last.pt"

    meta = {
        "model_yaml": str(Path(args.model_yaml).resolve()),
        "backbone_module": bb_type,
        "criterion": crit_name,
        "loss_mode": "Native-GIoU",
        "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>"),
        **train_kwargs,
    }
    (out_dir / "training_config.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        f"[TRAIN INIT] name={args.name} | backbone={bb_type} | yaml={args.model_yaml} "
        f"| criterion={crit_name}(Native-GIoU) | device={eff_device}",
        flush=True,
    )
    print(f"[TRAIN ARGS] {json.dumps(train_kwargs, ensure_ascii=False)}", flush=True)

    if args.resume and last_pt.is_file():
        print(f"[RESUME] Resuming {args.name} from `{last_pt}` on device={eff_device}...", flush=True)
        trainer_cls = type(
            "BoundSafeResumeRTDETRTrainer",
            (SafeResumeRTDETRTrainer,),
            {"_forced_device": eff_device},
        )
        res_model = RTDETR(str(last_pt))
        res_model.train(trainer=trainer_cls, resume=str(last_pt), device=eff_device)
    else:
        det.train(**train_kwargs)


if __name__ == "__main__":
    main()
