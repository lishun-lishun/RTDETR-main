#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Single-experiment trainer locked 100% to the original `exp31_legacy` recipe,
automatically selecting the exact repository Trainer for paired-init necks:
  - `nr_pair` in YAML (`06`, `09`)     -> `RTDETR_Neck_Rebuild.trainer.RebuildTrainer`
  - `paired_head` in YAML (`04`, `08`) -> `rtdetr_neck_v11.paired_init.PyramidTrainer`
  - standard YAML (`01,02,03,05,07`)   -> standard `RTDETRTrainer`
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

# Exact original exp31_legacy / LEGACY_RECIPE hyperparameters (100% unchanged)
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
    """
    Prevent Ultralytics `select_device` (`os.environ['CUDA_VISIBLE_DEVICES'] = device`)
    from overwriting an isolated `CUDA_VISIBLE_DEVICES=X` back onto GPU 0 when `--device 0` is passed.
    """
    dev = str(device_arg).strip()
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if vis and "," not in vis and dev == "0" and vis not in ("0", "-1"):
        return vis
    return dev


def resolve_trainer_cls(model_yaml: str):
    from ultralytics.nn.tasks import yaml_model_load

    raw = yaml_model_load(str(model_yaml))
    if "nr_pair" in raw:
        from RTDETR_Neck_Rebuild.trainer import RebuildTrainer

        return RebuildTrainer, "RebuildTrainer(nr_pair)"
    if "paired_head" in raw:
        from rtdetr_neck_v11.paired_init import PyramidTrainer

        return PyramidTrainer, "PyramidTrainer(paired_head)"
    return None, "RTDETRTrainer(standard)"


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
    hr_w = REPO_ROOT / "weights" / "hrnetv2_w18-8cb57bb9.pth"
    if hr_w.is_file() and not os.environ.get("RTHRNET_PRETRAINED"):
        os.environ["RTHRNET_PRETRAINED"] = str(hr_w)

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

    from ultralytics import RTDETR

    trainer_cls, trainer_tag = resolve_trainer_cls(args.model_yaml)
    det = RTDETR(args.model_yaml)
    crit = det.model.init_criterion()
    crit_name = type(crit).__name__
    crit_mode = getattr(crit, "mode", None)

    if "AmbiguityCost" in args.name:
        assert crit_name == "Imp3V3Criterion" and crit_mode == "ambiguity_cost", (
            f"[FATAL] {args.name} expected Imp3V3Criterion(mode='ambiguity_cost'), got {crit_name}(mode={crit_mode})"
        )

    out_dir = Path(args.project).resolve() / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    last_pt = out_dir / "weights" / "last.pt"

    meta = {
        "model_yaml": str(Path(args.model_yaml).resolve()),
        "trainer": trainer_tag,
        "criterion": crit_name,
        "criterion_mode": crit_mode,
        "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>"),
        **train_kwargs,
    }
    (out_dir / "training_config.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        f"[TRAIN INIT] name={args.name} | yaml={args.model_yaml} | trainer={trainer_tag} | "
        f"criterion={crit_name}(mode={crit_mode}) | device={eff_device}",
        flush=True,
    )
    print(f"[TRAIN ARGS] {json.dumps(train_kwargs, ensure_ascii=False)}", flush=True)

    if args.resume and last_pt.is_file():
        print(f"[RESUME] Resuming {args.name} from `{last_pt}`...", flush=True)
        res_model = RTDETR(str(last_pt))
        if trainer_cls is not None:
            res_model.train(trainer=trainer_cls, resume=str(last_pt), device=eff_device)
        else:
            res_model.train(resume=str(last_pt), device=eff_device)
    else:
        if trainer_cls is not None:
            det.train(trainer=trainer_cls, **train_kwargs)
        else:
            det.train(**train_kwargs)


if __name__ == "__main__":
    main()
