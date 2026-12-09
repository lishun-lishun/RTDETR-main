#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Single-GPU Standalone Trainer for Unified 16-Experiment `Exp32_Spatial_Backbone` (1 GPU = 1 Experiment, NO DDP):
  - Supports both Spatial-Fidelity schemes (`B1, B2, B4, B5, B6, B9, B7, B8`) and
    FGBG Anti-Confusion schemes (`F1..F8`).
  - Locked 100% to `exp31_legacy` hyperparameters (`LEGACY_RECIPE`) + Paper Native Neck + Native GIoU Loss.
  - Automatically activates train-only `AuxHardBgSepLoss` (`patch_backbone_fgbg_aux_loss(True)`) for `F7`/`F8`.
  - Saves all checkpoints and logs strictly under `Final_Exp32_Backbone_All/DUT-Anti-UAV/<run_name>/`.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
HERE = Path(__file__).resolve().parent
os.environ.setdefault("YOLO_CONFIG_DIR", str(REPO_ROOT / ".yolo"))
os.environ.setdefault("MPLCONFIGDIR", str(REPO_ROOT / ".yolo"))
for _fb in (
    str(REPO_ROOT),
    str(REPO_ROOT / ".pypkg"),
    r"E:\envs\my_env\Lib\site-packages",
    r"E:\envs\isaaclab\Lib\site-packages",
    r"E:\envs\RareCLIP\Lib\site-packages",
):
    if os.path.isdir(_fb) and _fb not in sys.path:
        sys.path.append(_fb)
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from prepare_configs import EXP_ALIASES, EXP_SPECS, build, resolve_exp_id

# 100% Locked Original `exp31_legacy` Recipe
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


def resolve_single_gpu_device(device_arg: str, parser: argparse.ArgumentParser) -> str:
    dev = str(device_arg).strip()
    if "," in dev or dev.lower().startswith("["):
        parser.error("Strictly 1 single GPU per experiment (`--device 0`, `--device 1`, etc.); multi-GPU DDP is forbidden.")
    if not (dev == "cpu" or dev.isdigit()):
        parser.error(f"Expected single physical GPU ID (e.g. `0`..`7`) or `cpu`, got `{dev}`.")
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if vis and "," not in vis and dev == "0" and vis not in ("0", "-1"):
        return vis
    return dev


def pin_hrnet_weights() -> tuple[Path, str]:
    raw_env = os.environ.get("RTHRNET_PRETRAINED", "").strip()
    if raw_env and Path(raw_env).expanduser().is_file():
        ckpt = Path(raw_env).expanduser().resolve()
    elif (REPO_ROOT / "weights" / "hrnetv2_w18-8cb57bb9.pth").is_file():
        ckpt = (REPO_ROOT / "weights" / "hrnetv2_w18-8cb57bb9.pth").resolve()
    else:
        from ultralytics.nn.modules.hrnet_lite_suite import _locate_or_download_hrnet_w18

        ckpt = _locate_or_download_hrnet_w18().resolve()

    os.environ["RTHRNET_PRETRAINED"] = str(ckpt)
    sha256 = hashlib.sha256(ckpt.read_bytes()).hexdigest()
    return ckpt, sha256


def resolve_dataset_yaml(dataset: str, raw_data: str, out_root: Path) -> Path:
    from RTDETR_Exp31_32_Ablation.train_8exp import resolve_abs_dataset_yaml

    custom = (raw_data or "").strip()
    if custom and not (Path(custom).is_file() or (REPO_ROOT / custom).is_file()):
        custom = ""
    return resolve_abs_dataset_yaml(dataset, custom_data=custom, out_root=out_root)


def main() -> None:
    p = argparse.ArgumentParser(description="Single-GPU Trainer for Unified 16-Exp Backbone Suite (1 GPU = 1 Experiment)")
    p.add_argument(
        "--exp",
        required=True,
        help="Experiment ID: Spatial (B1,B2,B4,B5,B6,B9,B7,B8) or FGBG (F1..F8 / FGBG_B1..FGBG_B8)",
    )
    p.add_argument("--data", type=str, default="dataset/DUT-Anti-UAV.yaml")
    p.add_argument("--dataset", type=str, default="DUT-Anti-UAV")
    p.add_argument("--device", type=str, default="0", help="Single physical GPU ID (0..7) or cpu")
    p.add_argument("--seed", type=int, default=LEGACY_RECIPE["seed"])
    p.add_argument("--epochs", type=int, default=LEGACY_RECIPE["epochs"])
    p.add_argument("--batch", type=int, default=LEGACY_RECIPE["batch"])
    p.add_argument("--workers", type=int, default=LEGACY_RECIPE["workers"])
    p.add_argument("--project", type=Path, default=REPO_ROOT / "Final_Exp32_Backbone_All")
    p.add_argument("--execute", action="store_true", help="Actually launch single-GPU training (default is dry-run)")
    p.add_argument("--resume", action="store_true", help="Resume an interrupted checkpoint (`weights/last.pt`)")
    args = p.parse_args()

    try:
        exp_id = resolve_exp_id(args.exp)
    except KeyError as exc:
        p.error(f"{exc} | Aliases: {sorted(EXP_ALIASES)}")

    eff_device = resolve_single_gpu_device(args.device, p)
    group, canonical_name, bb_cls, variant_arg, use_aux_sep = EXP_SPECS[exp_id]

    cfg = HERE / "configs" / f"{exp_id}.yaml"
    if not cfg.is_file():
        build()

    out_root = (args.project if args.project.is_absolute() else (REPO_ROOT / args.project)).resolve() / args.dataset
    run_name = canonical_name if int(args.seed) == 0 else f"{canonical_name}_seed{args.seed}"
    run_dir = out_root / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    data_yaml = resolve_dataset_yaml(args.dataset, args.data, out_root=run_dir)

    kw = copy.deepcopy(LEGACY_RECIPE)
    kw.update(
        model=str(cfg.resolve()),
        data=str(data_yaml.resolve()),
        device=eff_device,
        seed=int(args.seed),
        epochs=int(args.epochs),
        batch=int(args.batch),
        workers=int(args.workers),
        project=str(out_root),
        name=run_name,
        exist_ok=True,
    )

    print(
        json.dumps(
            {
                "exp_id": exp_id,
                "group": group,
                "backbone": bb_cls,
                "variant": variant_arg or "Exp32_Baseline",
                "loss_spec": "native_giou",
                "aux_fgbg_sep": use_aux_sep,
                **kw,
            },
            indent=2,
            ensure_ascii=False,
        ),
        flush=True,
    )
    if not args.execute:
        print(f"[DRY-RUN] Single-GPU target={eff_device} | exp={run_name} — add `--execute` to start training.", flush=True)
        return

    os.environ["PYTHONHASHSEED"] = str(args.seed)
    ckpt, sha256 = pin_hrnet_weights()

    import Exp32_Spatial_Backbone  # noqa: F401
    from Exp32_Spatial_Backbone.fgbg_backbone import patch_backbone_fgbg_aux_loss
    from paired_trainer import PairedTrainer
    from ultralytics import RTDETR
    from ultralytics.models.utils.loss import DETRLoss

    if getattr(DETRLoss, "_inner_nwd_patched", False):
        raise RuntimeError("Unexpected InnerNWD patch active; run in a clean native-GIoU Python process.")

    aux_status = patch_backbone_fgbg_aux_loss(bool(use_aux_sep))
    last_pt = run_dir / "weights" / "last.pt"

    trainer_cls = type(
        "BoundSingleGPUPairedTrainer",
        (PairedTrainer,),
        {"_forced_device": eff_device},
    )

    if args.resume and last_pt.is_file():
        print(f"[RESUME] Resuming `{run_name}` ({aux_status}) from `{last_pt}` on single GPU `{eff_device}`...", flush=True)
        RTDETR(str(last_pt)).train(trainer=trainer_cls, resume=str(last_pt), device=eff_device)
        return

    launch_meta = dict(
        kw,
        exp_id=exp_id,
        group=group,
        backbone=bb_cls,
        variant=variant_arg or "Exp32_Baseline",
        loss_spec="native_giou",
        aux_fgbg_sep=aux_status,
        imagenet_checkpoint=str(ckpt),
        imagenet_sha256=sha256,
        CUDA_VISIBLE_DEVICES=os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>"),
    )
    (run_dir / "launch.json").write_text(json.dumps(launch_meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[START] Single-GPU `{eff_device}` | `{run_name}` | NativeGIoU | {aux_status} | W18_SHA256={sha256[:16]}...", flush=True)
    RTDETR(str(cfg)).train(trainer=trainer_cls, **kw)


if __name__ == "__main__":
    main()
