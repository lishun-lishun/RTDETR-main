#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Train `00_Baseline_R18_Pretrained` with strict ImageNet-1K `resnet18d` backbone-only pretraining.

Fairness parity with `00_Baseline_HRNet`:
  - Backbone (`model.0..7`): 100% mapped from ImageNet-1K pretrained `resnet18d` (110/110 tensors,
    with `model.4.blocks.0.short` initialized to exact 64x64 identity to match resnet18d's skip).
  - Neck (`model.8..25`) & Decoder (`model.26`): 100% randomly initialized from scratch.
  - Training protocol: 100% locked `ultralytics/cfg/anti_detr_default.yaml` pure-FP32 recipe via
    `load_base_cfg_overrides()` from `train_single_exp.py`.
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path
from typing import Dict, Optional

SUITE_DIR = Path(__file__).resolve().parent
REPO_ROOT = SUITE_DIR.parent
os.environ.setdefault("YOLO_CONFIG_DIR", str(REPO_ROOT / ".yolo"))
os.environ.setdefault("MPLCONFIGDIR", str(REPO_ROOT / ".yolo"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)

import torch
from ultralytics.models.rtdetr.train import RTDETRTrainer

from UAV_10Backbones_Suite.train_single_exp import (
    ANTI_DETR_RECIPE,
    completed_epochs,
    load_base_cfg_overrides,
    resolve_effective_device,
)

_RESNET18D_URL = "https://github.com/rwightman/pytorch-image-models/releases/download/v0.1-weights/resnet18d_ra2-48a79e06.pth"


def _load_resnet18d_state_dict(weights_path: Optional[str] = None) -> tuple[Dict[str, torch.Tensor], str]:
    candidates = []
    if weights_path:
        candidates.append(Path(weights_path))
    env_p = os.environ.get("RESNET18D_PRETRAINED", "").strip()
    if env_p:
        candidates.append(Path(env_p))
    for d in (
        REPO_ROOT / "weights",
        REPO_ROOT / "pretrained",
        Path.home() / ".cache" / "torch" / "hub" / "checkpoints",
    ):
        for name in ("resnet18d_ra2-48a79e06.pth", "resnet18d.pth"):
            candidates.append(d / name)

    for p in candidates:
        if p.is_file():
            raw = torch.load(str(p), map_location="cpu")
            if isinstance(raw, dict):
                for key in ("state_dict", "model", "ema"):
                    if key in raw and isinstance(raw[key], dict):
                        raw = raw[key]
                        break
            return {k.replace("module.", ""): v for k, v in raw.items() if isinstance(v, torch.Tensor)}, str(p)

    # Try timm automatic cache/download first
    try:
        import timm

        m = timm.create_model("resnet18d", pretrained=True)
        return m.state_dict(), "timm:resnet18d(ImageNet-1K)"
    except Exception as timm_err:
        # Fallback: direct official PyTorch Image Models release URL
        cache_dir = Path.home() / ".cache" / "torch" / "hub" / "checkpoints"
        cache_dir.mkdir(parents=True, exist_ok=True)
        target = cache_dir / "resnet18d_ra2-48a79e06.pth"
        try:
            print(f"[R18-PRETRAINED] timm load failed ({timm_err}); downloading resnet18d to `{target}`...", flush=True)
            torch.hub.download_url_to_file(_RESNET18D_URL, str(target), progress=True)
            raw = torch.load(str(target), map_location="cpu")
            if isinstance(raw, dict) and "state_dict" in raw:
                raw = raw["state_dict"]
            return {k.replace("module.", ""): v for k, v in raw.items() if isinstance(v, torch.Tensor)}, str(target)
        except Exception as dl_err:
            raise FileNotFoundError(
                f"Could not obtain resnet18d ImageNet-1K weights (timm={timm_err}; url={dl_err}). "
                f"Please place `resnet18d_ra2-48a79e06.pth` in `weights/` or pass `--backbone-weights /path/to/file.pth`."
            ) from dl_err


def load_resnet18d_into_r18_detector(
    detector: torch.nn.Module,
    src_sd: Dict[str, torch.Tensor],
    src_label: str = "resnet18d",
) -> int:
    """Maps all 110 ImageNet-1K resnet18d backbone tensors into `detector.model[0..7]` with exact identity
    initialization on `model.4.blocks.0.short` (`64->64` 1x1 skip). Neck & Decoder remain untouched!
    """
    bn_keys = ("weight", "bias", "running_mean", "running_var")
    copied = 0

    def _copy_tensor(dst: torch.Tensor, key: str) -> None:
        nonlocal copied
        if key not in src_sd:
            raise KeyError(f"Missing expected resnet18d key: {key}")
        src = src_sd[key]
        if dst.shape != src.shape:
            raise ValueError(f"Shape mismatch for {key}: dst={tuple(dst.shape)} vs src={tuple(src.shape)}")
        dst.copy_(src.to(device=dst.device, dtype=dst.dtype))
        copied += 1

    with torch.no_grad():
        # 1. Deep 3-conv stem: model.0, model.1, model.2
        for layer_idx, conv_k, bn_pref in (
            (0, "conv1.0.weight", "conv1.1"),
            (1, "conv1.3.weight", "conv1.4"),
            (2, "conv1.6.weight", "bn1"),
        ):
            m = detector.model[layer_idx]
            _copy_tensor(m.conv.weight, conv_k)
            for bk in bn_keys:
                _copy_tensor(getattr(m.norm, bk), f"{bn_pref}.{bk}")

        # 2. Four ResNet-18-vd stages: model.4 (layer1) .. model.7 (layer4)
        for stage_num, model_idx in ((1, 4), (2, 5), (3, 6), (4, 7)):
            stage = detector.model[model_idx]
            for b_idx, blk in enumerate(stage.blocks):
                pref = f"layer{stage_num}.{b_idx}"
                _copy_tensor(blk.branch2a.conv.weight, f"{pref}.conv1.weight")
                for bk in bn_keys:
                    _copy_tensor(getattr(blk.branch2a.norm, bk), f"{pref}.bn1.{bk}")
                _copy_tensor(blk.branch2b.conv.weight, f"{pref}.conv2.weight")
                for bk in bn_keys:
                    _copy_tensor(getattr(blk.branch2b.norm, bk), f"{pref}.bn2.{bk}")

                if b_idx == 0 and stage_num == 1:
                    # Exact 64x64 identity for model.4.blocks.0.short (resnet18d uses direct skip x -> x)
                    w = blk.short.conv.weight
                    w.zero_()
                    idx = torch.arange(w.shape[0], device=w.device)
                    w[idx, idx, 0, 0] = 1.0
                    blk.short.norm.weight.fill_(1.0)
                    blk.short.norm.bias.zero_()
                    blk.short.norm.running_mean.zero_()
                    blk.short.norm.running_var.fill_(1.0)
                elif b_idx == 0 and stage_num > 1:
                    # variant='d' downsample: AvgPool2d + ConvNormLayer(1x1)
                    _copy_tensor(blk.short.conv.conv.weight, f"{pref}.downsample.1.weight")
                    for bk in bn_keys:
                        _copy_tensor(getattr(blk.short.conv.norm, bk), f"{pref}.downsample.2.{bk}")

        # Align backbone BN eps with PyTorch/timm default (1e-5) for exact ImageNet feature parity
        for i in range(8):
            for mod in detector.model[i].modules():
                if isinstance(mod, torch.nn.BatchNorm2d):
                    mod.eps = 1e-5

    print(
        f"[R18-PRETRAINED] Mapped {copied}/110 ImageNet-1K tensors from `{src_label}` into `model.0..7` "
        f"(Neck `model.8..25` & Decoder `model.26` remain 100% randomly initialized).",
        flush=True,
    )
    return copied


class R18ImageNetPretrainedTrainer(RTDETRTrainer):
    """RTDETRTrainer subclass injecting ImageNet-1K `resnet18d` weights into R18 backbone only."""

    def __init__(self, backbone_weights: Optional[str] = None, **kwargs) -> None:
        self._backbone_weights = backbone_weights
        super().__init__(**kwargs)

    def setup_model(self):
        ckpt = super().setup_model()
        if not self.args.resume:
            src_sd, src_label = _load_resnet18d_state_dict(self._backbone_weights)
            load_resnet18d_into_r18_detector(self.model, src_sd, src_label)
        return ckpt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="00_Baseline_R18_Pretrained")
    ap.add_argument("--cfg", default="UAV_10Backbones_Suite/configs/00_Baseline_R18.yaml")
    ap.add_argument("--backbone-weights", default="", help="Optional local path to resnet18d .pth file")
    ap.add_argument("--data", default="dataset/DUT-Anti-UAV.yaml")
    ap.add_argument("--project", default="Final_UAV_10Backbones/DUT-Anti-UAV")
    ap.add_argument("--device", default="", help='Pass "" when CUDA_VISIBLE_DEVICES selects a single GPU')
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--force-restart", action="store_true")
    args = ap.parse_args()

    cfg_path = Path(args.cfg)
    if not cfg_path.is_absolute():
        cfg_path = (REPO_ROOT / cfg_path).resolve()
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing config: {cfg_path}")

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
            f"[TRAIN-R18-PRETRAINED] {args.exp} | cfg={cfg_path.name} | "
            f"amp={overrides['amp']} cos_lr={overrides['cos_lr']} lrf={overrides['lrf']} "
            f"lr0={overrides['lr0']} warmup_epochs={overrides['warmup_epochs']} "
            f"deterministic={overrides['deterministic']} seed={overrides['seed']} "
            f"epochs={overrides['epochs']} batch={overrides['batch']} workers={overrides['workers']}",
            flush=True,
        )

    trainer = R18ImageNetPretrainedTrainer(
        backbone_weights=args.backbone_weights.strip() or None,
        overrides=overrides,
    )
    trainer.train()


if __name__ == "__main__":
    main()
