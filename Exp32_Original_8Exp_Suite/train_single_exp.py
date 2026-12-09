#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Single-experiment trainer locked 100% to the original Exp32 (`exp31_legacy`) recipe.
Explicitly binds and verifies `patch_rtdetr_inner_nwd_loss(ratio=1.25, nwd_c=0.05, nwd_max_weight=0.25)`
for `05 / 07 / 08`, and guarantees clean restoration to native `GIoU` for `01 / 02 / 03 / 04 / 06`.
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

from ultralytics import RTDETR
from ultralytics.models.rtdetr.train import RTDETRTrainer
from ultralytics.models.utils.loss import DETRLoss
from ultralytics.nn.modules.exp28_plus import (
    _detr_get_loss_bbox_inner_nwd,
    patch_rtdetr_inner_nwd_loss,
)

# Capture unpatched native GIoU method before any monkey-patch occurs
_ORIG_DETR_GET_LOSS_BBOX = DETRLoss._get_loss_bbox
INNER_NWD_CFG = {"ratio": 1.25, "nwd_c": 0.05, "nwd_max_weight": 0.25}
_PATCH_SOURCE = "Native-GIoU"

# Exact original Exp32 / exp31_legacy hyperparameters (100% unchanged)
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
    from overwriting `CUDA_VISIBLE_DEVICES=X` back onto physical GPU 0 when `--device 0` is passed.
    """
    dev = str(device_arg).strip()
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if vis and "," not in vis and dev == "0" and vis not in ("0", "-1"):
        return vis
    return dev


def pin_hrnet_pretrained() -> None:
    """Pin local HRNetV2-W18 ImageNet weights so multi-GPU subprocesses never race or fail offline."""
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


def apply_inner_nwd_patch(enable: bool) -> str:
    """
    Deterministically enable or disable original Exp32 `Scale-Aware Inner-GIoU + NWD` loss
    (`ratio=1.25, nwd_c=0.05, nwd_max_weight=0.25`). Never falls back silently.
    """
    global _PATCH_SOURCE
    if enable:
        patch_rtdetr_inner_nwd_loss(**INNER_NWD_CFG)
        if DETRLoss._get_loss_bbox is not _detr_get_loss_bbox_inner_nwd:
            raise RuntimeError("Failed to bind `_detr_get_loss_bbox_inner_nwd` onto `DETRLoss._get_loss_bbox`!")
        cfg_tuple = getattr(DETRLoss, "_inner_nwd_cfg", None)
        expected_tuple = (
            float(INNER_NWD_CFG["ratio"]),
            float(INNER_NWD_CFG["nwd_c"]),
            float(INNER_NWD_CFG["nwd_max_weight"]),
        )
        if cfg_tuple != expected_tuple:
            raise RuntimeError(f"Unexpected Inner-NWD config on DETRLoss: {cfg_tuple} != {expected_tuple}")
        _PATCH_SOURCE = (
            f"Inner-GIoU+NWD(ratio={INNER_NWD_CFG['ratio']}, "
            f"nwd_c={INNER_NWD_CFG['nwd_c']}, nwd_max_weight={INNER_NWD_CFG['nwd_max_weight']})"
        )
    else:
        DETRLoss._get_loss_bbox = _ORIG_DETR_GET_LOSS_BBOX
        DETRLoss._inner_nwd_patched = False
        if DETRLoss._get_loss_bbox is _detr_get_loss_bbox_inner_nwd:
            raise RuntimeError("Failed to unpatch `DETRLoss._get_loss_bbox` back to native GIoU!")
        _PATCH_SOURCE = "Native-GIoU"
    return _PATCH_SOURCE


def verify_criterion_state(model_or_det, expect_inner_nwd: bool) -> str:
    """Inspect the instantiated criterion's bound `_get_loss_bbox` method to forbid silent fallback."""
    nn_model = model_or_det.model if hasattr(model_or_det, "model") and hasattr(model_or_det, "val") else model_or_det
    crit = nn_model.init_criterion()
    cname = type(crit).__name__
    bound_fn = getattr(crit._get_loss_bbox, "__func__", crit._get_loss_bbox)
    is_inner_active = bound_fn is _detr_get_loss_bbox_inner_nwd

    if expect_inner_nwd and not is_inner_active:
        raise RuntimeError(
            f"[FATAL] Expected Inner-GIoU + NWD on {cname}, but `_get_loss_bbox` is `{bound_fn}`!"
        )
    if (not expect_inner_nwd) and is_inner_active:
        raise RuntimeError(
            f"[FATAL] Expected Native GIoU on {cname}, but `_get_loss_bbox` is still Inner-GIoU + NWD!"
        )
    return f"criterion={cname} | loss={_PATCH_SOURCE}"


class SafeResumeRTDETRTrainer(RTDETRTrainer):
    """Preserves exact save_dir and newly assigned GPU device when resuming an interrupted run."""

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
    parser.add_argument("--use-inner-nwd", action="store_true", help="Enable original Exp32 Inner-GIoU + NWD loss")
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--epochs", type=int, default=LEGACY_RECIPE["epochs"])
    parser.add_argument("--batch", type=int, default=LEGACY_RECIPE["batch"])
    parser.add_argument("--workers", type=int, default=LEGACY_RECIPE["workers"])
    parser.add_argument("--seed", type=int, default=LEGACY_RECIPE["seed"])
    parser.add_argument("--resume", dest="resume", action="store_true", default=True)
    parser.add_argument("--no-resume", dest="resume", action="store_false")
    args = parser.parse_args()

    # Safety assertion: 05/07/08 must never run without --use-inner-nwd
    if ("InnerNWD" in args.name or args.name.startswith("08_Full_Exp32")) and not args.use_inner_nwd:
        raise RuntimeError(f"[FATAL] Experiment `{args.name}` requires `--use-inner-nwd`, refusing to fall back to GIoU!")

    os.environ["PYTHONHASHSEED"] = str(args.seed)
    pin_hrnet_pretrained()
    eff_device = resolve_effective_device(args.device)
    apply_inner_nwd_patch(args.use_inner_nwd)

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
    crit_desc = verify_criterion_state(det, args.use_inner_nwd)

    out_dir = Path(args.project).resolve() / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    last_pt = out_dir / "weights" / "last.pt"

    meta = {
        "model_yaml": str(Path(args.model_yaml).resolve()),
        "use_inner_nwd": bool(args.use_inner_nwd),
        "inner_nwd_cfg": INNER_NWD_CFG if args.use_inner_nwd else None,
        "loss_status": crit_desc,
        "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>"),
        **train_kwargs,
    }
    (out_dir / "training_config.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        f"[TRAIN INIT] name={args.name} | yaml={args.model_yaml} | device={eff_device} | {crit_desc}",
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
        verify_criterion_state(res_model, args.use_inner_nwd)
        res_model.train(trainer=trainer_cls, resume=str(last_pt), device=eff_device)
    else:
        det.train(**train_kwargs)


if __name__ == "__main__":
    main()
