#!/usr/bin/env python3
"""Single-experiment trainer locked 100% to original Exp32 (`exp31_legacy`) recipe + verified Imp3V3_AmbiguityCost."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("YOLO_CONFIG_DIR", str(REPO_ROOT / ".yolo"))
os.environ.setdefault("MPLCONFIGDIR", str(REPO_ROOT / ".yolo"))
for _fb in (
    str(REPO_ROOT),
    str(REPO_ROOT / ".pypkg"),
    r"E:\envs\isaaclab\Lib\site-packages",
    r"E:\envs\RareCLIP\Lib\site-packages",
):
    if os.path.isdir(_fb) and _fb not in sys.path:
        sys.path.append(_fb)

from ultralytics import RTDETR
from ultralytics.models.rtdetr.train import RTDETRTrainer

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

    det = RTDETR(args.model_yaml)
    crit = det.model.init_criterion()
    cname, cmode = type(crit).__name__, getattr(crit, "mode", None)
    if cname != "Imp3V3Criterion" or cmode != "ambiguity_cost":
        raise RuntimeError(f"[FATAL] Expected Imp3V3Criterion(mode='ambiguity_cost'), got {cname}(mode={cmode})!")

    train_kwargs = dict(
        LEGACY_RECIPE,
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

    out_dir = Path(args.project).resolve() / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    last_pt = out_dir / "weights" / "last.pt"

    meta = {
        "model_yaml": str(Path(args.model_yaml).resolve()),
        "criterion": f"{cname}(mode={cmode})",
        **train_kwargs,
    }
    (out_dir / "training_config.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[TRAIN INIT] {args.name} | device={eff_device} | {cname}(mode={cmode})", flush=True)

    if args.resume and last_pt.is_file():
        print(f"[RESUME] {args.name} from {last_pt}", flush=True)
        trainer_cls = type("BoundSafeResumeRTDETRTrainer", (SafeResumeRTDETRTrainer,), {"_forced_device": eff_device})
        RTDETR(str(last_pt)).train(trainer=trainer_cls, resume=str(last_pt), device=eff_device)
    else:
        det.train(**train_kwargs)


if __name__ == "__main__":
    main()
