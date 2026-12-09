#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Single-checkpoint validation/test helper for `Exp32_Spatial_Backbone`."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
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

import Exp32_Spatial_Backbone  # noqa: F401
from RTDETR_Exp31_32_Ablation.train_8exp import resolve_abs_dataset_yaml
from ultralytics import RTDETR


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True)
    p.add_argument("--data", default="dataset/DUT-Anti-UAV.yaml")
    p.add_argument("--dataset", default="DUT-Anti-UAV")
    p.add_argument("--split", choices=["val", "test"], default="test")
    p.add_argument("--device", default="0")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    data_yaml = resolve_abs_dataset_yaml(args.dataset, custom_data=args.data, out_root=args.out)
    m = RTDETR(args.weights)
    r = m.val(
        data=str(data_yaml),
        split=args.split,
        imgsz=640,
        batch=8,
        device=args.device,
        plots=True,
        project=str(args.out.parent),
        name=args.out.name,
        exist_ok=True,
    )
    (args.out / "metrics.json").write_text(
        json.dumps({k: float(v) for k, v in r.results_dict.items()}, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
