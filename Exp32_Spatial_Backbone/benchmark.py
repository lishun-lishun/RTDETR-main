#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CUDA Event forward-only latency benchmark (mean & p95) for `Exp32_Spatial_Backbone`."""

from __future__ import annotations

import argparse
import json
import os
import statistics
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

import torch
import Exp32_Spatial_Backbone  # noqa: F401
from ultralytics import RTDETR


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--precision", choices=["fp32", "fp16"], default="fp32")
    p.add_argument("--warmup", type=int, default=50)
    p.add_argument("--iters", type=int, default=200)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    m = RTDETR(args.weights).model.float().eval().to(args.device)
    train_params = sum(param.numel() for param in m.parameters())
    m.fuse(verbose=False)
    if args.precision == "fp16":
        m.half()
    x = torch.randn(args.batch, 3, 640, 640, device=args.device, dtype=next(m.parameters()).dtype)
    times = []
    with torch.inference_mode():
        for _ in range(args.warmup):
            _ = m(x)
        torch.cuda.synchronize(args.device)
        for _ in range(args.iters):
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            _ = m(x)
            e.record()
            e.synchronize()
            times.append(s.elapsed_time(e))

    avg_batch = statistics.mean(times)
    p95_batch = sorted(times)[min(len(times) - 1, int(0.95 * len(times)))]
    result = dict(
        weights=str(args.weights),
        gpu=torch.cuda.get_device_name(args.device),
        torch=torch.__version__,
        batch=args.batch,
        precision=args.precision,
        mean_batch_ms=round(avg_batch, 4),
        p95_batch_ms=round(p95_batch, 4),
        mean_per_image_ms=round(avg_batch / args.batch, 4),
        p95_per_image_ms=round(p95_batch / args.batch, 4),
        fps=round(args.batch * 1000.0 / avg_batch, 2),
        checkpoint_graph_params=train_params,
        deploy_params=sum(param.numel() for param in m.parameters()),
    )
    print(json.dumps(result, indent=2))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
