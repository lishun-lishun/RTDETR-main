"""Paired full-model CUDA benchmark with resident input; no preprocessing/NMS.
Actual checkpoint weights required. Both models are fused separately.
"""

from __future__ import annotations

import argparse
import json
import statistics

try:
    from RTDETR_Neck_Rebuild._env import bootstrap_env
except ImportError:
    from _env import bootstrap_env

bootstrap_env()

import torch
from ultralytics import RTDETR


def run(m, x, n):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    start.record()
    for _ in range(n):
        m(x)
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / (n * x.shape[0])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--parent", required=True)
    p.add_argument("--candidate", required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--precision", choices=["fp16", "fp32"], default="fp16")
    p.add_argument("--rounds", type=int, default=6)
    p.add_argument("--iters", type=int, default=30)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--imgsz", type=int, default=640)
    a = p.parse_args()
    device = torch.device(a.device)
    assert device.type == "cuda" and torch.cuda.is_available()
    torch.cuda.set_device(device)
    dtype = torch.float16 if a.precision == "fp16" else torch.float32
    models = [RTDETR(w).model.to(device).float().eval().fuse().to(dtype=dtype) for w in (a.parent, a.candidate)]
    x = torch.rand(a.batch, 3, a.imgsz, a.imgsz, device=device, dtype=dtype)
    times = [[], []]
    with torch.inference_mode():
        for m in models:
            for _ in range(a.warmup):
                m(x)
        for r in range(a.rounds):
            for i in ([0, 1] if r % 2 == 0 else [1, 0]):
                times[i].append(run(models[i], x, a.iters))
    med = [statistics.median(t) for t in times]
    ratios = [b / a_ for a_, b in zip(*times)]
    print(
        json.dumps(
            dict(
                gpu=torch.cuda.get_device_name(device),
                torch=torch.__version__,
                precision=a.precision,
                batch=a.batch,
                imgsz=a.imgsz,
                ms_per_image=med,
                fps=[1000 / v for v in med],
                round_ms=times,
                delta_pct=100 * (statistics.median(ratios) - 1),
                deploy_params=[sum(p_.numel() for p_ in m.parameters()) for m in models],
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
