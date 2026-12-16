"""Paired latency of native R18 and ZoomQuery on one frame (batch 1, FP32, TF32 off).

Both start from the same decoded original frame already on the GPU (uint8), resize it to the input on the
GPU, and run the model; ZoomQuery also samples its patches from that frame. With random weights the gate
is forced open (worst case: max_queries patches per image every frame).
  python ZoomQuery_Suite/tools/speed.py --frame 1920x1080 --runs 300
"""

import argparse
import json
import os
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--frame", default="1920x1080")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--runs", type=int, default=300)
    p.add_argument("--warmup", type=int, default=50)
    p.add_argument("--device", default="0")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    from UAV_Geometry_8Backbones_Suite.runtime import bind_gpu

    bind_gpu(a.device)
    os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
    import torch
    import torch.nn.functional as F

    from ultralytics.nn.tasks import RTDETRDetectionModel
    from ZoomQuery_Suite.core import CTX, attach, flops_per_patch, take_stats
    from ZoomQuery_Suite.specs import BASE, MAIN

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    W, H = (int(v) for v in a.frame.lower().split("x"))
    dev = torch.device("cuda:0")
    frame = torch.randint(0, 256, (3, H, W), dtype=torch.uint8, device=dev)
    T = torch.tensor([[a.imgsz / W, 0, 0], [0, a.imgsz / H, 0], [0, 0, 1.0]], device=dev)[None]

    torch.manual_seed(0)
    native = RTDETRDetectionModel(str(BASE), nc=1, verbose=False).to(dev).eval()
    torch.manual_seed(0)
    zoom = RTDETRDetectionModel(str(BASE), nc=1, verbose=False)
    cfg = attach(zoom, dict(MAIN, tau_px=None, imgsz=a.imgsz))  # gate open: worst case
    zoom = zoom.to(dev).eval()

    def prep():
        return F.interpolate(frame[None].float() / 255, size=(a.imgsz, a.imgsz), mode="bilinear", align_corners=False)

    def step_native():
        native(prep())

    def step_zoom():
        CTX.set([frame], T, 255.0)
        zoom(prep())

    def timed(fn):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        out = []
        with torch.no_grad():
            for i in range(a.warmup + a.runs):
                torch.cuda.synchronize()
                start.record()
                fn()
                end.record()
                torch.cuda.synchronize()
                if i >= a.warmup:
                    out.append(start.elapsed_time(end))
        return out

    res = {}
    for _ in range(2):  # interleave to cancel clock drift
        for name, fn in (("native", step_native), ("zoomquery", step_zoom)):
            res.setdefault(name, []).extend(timed(fn))
    st = take_stats(zoom)
    patches = st["match"] / max(st["images"], 1)
    report = dict(frame=a.frame, imgsz=a.imgsz, gpu=torch.cuda.get_device_name(0), torch=torch.__version__,
                  runs=len(res["native"]), patches_per_frame=patches,
                  zoom_params=sum(p.numel() for p in zoom.model[-1].zoom.parameters()),
                  zoom_gmacs_per_frame=flops_per_patch(cfg["crop"]) * patches / 1e9,
                  **{f"{k}_ms_median": statistics.median(v) for k, v in res.items()},
                  **{f"{k}_ms_p90": sorted(v)[int(0.9 * len(v))] for k, v in res.items()})
    report["overhead_ms"] = report["zoomquery_ms_median"] - report["native_ms_median"]
    print(json.dumps(report, indent=2))
    if a.out:
        a.out.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
