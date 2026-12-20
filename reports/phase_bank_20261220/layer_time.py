"""Where does the native front spend its time? Cumulative latency of the first k operators, FP16 b8 and b1 (run alone)."""
import sys, statistics; sys.path[:0] = ["."]
from UAV_Geometry_8Backbones_Suite.runtime import bind_gpu
bind_gpu("0")
import torch
from ultralytics.nn.tasks import RTDETRDetectionModel
m = RTDETRDetectionModel("ultralytics/cfg/models/rt-detr/rtdetr-r18.yaml", nc=1, verbose=False).cuda().eval(); m.fuse(verbose=False); m.half(); L = m.model
ops = [("conv1", L[0]), ("conv2", L[1]), ("conv3", L[2]), ("pool", L[3]), ("S2.1", L[4].blocks[0]), ("S2.2", L[4].blocks[1]), ("S3", L[5]), ("S4", L[6]), ("S5", L[7])]
for bs in (1, 8):
    x0 = torch.rand(bs, 3, 640, 640).cuda().half(); T = {n: [] for n, _ in ops}
    with torch.no_grad():
        for r in range(120):
            x = x0
            for n, o in ops:
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True); torch.cuda.synchronize(); a.record(); x = o(x); b.record(); torch.cuda.synchronize()
                if r > 20: T[n].append(a.elapsed_time(b))
    print(f"b{bs}", "  ".join(f"{n} {statistics.median(t):.2f}" for n, t in T.items()), f" sum {sum(statistics.median(t) for t in T.values()):.2f} ms", flush=True)
