"""Paired eager latency of the phase bank (run alone)."""
import os, sys, statistics
sys.path[:0] = [".", "reports/phase_bank_20261220"]
from UAV_Geometry_8Backbones_Suite.runtime import bind_gpu
bind_gpu("0"); os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
import torch, arms
from torch.utils.flop_counter import FlopCounterMode
from ultralytics.nn.tasks import RTDETRDetectionModel
torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
M = {}
for n in ("native", "tdn", "lite", "pb:s3:2d:mean", "pb:s3:2d:mean+tdn", "lite+pb:s3:2d:mean", "lite+pb:s3:2d:mean+tdn", "pb:s3:22:mean+tdn"):
    torch.manual_seed(0); m = RTDETRDetectionModel("ultralytics/cfg/models/rt-detr/rtdetr-r18.yaml", nc=1, verbose=False)
    if n != "native": arms.attach(m, n)
    m = m.cuda().eval(); m.fuse(verbose=False)
    with torch.no_grad(), FlopCounterMode(display=False) as f: m(torch.zeros(1, 3, 640, 640).cuda())
    M[n] = m; print(f"{n:<16} {sum(p.numel() for p in m.parameters()) / 1e6:.2f} M  {f.get_total_flops() / 1e9:.1f} GFLOPs", flush=True)
for dt, bs in (("fp32", 1), ("fp16", 1), ("fp16", 8)):
    x = torch.rand(bs, 3, 640, 640).cuda(); x = x.half() if dt == "fp16" else x; T = {n: [] for n in M}
    with torch.no_grad():
        for r in range(6):
            for n, m in (list(M.items()) if r % 2 == 0 else list(M.items())[::-1]):
                m = m.half() if dt == "fp16" else m.float()
                for i in range(60):
                    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True); torch.cuda.synchronize(); a.record(); m(x); b.record(); torch.cuda.synchronize()
                    if i >= 15: T[n].append(a.elapsed_time(b))
    ref = statistics.median(T["native"]); print(dt, "b%d" % bs, "  ".join(f"{n} {statistics.median(t):.2f} ms ({100 * (statistics.median(t) / ref - 1):+.1f}%)" for n, t in T.items()), flush=True)
