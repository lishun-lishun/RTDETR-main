"""Parameters, GFLOPs and paired eager latency of native R18 against R18 + SSC / OS3 (run alone)."""
import os, sys, statistics
sys.path[:0] = [".", "reports/sharpness_20261219"]
from UAV_Geometry_8Backbones_Suite.runtime import bind_gpu
bind_gpu("0"); os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
import torch, finetune as f
from torch.utils.flop_counter import FlopCounterMode
from ultralytics.nn.tasks import RTDETRDetectionModel
torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
M = {}
for n, k in (("native", None), ("SSC", "ssc"), ("OS3", "os3")):
    torch.manual_seed(0); m = RTDETRDetectionModel("ultralytics/cfg/models/rt-detr/rtdetr-r18.yaml", nc=1, verbose=False).cuda().eval()
    m.fuse(verbose=False)
    if k: f.attach(m, k)
    m.eval(); x = torch.zeros(1, 3, 640, 640).cuda()
    with torch.no_grad(), FlopCounterMode(display=False) as c: m(x)
    M[n] = m; print(f"{n:<7} {sum(p.numel() for p in m.parameters()) / 1e6:.2f} M  {c.get_total_flops() / 1e9:.1f} GFLOPs")
for dt, bs in (("fp32", 1), ("fp16", 1), ("fp16", 8)):
    x = torch.rand(bs, 3, 640, 640).cuda(); x = x.half() if dt == "fp16" else x; T = {n: [] for n in M}
    with torch.no_grad():
        for r in range(4):
            for n, m in M.items():
                m = m.half() if dt == "fp16" else m.float()
                for i in range(90):
                    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True); torch.cuda.synchronize(); a.record(); m(x); b.record(); torch.cuda.synchronize()
                    if i >= 20: T[n].append(a.elapsed_time(b))
    ref = statistics.median(T["native"]); print(dt, "b%d" % bs, "  ".join(f"{n} {statistics.median(t):.2f} ms ({100 * (statistics.median(t) / ref - 1):+.1f}%)" for n, t in T.items()), flush=True)
