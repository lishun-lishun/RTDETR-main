import os, sys, statistics
sys.path[:0] = [".", "reports/csg_check_20261219"]
from UAV_Geometry_8Backbones_Suite.runtime import bind_gpu
bind_gpu("0"); os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
import torch, csg
from torch.utils.flop_counter import FlopCounterMode
from ultralytics.nn.tasks import RTDETRDetectionModel
from ultralytics.utils.torch_utils import fuse_conv_and_bn
from ultralytics.nn.modules.block import ConvNormLayer
torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
M = {}
for n, k in (("native", None), ("CSG128", {}), ("CSG160", dict(s3=160)), ("native+S3w160", dict(s3=160, s5=512, d=(2, 2, 2, 2), csrb=False, emd=False)), ("native+S3w192", dict(s3=192, s5=512, d=(2, 2, 2, 2), csrb=False, emd=False))):
    torch.manual_seed(0); m = RTDETRDetectionModel("ultralytics/cfg/models/rt-detr/rtdetr-r18.yaml", nc=1, verbose=False)
    if k is not None: csg.attach(m, **k)
    raw = sum(p.numel() for p in m.parameters()) / 1e6; m = m.cuda().eval(); m.fuse(verbose=False)
    left = sum(isinstance(x, torch.nn.BatchNorm2d) for x in m.modules())
    with torch.no_grad(), FlopCounterMode(display=False) as c: m(torch.zeros(1, 3, 640, 640).cuda())
    M[n] = m; print(f"{n:<14} {sum(p.numel() for p in m.parameters()) / 1e6:.2f} M (backbone {sum(p.numel() for i in range(8) for p in m.model[i].parameters()) / 1e6:.2f})  {c.get_total_flops() / 1e9:.1f} GFLOPs  BN left {left}", flush=True)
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
