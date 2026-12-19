"""Paired eager latency of the PAN-free Neck, alone and with the modules of PhaseFDR_Suite (run alone)."""
import os, sys, statistics
sys.path[:0] = [".", "reports/neck_paths_20261219"]
from UAV_Geometry_8Backbones_Suite.runtime import bind_gpu
bind_gpu("0"); os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
import torch, tdn
from torch.utils.flop_counter import FlopCounterMode
from PhaseFDR_Suite import core
from ultralytics.nn.tasks import RTDETRDetectionModel
torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
ALL = dict(psd="full", fdr=True, lqe=True); M = {}
for n, (t, c) in {"native": (None, None), "TDN": ("tdn", None), "TDN+X": ("tdn_x", None), "PSD": (None, dict(psd="full")), "TDN+PSD": ("tdn", dict(psd="full")), "TDN+PSD+FDR+LQE": ("tdn", ALL)}.items():
    torch.manual_seed(0); m = RTDETRDetectionModel("ultralytics/cfg/models/rt-detr/rtdetr-r18.yaml", nc=1, verbose=False)
    if c: r = core.attach(m, c); m = r if isinstance(r, torch.nn.Module) and hasattr(r, "model") else m
    if t: tdn.attach_tdn(m, t)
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
