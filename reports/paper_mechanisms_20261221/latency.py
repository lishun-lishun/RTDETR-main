"""Paired eager latency of the candidate structures against native R18 (run alone; fused). usage: latency.py <precision> <batch> [names...]; psc2r4 = 2 phases on C/4 channels"""
import os, sys, statistics
sys.path[:0] = [".", "reports/phase_bank_20261220", "reports/paper_mechanisms_20261221"]
from UAV_Geometry_8Backbones_Suite.runtime import bind_gpu
bind_gpu("0"); os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
import torch, arms, psc_front
from torch.utils.flop_counter import FlopCounterMode
from ultralytics.nn.tasks import RTDETRDetectionModel
torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
dt, bs = sys.argv[1], int(sys.argv[2]); M = {}
for n in ["native"] + (sys.argv[3:] or ["psc2", "tdn", "dec2", "psc2+tdn", "psc2+tdn+dec2", "psc4+tdn+dec2", "tdn+dec2"]):
    torch.manual_seed(0); m = RTDETRDetectionModel("ultralytics/cfg/models/rt-detr/rtdetr-r34.yaml" if n == "r34" else "ultralytics/cfg/models/rt-detr/rtdetr-r18.yaml", nc=1, verbose=False); H = m.model[-1]
    for p in n.split("+") if n != "r34" else []:
        if p == "tdn": arms.attach(m, "tdn")
        elif p.startswith("psc"): psc_front.attach(m, int(p[3]), ratio=int(p[5]) if len(p) > 4 else None)
        elif p.startswith("dec"): k = int(p[3]); H.decoder.layers, H.decoder.num_layers, H.decoder.eval_idx = H.decoder.layers[:k], k, k - 1; H.dec_score_head, H.dec_bbox_head = H.dec_score_head[:k], H.dec_bbox_head[:k]
    m = m.cuda().eval(); [x.fuse() for x in m.modules() if isinstance(x, psc_front.PSCFront)]; m.fuse(verbose=False)
    with torch.no_grad(), FlopCounterMode(display=False) as f: m(torch.zeros(1, 3, 640, 640).cuda())
    M[n] = m.half() if dt == "fp16" else m; print(f"{n:<16} {sum(p.numel() for p in m.parameters()) / 1e6:.2f} M  {f.get_total_flops() / 1e9:.1f} GFLOPs", flush=True)
x = torch.rand(bs, 3, 640, 640).cuda(); x = x.half() if dt == "fp16" else x; T = {n: [] for n in M}
with torch.no_grad():
    for r in range(6):
        for n, m in (list(M.items()) if r % 2 == 0 else list(M.items())[::-1]):
            for i in range(40):
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True); torch.cuda.synchronize(); a.record(); m(x); b.record(); torch.cuda.synchronize()
                if i >= 10: T[n].append(a.elapsed_time(b))
ref = statistics.median(T["native"]); print(dt, f"b{bs}", "  ".join(f"{n} {statistics.median(t):.2f} ms ({100 * (statistics.median(t) / ref - 1):+.1f}%)" for n, t in T.items()))
