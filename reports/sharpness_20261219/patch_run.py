"""Which backbone level carries the train/eval sharpness mismatch? Frozen native R18, val only.
The filter [1,10,1]/12 of reports/psdn_g0_20261218 stands for "aligned" input. Both inputs pass through the backbone and
single levels are exchanged before the neck. Diagnosis only. usage: patch_run.py <weights> <out.npz>"""
import os, sys, itertools
sys.path.insert(0, ".")
import numpy as np
from pathlib import Path
from UAV_Geometry_8Backbones_Suite.runtime import bind_gpu, dataset_config
bind_gpu("0"); os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
import torch, torch.nn.functional as F
from PhaseFDR_Suite.tools.evaluate import load_val
torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
IM, GT = load_val(dataset_config("DUT-Anti-UAV", Path("dataset/DUT-Anti-UAV.yaml"), required=("val",)))
ck = torch.load(sys.argv[1], map_location="cpu", weights_only=False); model = (ck.get("ema") or ck["model"]).float().eval().cuda(); L = model.model
t = torch.tensor([1., 10., 1.]).cuda() / 12; K = (t[:, None] * t[None]).expand(3, 1, 3, 3)
def back(x):
    y = []
    for m in L[:8]: x = m(x); y.append(x)
    return y
def rest(y):
    y = list(y); x = y[7]
    for m in L[8:]:
        if m.f != -1: x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]
        x = m(x); y.append(x)
    return x[0], y[19]
C = {"".join(str(i - 2) for i in c) or "none": c for r in range(4) for c in itertools.combinations((5, 6, 7), r)}  # 5,6,7 = S3,S4,S5
O = {k: ([], []) for k in C}; rel = {i: [] for i in (0, 2, 3, 4, 5, 6, 7)}; feat = []
with torch.no_grad():
    for s in range(0, len(IM), 8):
        x = torch.from_numpy(IM[s:s + 8]).cuda().permute(0, 3, 1, 2).float() / 255
        a, b = back(x), back(F.conv2d(F.pad(x, (1,) * 4, mode="replicate"), K, groups=3))
        for i in rel: rel[i].append(((a[i] - b[i]).pow(2).mean((1, 2, 3)) / a[i].pow(2).mean((1, 2, 3))).sqrt().cpu())
        for k, c in C.items():
            out, x3 = rest([b[i] if i in c else a[i] for i in range(8)])
            O[k][0].append(out[..., :4].cpu().numpy()); O[k][1].append(out[..., 4].cpu().numpy())
print("relative change of each layer output under the filter:", {i: round(torch.cat(v).mean().item(), 3) for i, v in rel.items()})
np.savez(sys.argv[2], **{f"b_{k}": np.concatenate(v[0]) for k, v in O.items()}, **{f"s_{k}": np.concatenate(v[1]) for k, v in O.items()})
