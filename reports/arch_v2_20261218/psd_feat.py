"""Phase stability and small-target contrast of the stride-4 stem output, frozen weights: native vs low-pass vs low-pass + envelope.
usage: psd_feat.py <weights> <preds.npz> <label>"""
import os, sys
sys.path.insert(0, ".")
import numpy as np
from UAV_Geometry_8Backbones_Suite.runtime import bind_gpu
bind_gpu("0"); os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
import cv2, torch, torch.nn.functional as F
from SubStride_Suite import metrics
sys.argv, av = ["x", "none"], sys.argv; sys.path.insert(0, "reports/arch_v2_20261218"); from protos import Blur
z = np.load(av[2]); ck = torch.load(av[1], map_location="cpu", weights_only=False); L = (ck.get("ema") or ck["model"]).float().eval().cuda().model
G = [z["gt"][z["gt_img"] == i] for i in range(len(z["names"]))]; it = [i for i, g in enumerate(G) if len(g) == 1 and metrics.size_px(g)[0] < 16 and .1 < g[0, :2].min() and g[0, :2].max() < .9]
b32, b64 = {c: (Blur(c, 1).cuda(), Blur(c, 2).cuda()) for c in (32, 64)}.values(); c0 = L[0]
def stem(x):
    def dn(v, b): y = b[1](v); return y, b[1]((v - b[0](v)).abs())
    n = F.max_pool2d(L[2](L[1](c0(x))), 3, 2, 1); d = c0.act(c0.norm(F.conv2d(x, c0.conv.weight, None, 1, 1))); lo, e0 = dn(d, b32); t = L[2](L[1](lo)); y, e = dn(F.max_pool2d(t, 3, 1, 1), b64)
    return {"native": n, "low-pass": y, "envelope only": e, "low-pass + envelope": torch.cat([y, e], 1)}
R = {}
with torch.no_grad():
    for i in it:
        im = cv2.resize(cv2.imread(str(z["names"][i]))[:, :, ::-1], (640, 640)); x = torch.from_numpy(np.ascontiguousarray(im)).permute(2, 0, 1)[None].cuda().float() / 255; g = G[i][0]; cell = (g[:2] * 160).astype(int); yy, xx = np.mgrid[:160, :160]; d = np.maximum(abs(xx - cell[0]), abs(yy - cell[1])); p = int(np.ceil(g[2:].max() * 80)); ring = torch.tensor((d > p + 2) & (d <= p + 7)).cuda(); f = {}
        for s in range(4):
            for k, v in stem(F.pad(x, (s, 0, s, 0), mode="replicate")[:, :, :640, :640]).items():
                q = torch.tensor([[[[2 * g[0] - 1 + 2 * s / 640, 2 * g[1] - 1 + 2 * s / 640]]]], dtype=torch.float32).cuda(); f[k, s] = F.grid_sample(v, q, align_corners=False)[0, :, 0, 0]
                if s == 0: bg = v[0][:, ring]; f[k, "bg"] = bg.mean(1), (bg - bg.mean(1, keepdim=True)).norm(dim=0).mean()
        for k in ("native", "low-pass", "envelope only", "low-pass + envelope"): mu, sp = f[k, "bg"]; c = (f[k, 0] - mu).norm(); R.setdefault(k, []).append([metrics.size_px(G[i])[0], (c / sp).item(), np.mean([((f[k, s] - f[k, 0]).norm() / c).item() for s in (1, 2, 3)])])
print(f"===== {av[3]}, {len(it)} targets <16 px, stride-4 stem output\n{'':<22}contrast to the local background  <8px | 8-16px     change under 1-3 px shift, relative to that contrast  <8px | 8-16px")
for k, v in R.items(): v = np.array(v); t = v[:, 0] < 8; print(f"{k:<22}{np.median(v[t, 1]):6.2f} | {np.median(v[~t, 1]):.2f}      {np.median(v[t, 2]):.3f} | {np.median(v[~t, 2]):.3f}")
