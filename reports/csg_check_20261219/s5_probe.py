"""Frozen native R18, val only. (a) S5 output replaced by its per-channel dataset mean: is S5 idle? (b) effective rank of S5
before/after the 1x1 projection. (c) target contrast and footprint across MaxPool, against plain subsampling of the same map.
A frozen ablation shows dependence of this model on S5, not what a retrained network would need."""
import os, sys
sys.path.insert(0, ".")
from UAV_Geometry_8Backbones_Suite.runtime import bind_gpu, dataset_config
bind_gpu("0"); os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
import numpy as np, torch
from PhaseFDR_Suite import stats
from PhaseFDR_Suite.tools.evaluate import load_val
torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
images, gt = load_val(dataset_config("DUT-Anti-UAV", "dataset/DUT-Anti-UAV.yaml", required=("val",))); size = [np.sqrt(g[:, 2] * g[:, 3]) * 640 for g in gt]
def run(m, hook=None, layer=7):
    h = m.model[layer].register_forward_hook(hook) if hook else None; B, S = [], []
    with torch.no_grad():
        for s in range(0, len(images), 8):
            y = m(torch.from_numpy(images[s:s + 8]).cuda().permute(0, 3, 1, 2).float() / 255)[0].double(); B.append(y[..., :4].cpu().numpy()); S.append(y[..., 4:].amax(-1).cpu().numpy())
    if h: h.remove()
    return np.concatenate(B), np.concatenate(S)
def ap(b, s, lo=0, hi=1e9):
    k = [i for i in range(len(gt)) if len(gt[i]) and (size[i] >= lo).all() and (size[i] < hi).all()] if hi < 1e9 or lo else range(len(gt))
    r = stats.ultra(b[k], s[k], [gt[i] for i in k]); return f"{r['ap50']:.2f}/{r['ap75']:.2f}/{r['ap']:.2f}"
for name, w in (("E0", "runs/uav_ablation/e0_baseline/seed0/weights/best.pt"), ("B1", "runs/DEMO/01_Baseline_R18/weights/best.pt")):
    ck = torch.load(w, map_location="cpu", weights_only=False); m = (ck.get("ema") or ck["model"]).float().eval().cuda()
    acc = {k: [0, 0, 0] for k in (7, 8)}; con = {k: [] for k in ("before", "sub", "max")}; CS = []; cap = {}
    hs = [m.model[i].register_forward_hook(lambda mod, a, o, i=i: cap.__setitem__(i, o)) for i in (2, 3, 7, 8)]
    # pass 1: statistics
    with torch.no_grad():
        for s in range(0, len(images), 8):
            m(torch.from_numpy(images[s:s + 8]).cuda().permute(0, 3, 1, 2).float() / 255)
            for k in acc:
                f = cap[k].transpose(0, 1).flatten(1).double(); acc[k][0] += f.shape[1]; acc[k][1] = acc[k][1] + f.sum(1); acc[k][2] = acc[k][2] + f @ f.T
            for b in range(cap[2].shape[0]):
                g = gt[s + b]
                if len(g) != 1 or size[s + b][0] >= 16: continue
                for k, f, n in (("before", cap[2][b], 320), ("sub", cap[2][b][:, ::2, ::2], 160), ("max", cap[3][b], 160)):
                    yy, xx = torch.meshgrid(*(torch.arange(n, device="cuda") + .5,) * 2, indexing="ij"); c = g[0, :2] * n; h = np.maximum(g[0, 2:] * n / 2, .5)
                    d = torch.maximum((xx - c[0]).abs() - h[0], (yy - c[1]).abs() - h[1]); inn, ring = d <= 0, (d > n / 160) & (d <= n / 160 * 5)
                    bg = f[:, ring]; mu = bg.mean(1); con[k].append(((f[:, inn].mean(1) - mu).norm() / (bg - mu[:, None]).norm(dim=0).mean()).item() if inn.any() and ring.any() else np.nan)
                CS.append(size[s + b][0])
    for h in hs: h.remove()
    for k, (n, a, c) in acc.items():
        mu = a / n; e = torch.linalg.eigvalsh(c / n - mu[:, None] @ mu[None]).clamp_min(0).flip(0); p = e / e.sum(); cs = p.cumsum(0)
        print(f"{name} layer {k}: {len(e)} channels, effective rank {torch.exp(-(p * (p + 1e-12).log()).sum()):.0f}, components for 99% variance {int((cs < .99).sum()) + 1}")
    mean = (acc[7][1] / acc[7][0]).float()[None, :, None, None]
    base = run(m); cut = run(m, lambda mod, a, o: mean.expand_as(o).contiguous())
    for lab, r in (("", ()), ("<16 px", (0, 16)), ("16-32", (16, 32)), ("32-64", (32, 64)), (">=64", (64, 1e8))): print(f"{name} {lab or 'all':<7} native {ap(*base, *r)}   S5 -> mean {ap(*cut, *r)}", flush=True)
    CS = np.array(CS)
    for lo, hi in ((0, 8), (8, 16)):
        q = (CS >= lo) & (CS < hi); v = {k: np.nanmedian(np.array(x)[q]) for k, x in con.items()}; print(f"{name} {lo}-{hi} px n={q.sum()} contrast before pool {v['before']:.2f}, plain subsample {v['sub']:.2f}, MaxPool {v['max']:.2f} ({100 * (v['max'] / v['before'] - 1):+.0f}% vs before)", flush=True)
