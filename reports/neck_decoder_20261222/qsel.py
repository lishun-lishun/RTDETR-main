"""Query selection and far-background FPs of frozen native R18 (E0, B1) on val. Checks two premises of the Neck/Decoder brief:
(1) top-300 query selection pushes tiny targets out of the candidate pool; (2) far static background outscores the target.
GT token: a token whose cell contains the GT centre at its level, or whose anchor centre lies inside the GT box. Far: > 48 px (640 space)
from every GT centre. Bins by the largest GT of the image (99.5% of DUT images have one target)."""
import os, sys
sys.path.insert(0, ".")
from UAV_Geometry_8Backbones_Suite.runtime import bind_gpu, dataset_config
bind_gpu("0")
import numpy as np, torch
from PhaseFDR_Suite.tools.evaluate import load_val
images, gt = load_val(dataset_config("DUT-Anti-UAV", "dataset/DUT-Anti-UAV.yaml", required=("val",)))
W = {"E0": "runs/uav_ablation/e0_baseline/seed0/weights/best.pt", "B1": "runs/DEMO/01_Baseline_R18/weights/best.pt"}
BINS = ((0, 8), (8, 16), (16, 32), (32, 64), (64, 1e9))
def iou(a, b):  # cxcywh, (n,4) x (m,4)
    a1, a2, b1, b2 = a[:, None, :2] - a[:, None, 2:] / 2, a[:, None, :2] + a[:, None, 2:] / 2, b[None, :, :2] - b[None, :, 2:] / 2, b[None, :, :2] + b[None, :, 2:] / 2
    inter = (np.minimum(a2, b2) - np.maximum(a1, b1)).clip(0).prod(-1); return inter / (a[:, None, 2:].prod(-1) + b[None, :, 2:].prod(-1) - inter + 1e-12)
for name, w in W.items():
    ck = torch.load(w, map_location="cpu", weights_only=False); m = (ck.get("ema") or ck["model"]).float().eval().cuda(); dec = m.model[-1]
    rec = {b: [] for b in BINS}
    with torch.no_grad():
        for s in range(0, len(images), 8):
            x = torch.from_numpy(images[s:s + 8]).cuda().permute(0, 3, 1, 2).float() / 255; y = []
            for l in m.model[:-1]:
                if l.f != -1: x = y[l.f] if isinstance(l.f, int) else [x if j == -1 else y[j] for j in l.f]
                x = l(x); y.append(x)
            feats, shapes = dec._get_encoder_input([y[19], y[22], y[25]]); anchors, valid = dec._generate_anchors(shapes, dtype=feats.dtype, device=feats.device)
            sc = dec.enc_score_head(dec.enc_output(valid * feats)).max(-1).values.cpu().numpy()
            out = dec([y[19], y[22], y[25]])[0].cpu().numpy()
            if s == 0:
                ctr = np.concatenate([np.stack(np.meshgrid((np.arange(wd) + .5) / wd, (np.arange(h) + .5) / h), -1).reshape(-1, 2) for h, wd in shapes])
                lvl_hw = np.concatenate([np.full((h * wd, 2), (wd, h)) for h, wd in shapes])
            for b in range(len(sc)):
                g = gt[s + b]
                if not len(g): continue
                size = np.sqrt(g[:, 2] * g[:, 3]).max() * 640; key = next(k for k in BINS if k[0] <= size < k[1])
                rank = np.empty(len(sc[b]), int); rank[np.argsort(-sc[b])] = np.arange(len(sc[b]))
                d = np.sqrt((((ctr[:, None] - g[None, :, :2]) * 640) ** 2).sum(-1)).min(1); far = d > 48
                inbox = (np.abs(ctr[:, None] - g[None, :, :2]) <= g[None, :, 2:] / 2).all(-1).any(1)
                cell = (np.floor(ctr[:, None] * lvl_hw[:, None]) == np.floor(g[None, :, :2] * lvl_hw[:, None])).all(-1).any(1)
                r_gt = rank[inbox | cell].min(); n_far = int((far & (rank < r_gt)).sum())
                o = out[b]; o = o[np.argsort(-o[:, 4])]; tp = iou(o[:, :4], g).max(1) >= 0.5
                od = np.sqrt((((o[:, None, :2] - g[None, :, :2]) * 640) ** 2).sum(-1)).min(1) > 48
                best_tp = o[tp, 4].max() if tp.any() else -1.
                rec[key].append((r_gt < 300, r_gt < 100, n_far, tp.any(), od[0], (o[od, 4] > best_tp).any(), o[od, 4].max() if od.any() else 0.))
    print(f"== {name} (val) | bin: n | GT token in top-300 / top-100 | far tokens above the GT token: median, share with >=1 | no box IoU>=0.5 | top-1 is far FP | a far FP outscores the best TP | far FP max score median")
    for k, r in rec.items():
        r = np.array(r, float); print(f"{k[0]:>3}-{k[1] if k[1] < 1e9 else 'inf'}: {len(r):4d} | {r[:, 0].mean():.3f} / {r[:, 1].mean():.3f} | {np.median(r[:, 2]):.0f}, {(r[:, 2] > 0).mean():.3f} | {1 - r[:, 3].mean():.3f} | {r[:, 4].mean():.3f} | {r[:, 5].mean():.3f} | {np.median(r[:, 6]):.3f}")
