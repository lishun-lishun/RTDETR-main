"""Frozen val ablation of a trained M3 (PAR) screen model: which part of PAR gives the gain, where the >=64 px loss comes from.
usage: python par_ablate.py <baseline.pt> <par.pt> [...]   (screen checkpoints: dict(model=EMA model))"""
import sys; sys.path[:0] = [".", "reports/phase_bank_20261220", "reports/sampling_consistent_20261221"]
from pathlib import Path
import numpy as np, torch
from UAV_Geometry_8Backbones_Suite.runtime import dataset_config
from PhaseFDR_Suite.tools.evaluate import load_val
from PhaseFDR_Suite import stats
data = dataset_config("DUT-Anti-UAV", Path("dataset/DUT-Anti-UAV.yaml"), required=("train", "val")); IM, GT = load_val(data)
z = np.array([np.sqrt(g[:, 2] * g[:, 3]).max() * 640 if len(g) else -1 for g in GT])
BINS = (("<8", 0, 8), ("8-16", 8, 16), ("16-32", 16, 32), ("32-64", 32, 64), (">=64", 64, 1e9))


def run(model):
    b, s = [], []
    with torch.no_grad():
        for i in range(0, len(IM), 8):
            y = model(torch.from_numpy(IM[i:i + 8]).cuda().permute(0, 3, 1, 2).float() / 255)[0].double()
            b.append(y[..., :4].cpu().numpy()); s.append(y[..., 4].cpu().numpy())
    b, s = np.concatenate(b), np.concatenate(s); u = stats.ultra(b, s, GT); row = dict(all=(u["ap"], u["ap50"], u["ap75"]))
    for n, lo, hi in BINS:
        q = np.nonzero((z >= lo) & (z < hi))[0]; v = stats.ultra(b[q], s[q], [GT[i] for i in q]); row[n] = (v["ap"], v["ap50"], v["ap75"])
    return row


def show(name, r):
    print(f"{name:28s}" + " ".join(f"{k}:{a:5.2f}/{a50:5.2f}/{a75:5.2f}" for k, (a, a50, a75) in r.items()), flush=True)


print("AP / AP50 / AP75 per bin; n per bin:", {n: int(((z >= lo) & (z < hi)).sum()) for n, lo, hi in BINS})
for p in sys.argv[1:]:
    m = torch.load(p, map_location="cpu", weights_only=False)["model"].cuda().eval(); head = m.model[-1]; tag = Path(p).stem
    if not hasattr(head, "refine"):
        show(tag, run(m)); continue
    full = head.refine
    variants = dict(full=full, off=lambda b, q, l: (b, l), box_only=lambda b, q, l: (full(b, q, l)[0], l), score_only=lambda b, q, l: (b, full(b, q, l)[1]))
    for k, f in variants.items():
        head.refine = f; show(f"{tag}:{k}", run(m))
    head.refine = full
