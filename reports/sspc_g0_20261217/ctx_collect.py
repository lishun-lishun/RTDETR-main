"""G0-2 (step 1/2): collect frozen E0 neck features for the context-normalisation probe. GPU, no training, no test labels.

F = layer 17 output (input_proj.0 of backbone S3, P3, 80x80x256): the fine feature PCF would normalise.
U = layer 15 output (Y4 lateral conv, P4, 40x40x256): the coarse feature PCF would predict from (1x1, nearest upsample).
Tokens saved per image:
  pos : the P3 cell of every GT centre
  neg : P3 cells of final E0 detections with score in [0.05, 0.4] and IoU < 0.1 with every GT (hard background), <= 20
  rnd : 24 uniformly random P3 cells (train only; used to fit the context predictor)
For every token: F, U at the parent P4 cell, and G = per-image per-channel z-score of F (a SimAM-like global reference).

usage: ctx_collect.py <weights> <split> <dir with dets_e0_<split>.npz> <out.npz>
"""
import os, sys
sys.path.insert(0, ".")
import numpy as np
from pathlib import Path
from UAV_Geometry_8Backbones_Suite.runtime import bind_gpu, dataset_config
bind_gpu("0"); os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
import cv2, torch
from SubStride_Suite.tools.diagnose import load_split
from SubStride_Suite import metrics
torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False

weights, split, O, out = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
rng = np.random.default_rng(0)
data = dataset_config("DUT-Anti-UAV", Path("dataset/DUT-Anti-UAV.yaml"), required=(split,))
ck = torch.load(weights, map_location="cpu", weights_only=False)
model = (ck.get("ema") or ck["model"]).float().eval().cuda()
feats = {}
model.model[15].register_forward_hook(lambda m, i, o: feats.__setitem__("U", o.detach()))
model.model[17].register_forward_hook(lambda m, i, o: feats.__setitem__("F", o.detach()))
d = np.load(f"{O}/dets_e0_{split}.npz")
dbox, dsc, dgt, dgi = d["box"].astype(np.float64), d["score"], d["gt"].astype(np.float64), d["gt_img"]
ims, labels = load_split(data[split], 0)
assert len(ims) == len(dbox), "image list differs from the dets file"

rows = {k: dict(F=[], U=[], G=[], img=[], aux=[]) for k in ("pos", "neg", "rnd")}


def take(kind, b, i, cells, aux):
    if not len(cells):
        return
    cells = np.asarray(cells, int); F, U = feats["F"][b], feats["U"][b]
    mu = F.mean((1, 2), keepdim=True); sd = F.std((1, 2), keepdim=True) + 1e-6
    yy, xx = torch.as_tensor(cells[:, 1]).cuda(), torch.as_tensor(cells[:, 0]).cuda()
    f = F[:, yy, xx].T; u = U[:, yy // 2, xx // 2].T; g = ((F - mu) / sd)[:, yy, xx].T
    r = rows[kind]; r["F"].append(f.half().cpu().numpy()); r["U"].append(u.half().cpu().numpy()); r["G"].append(g.half().cpu().numpy())
    r["img"].append(np.full(len(cells), i)); r["aux"].append(np.asarray(aux, np.float32))


cell = lambda xy: (min(int(xy[0] * 80), 79), min(int(xy[1] * 80), 79))
with torch.no_grad():
    for s in range(0, len(ims), 16):
        xs = []
        for p in ims[s:s + 16]:
            im = cv2.imread(str(p))[:, :, ::-1]
            xs.append(torch.from_numpy(np.ascontiguousarray(cv2.resize(im, (640, 640)))).permute(2, 0, 1))
        model(torch.stack(xs).cuda().float() / 255)
        for b in range(len(xs)):
            i = s + b; g = dgt[dgi == i]
            take("pos", b, i, [cell(x) for x in g], np.sqrt(g[:, 2] * g[:, 3]) * 640 if len(g) else [])
            sc = dsc[i]; m = (sc >= 0.05) & (sc <= 0.4)
            if len(g):
                m &= metrics.iou(g, dbox[i]).max(0) < 0.1
            seen, nc, na = set(), [], []
            for j in np.nonzero(m)[0][np.argsort(-sc[m])]:
                c = cell(dbox[i, j])
                if c not in seen:
                    seen.add(c); nc.append(c); na.append(sc[j])
                if len(nc) == 20:
                    break
            take("neg", b, i, nc, na)
            if split == "train":
                take("rnd", b, i, rng.integers(0, 80, size=(24, 2)), np.zeros(24))
        if s % 800 == 0:
            print(split, s, len(ims), flush=True)
np.savez(out, **{f"{k}_{f}": (np.concatenate(v[f]) if v[f] else np.zeros((0,))) for k, v in rows.items() for f in v})
print("saved", out, {k: sum(len(x) for x in v["img"]) for k, v in rows.items()})
