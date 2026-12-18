"""How much surrounding image does E0 use to tell targets from background? Val only.
Outside radius r of a location the image is replaced by a strongly blurred copy; we read the best score of boxes near it.
usage: context.py <weights> <e0.npz>"""
import os, sys
sys.path.insert(0, ".")
import numpy as np
from UAV_Geometry_8Backbones_Suite.runtime import bind_gpu
bind_gpu("0"); os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
import cv2, torch
from SubStride_Suite import metrics
z = np.load(sys.argv[2]); ck = torch.load(sys.argv[1], map_location="cpu", weights_only=False); model = (ck.get("ema") or ck["model"]).float().eval().cuda()
box, score = z["box"][:, 2], z["score"][:, 2]; it = []
for i in range(len(box)):
    g = z["gt"][z["gt_img"] == i].astype(np.float64); I = metrics.iou(g, box[i].astype(np.float64)); mx = I.max(0); j = score[i].argmax()
    if len(g) == 1 and metrics.size_px(g)[0] < 16 and mx[j] >= .5 and score[i, j] < .8: it.append((i, j, 1))  # targets that are not trivially easy
    c = np.nonzero((mx < .1) & (score[i] >= .15))[0]
    if len(c): it.append((i, c[score[i, c].argmax()], 0))
rng = np.random.default_rng(0); pos = [t for t in it if t[2]]; pos = [pos[k] for k in rng.permutation(len(pos))[:300]]; it = pos + [t for t in it if not t[2]]
RS = (16, 32, 64, 128, 256, 999); yy, xx = np.mgrid[:640, :640]; S = np.zeros((len(it), len(RS)))
with torch.no_grad():
    for n, (i, j, _) in enumerate(it):
        im = cv2.resize(cv2.imread(str(z["names"][i]))[:, :, ::-1], (640, 640)).astype(np.float32); bl = cv2.GaussianBlur(im, (0, 0), 12); c = box[i, j]; d = np.hypot(xx - c[0] * 640, yy - c[1] * 640)
        x = np.stack([im * (m := 1 / (1 + np.exp(np.clip((d - r) / 2, -50, 50))))[..., None] + bl * (1 - m[..., None]) for r in RS]) / 255
        y = model(torch.from_numpy(x.astype(np.float32)).permute(0, 3, 1, 2).cuda())[0].cpu().numpy()
        for k in range(len(RS)):
            near = (np.abs(y[k, :, :2] - c[:2]) * 640 < np.maximum(8, c[2:] * 320)).all(1); S[n, k] = y[k, near, 4].max() if near.any() else 0
Y = np.array([t[2] for t in it])
def auc(s, y): r = s.argsort().argsort() + 1.; p = y == 1; return (r[p].sum() - p.sum() * (p.sum() + 1) / 2) / (p.sum() * (~p).sum())
print(f"{Y.sum()} targets <16px (score<.8), {(1 - Y).sum()} background boxes (score>=.15)")
for k, r in enumerate(RS): print(f"radius {r if r < 900 else 'full'}: AUROC {auc(S[:, k], Y):.3f}  median score target {np.median(S[Y == 1, k]):.2f}  background {np.median(S[Y == 0, k]):.2f}")
