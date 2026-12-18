"""Paired image bootstrap of the `taps` gain (see resample_shift.py) on val. Same images, same weights, two inputs.
Image-level resampling treats frames as independent; neighbouring frames of a video are not, so the interval is optimistic.
A block bootstrap over runs of 50 consecutive files is reported as well.
usage: resample_bootstrap.py <weights> [n_boot]
"""
import os
import sys
sys.path.insert(0, ".")
import numpy as np
from pathlib import Path
from UAV_Geometry_8Backbones_Suite.runtime import bind_gpu, dataset_config
bind_gpu("0"); os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
import cv2
import torch
from SubStride_Suite import metrics
from SubStride_Suite.tools.diagnose import load_split
torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False

weights, nb = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 200
data = dataset_config("DUT-Anti-UAV", Path("dataset/DUT-Anti-UAV.yaml"), required=("val",))
ck = torch.load(weights, map_location="cpu", weights_only=False)
model = (ck.get("ema") or ck["model"]).float().eval().cuda()
T = np.array([1, 10, 1]) / 12
ims, labels = load_split(data["val"], 0)
A, B = [], []
with torch.no_grad():
    for s in range(0, len(ims), 8):
        im = [cv2.resize(cv2.imread(str(p)), (640, 640)) for p in ims[s:s + 8]]
        xs = im + [cv2.sepFilter2D(i, -1, T, T) for i in im]
        x = torch.stack([torch.from_numpy(np.ascontiguousarray(i[:, :, ::-1])).permute(2, 0, 1) for i in xs]).cuda().float() / 255
        y = model(x)[0].float().cpu().numpy().astype(np.float64)
        for k, p in enumerate(ims[s:s + 8]):
            g = np.loadtxt(labels / (p.stem + ".txt"), ndmin=2)[:, 1:5]
            for R, z in ((A, y[k]), (B, y[len(im) + k])):
                R.append(dict(gt=g, box=z[:, :4], score=z[:, 4]))


def d(idx):
    a, b = (metrics.evaluate([R[i] for i in idx]) for R in (A, B))
    return 100 * np.array([b.mean() - a.mean(), b[5] - a[5], b[0] - a[0]])


n = len(A)
rng = np.random.default_rng(0)
print("point  AP50:95 {:+.2f}  AP75 {:+.2f}  AP50 {:+.2f}".format(*d(np.arange(n))), flush=True)
blocks = [np.arange(i, min(i + 50, n)) for i in range(0, n, 50)]
for name, draw in (("image", lambda: rng.integers(0, n, n)), ("block50", lambda: np.concatenate([blocks[i] for i in rng.integers(0, len(blocks), len(blocks))]))):
    D = np.array([d(draw()) for _ in range(nb)])
    lo, hi = np.percentile(D, [2.5, 97.5], 0)
    print(f"{name:<8}" + "  ".join(f"{m} [{l:+.2f}, {h:+.2f}]" for m, l, h in zip(("AP50:95", "AP75", "AP50"), lo, hi)) + f"  P(AP50:95 gain<=0) {(D[:, 0] <= 0).mean():.3f}", flush=True)
