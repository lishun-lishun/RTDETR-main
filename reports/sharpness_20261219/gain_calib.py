"""In-box gradient energy of native-augmented images after x + g (x - B x), B = [1,2,1]^2/16, relative to the one-warp image
with the same random affine. Which gains g cover the evaluation sharpness? CPU only."""
import sys, random
sys.path.insert(0, ".")
import numpy as np, torch, cv2
from pathlib import Path
from UAV_Geometry_8Backbones_Suite.runtime import dataset_config
from OneWarp_Suite.data import OneWarpDataset
from UAV_Scratch_8_Suite.train_single_exp import recipe
from ultralytics.cfg import get_cfg
from ultralytics.models.rtdetr.val import RTDETRDataset
cv2.setNumThreads(2); data = dataset_config("DUT-Anti-UAV", Path("dataset/DUT-Anti-UAV.yaml"), required=("train",)); hyp = get_cfg(overrides=dict(recipe(False), epochs=1, seed=0, workers=0, imgsz=640))
D = [c(img_path=data["train"], imgsz=640, batch_size=8, augment=True, hyp=hyp, rect=False, cache=None, prefix="", data=data) for c in (RTDETRDataset, OneWarpDataset)]
G = (-.5, 0., .25, .5, .75, 1., 1.5, 2.); R = {g: [] for g in G}; sz = []
k = np.array([1, 2, 1.]) / 4
def en(x, b):
    x0, y0, x1, y1 = [int(v) for v in (max(b[0] - b[2] / 2 - 2, 0), max(b[1] - b[3] / 2 - 2, 0), min(b[0] + b[2] / 2 + 3, 640), min(b[1] + b[3] / 2 + 3, 640))]; p = x[y0:y1, x0:x1]; return (np.diff(p, axis=0) ** 2).sum() + (np.diff(p, axis=1) ** 2).sum() + 1e-6
for i in np.random.default_rng(0).choice(5200, 500, replace=False):
    q = []
    for d in D: random.seed(int(i)); np.random.seed(int(i)); torch.manual_seed(int(i)); q.append(d[int(i)])
    if len(q[0]["bboxes"]) != 1: continue
    b = q[0]["bboxes"][0].numpy() * 640; a, o = (v["img"].float().mean(0).numpy() for v in q); e = en(o, b); sz.append((b[2] * b[3]) ** .5)
    for g in G: R[g].append(en(np.clip(a + g * (a - cv2.sepFilter2D(a, -1, k, k)), 0, 255), b) / e)
sz = np.array(sz)
for g in G: r = np.array(R[g]); print(f"g {g:+.2f}  energy / one-warp energy: median {np.median(r):.2f}  [10%, 90%] {np.quantile(r, .1):.2f} {np.quantile(r, .9):.2f}   <16 px {np.median(r[sz < 16]):.2f}")
