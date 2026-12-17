"""Sanity check of the PSP failure on val: where do peaks fall, and does a GT-centred pixel (oracle position) do better?"""
import sys; sys.path.insert(0, ".")
import numpy as np, cv2
from pathlib import Path
from scipy.ndimage import gaussian_filter
from UAV_Geometry_8Backbones_Suite.runtime import dataset_config
from SubStride_Suite.tools.diagnose import load_split
S = sys.argv[1]
z = np.load(f"{S}/psp_val.npz"); sig = z["sig"]; g = z["gt"]; w = g[:, 2] * 640
k = z["rx"][:, ::2].argmax(1)
for lo, hi in ((3, 8), (8, 16), (16, 24), (24, 64), (64, 1e9)):
    m = (w >= lo) & (w < hi); print(f"cell-max design, width [{lo},{hi}) argmax scale histogram (sigma 0.7..11.2):", np.bincount(k[m], minlength=5))
# oracle: response at the exact GT-centre pixel, synthetic-check of the formula first
x = np.arange(200, dtype=np.float32)
for wd in (4, 8, 16):
    bar = ((x > 100 - wd / 2) & (x < 100 + wd / 2)).astype(np.float32)[None].repeat(5, 0)
    R = [s * s * abs(gaussian_filter(bar, s, order=(0, 2))[2, 100]) for s in sig]
    print(f"synthetic bar width {wd}: peak sigma {sig[int(np.argmax(R))]:.2f} (theory 0.41*w = {0.41 * wd:.2f})")
data = dataset_config("DUT-Anti-UAV", Path("dataset/DUT-Anti-UAV.yaml"), required=("val",)); ims, _ = load_split(data["val"], 0)
rng = np.random.default_rng(0); pick = rng.choice(len(g), 600, replace=False); L, P = [], []
for t in pick:
    im = cv2.resize(cv2.imread(str(ims[z["gt_img"][t]]))[:, :, ::-1], (640, 640))
    gr = np.pad(cv2.cvtColor(np.ascontiguousarray(im), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255, 48, mode="reflect")
    cx, cy = int(g[t, 0] * 640) + 48, int(g[t, 1] * 640) + 48; c = gr[cy - 48:cy + 49, cx - 48:cx + 49]
    R = [s * s * abs(gaussian_filter(c, s, order=(0, 2), truncate=3.5)[48, 48]) for s in sig]
    L.append(np.log(w[t])); P.append(np.log(sig[int(np.argmax(R))]))
L, P = np.array(L), np.array(P); m = (np.exp(L) >= 8) & (np.exp(L) < 24)
print(f"GT-centre pixel (oracle position), half-octave argmax: slope 8-24 px {np.polyfit(L[m], P[m], 1)[0]:.3f}, "
      f"all <64 px {np.polyfit(L[np.exp(L) < 64], P[np.exp(L) < 64], 1)[0]:.3f}, corr <64 px {np.corrcoef(L[np.exp(L) < 64], P[np.exp(L) < 64])[0, 1]:.3f}")
