"""G0-1 (step 1/2): pixel scale-space probe (PSP) at the P3 cell of every GT. CPU only, no model, no test labels.

PSP as designed in reports/sspc_detr_structural_redesign_zh.md 5.4:
  image -> stretched to 640x640 (cv2.resize default, as the detector sees it) -> gray in [0,1]
  R_k^x = s_k^2 |d_xx G_{s_k} * I|, R_k^y = s_k^2 |d_yy G_{s_k} * I|  (gamma-normalised axial second derivatives)
  max of R_k over the 8x8 P3 cell that contains the GT centre.
Scales are computed on a half-octave grid s = 0.7 * 2^(j/2), j = 0..8; the design's octave grid is j even.

usage: psp_measure.py <split> <out.npz>
"""
import sys
sys.path.insert(0, ".")
import numpy as np, cv2
from pathlib import Path
from scipy.ndimage import gaussian_filter
from UAV_Geometry_8Backbones_Suite.runtime import dataset_config
from SubStride_Suite.tools.diagnose import load_split

split, out = sys.argv[1], sys.argv[2]
SIG = 0.7 * 2.0 ** (np.arange(9) / 2.0)
M = 40  # crop margin: covers the 3.5-sigma support of the largest scale (11.2 px -> 39 px)
data = dataset_config("DUT-Anti-UAV", Path("dataset/DUT-Anti-UAV.yaml"), required=(split,))
ims, labels = load_split(data[split], 0)
G, GI, RX, RY = [], [], [], []
for i, p in enumerate(ims):
    lp = labels / (p.stem + ".txt")
    g = np.loadtxt(lp, ndmin=2)[:, 1:5] if lp.is_file() and lp.stat().st_size else np.zeros((0, 4))
    if not len(g):
        continue
    im = cv2.resize(cv2.imread(str(p))[:, :, ::-1], (640, 640))
    gray = np.pad(cv2.cvtColor(np.ascontiguousarray(im), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0, M + 8, mode="reflect")
    for b in g:
        cx, cy = min(int(b[0] * 80), 79), min(int(b[1] * 80), 79)
        # image pixels [8c - M, 8c + 8 + M) sit at padded [8c + 8, 8c + 16 + 2M); the cell is crop[M:M+8]
        x0, y0 = cx * 8 + 8, cy * 8 + 8
        crop = gray[y0: y0 + 8 + 2 * M, x0: x0 + 8 + 2 * M]
        rx, ry = [], []
        for s in SIG:
            dxx = gaussian_filter(crop, s, order=(0, 2), mode="reflect", truncate=3.5)
            dyy = gaussian_filter(crop, s, order=(2, 0), mode="reflect", truncate=3.5)
            c = (slice(M, M + 8), slice(M, M + 8))
            rx.append(s * s * np.abs(dxx[c]).max()); ry.append(s * s * np.abs(dyy[c]).max())
        G.append(b); GI.append(i); RX.append(rx); RY.append(ry)
    if i % 500 == 0:
        print(split, i, len(ims), flush=True)
np.savez(out, gt=np.array(G), gt_img=np.array(GI), rx=np.array(RX, np.float32), ry=np.array(RY, np.float32), sig=SIG)
print("saved", out, len(G))
