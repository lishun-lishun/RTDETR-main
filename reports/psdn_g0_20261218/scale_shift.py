"""Where does the small-box inflation come from? Frozen E0; the only thing that changes is the image scale s.

Every single-GT image is warped exactly like ultralytics RandomPerspective with a fixed scale s and no translation
(cv2.warpAffine about the centre, grey border), the GT box is scaled with it, and the top detection (IoU >= 0.5)
is compared with the GT. Training draws s ~ U(0.5, 1.5); evaluation always uses s = 1.
If the bias at a fixed predicted size depends on s, the inflation at s = 1 is a train/eval scale mismatch, which a
change of the denoising noise does not address.
usage: scale_shift.py <weights> <split> <out.npz> [s ...]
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

weights, split, out = sys.argv[1:4]
assert split in ("train", "val")
scales = [float(x) for x in sys.argv[4:]] or [0.5, 0.6, 0.75, 0.9, 1.0, 1.1, 1.25, 1.5]
data = dataset_config("DUT-Anti-UAV", Path("dataset/DUT-Anti-UAV.yaml"), required=(split,))
ck = torch.load(weights, map_location="cpu", weights_only=False)
model = (ck.get("ema") or ck["model"]).float().eval().cuda()
ims, labels = load_split(data[split], 0)
rows = []
with torch.no_grad():
    for n0 in range(0, len(ims), 8):
        xs, meta = [], []
        for p in ims[n0:n0 + 8]:
            g = np.loadtxt(labels / (p.stem + ".txt"), ndmin=2)[:, 1:5]
            if len(g) != 1:
                continue
            im = cv2.resize(cv2.imread(str(p)), (640, 640))
            for s in scales:
                b = np.r_[(g[0, :2] - 0.5) * s + 0.5, g[0, 2:] * s]
                if (b[:2] - b[2:] / 2).min() < 0 or (b[:2] + b[2:] / 2).max() > 1:
                    continue
                M = np.array([[s, 0, 320 * (1 - s)], [0, s, 320 * (1 - s)]])
                w = im if s == 1 else cv2.warpAffine(im, M, dsize=(640, 640), borderValue=(114, 114, 114))
                xs.append(torch.from_numpy(np.ascontiguousarray(w[:, :, ::-1])).permute(2, 0, 1)); meta.append((s, b, g[0]))
        for c in range(0, len(xs), 16):
            y = model(torch.stack(xs[c:c + 16]).cuda().float() / 255)[0].float().cpu().numpy()
            for k, (s, b, g0) in enumerate(meta[c:c + 16]):
                iou = metrics.iou(b[None], y[k, :, :4].astype(np.float64))[0]
                ok = np.nonzero(iou >= 0.5)[0]
                if len(ok):
                    j = ok[np.argmax(y[k, ok, 4])]
                    rows.append(np.r_[s, b, y[k, j, :4], g0[2:], iou[j], n0])
R = np.array(rows)
np.savez_compressed(out, R=R, scales=scales)
px = lambda a: np.sqrt(a[:, 0] * a[:, 1]) * 640
BINS = ((3, 6), (6, 8), (8, 12), (12, 16), (16, 32), (32, 1e9))
for name, key in (("predicted size after scaling", R[:, 7:9]), ("ORIGINAL GT size (before scaling)", R[:, 9:11])):
    print(f"\n{split}: median log(pred/GT) per side, by {name}; n in brackets")
    print(f"{'s':<6}" + "".join(f"{f'{lo}-{hi:g}':>16}" for lo, hi in BINS))
    for s in scales:
        line = f"{s:<6}"
        for lo, hi in BINS:
            m = (R[:, 0] == s) & (px(key) >= lo) & (px(key) < hi)
            v = 0.5 * np.log(R[m, 7:9] / R[m, 3:5]).sum(1)
            line += f"{np.median(v):>+9.3f} ({m.sum():>4})" if m.sum() >= 30 else f"{'-':>16}"
        print(line)
