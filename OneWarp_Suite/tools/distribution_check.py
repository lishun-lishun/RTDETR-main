"""Does the new training distribution look like the evaluation one? Frozen native weights, train split, no optimisation.

The same images, random draws and boxes go through both training pipelines, and a third time without augmentation.
For weights trained on the native pipeline the size bias should be about zero on it, and on single-warp images it
should move to the bias seen on evaluation images. Sharpness is the gradient energy inside the GT box for draws with
0.9 < s < 1.1, relative to the evaluation image.
usage: distribution_check.py <native weights> [n images]
"""

import os
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402

from UAV_Geometry_8Backbones_Suite.runtime import bind_gpu, dataset_config  # noqa: E402


def energy(img, b):
    """Mean squared gradient over the box grown by 1 px; img is (3, 640, 640) uint8 RGB, b normalised xywh."""
    g = img.astype(np.float64).mean(0)
    x0, y0 = np.maximum(((b[:2] - b[2:] / 2) * 640 - 1).astype(int), 0)
    x1, y1 = np.minimum(np.ceil((b[:2] + b[2:] / 2) * 640 + 1).astype(int), 639)
    p = g[y0:y1 + 1, x0:x1 + 1]
    return (np.diff(p, axis=0) ** 2).mean() + (np.diff(p, axis=1) ** 2).mean()


def main():
    weights, n = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 2000
    data = dataset_config("DUT-Anti-UAV", ROOT / "dataset/DUT-Anti-UAV.yaml", required=("train",))
    bind_gpu("0")
    os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
    import torch

    from OneWarp_Suite.data import OneWarpDataset
    from SubStride_Suite import metrics
    from UAV_Scratch_8_Suite.train_single_exp import recipe
    from ultralytics.models.rtdetr.val import RTDETRDataset
    from ultralytics.utils import DEFAULT_CFG_DICT, IterableSimpleNamespace

    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    ck = torch.load(weights, map_location="cpu", weights_only=False)
    model = (ck.get("ema") or ck["model"]).float().eval().cuda()
    kw = dict(img_path=data["train"], imgsz=640, batch_size=8, rect=False, cache=None, prefix="", data=data)
    hyp = lambda: IterableSimpleNamespace(**{**DEFAULT_CFG_DICT, **recipe(), "hsv_h": 0.0, "hsv_s": 0.0, "hsv_v": 0.0})
    sets = dict(native=RTDETRDataset(augment=True, hyp=hyp(), **kw), onewarp=OneWarpDataset(augment=True, hyp=hyp(), **kw),
                evaluation=RTDETRDataset(augment=False, hyp=hyp(), **kw))
    order = np.random.default_rng(0).permutation(len(sets["native"]))[:n]
    rows = {k: [] for k in sets}
    sharp = {k: [] for k in sets}
    with torch.no_grad():
        for c in range(0, len(order), 4):
            xs, meta = [], []
            for i in order[c:c + 4]:
                item = {}
                for k, ds in sets.items():
                    random.seed(int(i)), np.random.seed(int(i)), torch.manual_seed(int(i))
                    item[k] = ds[int(i)]
                if any(len(v["bboxes"]) != 1 for v in item.values()):
                    continue
                s = (item["native"]["bboxes"][0, 3] / item["evaluation"]["bboxes"][0, 3]).item()
                for k, v in item.items():
                    b = v["bboxes"][0].numpy().astype(np.float64)
                    xs.append(v["img"]), meta.append((k, b))
                    if 0.9 < s < 1.1:
                        sharp[k].append(energy(v["img"].numpy(), b))
            if not xs:
                continue
            y = model(torch.stack(xs).cuda().float() / 255)[0].float().cpu().numpy().astype(np.float64)
            for (k, b), z in zip(meta, y):
                ok = np.nonzero(metrics.iou(b[None], z[:, :4])[0] >= 0.5)[0]
                if len(ok):
                    p = z[ok[np.argmax(z[ok, 4])], :4]
                    rows[k].append((np.sqrt(p[2] * p[3]) * 640, 0.5 * np.log(p[2:] / b[2:]).sum()))
    print("median log(pred/GT) per side by predicted size")
    for k, r in rows.items():
        r = np.array(r)
        cells = []
        for lo, hi in ((3, 8), (8, 12), (12, 16), (16, 32), (32, 1e9)):
            v = r[(r[:, 0] >= lo) & (r[:, 0] < hi), 1]
            cells.append(f"{lo}-{hi:g}: {np.median(v):+.3f} (n={len(v)})")
        print(f"  {k:<11}" + "  ".join(cells))
    ref = np.array(sharp["evaluation"])
    print(f"gradient energy in the box relative to the evaluation image, median over {len(ref)} images with 0.9 < s < 1.1")
    for k in ("native", "onewarp"):
        print(f"  {k:<11}{np.median(np.array(sharp[k]) / ref):.3f}")


if __name__ == "__main__":
    main()
