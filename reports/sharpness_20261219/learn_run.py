"""Frozen native R18 on augmented TRAIN images: boxes, labels and S3 features at the boxes, plus the same for val.
Features: S3 at the box centre and its change under a small known re-blur of the input (the sharpness tangent).
usage: learn_run.py <weights> <out.npz>"""
import os, sys
sys.path.insert(0, ".")
import numpy as np
from pathlib import Path
from UAV_Geometry_8Backbones_Suite.runtime import bind_gpu, dataset_config
bind_gpu("0"); os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
import torch, torch.nn.functional as F, random
from PhaseFDR_Suite.tools.evaluate import load_val
from OneWarp_Suite.data import OneWarpDataset
from UAV_Scratch_8_Suite.train_single_exp import recipe
from ultralytics.cfg import get_cfg
from ultralytics.models.rtdetr.val import RTDETRDataset
data = dataset_config("DUT-Anti-UAV", Path("dataset/DUT-Anti-UAV.yaml"), required=("train", "val"))
ck = torch.load(sys.argv[1], map_location="cpu", weights_only=False); model = (ck.get("ema") or ck["model"]).float().eval().cuda(); L = model.model
t = torch.tensor([1., 10., 1.]).cuda() / 12; K = (t[:, None] * t[None]).expand(3, 1, 3, 3); cap = {}
L[5].register_forward_hook(lambda m, a, o: cap.__setitem__("s3", o))
def run(x):
    y = model(x)[0]; f = cap["s3"]; z = F.conv2d(F.pad(x, (1,) * 4, mode="replicate"), K, groups=3)
    for m in L[:6]: z = m(z)
    sc, k = y[..., 4].topk(20, 1); b = y[..., :4].gather(1, k[..., None].expand(-1, -1, 4)); p = b[:, :, None, :2] * 2 - 1
    at = lambda q: F.grid_sample(q, p, align_corners=False)[..., 0].transpose(1, 2)
    return b, sc, at(f), at(f - z)
O = {}
def collect(name, batches):
    R = [[], [], [], []]; G = []; E = []
    with torch.no_grad():
        for x, g in batches:
            x = x.cuda().float() / 255
            for r, v in zip(R, run(x)): r.append(v.cpu().numpy().astype(np.float32))
            G += g; h = x.mean(1); E.append(((h[:, :, 1:] - h[:, :, :-1]) ** 2).mean((1, 2)).cpu().numpy())
    for k, r in zip(("box", "score", "s3", "ds3"), R): O[f"{name}_{k}"] = np.concatenate(r)
    O[f"{name}_gt"] = np.concatenate(G); O[f"{name}_gi"] = np.concatenate([np.full(len(g), i) for i, g in enumerate(G)]); print(name, len(G), "images, gradient energy", np.concatenate(E).mean(), flush=True)
IM, GT = load_val(data)
collect("val", ((torch.from_numpy(IM[s:s + 8]).permute(0, 3, 1, 2), GT[s:s + 8]) for s in range(0, len(IM), 8)))
hyp = get_cfg(overrides=dict(recipe(False), epochs=1, seed=0, workers=0, imgsz=640))
for name, cls in (("native", RTDETRDataset), ("onewarp", OneWarpDataset)):
    ds = cls(img_path=data["train"], imgsz=640, batch_size=8, augment=True, hyp=hyp, rect=False, cache=None, prefix="", data=data)
    def it():
        random.seed(0); np.random.seed(0); torch.manual_seed(0)
        for s in range(0, len(ds), 8):
            q = [ds[i] for i in range(s, min(s + 8, len(ds)))]; yield torch.stack([d["img"] for d in q]), [d["bboxes"].numpy().reshape(-1, 4) for d in q]
    collect(name, it())
np.savez(sys.argv[2], **O)
