"""Val predictions (all decoder layers + encoder proposals) of one frozen native R18, with an optional flip pass.
usage: collect.py <weights> <out.npz>"""
import os, sys
sys.path.insert(0, ".")
import numpy as np
from pathlib import Path
from UAV_Geometry_8Backbones_Suite.runtime import bind_gpu, dataset_config
bind_gpu("0"); os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
import cv2, torch
from SubStride_Suite.tools.diagnose import load_split
torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
data = dataset_config("DUT-Anti-UAV", Path("dataset/DUT-Anti-UAV.yaml"), required=("val",))
ck = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
model = (ck.get("ema") or ck["model"]).float().eval().cuda()
model.model[-1].decoder.training = True  # return every layer; head.training stays False, so no denoising
ims, labels = load_split(data["val"], 0)
O = {k: [] for k in ("box", "score", "enc_box", "enc_score", "fbox", "fscore")}; gt, gi = [], []
with torch.no_grad():
    for s in range(0, len(ims), 8):
        x = torch.stack([torch.from_numpy(np.ascontiguousarray(cv2.resize(cv2.imread(str(p))[:, :, ::-1], (640, 640)))).permute(2, 0, 1) for p in ims[s:s + 8]]).cuda().float() / 255
        _, (b, c, eb, es, _) = model(x)
        _, (fb, fc, *_) = model(x.flip(3))
        fb = fb[-1].clone(); fb[..., 0] = 1 - fb[..., 0]
        for k, v in (("box", b.transpose(0, 1)), ("score", c.sigmoid().max(-1).values.transpose(0, 1)), ("enc_box", eb), ("enc_score", es.sigmoid().max(-1).values), ("fbox", fb), ("fscore", fc[-1].sigmoid().max(-1).values)):
            O[k].append(v.cpu().numpy().astype(np.float32))
        for j, p in enumerate(ims[s:s + 8]):
            g = np.loadtxt(labels / (p.stem + ".txt"), ndmin=2)[:, 1:5]; gt.append(g); gi += [s + j] * len(g)
np.savez(sys.argv[2], gt=np.concatenate(gt), gt_img=np.array(gi), names=np.array([str(p) for p in ims]), **{k: np.concatenate(v) for k, v in O.items()})
print("saved", sys.argv[2])
