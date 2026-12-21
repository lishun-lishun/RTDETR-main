"""Fit and save P for mb (train images), then check the warm starts, the geometry and the gradients. usage: check.py <E0> <B1> <dir for P>"""
import os, sys, copy; sys.path[:0] = [".", "reports/phase_bank_20261220", "reports/second_view_20261221"]
from UAV_Geometry_8Backbones_Suite.runtime import bind_gpu, dataset_config
bind_gpu("0")
from pathlib import Path
import cv2, numpy as np, torch, arms, parts
data = dataset_config("DUT-Anti-UAV", "dataset/DUT-Anti-UAV.yaml", required=("train", "val")); files = sorted(p for p in Path(data["train"]).iterdir() if p.suffix.lower() in (".jpg", ".png", ".jpeg"))[::26][:200]
def load(w): ck = torch.load(w, map_location="cpu", weights_only=False); return (ck.get("ema") or ck["model"]).float().eval().cuda()
def batch(s): return torch.from_numpy(np.stack([cv2.resize(cv2.imread(str(f)), (640, 640))[..., ::-1] for f in files[s:s + 8]])).cuda().permute(0, 3, 1, 2).float() / 255
for lab, w in (("E0", sys.argv[1]), ("B1", sys.argv[2])):
    m = load(w); os.environ.pop("MIRROR_P", None)
    with torch.no_grad():
        front = torch.nn.Sequential(*m.model[:6]); xx = xy = 0
        for s in range(0, 200, 8): x = batch(s); X = parts.shift(front(parts.shift(x, 0, 1).flip(3)).flip(3), 1)[..., 1:].transpose(0, 1).flatten(1); Y = front(parts.shift(x, 1, 1))[..., 1:].transpose(0, 1).flatten(1); X = torch.cat([X, torch.ones_like(X[:1])]); xx = xx + X @ X.T; xy = xy + X @ Y.T
        xx, xy = xx.double(), xy.double(); P = torch.linalg.solve(xx + 1e-4 * xx.diagonal().mean() * torch.eye(129).cuda().double(), xy).T.float(); torch.save(P.cpu(), f"{sys.argv[3]}/P_{lab}.pt")
        x = batch(0); dt = copy.deepcopy(m); arms.attach(dt, "pb:s3:2d:mean+tdn"); ref = dt(x)[0]
        for k in ("bt", "a16", "bt+a16"): q = copy.deepcopy(m); arms.attach(q, "pb:s3:2d:mean+tdn+" + k); d = (q(x)[0] - ref).abs().max().item(); print(f"{lab} +{k}: start differs from dual phase + TDN by {d:.1e}")
        os.environ["MIRROR_P"] = f"{sys.argv[3]}/P_{lab}.pt"; q = copy.deepcopy(m); arms.attach(q, "mb"); a = front(x); b = q.model[0](x); c = (a + front(parts.shift(x, 1, 1))) / 2; print(f"{lab} mb: correlation of the merged S3 with the dual-phase S3 {torch.corrcoef(torch.stack([b.flatten(), c.flatten()]))[0, 1]:.3f}")
q = copy.deepcopy(m); new = arms.attach(q, "pb:s3:2d:mean+tdn+bt+a16")
for p in q.parameters(): p.requires_grad_(True)
q.train(); [setattr(z, "weight", torch.nn.Parameter(torch.randn_like(z.weight) * .01)) for z in q.modules() if isinstance(z, torch.nn.Conv2d) and z.weight.abs().sum() == 0]
from ultralytics.cfg import get_cfg; q.args = get_cfg(); t = dict(img=x, cls=torch.zeros(8, 1).cuda(), bboxes=torch.tensor([[.5, .5, .1, .1]] * 8).cuda(), batch_idx=torch.arange(8).cuda()); q.loss(t)[0].backward()
print("new parameters without gradient:", [n for n, p in q.named_parameters() if p.grad is None and not n.startswith("model.26.denoising")][:5], f"new {sum(p.numel() for p in new) / 1e6:.2f} M")
