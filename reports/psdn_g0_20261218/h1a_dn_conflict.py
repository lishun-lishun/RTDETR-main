"""PS-DN gate G0-a (H1a): does the DN branch push small boxes larger? Frozen E0, train split, no optimisation.

For the decoder outputs of (1) Hungarian-matched queries and (2) DN positives under several noise distributions,
find the size offset d* per predicted-size bin that minimises the training box loss (5 L1 + 2 GIoU) of
box * exp(d*). At a trained optimum the two groups' pulls cancel. H1a (native DN noise inflates small boxes)
predicts d* < 0 for matched queries and d* > 0 for native DN, and that symmetric noise changes the DN value.
Also reports the plain median log(GT/pred), which is what post-hoc calibration uses.
usage: h1a_dn_conflict.py <weights> <train_aug|train_raw|val_raw> <out.npz> [limit]
"""
import math
import os
import sys
sys.path.insert(0, ".")
import numpy as np
from pathlib import Path
from UAV_Geometry_8Backbones_Suite.runtime import bind_gpu, dataset_config
bind_gpu("0"); os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
import cv2
import torch
import yaml
import ultralytics.models.utils.ops as dnops
from SubStride_Suite.tools.diagnose import load_split
from ultralytics.utils import IterableSimpleNamespace, DEFAULT_CFG_DICT
from ultralytics.utils.metrics import bbox_iou
torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False

weights, mode, out = sys.argv[1:4]
limit = int(sys.argv[4]) if len(sys.argv) > 4 else 0
split = mode.split("_")[0]
data = dataset_config("DUT-Anti-UAV", Path("dataset/DUT-Anti-UAV.yaml"), required=(split,))
ck = torch.load(weights, map_location="cpu", weights_only=False)
model = (ck.get("ema") or ck["model"]).float().eval().cuda()
head = model.model[-1]
criterion = model.init_criterion()
matcher = criterion.matcher
print("loss gains", criterion.loss_gain, "| DN", head.num_denoising, head.box_noise_scale, flush=True)

native = dnops.get_cdn_group
STATE = dict(kind="native", errors=None)


def patched(batch, *a, **k):
    emb, box, mask, meta = native(batch, *a, **k)
    if meta is None or STATE["kind"] == "native":
        return emb, box, mask, meta
    n = meta["dn_num_group"]
    start = 0
    for b, idx in enumerate(meta["dn_pos_idx"]):  # group-major (n groups x GTs of this image)
        m = batch["gt_groups"][b]
        gt = batch["bboxes"][start:start + m].repeat(n, 1)
        start += m
        if not m:
            continue
        if STATE["kind"] == "sym":
            c = (2 * torch.rand(len(gt), 2, device=gt.device) - 1) * 0.5
            s = (2 * torch.rand(len(gt), 2, device=gt.device) - 1) * math.log(2)
        else:  # prop: matched encoder-proposal errors of the same GT-size bin
            px = (gt[:, 2] * gt[:, 3]).sqrt() * 640
            pool, ps = STATE["errors"]
            e = torch.empty(len(gt), 4, device=gt.device)
            for j in range(m):
                near = ((ps / px[j]).log().abs()).argsort()[:200]
                e[j::m] = pool[near[torch.randint(len(near), (n,), device=gt.device)]]
            c, s = e[:, :2], e[:, 2:]
        new = torch.cat([gt[:, :2] + c * gt[:, 2:], gt[:, 2:] * s.exp()], 1).clamp(0, 1)
        box[b, idx.to(box.device)] = torch.logit(new, eps=1e-6)
    return emb, box, mask, meta


dnops.get_cdn_group = patched


def batches():
    if mode.endswith("aug"):
        from ultralytics.models.rtdetr.val import RTDETRDataset
        args = yaml.safe_load(Path("runs/uav_ablation/e0_baseline/seed0/args.yaml").read_text(encoding="utf-8"))
        hyp = IterableSimpleNamespace(**{**DEFAULT_CFG_DICT, **args})
        ds = RTDETRDataset(img_path=data["train"], imgsz=640, batch_size=8, augment=True, hyp=hyp, rect=False, cache=None, prefix="", data=data)
        g = torch.Generator().manual_seed(0)
        dl = torch.utils.data.DataLoader(ds, batch_size=8, shuffle=True, generator=g, num_workers=0, collate_fn=ds.collate_fn)
        seen = 0
        for b in dl:
            yield b["img"].cuda().float() / 255, b["bboxes"].cuda().float(), b["cls"].cuda().view(-1).long(), b["batch_idx"].cuda().long()
            seen += len(b["img"])
            if limit and seen >= limit:
                return
    else:
        ims, labels = load_split(data[split], limit)
        for s in range(0, len(ims), 8):
            xs, bb, bi = [], [], []
            for n, p in enumerate(ims[s:s + 8]):
                xs.append(torch.from_numpy(np.ascontiguousarray(cv2.resize(cv2.imread(str(p))[:, :, ::-1], (640, 640)))).permute(2, 0, 1))
                g = np.loadtxt(labels / (p.stem + ".txt"), ndmin=2)[:, 1:5]
                bb.append(g); bi += [n] * len(g)
            bb = torch.tensor(np.concatenate(bb), dtype=torch.float32).cuda()
            yield torch.stack(xs).cuda().float() / 255, bb, torch.zeros(len(bb), dtype=torch.long).cuda(), torch.tensor(bi).cuda()


cap = {}
head.register_forward_pre_hook(lambda m, a: cap.__setitem__("x", a[0]))
np.random.seed(0); torch.manual_seed(0); import random; random.seed(0)
R = {}


def add(key, pred, gt, inp):
    R.setdefault(key, []).append(torch.cat([pred, gt, inp], -1).cpu().numpy())


def run(x, targets, kind):
    STATE["kind"] = kind
    head.training = head.decoder.training = True
    try:
        return head.forward(x, targets)
    finally:
        head.training = head.decoder.training = False


with torch.no_grad():
    # proposal-error pool from a first pass over raw train images (matched at the last layer)
    pool, ps = [], []
    raw, lab = load_split(dataset_config("DUT-Anti-UAV", Path("dataset/DUT-Anti-UAV.yaml"), required=("train",))["train"], 0)
    it = range(0, min(len(raw), limit or len(raw)), 8)
    for s in it:
        xs, g0 = [], []
        for p in raw[s:s + 8]:
            g = np.loadtxt(lab / (p.stem + ".txt"), ndmin=2)[:, 1:5]
            if len(g) == 1:
                xs.append(torch.from_numpy(np.ascontiguousarray(cv2.resize(cv2.imread(str(p))[:, :, ::-1], (640, 640)))).permute(2, 0, 1)); g0.append(g[0])
        if not xs:
            continue
        model(torch.stack(xs).cuda().float() / 255)
        gt = torch.tensor(np.array(g0), dtype=torch.float32).cuda()
        STATE["kind"] = "native"
        head.decoder.training = True
        _, o = head.forward(cap["x"])
        head.decoder.training = False
        db, ds_, eb, _, _ = o
        ind = matcher(db[-1], ds_[-1], gt, torch.zeros(len(gt), dtype=torch.long).cuda(), [1] * len(gt))
        e = torch.stack([eb[b, i[0][0]] for b, i in enumerate(ind)])
        pool.append(torch.cat([(e[:, :2] - gt[:, :2]) / gt[:, 2:], (e[:, 2:] / gt[:, 2:]).log()], 1)); ps.append((gt[:, 2] * gt[:, 3]).sqrt() * 640)
    STATE["errors"] = (torch.cat(pool), torch.cat(ps))
    print("proposal error pool", len(STATE["errors"][1]), flush=True)
    n = 0
    for x, bb, cls, bi in batches():
        groups = [(bi == i).sum().item() for i in range(len(x))]
        if max(groups) == 0:
            continue
        targets = dict(cls=cls, bboxes=bb, batch_idx=bi, gt_groups=groups)
        model(x)
        feats = cap["x"]
        offs = np.cumsum([0] + groups[:-1])
        for kind in ("native", "sym", "prop"):
            db, ds_, eb, es, meta = run(feats, targets, kind)
            nd = meta["dn_num_split"][0]
            for b, idx in enumerate(meta["dn_pos_idx"]):
                if groups[b]:
                    gt = bb[offs[b]:offs[b] + groups[b]].repeat(meta["dn_num_group"], 1)
                    add(f"dn_{kind}", db[-1][b, idx.cuda()], gt, db[0][b, idx.cuda()])
            if kind == "native":
                ind = matcher(db[-1][:, nd:].contiguous(), ds_[-1][:, nd:].contiguous(), bb, cls, groups)
                for b, (i, j) in enumerate(ind):
                    if len(i):  # j already indexes the concatenated GT list
                        add("matched", db[-1][b, nd + i.cuda()], bb[j.cuda()], eb[b, i.cuda()])
        n += len(x)
        if n % 800 == 0:
            print(n, flush=True)
Z = {k: np.concatenate(v) for k, v in R.items()}
np.savez_compressed(out, **Z)


def loss(p, g):
    return 5 * (p - g).abs().sum(-1) + 2 * (1 - bbox_iou(p, g, xywh=True, GIoU=True).squeeze(-1))


D = torch.linspace(-0.2, 0.2, 81).cuda()
print(f"\n{mode}: loss-optimal log-size offset d* of the last-layer box (>0: the box should grow), per predicted size")
print(f"{'group':<12}{'pred px':<9}{'n':>8}{'d*':>8}{'boot SE':>9}{'loss gain%':>11}{'med log(GT/pred)':>18}{'mean IoU':>10}")
for k, z in Z.items():
    z = torch.tensor(z).cuda()
    sz = (z[:, 2] * z[:, 3]).sqrt() * 640
    for lo, hi in ((2, 6), (6, 8), (8, 12), (12, 16), (16, 32), (32, 1e9)):
        q = z[(sz >= lo) & (sz < hi)]
        if len(q) < 40:
            continue
        L = torch.stack([loss(torch.cat([q[:, :2], q[:, 2:4] * d.exp()], 1), q[:, 4:8]) for d in D])
        # bootstrap over GT boxes (DN queries of one GT are not independent)
        _, u = torch.unique(q[:, 4:8], dim=0, return_inverse=True)
        S_ = torch.zeros(len(D), int(u.max()) + 1, device=q.device, dtype=torch.float64).index_add_(1, u, L.double())
        bs = [D[(S_[:, torch.randint(S_.shape[1], (S_.shape[1],), device=q.device)]).sum(1).argmin()].item() for _ in range(100)]
        m = L.double().mean(1)
        med = (0.5 * (q[:, 6:8] / q[:, 2:4]).log().sum(1)).median()
        print(f"{k:<12}{f'{lo}-{hi:g}':<9}{len(q):>8}{D[m.argmin()].item():>+8.3f}{np.std(bs):>9.3f}{100 * (1 - m.min() / m[40]).item():>11.2f}{med.item():>+18.3f}"
              f"{bbox_iou(q[:, :4], q[:, 4:8], xywh=True).mean().item():>10.3f}")
