"""Headroom check for dense soft-foreground supervision (DSF), frozen E0, val only, no training, no test labels.

RT-DETR supervises encoder classification only on its own top-300 tokens (enc_scores = scores[topk]), so ~8100
of the 8400 tokens never receive a classification gradient. This script records the dense encoder score map
(enc_score_head over all tokens) and asks:
  1. rank of the best GT token (tokens whose cell contains the GT centre, any level) among all 8400 tokens;
  2. how many far-background tokens (cell centre outside the GT box enlarged 3x) outrank it;
  3. what share of the 300 selected queries are far background, per GT size bin and for seen / new scenes;
  4. whether far-background tokens that outrank the GT token sit where final E0 hard negatives sit
     (final detections with score 0.05-0.4 and IoU < 0.1 with every GT).
usage: dense_enc_probe.py <weights> <dir with dets_e0_val.npz and val_nn_train.npy> <out.json>
"""
import os, sys, json
sys.path.insert(0, ".")
import numpy as np
from pathlib import Path
from UAV_Geometry_8Backbones_Suite.runtime import bind_gpu, dataset_config
bind_gpu("0"); os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
import cv2, torch
from SubStride_Suite.tools.diagnose import load_split
from SubStride_Suite import metrics
torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False

weights, O, out = sys.argv[1], sys.argv[2], sys.argv[3]
data = dataset_config("DUT-Anti-UAV", Path("dataset/DUT-Anti-UAV.yaml"), required=("val",))
ck = torch.load(weights, map_location="cpu", weights_only=False)
model = (ck.get("ema") or ck["model"]).float().eval().cuda()
head = model.model[-1]
grab = {}
head.enc_score_head.register_forward_hook(lambda m, i, o: grab.__setitem__("s", o.detach()))
d = np.load(f"{O}/dets_e0_val.npz")
dbox, dsc, dgt, dgi = d["box"].astype(np.float64), d["score"], d["gt"].astype(np.float64), d["gt_img"]
seen = np.load(f"{O}/val_nn_train.npy") < 0.05
ims, _ = load_split(data["val"], 0)
assert len(ims) == len(dbox)

# token centres and strides for the three levels at 640
cen, stride = [], []
for s in (8, 16, 32):
    n = 640 // s
    yy, xx = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    cen.append(np.stack([(xx.ravel() + 0.5) / n, (yy.ravel() + 0.5) / n], 1)); stride.append(np.full(n * n, s))
cen, stride = np.concatenate(cen), np.concatenate(stride)
rows = []
with torch.no_grad():
    for s0 in range(0, len(ims), 16):
        xs = [torch.from_numpy(np.ascontiguousarray(cv2.resize(cv2.imread(str(p))[:, :, ::-1], (640, 640)))).permute(2, 0, 1)
              for p in ims[s0:s0 + 16]]
        model(torch.stack(xs).cuda().float() / 255)
        S = grab["s"][..., 0].sigmoid().cpu().numpy()  # bs, 8400
        for b in range(len(xs)):
            i = s0 + b; g = dgt[dgi == i]; sc = S[b]
            top = np.argsort(-sc)[:300]
            # hard negatives of the final E0 output
            m = (dsc[i] >= 0.05) & (dsc[i] <= 0.4)
            if len(g):
                m &= metrics.iou(g, dbox[i]).max(0) < 0.1
            hn = dbox[i][m][:, :2]
            far = np.ones(len(sc), bool)
            for gt in g:
                far &= ~((np.abs(cen[:, 0] - gt[0]) < 1.5 * gt[2] + 0.5 * stride / 640)
                         & (np.abs(cen[:, 1] - gt[1]) < 1.5 * gt[3] + 0.5 * stride / 640))
            for gt in g:
                inside = (np.abs(cen[:, 0] - gt[0]) <= 0.5 * stride / 640) & (np.abs(cen[:, 1] - gt[1]) <= 0.5 * stride / 640)
                best = sc[inside].max()
                rank = int((sc > best).sum())
                out_far = far & (sc > best)
                near_hn = 0
                if out_far.any() and len(hn):
                    dd = np.abs(cen[out_far][:, None, :] - hn[None]).max(-1) * 640
                    near_hn = float((dd.min(1) <= stride[out_far]).mean())
                rows.append(dict(size=float(np.sqrt(gt[2] * gt[3]) * 640), seen=bool(seen[i]), best=float(best), rank=rank,
                                 far_above=int(out_far.sum()), far_in_top300=float(far[top].mean()),
                                 far_above_near_hn=near_hn, n_hn=int(m.sum())))
        if s0 % 800 == 0:
            print(s0, len(ims), flush=True)

R = {k: np.array([r[k] for r in rows]) for k in rows[0]}
rep = {}
for name, sel in (("all", np.ones(len(rows), bool)), ("seen", R["seen"]), ("new", ~R["seen"])):
    for lo, hi in ((0, 1e9), (3, 8), (8, 16), (16, 32), (32, 1e9)):
        k = sel & (R["size"] >= lo) & (R["size"] < hi)
        if not k.any():
            continue
        rep[f"{name} {lo}-{hi:g}px"] = dict(
            n=int(k.sum()), gt_rank0=float((R["rank"][k] == 0).mean()), gt_rank_le5=float((R["rank"][k] <= 5).mean()),
            gt_rank_median=float(np.median(R["rank"][k])), gt_score_median=float(np.median(R["best"][k])),
            far_above_mean=float(R["far_above"][k].mean()), far_above_any=float((R["far_above"][k] > 0).mean()),
            far_share_of_top300=float(R["far_in_top300"][k].mean()),
            far_above_near_final_hn=float(np.mean([v for v, a in zip(R["far_above_near_hn"][k], R["far_above"][k]) if a > 0]))
            if (R["far_above"][k] > 0).any() else None)
Path(out).write_text(json.dumps(rep, indent=2), encoding="utf-8")
print(f"{'subset':<20}{'n':>6}{'rank0':>8}{'rank<=5':>9}{'med rank':>10}{'med score':>10}{'far>GT any':>11}{'far>GT mean':>12}{'far/top300':>11}{'near HN':>9}")
for k, v in rep.items():
    print(f"{k:<20}{v['n']:>6}{v['gt_rank0']:>8.3f}{v['gt_rank_le5']:>9.3f}{v['gt_rank_median']:>10.1f}{v['gt_score_median']:>10.3f}"
          f"{v['far_above_any']:>11.3f}{v['far_above_mean']:>12.2f}{v['far_share_of_top300']:>11.3f}"
          f"{(v['far_above_near_final_hn'] if v['far_above_near_final_hn'] is not None else float('nan')):>9.3f}")
