"""D-FINE style regression on REAL val residuals of frozen baselines (CPU, no training).
1 does the last layer teach anything (GO-LSD premise)  2 range/resolution of W(n)  3 gradient direction and size weighting of FGL
4 P3 grid: does a target without a P3 cell centre inside localize worse (P2-proposal premise)
usage: fdr_check.py <preds.npz> <label>"""
import sys
sys.path.insert(0, ".")
import numpy as np, torch
import torch.nn.functional as F
from SubStride_Suite import metrics
torch.set_num_threads(2); z = dict(np.load(sys.argv[1])); G = [z["gt"][z["gt_img"] == i].astype(np.float64) for i in range(len(z["box"]))]; R = []
for i, g in enumerate(G):
    I = metrics.iou(g, z["box"][i, 2].astype(np.float64)); own, mx = I.argmax(0), I.max(0)
    for k in range(len(g)):
        c = np.nonzero((own == k) & (mx >= .1))[0]
        if len(c): j = c[z["score"][i, 2, c].argmax()]; R.append(np.r_[g[k], z["enc_box"][i, j], z["box"][i, :, j].ravel(), metrics.size_px(g[k:k + 1])])
R = np.array(R); gt, enc, L0, L1, L2, sz = R[:, :4], R[:, 4:8], R[:, 8:12], R[:, 12:16], R[:, 16:20], R[:, 20]; BINS = ((0, 8), (8, 16), (16, 32), (32, 1e9))
def iou(a, b):
    a, b = torch.as_tensor(a), torch.as_tensor(b); lt = torch.maximum(a[:, :2] - a[:, 2:] / 2, b[:, :2] - b[:, 2:] / 2); rb = torch.minimum(a[:, :2] + a[:, 2:] / 2, b[:, :2] + b[:, 2:] / 2); n = (rb - lt).clamp(min=0).prod(1); return n / (a[:, 2:].prod(1) + b[:, 2:].prod(1) - n)
print(f"===== {sys.argv[2]}, {len(R)} targets\n1. mean IoU of the final query: encoder / L0 / L1 / L2;  share of targets where L2 beats L0")
for lo, hi in BINS: m = (sz >= lo) & (sz < hi); v = [iou(b[m], gt[m]).numpy() for b in (enc, L0, L1, L2)]; print(f"   {lo}-{hi:g}px  " + " / ".join(f"{x.mean():.3f}" for x in v) + f"   {(v[3] > v[1]).mean():.0%}")
M, up, rs = 32, .5, 4.
def W():
    u1, u2 = up * rs, up * rs * 2; st = (u1 + 1) ** (2 / (M - 2)); l = [-(st ** i) + 1 for i in range(M // 2 - 1, 0, -1)]; r = [st ** i - 1 for i in range(1, M // 2)]; return torch.tensor([-u2] + l + [0.] + r + [u2], dtype=torch.float64)
w = W(); assert len(w) == M + 1
E = lambda b: np.stack([b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2, b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2], 1); sg = np.array([-1, -1, 1, 1.])
def dist(b, ref): return (E(b) - E(ref)) * sg / ref[:, [2, 3, 2, 3]] * rs  # edge displacement in units of the reference box / reg_scale
print(f"2. W(n): range +-{w[-1] / rs:.2f} of the reference box, finest step {(w[17] - w[16]) / rs:.4f} (on 8 px = {8 * (w[17] - w[16]) / rs:.3f} px)\n   reference = L0 box: |target displacement| / box 50%, 99%; outside range;  IoU lost by rounding the target to the nearest bin")
for lo, hi in BINS:
    m = (sz >= lo) & (sz < hi); d = dist(gt[m], L0[m]); q = w.numpy()[abs(d[..., None] - w.numpy()).argmin(-1)]; e = E(L0[m]) + q * sg * L0[m][:, [2, 3, 2, 3]] / rs; bb = np.c_[(e[:, :2] + e[:, 2:]) / 2, e[:, 2:] - e[:, :2]]
    print(f"   {lo}-{hi:g}px  {np.percentile(abs(d) / rs, 50):.3f} {np.percentile(abs(d) / rs, 99):.3f}   {(abs(d) > 4).mean():.2%}   {1 - iou(bb, gt[m]).mean():.4f}")
def box_from(lg, ref):
    d = (lg.softmax(-1) * w).sum(-1); ref = torch.as_tensor(ref); e = torch.as_tensor(E(ref.numpy())) + d * torch.as_tensor(sg) * ref[:, [2, 3, 2, 3]] / rs; return torch.cat([(e[:, :2] + e[:, 2:]) / 2, e[:, 2:] - e[:, :2]], 1)
def giou(a, b):
    A, B = [torch.cat([x[:, :2] - x[:, 2:] / 2, x[:, :2] + x[:, 2:] / 2], 1) for x in (a, b)]; c = (torch.maximum(A[:, 2:], B[:, 2:]) - torch.minimum(A[:, :2], B[:, :2])).prod(1); n = (torch.minimum(A[:, 2:], B[:, 2:]) - torch.maximum(A[:, :2], B[:, :2])).clamp(min=0).prod(1); u = a[:, 2:].prod(1) + b[:, 2:].prod(1) - n; return n / u - (c - u) / c
print("3. one gradient step on the logits from the real L2 state (Gaussian-shaped distribution centred on the L2 displacement). Gain = mean IoU change for the same mean step length; norm = median gradient on the edge distance relative to >=32 px")
d2 = torch.tensor(dist(L2, L0)).clamp(-3.9, 3.9)
for shape in (.15, .5):
    lg0 = -(w - d2[..., None]) ** 2 / (2 * shape ** 2)
    for _ in range(30): lg0 = lg0 + ((d2 - (lg0.softmax(-1) * w).sum(-1)) / shape ** 2)[..., None] * w  # make the mean exact
    t = torch.tensor(dist(gt, L0)).clamp(-3.99, 3.99); hi_ = torch.searchsorted(w, t.contiguous()).clamp(1, M); lo_ = hi_ - 1; wr = (t - w[lo_]) / (w[hi_] - w[lo_]); T = torch.tensor(gt); i0 = iou(L2, gt); res = {}
    for n in ("GIoU+L1", "FGL", "FGL without IoU weight", "both"):
        lg = lg0.clone().requires_grad_(); b = box_from(lg, L0); ce = -(lg.log_softmax(-1).gather(-1, lo_[..., None])[..., 0] * (1 - wr) + lg.log_softmax(-1).gather(-1, hi_[..., None])[..., 0] * wr); reg = 2 * (1 - giou(b, T)) + 5 * (b - T).abs().sum(1); fg = ce.mean(1)
        loss = dict(zip(("GIoU+L1", "FGL", "FGL without IoU weight", "both"), (reg, fg * i0, fg, reg + .15 * 4 * fg * i0)))[n]; g, = torch.autograd.grad(loss.sum(), lg); p = lg0.softmax(-1); dd = -(p * w * g).sum(-1) + (p * w).sum(-1) * (p * g).sum(-1)  # first-order change of the displacement
        step = dd / dd.norm(dim=1).clamp_min(1e-12)[:, None] * .02 * rs; e = torch.tensor(E(L2)) + step * torch.tensor(sg) * torch.tensor(L0[:, [2, 3, 2, 3]]) / rs; nb = torch.cat([(e[:, :2] + e[:, 2:]) / 2, e[:, 2:] - e[:, :2]], 1); res[n] = (iou(nb, gt) - i0, g.flatten(1).norm(dim=1))
    print(f"   distribution width {shape / rs:.3f} box, actual mean {'ok' if abs(d2 - (lg0.softmax(-1) * w).sum(-1)).max() < .05 else 'OFF'}")
    for n, (gain, gn) in res.items(): ref = gn[sz >= 32].median(); print(f"     {n:<24}" + "  ".join(f"{lo}-{hi:g}: {gain[(sz >= lo) & (sz < hi)].mean():+.4f} norm {gn[(sz >= lo) & (sz < hi)].median() / ref:.2f}" for lo, hi in BINS))
print("4. targets <8 px: P3 cell centre inside the box or not -> n, mean IoU of L2, top score is found >= .5")
c = gt[:, :2] * 80 - .5; near = np.abs(c - np.round(c)) * 8; inside = (near <= gt[:, 2:] * 320).all(1); u = iou(L2, gt).numpy()
for lo, hi in ((0, 6), (6, 8), (8, 12)): m = (sz >= lo) & (sz < hi); print(f"   {lo}-{hi}px inside {(m & inside).sum()} IoU {u[m & inside].mean():.3f} | outside {(m & ~inside).sum()} IoU {u[m & ~inside].mean():.3f}")
