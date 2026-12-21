"""Frozen predictions on val and frequency edits of one feature map (premises of SET, HS-FPN and EagleConv).
usage: predict.py <label=weights> <out dir> <edit> [edit ...]
edit = plain | dec:L0, dec:L1 (stop after that decoder layer), dec:q100 (100 queries) | <layer>:<op>[:mask]; layer S2, S3 (backbone) or X3 (neck output for the decoder)
op   = b3, b5 (binomial low-pass), cs (centre minus .25 x surround, spatial mean kept), dim (background x .9, same mask, no frequency change)
mask = gt (background = outside the labelled boxes, as in SET) | own (outside the model's own boxes with score >= .05, usable at inference); none = whole map"""
import os, sys
sys.path[:0] = ["."]
import numpy as np
from UAV_Geometry_8Backbones_Suite.runtime import bind_gpu, dataset_config
bind_gpu("0")
import torch
from PhaseFDR_Suite.tools.evaluate import load_val
IM, GT = load_val(dataset_config("DUT-Anti-UAV", "dataset/DUT-Anti-UAV.yaml", required=("val",)))
lab, w = sys.argv[1].split("="); out = sys.argv[2]; ck = torch.load(w, map_location="cpu", weights_only=False); m = (ck.get("ema") or ck["model"]).float().eval().cuda()
LAYER = {"S2": 4, "S3": 5, "X3": 19}; st = {}
def blur(f, k):
    """binomial low-pass of width k with replicated borders (an FFT cut-off wraps around and creates false detections at the image border)"""
    w = torch.tensor({3: [1, 2, 1], 5: [1, 4, 6, 4, 1], 9: [1, 8, 28, 56, 70, 56, 28, 8, 1]}[k], device=f.device, dtype=torch.float32); w = w / w.sum(); C = f.shape[1]; f = torch.nn.functional.pad(f.float(), (k // 2,) * 4, mode="replicate")
    return torch.nn.functional.conv2d(torch.nn.functional.conv2d(f, w.view(1, 1, 1, k).expand(C, 1, 1, k), groups=C), w.view(1, 1, k, 1).expand(C, 1, k, 1), groups=C)
def band(f, op): return (blur(f, int(op[1])) if op[0] == "b" else f.float() - .25 * (blur(f, 9) - f.float().mean((2, 3), keepdim=True))).to(f.dtype)
def fg(boxes, H, W):
    M = torch.zeros(len(boxes), 1, H, W, device="cuda")
    for i, b in enumerate(boxes):
        for cx, cy, bw, bh in b: M[i, :, int(max(0, np.floor((cy - bh / 2) * H))):int(np.ceil((cy + bh / 2) * H)), int(max(0, np.floor((cx - bw / 2) * W))):int(np.ceil((cx + bw / 2) * W))] = 1
    return M
def hook(k):
    def f(mod, i, o):
        if st.get("at") != k: return
        op, mask = st["op"], st["mask"]; new = o * .9 if op == "dim" else band(o, op)
        if mask is None: return new
        M = fg(mask, *o.shape[2:]).to(o.dtype); return o * M + new * (1 - M)
    return f
[m.model[i].register_forward_hook(hook(k)) for k, i in LAYER.items()]
P0 = None
for e in ["plain"] + [a for a in sys.argv[3:] if a != "plain"]:
    p = e.split(":"); B, S = [], []; H = m.model[-1]; H.decoder.eval_idx = int(p[1][1]) if p[0] == "dec" and p[1][0] == "L" else 2; H.num_queries = int(p[1][1:]) if p[0] == "dec" and p[1][0] == "q" else 300
    with torch.no_grad(), torch.autocast("cuda", torch.float16):
        for s in range(0, len(IM), 16):
            n = np.arange(s, min(s + 16, len(IM)))
            st.clear()
            if p[0] in LAYER: st.update(at=p[0], op=p[1], mask=None if len(p) < 3 else [GT[i] for i in n] if p[2] == "gt" else [P0[0][i][P0[1][i] >= .05] for i in n])
            y = m(torch.from_numpy(IM[s:s + 16]).cuda().permute(0, 3, 1, 2).float() / 255)[0].double().cpu().numpy(); B.append(y[..., :4]); S.append(y[..., 4])
    r = np.concatenate(B), np.concatenate(S); P0 = P0 or r; np.savez(f"{out}/{lab}_{e.replace(':', '-')}.npz", b=r[0], s=r[1]); print(lab, e, flush=True)
import pickle; pickle.dump(GT, open(f"{out}/gt.pkl", "wb"))
