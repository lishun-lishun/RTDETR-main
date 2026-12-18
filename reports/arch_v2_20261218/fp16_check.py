"""FP16 error with TRAINED E0 weights and real val boxes. usage: fp16_check.py <weights> <preds.npz>"""
import copy, os, sys
sys.path.insert(0, "."); av = sys.argv; sys.argv = ["x", "none"]; sys.path.insert(0, "reports/arch_v2_20261218")
from protos import PhaseStableDown, FDRDecoder, w_n
import numpy as np, cv2, torch
z = np.load(av[2]); ck = torch.load(av[1], map_location="cpu", weights_only=False); m = (ck.get("ema") or ck["model"]).float().eval().cuda(); ix = np.linspace(0, len(z["names"]) - 1, 256).astype(int)
im = [cv2.resize(cv2.imread(str(z["names"][i]))[:, :, ::-1], (640, 640)) for i in ix]
def pair(m, name):
    h = copy.deepcopy(m).half(); d, s = [], []
    with torch.no_grad():
        for k in range(0, 256, 8):
            x = torch.from_numpy(np.stack(im[k:k + 8])).cuda().permute(0, 3, 1, 2).float() / 255; a, b = m(x)[0], h(x.half())[0].float(); j = a[..., 4].argmax(1); r = torch.arange(len(a)); p = a[r, j]
            q = ((b[..., :4] - p[:, None, :4]).abs().sum(-1)).argmin(1); d.append((b[r, q, :4] - p[:, :4]).abs() * 640); s.append((b[r, q, 4] - p[:, 4]).abs())
    d, s = torch.cat(d), torch.cat(s); print(f"{name:<26} top box |FP16 - FP32|: centre median {d[:, :2].median():.3f} px, 95% {d[:, :2].quantile(.95):.3f}; size median {d[:, 2:].median():.3f} px, 95% {d[:, 2:].quantile(.95):.3f}; score 95% {s.quantile(.95):.4f}")
pair(m, "native E0"); p = copy.deepcopy(m); c = p.model[0]; c.conv.stride = (1, 1); q = PhaseStableDown(c, 32).cuda()
for k in ("i", "f", "type"): setattr(q, k, getattr(c, k))
p.model[0] = q; pair(p, "PSD first conv (frozen)")
# distribution decoding: real L0 -> L2 displacement, logits stored in FP16, box maths FP32 vs FP16
D = FDRDecoder.__new__(FDRDecoder); torch.nn.Module.__init__(D); D.rs, D.m = 4., 32; D.register_buffer("W", w_n()); j = z["score"][:, 2].argmax(1); r = np.arange(len(j)); a, b = (torch.tensor(z["box"][r, l, j]) for l in (0, 2)); e = lambda v: torch.cat([v[:, :2] - v[:, 2:] / 2, v[:, :2] + v[:, 2:] / 2], 1)
t = ((e(b) - e(a)) * torch.tensor([-1, -1, 1, 1.]) / a[:, [2, 3, 2, 3]] * 4).clamp(-3.9, 3.9); lg = -(D.W - t[..., None]) ** 2 / (2 * .3 ** 2); lg = lg - lg.mean(-1, keepdim=True); ref = D.decode(a, lg); f = D.decode(a, lg.half())
d = (lg.half().softmax(-1) * D.W.half()).sum(-1) / 4; A = a.half(); lo, hi = A[:, :2] - A[:, 2:] * (.5 + d[:, :2]), A[:, :2] + A[:, 2:] * (.5 + d[:, 2:]); g = torch.cat([(lo + hi) / 2, hi - lo], 1).float(); small = b[:, 2:].prod(1).sqrt() * 640 < 16
for n, v in (("box maths FP32 (prototype)", f), ("box maths FP16", g)): x = (v - ref).abs()[small] * 640; print(f"FDR decode, {n:<27} <16 px: size error median {x[:, 2:].median():.3f} px, 95% {x[:, 2:].quantile(.95):.3f}; centre 95% {x[:, :2].quantile(.95):.3f}")
