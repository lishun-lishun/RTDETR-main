"""Val predictions of a FROZEN native R18 under image shifts, with (a) the val-side filter (diagnosis only, not a proposal),
(b) its stride-2 stem operators evaluated densely and followed by a fixed blur, (c) a scaled coarse input of the P3 fusion.
usage: phase_run.py <weights> <preds.npz> <out.npz>"""
import os, sys
sys.path.insert(0, ".")
import numpy as np
from UAV_Geometry_8Backbones_Suite.runtime import bind_gpu
bind_gpu("0"); os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
import cv2, torch, time
import torch.nn.functional as F
from concurrent.futures import ThreadPoolExecutor
torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
z = np.load(sys.argv[2]); ck = torch.load(sys.argv[1], map_location="cpu", weights_only=False); model = (ck.get("ema") or ck["model"]).float().eval().cuda(); L = model.model
with ThreadPoolExecutor(6) as ex: IM = np.stack(list(ex.map(lambda p: cv2.resize(cv2.imread(str(p))[:, :, ::-1], (640, 640)), z["names"])))
def sep(x, taps, stride=1):
    t = torch.tensor(taps, dtype=x.dtype, device=x.device); t = t / t.sum(); r = len(taps) // 2; c = x.shape[1]
    return F.conv2d(F.pad(x, (r,) * 4, mode="replicate"), (t[:, None] * t[None]).expand(c, 1, -1, -1), stride=stride, groups=c)
on = dict(stem=None, pool=None, s3=None); fac = [1.]; cap = {}
c0, b0 = L[0], L[5].blocks[0].branch2a
assert c0.conv.stride == (2, 2) and b0.conv.stride == (2, 2) and L[3].kernel_size == 3
def wrap(m, key):
    old = m.forward
    def f(x):
        if on[key] is None: return old(x)
        return sep(m.act(m.norm(F.conv2d(x, m.conv.weight, m.conv.bias, 1, m.conv.padding))), on[key], 2)
    m.forward = f
wrap(c0, "stem"); wrap(b0, "s3"); pold = L[3].forward
L[3].forward = lambda x: pold(x) if on["pool"] is None else sep(F.max_pool2d(x, 3, 1, 1), on["pool"], 2)
L[16].register_forward_hook(lambda m, a, o: o * fac[0] if fac[0] != 1 else None)
for k, i in (("X3", 19), ("F4", 22)): L[i].register_forward_hook(lambda m, a, o, k=k: cap.__setitem__(k, o))
def run(shift=0, filt=False, feat=False):
    B, C, Ft = [], [], []
    with torch.no_grad():
        for s in range(0, len(IM), 8):
            x = torch.from_numpy(IM[s:s + 8]).cuda().permute(0, 3, 1, 2).float() / 255
            if shift: x = F.pad(x, (shift, 0, shift, 0), mode="replicate")[:, :, :640, :640]
            if filt: x = sep(x, (1, 10, 1))
            y = model(x)[0]; b, c = y[..., :4].clone(), y[..., 4:].max(-1).values
            if feat:
                o = c.topk(20, 1).indices; p = b.gather(1, o[..., None].expand(-1, -1, 2)); Ft.append(torch.cat([F.grid_sample(cap[k], p[:, :, None] * 2 - 1, align_corners=False)[..., 0].transpose(1, 2) for k in ("X3", "F4")], -1).cpu().numpy())
            b[..., :2] -= shift / 640; B.append(b.cpu().numpy()); C.append(c.cpu().numpy())
    return np.concatenate(B), np.concatenate(C), Ft
T3, T5 = (1, 2, 1), (1, 4, 6, 4, 1); out = {}; t = time.time()
def put(n, r): out["b_" + n], out["s_" + n] = r[0], r[1]
r = run(feat=True); put("native_0", r); out["feat"] = np.concatenate(r[2])
for s in (1, 2, 3, 4): put(f"native_{s}", run(s))
for s in (0, 1, 2, 3): put(f"filter_{s}", run(s, filt=True))
for n, kw in (("pool3", dict(pool=T3)), ("stem3", dict(stem=T3)), ("both3", dict(stem=T3, pool=T3)), ("both5", dict(stem=T5, pool=T5)), ("all3", dict(stem=T3, pool=T3, s3=T3))):
    on.update(dict(stem=None, pool=None, s3=None), **kw)
    for s in (0, 1, 2, 3): put(f"{n}_{s}", run(s))
on.update(stem=None, pool=None, s3=None)
for v in (.25, .5, .75): fac[0] = v; put(f"coarse{v}_0", run())
np.savez(sys.argv[3], gt=z["gt"], gt_img=z["gt_img"], names=z["names"], **out); print(f"saved {sys.argv[3]} in {time.time() - t:.0f}s", flush=True)
