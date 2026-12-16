"""Collect frozen-E0 evidence around decoder boxes for a box-refinement probe.

For each image: decoder boxes (top-K by score) and, around each box (2x context), roi-aligned samples of
  S2   backbone layer 4, stride 4, 64 ch, 7x7
  P3   neck layer 19 (what the decoder reads at its finest level), stride 8, 256 ch, 5x5
  RGB640  the stretched 640 input the model sees, 3x40x40
  RGBnat  the original-resolution frame, 3x40x40
"""
import sys
from pathlib import Path
import numpy as np, torch, cv2
from torchvision.ops import roi_align

W, SPLIT, OUT, K = sys.argv[1], sys.argv[2], Path(sys.argv[3]), int(sys.argv[4])
ROOT = Path(r"E:/code/RT-DETR/DUT-Anti-UAV/DUT-Anti-UAV")
torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
ck = torch.load(W, map_location="cpu", weights_only=False)
m = (ck.get("ema") or ck["model"]).float().eval().cuda()
feats = {}
m.model[4].register_forward_hook(lambda mod, i, o: feats.__setitem__("s2", o))
m.model[19].register_forward_hook(lambda mod, i, o: feats.__setitem__("p3", o))


def ctx(b, f=2.0, mn=12.0):  # xywh (640 px) -> xyxy context window
    wh = torch.clamp(b[:, 2:] * f, min=mn)
    return torch.cat([b[:, :2] - wh / 2, b[:, :2] + wh / 2], 1)


ims = sorted((ROOT / "images" / SPLIT).iterdir())
store = {k: [] for k in ("s2", "p3", "rgb640", "rgbnat", "box", "score", "gt", "img", "res")}
for s in range(0, len(ims), 16):
    batch, natives, gts = [], [], []
    for p in ims[s:s + 16]:
        im = cv2.imread(str(p))[:, :, ::-1].copy()
        natives.append(torch.from_numpy(im).permute(2, 0, 1).float().cuda() / 255)
        batch.append(torch.from_numpy(np.ascontiguousarray(cv2.resize(im, (640, 640)))).permute(2, 0, 1).float() / 255)
        lp = ROOT / "labels" / SPLIT / (p.stem + ".txt")
        gts.append(np.loadtxt(lp, ndmin=2)[:, 1:5] if lp.stat().st_size else np.zeros((0, 4)))
    x = torch.stack(batch).cuda()
    with torch.no_grad():
        y = m(x)[0]
        for i in range(len(batch)):
            sc = y[i, :, 4:].max(-1).values
            top = sc.argsort(descending=True)[:K]
            b = y[i, top, :4] * 640  # xywh px in 640 space
            r = ctx(b)
            ri = torch.cat([torch.zeros(len(r), 1, device=r.device), r], 1)
            store["s2"].append(roi_align(feats["s2"][i:i + 1], ri, 7, 1 / 4, 2, True).half().cpu())
            store["p3"].append(roi_align(feats["p3"][i:i + 1], ri, 5, 1 / 8, 2, True).half().cpu())
            store["rgb640"].append(roi_align(x[i:i + 1], ri, 40, 1.0, 2, True).half().cpu())
            H, Wd = natives[i].shape[1:]
            rn = r.clone(); rn[:, [0, 2]] *= Wd / 640; rn[:, [1, 3]] *= H / 640
            rn = torch.cat([torch.zeros(len(rn), 1, device=r.device), rn], 1)
            store["rgbnat"].append(roi_align(natives[i][None], rn, 40, 1.0, 2, True).half().cpu())
            store["box"].append((b / 640).cpu()); store["score"].append(sc[top].cpu())
            store["gt"].append(gts[i]); store["img"].append(s + i); store["res"].append((Wd, H))
    if s % 800 == 0:
        print(SPLIT, s, flush=True)
out = {k: torch.cat(v) for k, v in store.items() if k in ("s2", "p3", "rgb640", "rgbnat", "box", "score")}
torch.save(dict(out, gt=store["gt"], img=store["img"], res=store["res"], K=K, names=[p.name for p in ims]), OUT)
print("saved", OUT, {k: tuple(v.shape) for k, v in out.items()})
