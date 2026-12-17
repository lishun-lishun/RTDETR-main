"""Mechanism indicators of a trained A-arm checkpoint on val (reports/sspc_detr_structural_redesign_zh.md 8.3).

P-M1a  Spearman correlation between the scale code (s_x, s_y) at the GT-centre cell and log GT width / height.
       Read on the level the native anchor size points to (P3 < 48 px <= P4 < 96 px <= P5), and on P3 for all GT.
P-M3a  Log size bias of the encoder proposal (enc_bboxes) per GT size bin: for every GT, the top-300 encoder
       proposal with the highest IoU (>= 0.3); bias = median log(proposal w / GT w), same for h.
Also reports the learned anchor weights b and the selection temperature / prior of every SSConv.
Works for native checkpoints too (P-M3a only), so A0/A1 give the reference row.
  python SSPC_Suite/tools/probe.py --weights <run>/weights/best_e150.pt --out <run>/_probe_val.json
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
BINS = (3, 8, 16, 24, 32, 64, 1e9)


def spearman(a, b):
    if len(a) < 3:
        return None
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--data", type=Path, default=ROOT / "dataset/DUT-Anti-UAV.yaml")
    p.add_argument("--split", choices=("val",), default="val")
    p.add_argument("--device", default="0")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    from UAV_Geometry_8Backbones_Suite.runtime import bind_gpu, dataset_config

    bind_gpu(a.device)
    os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
    import cv2
    import torch

    from SubStride_Suite import metrics
    from SubStride_Suite.tools.diagnose import load_split
    from SSPC_Suite import core

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    ck = torch.load(a.weights, map_location="cpu", weights_only=False)
    model = (ck.get("ema") or ck["model"]).float().eval().cuda()
    head = model.model[-1]
    cfg = getattr(head, "sspc_cfg", None)
    emit = cfg is not None and cfg["m3"] is not None
    code_sites = [model.model[i].sspc_m1 for i in core.CODE_SITES] if emit else []
    grab = {}
    if emit:  # SSPCModel.predict hands the codes to the head; keep a copy for the probe
        orig = head.forward

        def spy(x, batch=None):
            grab["codes"] = [c.detach() for c in head.sspc_codes]
            out = orig(x, batch)
            grab["enc"] = out[1][2].detach()
            return out
        head.forward = spy
    else:
        head.register_forward_hook(lambda m, i, o: grab.__setitem__("enc", o[1][2].detach()))
    data = dataset_config(a.data.stem, a.data, required=(a.split,))
    ims, labels = load_split(data[a.split], a.limit)
    rows = []
    with torch.no_grad():
        for s in range(0, len(ims), a.batch):
            xs, gts = [], []
            for im in ims[s:s + a.batch]:
                img = cv2.imread(str(im))[:, :, ::-1]
                xs.append(torch.from_numpy(np.ascontiguousarray(cv2.resize(img, (640, 640)))).permute(2, 0, 1))
                lab = labels / (im.stem + ".txt")
                g = np.loadtxt(lab, ndmin=2)[:, 1:5] if lab.exists() and lab.stat().st_size else np.zeros((0, 4))
                gts.append(g)
            model(torch.stack(xs).cuda().float() / 255)
            enc = grab["enc"].cpu().numpy().astype(np.float64)
            codes = [c.cpu().numpy() for c in grab.get("codes", [])]
            for b, g in enumerate(gts):
                if not len(g):
                    continue
                I = metrics.iou(g, enc[b])
                for k, gt in enumerate(g):
                    r = dict(w=gt[2] * 640, h=gt[3] * 640, enc=None)
                    j = int(I[k].argmax())
                    if I[k, j] >= 0.3:
                        r["enc"] = np.log(enc[b, j, 2:4] / gt[2:4]).tolist()
                    for lv, c in enumerate(codes):
                        H, W = c.shape[-2:]
                        cx, cy = min(int(gt[0] * W), W - 1), min(int(gt[1] * H), H - 1)
                        r[f"code{lv}"] = c[b, :, cy, cx].tolist()
                    rows.append(r)
    w, h = np.array([r["w"] for r in rows]), np.array([r["h"] for r in rows])
    size = np.sqrt(w * h)
    report = dict(weights=str(a.weights), sspc=cfg, n_gt=len(rows), params=core.param_stats(model) if cfg else {})
    if emit:
        lvl = np.digitize(size, (48, 96))
        own = np.array([r[f"code{l}"] for r, l in zip(rows, lvl)])
        p3 = np.array([r["code0"] for r in rows])
        report["P-M1a"] = dict(
            own_level=dict(sx_vs_logw=spearman(own[:, 0], np.log(w)), sy_vs_logh=spearman(own[:, 1], np.log(h))),
            p3_all=dict(sx_vs_logw=spearman(p3[:, 0], np.log(w)), sy_vs_logh=spearman(p3[:, 1], np.log(h))),
            p3_lt32=dict(sx_vs_logw=spearman(p3[size < 32, 0], np.log(w[size < 32])),
                         sy_vs_logh=spearman(p3[size < 32, 1], np.log(h[size < 32]))),
            code_mean_by_bin={f"{lo}-{hi:g}": np.round(own[(size >= lo) & (size < hi)].mean(0), 4).tolist()
                              for lo, hi in zip(BINS[:-1], BINS[1:]) if ((size >= lo) & (size < hi)).any()})
    m3a = {}
    for lo, hi in zip(BINS[:-1], BINS[1:]):
        e = np.array([r["enc"] for r, s_ in zip(rows, size) if lo <= s_ < hi and r["enc"] is not None])
        n = int(((size >= lo) & (size < hi)).sum())
        if n:
            m3a[f"{lo}-{hi:g}"] = dict(n=n, matched=len(e), bias_logw=float(np.median(e[:, 0])) if len(e) else None,
                                       bias_logh=float(np.median(e[:, 1])) if len(e) else None)
    report["P-M3a"] = m3a
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "params"}, indent=2))


if __name__ == "__main__":
    main()
