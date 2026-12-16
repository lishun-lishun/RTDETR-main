"""Mechanism diagnosis for any trained RT-DETR checkpoint (read-only).

For every GT it records the encoder Top-300 and final-decoder boxes, then reports by GT short side:
  coverage     share of GTs with an IoU>=0.5 encoder / decoder candidate
  top-1 hits   whether the highest-scoring box reaches IoU 0.5 / 0.75
  miss causes  no candidate / outranked by a far background box / outranked by a poorly placed neighbour
  confidence   mean score vs mean IoU of top-1 hits, and score at equal IoU (size bias, problem 1)

Images are stretched to imgsz x imgsz with bilinear resize like the RT-DETR validator; FP32, TF32 off.
Example:
  python SPARC_Suite/tools/diagnose.py --weights runs/SPARC/P0_R18_Baseline_seed0_e150/weights/best.pt \
      --root /path/DUT-Anti-UAV --split val --out runs/SPARC/diag/P0.json
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

SIZE_BINS = [(0, 8), (8, 12), (12, 16), (16, 32), (32, float("inf"))]
IOU_BINS = [(0.5, 0.7), (0.7, 0.8), (0.8, 0.9), (0.9, 1.01)]
COARSE = [(0, 8), (8, 16), (16, float("inf"))]


def _iou(a, b):
    import torch

    lt = torch.max(a[:, None, :2], b[None, :, :2])
    rb = torch.min(a[:, None, 2:], b[None, :, 2:])
    inter = (rb - lt).clamp(min=0).prod(-1)
    aa = (a[:, 2:] - a[:, :2]).prod(-1)
    bb = (b[:, 2:] - b[:, :2]).prod(-1)
    return inter / (aa[:, None] + bb[None] - inter + 1e-9)


def collect(weights, root, split="val", imgsz=640, batch=8, device="cuda"):
    import cv2
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    ck = torch.load(weights, map_location="cpu", weights_only=False)
    model = (ck.get("ema") or ck["model"]).float().eval().to(device)
    xyxy = lambda b: torch.cat([b[..., :2] - b[..., 2:] / 2, b[..., :2] + b[..., 2:] / 2], -1)
    images = sorted(p for p in (Path(root) / "images" / split).iterdir()
                    if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"})
    records = []
    for s in range(0, len(images), batch):
        ims, gts = [], []
        for p in images[s:s + batch]:
            im = cv2.imread(str(p))[:, :, ::-1]
            im = cv2.resize(im, (imgsz, imgsz), interpolation=cv2.INTER_LINEAR)
            ims.append(torch.from_numpy(np.ascontiguousarray(im)).permute(2, 0, 1).float() / 255)
            lp = Path(root) / "labels" / split / (p.stem + ".txt")
            g = np.loadtxt(lp, ndmin=2) if lp.is_file() and lp.stat().st_size else np.zeros((0, 5))
            gts.append(torch.tensor(g[:, 1:5], dtype=torch.float32))
        with torch.no_grad():
            _, (dec_b, dec_s, enc_b, _, _) = model(torch.stack(ims).to(device))
        for i, g in enumerate(gts):
            if not len(g):
                continue
            g = g.to(device)
            db, ds = dec_b[-1, i], dec_s[-1, i].max(-1).values.sigmoid()
            di, ei = _iou(xyxy(g), xyxy(db)), _iou(xyxy(g), xyxy(enc_b[i]))
            order = ds.argsort(descending=True)
            rank = torch.empty_like(order)
            rank[order] = torch.arange(len(order), device=order.device)
            top = order[0]
            for k in range(len(g)):
                ok = di[k] >= 0.5
                records.append(dict(
                    image=images[s + i].name, short=float(g[k, 2:].min() * imgsz), gt=g[k].tolist(),
                    enc_max=float(ei[k].max()), dec_max=float(di[k].max()),
                    best_rank=int(rank[ok].min()) if ok.any() else -1,
                    best_score=float(ds[ok].max()) if ok.any() else 0.0,
                    top1_iou=float(di[k, top]), top1_score=float(ds[top]), top1_box=db[top].tolist()))
    return records


def summarize(r):
    def pick(lo, hi, rows=r):
        return [x for x in rows if lo <= x["short"] < hi]

    out = dict(n=len(r), by_size=[], misses={}, score_vs_iou=[], score_at_equal_iou=[])
    for lo, hi in SIZE_BINS + [(0, float("inf"))]:
        s = pick(lo, hi)
        if not s:
            continue
        hits = [x for x in s if x["top1_iou"] >= 0.5]
        f = lambda c: 100.0 * sum(1 for x in s if c(x)) / len(s)
        out["by_size"].append(dict(
            bin=f"[{lo},{hi})", n=len(s), enc_cov50=f(lambda x: x["enc_max"] >= 0.5),
            dec_cov50=f(lambda x: x["dec_max"] >= 0.5), top1_hit50=f(lambda x: x["top1_iou"] >= 0.5),
            top1_hit75=f(lambda x: x["top1_iou"] >= 0.75)))
        if hits:
            iou = np.array([x["top1_iou"] for x in hits])
            sc = np.array([x["top1_score"] for x in hits])
            out["score_vs_iou"].append(dict(bin=f"[{lo},{hi})", hits=len(hits), mean_iou=float(iou.mean()),
                                            mean_score=float(sc.mean()), ratio=float((sc / iou).mean()),
                                            corr=float(np.corrcoef(iou, sc)[0, 1]) if len(hits) > 2 else None))
    miss = [x for x in r if x["top1_iou"] < 0.5]
    cand = [x for x in miss if x["dec_max"] >= 0.5]
    out["misses"] = dict(
        total=len(miss), no_candidate=sum(x["dec_max"] < 0.5 for x in miss),
        no_candidate_lt8=sum(x["dec_max"] < 0.5 and x["short"] < 8 for x in miss),
        outranked_background=sum(x["top1_iou"] < 0.1 for x in cand),
        outranked_neighbour=sum(x["top1_iou"] >= 0.1 for x in cand),
        median_rank_of_correct=float(np.median([x["best_rank"] for x in cand])) if cand else None,
        mean_top1_score_on_miss=float(np.mean([x["top1_score"] for x in miss])) if miss else None)
    for a, b in IOU_BINS:
        row = dict(iou=f"[{a},{b})")
        for lo, hi in COARSE:
            s = [x["top1_score"] for x in pick(lo, hi) if a <= x["top1_iou"] < b]
            row[f"[{lo},{hi})"] = (float(np.mean(s)), len(s)) if s else None
        out["score_at_equal_iou"].append(row)
    return out


def render(s):
    lines = ["| GT short side | n | Enc cov@0.5 | Dec cov@0.5 | top-1 hit@0.5 | top-1 hit@0.75 |", "|---|---:|---:|---:|---:|---:|"]
    lines += [f"| {x['bin']} | {x['n']} | {x['enc_cov50']:.1f}% | {x['dec_cov50']:.1f}% | {x['top1_hit50']:.1f}% | {x['top1_hit75']:.1f}% |"
              for x in s["by_size"]]
    m = s["misses"]
    lines += ["", f"Top-1 misses {m['total']}: no candidate {m['no_candidate']} (<8 px {m['no_candidate_lt8']}), "
              f"outranked by far background {m['outranked_background']}, by neighbour {m['outranked_neighbour']}, "
              f"median rank of correct box {m['median_rank_of_correct']}", "",
              "| GT short side | hits | mean IoU | mean score | score/IoU | corr |", "|---|---:|---:|---:|---:|---:|"]
    lines += [f"| {x['bin']} | {x['hits']} | {x['mean_iou']:.3f} | {x['mean_score']:.3f} | {x['ratio']:.3f} | "
              f"{x['corr']:.2f} |" for x in s["score_vs_iou"]]
    lines += ["", "| top-1 IoU | " + " | ".join(f"{lo}-{hi} px" for lo, hi in COARSE) + " |", "|---|---:|---:|---:|"]
    for row in s["score_at_equal_iou"]:
        cells = [f"{v[0]:.3f} (n={v[1]})" if v else "-" for k, v in row.items() if k != "iou"]
        lines.append(f"| {row['iou']} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", type=Path, required=True)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--root", type=Path, help="Dataset folder containing images/<split> and labels/<split>")
    src.add_argument("--data", type=Path, help="Dataset YAML, resolved like training (e.g. dataset/DUT-Anti-UAV.yaml)")
    p.add_argument("--split", default="val", choices=["val", "test"])
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", type=Path, required=True, help="JSON with per-GT records and the summary")
    a = p.parse_args()
    if a.data:
        from UAV_Geometry_8Backbones_Suite.runtime import dataset_config

        a.root = Path(dataset_config(a.data.stem, a.data, required=(a.split,))[a.split]).parent.parent
    records = collect(a.weights, a.root, a.split, a.imgsz, device=a.device)
    summary = summarize(records)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(dict(weights=str(a.weights), split=a.split, summary=summary, records=records)), encoding="utf-8")
    text = render(summary)
    a.out.with_suffix(".md").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
