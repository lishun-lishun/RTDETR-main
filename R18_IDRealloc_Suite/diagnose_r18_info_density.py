#!/usr/bin/env python3
"""Quantitative Information Density, Channel Redundancy & Tiny-UAV Survival Diagnostic for R18.

Runs on an ALREADY-TRAINED `01_Baseline_R18/weights/best.pt` (30 seconds, zero training)
to provide hard quantitative evidence for Priorities #1, #2, #3, and #4:
  1) Per-stage Effective Rank (eRank), 95%-Variance Principal Channels (K95),
     and Channel Redundancy Ratio (1 - K95 / C) across Stem, P2, P3, P4, P5.
  2) Per-stage Mean Pairwise |Cosine| Redundancy & % near-duplicate channel pairs.
  3) Size-bucketed (Tiny <16px, Small 16-32px, Medium >32px) GT UAV Foreground-to-Background
     SNR and Peak Localization Survival Rate from Stem(320) -> MaxPool(160) -> P2 -> P3 -> P4 -> P5.
  4) Stage-level Information Density (eRank / Conv_GFLOPs and eRank / FP16_Act_MB).
"""
import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

SUITE_DIR = Path(__file__).resolve().parent
REPO_ROOT = SUITE_DIR.parent
os.environ.setdefault("YOLO_CONFIG_DIR", str(REPO_ROOT / ".yolo"))
os.environ.setdefault("MPLCONFIGDIR", str(REPO_ROOT / ".yolo"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)

import cv2
import numpy as np
import torch
import yaml
from ultralytics import RTDETR

# Analytical fused R18 stage costs at 640x640 (for Information Density ratio)
R18_STAGE_COST = {
    "Stem_320": (5.839, 25.00),
    "MaxPool_160": (5.839, 25.00),
    "Stage2_P2": (7.550, 12.50),
    "Stage3_P3": (6.711, 7.81),
    "Stage4_P4": (6.711, 3.91),
    "Stage5_P5": (6.711, 1.95),
}


def _resolve_split_images(data_yaml: Path, split: str, out_dir: Path) -> Tuple[Path, Path]:
    resolved_yaml = data_yaml
    try:
        from RTDETR_Exp31_32_Ablation.train_8exp import resolve_abs_dataset_yaml

        dp = data_yaml if data_yaml.is_absolute() else (REPO_ROOT / data_yaml).resolve()
        ds_name = dp.stem if dp.suffix in (".yaml", ".yml") else "DUT-Anti-UAV"
        resolved_yaml = resolve_abs_dataset_yaml(ds_name, custom_data=str(dp) if dp.is_file() else "", out_root=out_dir)
    except Exception:
        pass
    cfg = yaml.safe_load(resolved_yaml.read_text(encoding="utf-8"))
    root = Path(cfg.get("path", ""))
    rel = cfg.get(split, f"images/{split}")
    img_dir = Path(rel) if Path(rel).is_absolute() else (root / rel)
    lbl_dir = Path(img_dir.as_posix().replace("/images/", "/labels/"))
    return img_dir, lbl_dir


def _load_yolo_boxes(lbl_path: Path) -> List[Tuple[float, float, float, float]]:
    if not lbl_path.is_file():
        return []
    boxes = []
    for line in lbl_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) >= 5:
            boxes.append(tuple(float(v) for v in parts[1:5]))
    return boxes


def _letterbox_640(img_bgr: np.ndarray, imgsz: int = 640):
    h0, w0 = img_bgr.shape[:2]
    r = min(imgsz / h0, imgsz / w0)
    nh, nw = int(round(h0 * r)), int(round(w0 * r))
    resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    pad_w, pad_h = (imgsz - nw) / 2.0, (imgsz - nh) / 2.0
    top, bottom = int(round(pad_h - 0.1)), int(round(pad_h + 0.1))
    left, right = int(round(pad_w - 0.1)), int(round(pad_w + 0.1))
    padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    rgb = padded[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0
    return np.ascontiguousarray(rgb), (r, left, top, w0, h0)


def _map_box_to_640(box, meta, imgsz: int = 640):
    cx, cy, bw, bh = box
    r, left, top, w0, h0 = meta
    x1 = (cx - bw * 0.5) * w0 * r + left
    y1 = (cy - bh * 0.5) * h0 * r + top
    x2 = (cx + bw * 0.5) * w0 * r + left
    y2 = (cy + bh * 0.5) * h0 * r + top
    return (
        max(0.0, min(float(imgsz), x1)),
        max(0.0, min(float(imgsz), y1)),
        max(0.0, min(float(imgsz), x2)),
        max(0.0, min(float(imgsz), y2)),
    )


def _bucket_name(x1, y1, x2, y2) -> str:
    side = math.sqrt(max(1.0, (x2 - x1) * (y2 - y1)))
    if side < 16.0:
        return "tiny(<16px)"
    if side < 32.0:
        return "small(16-32px)"
    return "medium(>=32px)"


class OnlineChannelCov:
    """Streaming channel covariance matrix C x C for exact SVD / Effective Rank."""

    def __init__(self, c: int) -> None:
        self.c = c
        self.n = 0
        self.sum_x = torch.zeros(c, dtype=torch.float64)
        self.sum_xx = torch.zeros((c, c), dtype=torch.float64)

    def update(self, feat: torch.Tensor, max_tokens: int = 512) -> None:
        # feat: [1, C, H, W]
        x = feat[0].flatten(1).T.double().cpu()  # [HW, C]
        if x.shape[0] > max_tokens:
            idx = torch.linspace(0, x.shape[0] - 1, max_tokens).long()
            x = x[idx]
        self.n += x.shape[0]
        self.sum_x += x.sum(dim=0)
        self.sum_xx += x.T @ x

    def summary(self) -> Dict[str, float]:
        mean = self.sum_x / max(1, self.n)
        cov = self.sum_xx / max(1, self.n) - torch.outer(mean, mean)
        cov = 0.5 * (cov + cov.T)
        evals = torch.linalg.eigvalsh(cov).clamp_min(0.0).flip(0)
        total = float(evals.sum().item()) + 1e-12
        probs = (evals / total).clamp_min(1e-12)
        erank = float(torch.exp(-(probs * torch.log(probs)).sum()).item())
        cum = torch.cumsum(evals / total, dim=0)
        k95 = int((cum < 0.95).sum().item()) + 1
        k99 = int((cum < 0.99).sum().item()) + 1

        # Pairwise channel correlation (cosine of centered channels)
        diag = cov.diag().clamp_min(1e-12).sqrt()
        corr = (cov / torch.outer(diag, diag)).abs()
        mask = ~torch.eye(self.c, dtype=torch.bool)
        off = corr[mask]
        mean_abs_corr = float(off.mean().item())
        dup_ratio = float((off > 0.7).float().mean().item())
        return dict(
            C=self.c,
            eRank=erank,
            eRank_ratio=erank / self.c,
            K95=k95,
            K99=k99,
            redundancy_95=1.0 - (k95 / self.c),
            mean_abs_corr=mean_abs_corr,
            high_corr_pairs_gt07=dup_ratio,
        )


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--weights",
        default="Final_Exp32_Original_Ablation/DUT-Anti-UAV/01_Baseline_R18/weights/best.pt",
    )
    ap.add_argument("--data", default="dataset/DUT-Anti-UAV.yaml")
    ap.add_argument("--split", default="val", choices=("val", "test"))
    ap.add_argument("--max-images", type=int, default=200)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="0")
    ap.add_argument("--out-dir", default="Final_R18_IDRealloc_Ablation/DUT-Anti-UAV/_baseline_r18_diag")
    args = ap.parse_args()

    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    dev_idx = "0" if (cvd and len([x for x in cvd.split(",") if x.strip()]) == 1) else str(args.device)
    dev = torch.device(f"cuda:{dev_idx}" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    img_dir, lbl_dir = _resolve_split_images(Path(args.data), args.split, out_dir)
    img_paths = sorted(
        [p for p in img_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp")]
    )
    if args.max_images > 0 and len(img_paths) > args.max_images:
        step = len(img_paths) / args.max_images
        img_paths = [img_paths[int(i * step)] for i in range(args.max_images)]

    det = RTDETR(args.weights)
    model = det.model.to(dev).eval().fuse(verbose=False)

    # Hook original R18 layers 2..7
    hook_map = {
        2: "Stem_320",
        3: "MaxPool_160",
        4: "Stage2_P2",
        5: "Stage3_P3",
        6: "Stage4_P4",
        7: "Stage5_P5",
    }
    captured: Dict[str, torch.Tensor] = {}
    handles = []
    for idx, sname in hook_map.items():
        def _make_hook(k):
            def _fn(_m, _inp, out):
                captured[k] = out.detach()
            return _fn
        handles.append(model.model[idx].register_forward_hook(_make_hook(sname)))

    covs: Dict[str, OnlineChannelCov] = {}
    buckets = ("tiny(<16px)", "small(16-32px)", "medium(>=32px)")
    snr_stats = {s: {b: [] for b in buckets} for s in hook_map.values()}
    surv_stats = {s: {b: [] for b in buckets} for s in hook_map.values()}

    for img_p in img_paths:
        img = cv2.imread(str(img_p))
        if img is None:
            continue
        rgb, meta = _letterbox_640(img, args.imgsz)
        x = torch.from_numpy(rgb).unsqueeze(0).to(dev)
        captured.clear()
        _ = model(x)

        lbl_p = lbl_dir / f"{img_p.stem}.txt"
        boxes_640 = [_map_box_to_640(b, meta, args.imgsz) for b in _load_yolo_boxes(lbl_p)]

        for sname, feat in captured.items():
            c = feat.shape[1]
            if sname not in covs:
                covs[sname] = OnlineChannelCov(c)
            covs[sname].update(feat)

            if not boxes_640:
                continue
            # Spatial energy map [H, W]
            f32 = feat[0].float()
            energy = torch.linalg.vector_norm(f32, dim=0)  # [H, W]
            h, w = energy.shape
            bg_mean = float(energy.mean().item())
            bg_std = float(energy.std().item()) + 1e-6
            thr = bg_mean + 2.0 * bg_std

            for (x1, y1, x2, y2) in boxes_640:
                bname = _bucket_name(x1, y1, x2, y2)
                gx1 = max(0, min(w - 1, int(math.floor(x1 / args.imgsz * w))))
                gy1 = max(0, min(h - 1, int(math.floor(y1 / args.imgsz * h))))
                gx2 = max(gx1 + 1, min(w, int(math.ceil(x2 / args.imgsz * w))))
                gy2 = max(gy1 + 1, min(h, int(math.ceil(y2 / args.imgsz * h))))
                patch = energy[gy1:gy2, gx1:gx2]
                fg_peak = float(patch.max().item())
                fg_mean = float(patch.mean().item())
                snr_stats[sname][bname].append(fg_mean / (bg_mean + 1e-6))
                surv_stats[sname][bname].append(1.0 if fg_peak > thr else 0.0)

    for h in handles:
        h.remove()

    # Build report
    report = {"images_analyzed": len(img_paths), "stages": {}}
    lines = [
        f"### 1. R18 各阶段有效信息密度与通道冗余度实测（{args.split}, N={len(img_paths)} 张）",
        "| 阶段 | C | 有效秩 eRank | 有效秩占比 | K95 (95%方差通道) | 冗余度 (1-K95/C) | 平均通道相关性 | 高相关对(>0.7) | eRank/GFLOPs | eRank/MB |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for sname in hook_map.values():
        st = covs[sname].summary()
        gf, mb = R18_STAGE_COST[sname]
        st["eRank_per_GFLOP"] = st["eRank"] / gf
        st["eRank_per_MB"] = st["eRank"] / mb
        report["stages"][sname] = st
        lines.append(
            f"| {sname} | {st['C']} | {st['eRank']:.1f} | {st['eRank_ratio']*100:.1f}% | "
            f"{st['K95']} | {st['redundancy_95']*100:.1f}% | {st['mean_abs_corr']:.3f} | "
            f"{st['high_corr_pairs_gt07']*100:.1f}% | {st['eRank_per_GFLOP']:.2f} | {st['eRank_per_MB']:.2f} |"
        )

    lines += [
        "\n### 2. 不同尺度无人机目标前景信噪比（FG/BG Mean Ratio）与峰值存活率（Peak > μ+2σ）",
        "| 阶段 | Tiny(<16px) SNR / 存活率 | Small(16-32px) SNR / 存活率 | Medium(>=32px) SNR / 存活率 |",
        "| --- | --- | --- | --- |",
    ]
    report["survival"] = {}
    for sname in hook_map.values():
        row_cells = []
        report["survival"][sname] = {}
        for bname in buckets:
            snrs = snr_stats[sname][bname]
            survs = surv_stats[sname][bname]
            if snrs:
                ms, mv = float(np.mean(snrs)), float(np.mean(survs)) * 100.0
                row_cells.append(f"{ms:.2f}× / {mv:.1f}% (n={len(snrs)})")
                report["survival"][sname][bname] = {"snr": ms, "survival_pct": mv, "n": len(snrs)}
            else:
                row_cells.append("—")
        lines.append(f"| {sname} | " + " | ".join(row_cells) + " |")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "r18_info_density.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    md = "\n".join(lines) + "\n"
    (out_dir / "r18_info_density.md").write_text(md, encoding="utf-8")
    print("\n" + md)


if __name__ == "__main__":
    main()
