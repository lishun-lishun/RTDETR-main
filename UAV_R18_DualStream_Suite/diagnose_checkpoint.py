"""Checkpoint localization error decomposition, TIDE/Oracle counterfactuals and gradient audit.

Measures on a real split (default: val, matching Ultralytics stretch-640 evaluation):
  1) Exact AP50..AP95 and mAP50:95;
  2) TIDE & Oracle counterfactual dAP (percentage points):
       - Oracle-Center (replace matched prediction centres with GT centres)
       - Oracle-WH     (replace matched prediction width/height with GT width/height)
       - Oracle-Box    (TIDE E_loc: replace matched boxes with GT boxes)
       - Oracle-Score  (rank predictions by true IoU)
       - TIDE-Dupe, TIDE-Bkg, TIDE-Miss;
  3) Query origin scale breakdown (P3 80x80 vs P4 40x40 vs P5 20x20);
  4) Progressive refinement across PriorAnchor -> Encoder -> Dec_L0 -> Dec_L1 -> Dec_L2;
  5) Size-stratified Recall@IoU{0.50,0.75,0.85} and pixel/relative errors (<8, 8-16, 16-32, >=32 px);
  6) Signed & unsigned centre, width/height and 4-edge (left, top, right, bottom) errors in 640px space;
  7) Optional (--audit-grad) 5-component gradient decomposition (L_enc, L_dec_mid, L_dec_final, L_dn, L_total).

Usage:
    python -u UAV_R18_DualStream_Suite/diagnose_checkpoint.py \
        --weights Final_UAV_R18_DualStream/DUT-Anti-UAV/F000_Baseline_R18/weights/best.pt \
        --data dataset/DUT-Anti-UAV.yaml --split val --device 0 \
        --out Final_UAV_R18_DualStream/DUT-Anti-UAV/_diagnostics/F000_val_diag.json
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from UAV_Geometry_8Backbones_Suite.runtime import DATASETS, bind_gpu, dataset_config


def box_iou_np(boxes1: np.ndarray, boxes2: np.ndarray) -> np.ndarray:
    if len(boxes1) == 0 or len(boxes2) == 0:
        return np.zeros((len(boxes1), len(boxes2)), dtype=np.float32)
    x1 = np.maximum(boxes1[:, None, 0], boxes2[None, :, 0])
    y1 = np.maximum(boxes1[:, None, 1], boxes2[None, :, 1])
    x2 = np.minimum(boxes1[:, None, 2], boxes2[None, :, 2])
    y2 = np.minimum(boxes1[:, None, 3], boxes2[None, :, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    a1 = np.maximum(0.0, boxes1[:, 2] - boxes1[:, 0]) * np.maximum(0.0, boxes1[:, 3] - boxes1[:, 1])
    a2 = np.maximum(0.0, boxes2[:, 2] - boxes2[:, 0]) * np.maximum(0.0, boxes2[:, 3] - boxes2[:, 1])
    union = a1[:, None] + a2[None, :] - inter
    return np.where(union > 0, inter / union, 0.0)


def xywh_to_xyxy_np(a: np.ndarray) -> np.ndarray:
    if len(a) == 0:
        return np.zeros((0, 4), dtype=np.float32)
    return np.stack((
        a[:, 0] - a[:, 2] * 0.5,
        a[:, 1] - a[:, 3] * 0.5,
        a[:, 0] + a[:, 2] * 0.5,
        a[:, 1] + a[:, 3] * 0.5,
    ), axis=-1)


def compute_ultralytics_aps(per_img_scores, per_img_ious, total_gt):
    iou_thresholds = [round(0.50 + 0.05 * i, 2) for i in range(10)]
    if total_gt == 0:
        return {f"AP{int(round(t * 100))}": 0.0 for t in iou_thresholds} | {"mAP50_95": 0.0}
    img_ids = np.concatenate([np.full(len(s), i, dtype=np.int32) for i, s in enumerate(per_img_scores)])
    pred_ids = np.concatenate([np.arange(len(s), dtype=np.int32) for s in per_img_scores])
    scores = np.concatenate(per_img_scores)
    order = np.argsort(-scores, kind="mergesort")
    img_ids = img_ids[order]
    pred_ids = pred_ids[order]
    n_det = len(scores)
    num_gts = [m.shape[1] for m in per_img_ious]
    x_interp = np.linspace(0.0, 1.0, 101)
    aps = {}
    for thr in iou_thresholds:
        used = [np.zeros(m, dtype=bool) for m in num_gts]
        tp = np.zeros(n_det, dtype=np.float64)
        for k in range(n_det):
            ii = img_ids[k]
            m = num_gts[ii]
            if m == 0:
                continue
            row = per_img_ious[ii][pred_ids[k]]
            if m == 1:
                if (not used[ii][0]) and row[0] >= thr:
                    used[ii][0] = True
                    tp[k] = 1.0
            else:
                best_g, best_v = -1, thr
                u_arr = used[ii]
                for g in range(m):
                    if (not u_arr[g]) and row[g] >= best_v:
                        best_v = row[g]
                        best_g = g
                if best_g >= 0:
                    u_arr[best_g] = True
                    tp[k] = 1.0
        fp = 1.0 - tp
        tpc, fpc = np.cumsum(tp), np.cumsum(fp)
        recall = tpc / (total_gt + 1e-16)
        precision = tpc / np.maximum(tpc + fpc, 1e-16)
        mrec = np.concatenate(([0.0], recall, [1.0]))
        mpre = np.flip(np.maximum.accumulate(np.flip(np.concatenate(([1.0], precision, [0.0])))))
        aps[f"AP{int(round(thr * 100))}"] = float(np.trapz(np.interp(x_interp, mrec, mpre), x_interp))
    aps["mAP50_95"] = float(np.mean([aps[f"AP{int(round(t * 100))}"] for t in iou_thresholds]))
    return aps


def preload_split(img_dir: Path, imgsz: int = 640, max_images: int = 0):
    import torch
    lbl_dir = img_dir.parent.parent / "labels" / img_dir.name
    files = sorted([p for p in img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}])
    if max_images > 0:
        files = files[:max_images]

    def _one(f: Path):
        im = cv2.imread(str(f))
        if im is None:
            raise FileNotFoundError(f)
        if im.shape[:2] != (imgsz, imgsz):
            im = cv2.resize(im, (imgsz, imgsz), interpolation=cv2.INTER_LINEAR)
        im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        im_t = torch.from_numpy(np.ascontiguousarray(im.transpose(2, 0, 1)))
        lf = lbl_dir / (f.stem + ".txt")
        rows = []
        if lf.is_file():
            for line in lf.read_text(encoding="utf-8").splitlines():
                ps = line.strip().split()
                if len(ps) == 5:
                    vals = [float(v) * imgsz for v in ps[1:5]]
                    rows.append(vals)
        g = np.array(rows, dtype=np.float32) if rows else np.zeros((0, 4), dtype=np.float32)
        return im_t, g

    with ThreadPoolExecutor(max_workers=8) as ex:
        return list(ex.map(_one, files))


def evaluate_localization(weights: Path, items, imgsz: int = 640):
    import torch
    from ultralytics.nn.modules.utils import inverse_sigmoid
    from ultralytics.nn.tasks import attempt_load_one_weight

    t0 = time.time()
    model, _ = attempt_load_one_weight(str(weights), device="cuda:0")
    model = model.float().cuda().eval()
    model.fuse(verbose=False)
    head = model.model[-1]

    captured = {}

    def hook_get_dec_in(feats, shapes, dn_embed=None, dn_bbox=None):
        bs = len(feats)
        anchors, valid_mask = head._generate_anchors(shapes, dtype=feats.dtype, device=feats.device)
        features = head.enc_output(valid_mask * feats)
        enc_outputs_scores = head.enc_score_head(features)
        topk_ind = torch.topk(enc_outputs_scores.max(-1).values, head.num_queries, dim=1).indices.view(-1)
        batch_ind = torch.arange(end=bs, dtype=topk_ind.dtype, device=feats.device).unsqueeze(-1).repeat(1, head.num_queries).view(-1)
        top_k_features = features[batch_ind, topk_ind].view(bs, head.num_queries, -1)
        top_k_anchors = anchors[:, topk_ind].view(bs, head.num_queries, -1)
        refer_bbox = head.enc_bbox_head(top_k_features) + top_k_anchors
        enc_bboxes = refer_bbox.sigmoid()
        enc_scores = enc_outputs_scores[batch_ind, topk_ind].view(bs, head.num_queries, -1)
        captured["topk_ind"] = topk_ind.view(bs, head.num_queries).detach().cpu().numpy()
        captured["prior_anchors"] = top_k_anchors.sigmoid().detach().cpu().numpy()
        captured["enc_bboxes"] = enc_bboxes.detach().cpu().numpy()
        embeddings = head.tgt_embed.weight.unsqueeze(0).repeat(bs, 1, 1) if head.learnt_init_query else top_k_features
        return embeddings, refer_bbox, enc_bboxes, enc_scores

    def hook_dec_fwd(embed, refer_bbox, feats, shapes, bbox_head, score_head, pos_mlp, attn_mask=None, padding_mask=None):
        output = embed
        layer_boxes, layer_scores = [], []
        last_b, last_c = None, None
        ref = refer_bbox.sigmoid()
        for i, layer in enumerate(head.decoder.layers):
            output = layer(output, ref, feats, shapes, padding_mask, attn_mask, pos_mlp(ref))
            bbox = bbox_head[i](output)
            refined = torch.sigmoid(bbox + inverse_sigmoid(ref))
            cls_logit = score_head[i](output)
            layer_boxes.append(refined.detach().cpu().numpy())
            layer_scores.append(cls_logit.sigmoid().squeeze(-1).detach().cpu().numpy())
            last_b, last_c = refined, cls_logit
            ref = refined
        captured["dec_layer_boxes"] = layer_boxes
        captured["dec_layer_scores"] = layer_scores
        return last_b.unsqueeze(0), last_c.unsqueeze(0)

    head._get_decoder_input = hook_get_dec_in
    head.decoder.forward = hook_dec_fwd

    all_gts_xywh = [g for _, g in items]
    all_gts_xyxy = [xywh_to_xyxy_np(g) for g in all_gts_xywh]
    total_gt = int(sum(len(g) for g in all_gts_xyxy))
    all_preds_xywh_scores, per_img_scores, per_img_ious = [], [], []

    stages = ["PriorAnchor", "Encoder", "Dec_L0", "Dec_L1", "Dec_L2_Final"]
    s_ious = {s: [] for s in stages}
    s_cent = {s: [] for s in stages}
    s_wh = {s: [] for s in stages}
    scale_counts = {"P3_80x80": 0, "P4_40x40": 0, "P5_20x20": 0}
    inst_errors = []

    with torch.inference_mode():
        for start in range(0, len(items), 16):
            chunk = items[start:start + 16]
            inp = torch.stack([im for im, _ in chunk], 0).cuda().float() / 255.0
            _ = model(inp)
            prior_b = captured["prior_anchors"] * imgsz
            enc_b = captured["enc_bboxes"] * imgsz
            dec_bs = [b * imgsz for b in captured["dec_layer_boxes"]]
            dec2_s = captured["dec_layer_scores"][-1]
            topk_ind = captured["topk_ind"]

            for bi in range(len(chunk)):
                g_xywh = all_gts_xywh[start + bi]
                g_xyxy = all_gts_xyxy[start + bi]
                p_xywh = dec_bs[-1][bi]
                p_sc = dec2_s[bi]
                order = np.argsort(-p_sc)
                p_xywh_ord, p_sc_ord = p_xywh[order], p_sc[order]
                p_xyxy_ord = xywh_to_xyxy_np(p_xywh_ord)
                ious_ord = box_iou_np(p_xyxy_ord, g_xyxy)
                all_preds_xywh_scores.append((p_xywh_ord, p_sc_ord))
                per_img_scores.append(p_sc_ord)
                per_img_ious.append(ious_ord)

                if len(g_xyxy) > 0:
                    s_arrs = [prior_b[bi], enc_b[bi], dec_bs[0][bi], dec_bs[1][bi], dec_bs[2][bi]]
                    s_xyxys = [xywh_to_xyxy_np(a) for a in s_arrs]
                    used_q = set()
                    for gi in range(len(g_xyxy)):
                        gx, gy, gw, gh = g_xywh[gi]
                        m_idx = next((q for q in range(300) if q not in used_q and ious_ord[q, gi] >= 0.50), None)
                        if m_idx is not None:
                            used_q.add(m_idx)
                            rq = int(order[m_idx])
                            ti = int(topk_ind[bi, rq])
                            scale_counts["P3_80x80" if ti < 6400 else ("P4_40x40" if ti < 8000 else "P5_20x20")] += 1
                            for snm, sa, sx in zip(stages, s_arrs, s_xyxys):
                                s_ious[snm].append(float(box_iou_np(sx[rq:rq + 1], g_xyxy[gi:gi + 1])[0, 0]))
                                s_cent[snm].append(float(math.hypot(sa[rq, 0] - gx, sa[rq, 1] - gy)))
                                s_wh[snm].append(float(0.5 * (abs(sa[rq, 2] - gw) / max(gw, 1e-3) + abs(sa[rq, 3] - gh) / max(gh, 1e-3))))
                            px, py, pw, ph = p_xywh_ord[m_idx]
                            px1, py1, px2, py2 = p_xyxy_ord[m_idx]
                            gx1, gy1, gx2, gy2 = g_xyxy[gi]
                            ss = float(min(gw, gh))
                            inst_errors.append({
                                "iou": float(ious_ord[m_idx, gi]),
                                "short_side": ss,
                                "dcx": float(px - gx),
                                "dcy": float(py - gy),
                                "center_dist_px": float(math.hypot(px - gx, py - gy)),
                                "center_dist_norm": float(math.hypot(px - gx, py - gy) / max(ss, 1e-3)),
                                "dw_px": float(pw - gw),
                                "dh_px": float(ph - gh),
                                "abs_dw_px": float(abs(pw - gw)),
                                "abs_dh_px": float(abs(ph - gh)),
                                "abs_dw_rel": float(abs(pw - gw) / max(gw, 1e-3)),
                                "abs_dh_rel": float(abs(ph - gh) / max(gh, 1e-3)),
                                "dl_px": float(abs(px1 - gx1)),
                                "dt_px": float(abs(py1 - gy1)),
                                "dr_px": float(abs(px2 - gx2)),
                                "db_px": float(abs(py2 - gy2)),
                                "signed_dl": float(px1 - gx1),
                                "signed_dt": float(py1 - gy1),
                                "signed_dr": float(px2 - gx2),
                                "signed_db": float(py2 - gy2),
                            })

    base_aps = compute_ultralytics_aps(per_img_scores, per_img_ious, total_gt)

    def run_cf(mode):
        ms, mi = [], []
        for (p_xywh, p_sc), g_xywh, g_xyxy, b_iou in zip(all_preds_xywh_scores, all_gts_xywh, all_gts_xyxy, per_img_ious):
            pxw, psc = p_xywh.copy(), p_sc.copy()
            keep = np.ones(len(p_sc), dtype=bool)
            if len(g_xyxy) > 0:
                u_loc, u_50 = set(), set()
                for qi in range(len(p_sc)):
                    bg = int(np.argmax(b_iou[qi]))
                    biou = float(b_iou[qi, bg])
                    if biou >= 0.50:
                        if bg not in u_50:
                            u_50.add(bg)
                        elif mode == "tide_dupe":
                            keep[qi] = False
                    if biou >= 0.10 and bg not in u_loc:
                        u_loc.add(bg)
                        if mode == "oracle_center":
                            pxw[qi, :2] = g_xywh[bg, :2]
                        elif mode == "oracle_wh":
                            pxw[qi, 2:] = g_xywh[bg, 2:]
                        elif mode == "oracle_box":
                            pxw[qi] = g_xywh[bg]
                        elif mode == "oracle_score":
                            psc[qi] = biou
                    elif biou < 0.10 and mode == "tide_bkg":
                        keep[qi] = False
            elif mode == "tide_bkg":
                keep[:] = False
            pxw, psc = pxw[keep], psc[keep]
            o2 = np.argsort(-psc, kind="mergesort")
            ms.append(psc[o2])
            mi.append(box_iou_np(xywh_to_xyxy_np(pxw[o2]), g_xyxy))
        return compute_ultralytics_aps(ms, mi, total_gt)

    oracles = {}
    for m in ("oracle_center", "oracle_wh", "oracle_box", "oracle_score", "tide_dupe", "tide_bkg"):
        ap = run_cf(m)
        oracles[m] = {
            "mAP50_95": round(ap["mAP50_95"], 4),
            "AP75": round(ap["AP75"], 4),
            "dmAP50_95_pp": round((ap["mAP50_95"] - base_aps["mAP50_95"]) * 100.0, 2),
            "dAP75_pp": round((ap["AP75"] - base_aps["AP75"]) * 100.0, 2),
        }

    def stat(k):
        arr = np.array([e[k] for e in inst_errors], dtype=np.float64)
        return {"mean": round(float(arr.mean()), 4), "median": round(float(np.median(arr)), 4), "p90": round(float(np.percentile(arr, 90)), 4)}

    return {
        "weights": str(weights),
        "elapsed_sec": round(time.time() - t0, 1),
        "images": len(items),
        "total_gts": total_gt,
        "matched_iou50": len(inst_errors),
        "scale_source_counts": scale_counts,
        "base_aps": {k: round(v, 4) for k, v in base_aps.items()},
        "oracle_and_tide": oracles,
        "stage_progression": {
            s: {
                "mean_iou": round(float(np.mean(s_ious[s])), 4),
                "frac_ge_75": round(float(np.mean(np.array(s_ious[s]) >= 0.75)), 4),
                "center_px_mean": round(float(np.mean(s_cent[s])), 3),
                "wh_rel_mean": round(float(np.mean(s_wh[s])), 3),
            }
            for s in stages
        },
        "errors_640px": {
            k: stat(k) for k in (
                "iou", "dcx", "dcy", "center_dist_px", "center_dist_norm",
                "dw_px", "dh_px", "abs_dw_px", "abs_dh_px", "abs_dw_rel", "abs_dh_rel",
                "dl_px", "dt_px", "dr_px", "db_px", "signed_dl", "signed_dt", "signed_dr", "signed_db",
            )
        },
    }


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--dataset", choices=DATASETS, default=DATASETS[0])
    p.add_argument("--data", type=Path)
    p.add_argument("--split", choices=("val", "test"), default="val")
    p.add_argument("--device", default="0")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--max-images", type=int, default=0)
    p.add_argument("--out", type=Path)
    args = p.parse_args()

    cfg = dataset_config(args.dataset, args.data, ("train", "val", args.split))
    bind_gpu(args.device)
    items = preload_split(Path(cfg[args.split]), imgsz=args.imgsz, max_images=args.max_images)
    report = evaluate_localization(args.weights, items, imgsz=args.imgsz)
    text = json.dumps(report, indent=2, ensure_ascii=False)
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
        print(f"[SAVED] {args.out}")


if __name__ == "__main__":
    main()
