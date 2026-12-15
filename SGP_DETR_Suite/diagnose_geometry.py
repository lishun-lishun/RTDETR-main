"""Geometric error, scale-bucket recall, Oracle decomposition, and layer-wise IoU diagnostics."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ._env import bootstrap_env

bootstrap_env()

import numpy as np
import torch
import yaml

from .runtime import bind_gpu, configure_cuda_determinism


def _box_iou_xywh_np(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise IoU [N, M] for [cx, cy, w, h]."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float64)
    ax1, ay1 = a[:, 0:1] - 0.5 * a[:, 2:3], a[:, 1:2] - 0.5 * a[:, 3:4]
    ax2, ay2 = a[:, 0:1] + 0.5 * a[:, 2:3], a[:, 1:2] + 0.5 * a[:, 3:4]
    bx1, by1 = b[:, 0:1].T - 0.5 * b[:, 2:3].T, b[:, 1:2].T - 0.5 * b[:, 3:4].T
    bx2, by2 = b[:, 0:1].T + 0.5 * b[:, 2:3].T, b[:, 1:2].T + 0.5 * b[:, 3:4].T
    iw = np.maximum(0.0, np.minimum(ax2, bx2) - np.maximum(ax1, bx1))
    ih = np.maximum(0.0, np.minimum(ay2, by2) - np.maximum(ay1, by1))
    inter = iw * ih
    area_a = np.maximum(1e-9, a[:, 2:3] * a[:, 3:4])
    area_b = np.maximum(1e-9, b[:, 2:3].T * b[:, 3:4].T)
    union = np.maximum(1e-9, area_a + area_b - inter)
    return inter / union


def _compute_coco_ap(preds_list, gts_list) -> dict:
    """Compute exact 10-threshold AP50..AP95 via Ultralytics ap_per_class."""
    from ultralytics.utils.metrics import ap_per_class

    ious_thr = np.linspace(0.50, 0.95, 10)
    tp_all, conf_all, pcls_all, tcls_all = [], [], [], []
    for pred_xywh_conf, gt_xywh in zip(preds_list, gts_list):
        nl = len(gt_xywh)
        if nl:
            tcls_all.append(np.zeros(nl, dtype=np.float64))
        npr = len(pred_xywh_conf)
        if npr == 0:
            continue
        order = np.argsort(-pred_xywh_conf[:, 4])
        p = pred_xywh_conf[order]
        correct = np.zeros((npr, 10), dtype=bool)
        if nl:
            iou_mat = _box_iou_xywh_np(p[:, :4], gt_xywh)
            for t_idx, thr in enumerate(ious_thr):
                used = set()
                for pi in range(npr):
                    best_g = -1
                    best_iou = thr
                    for gi in range(nl):
                        if gi not in used and iou_mat[pi, gi] >= best_iou:
                            best_iou = iou_mat[pi, gi]
                            best_g = gi
                    if best_g >= 0:
                        used.add(best_g)
                        correct[pi, t_idx] = True
        tp_all.append(correct)
        conf_all.append(p[:, 4])
        pcls_all.append(np.zeros(npr, dtype=np.float64))

    if not tp_all or not tcls_all:
        return {"mAP50": 0.0, "mAP75": 0.0, "mAP50_95": 0.0}
    tp_cat = np.concatenate(tp_all, axis=0)
    conf_cat = np.concatenate(conf_all, axis=0)
    pcls_cat = np.concatenate(pcls_all, axis=0)
    tcls_cat = np.concatenate(tcls_all, axis=0)
    all_ap = ap_per_class(tp_cat, conf_cat, pcls_cat, tcls_cat, plot=False, names={0: "UAV"})[5]
    if len(all_ap) == 0:
        return {"mAP50": 0.0, "mAP75": 0.0, "mAP50_95": 0.0}
    return {
        "mAP50": float(all_ap[:, 0].mean()),
        "mAP75": float(all_ap[:, 5].mean()),
        "mAP50_95": float(all_ap.mean()),
    }


def diagnose(weights: Path, data_yaml: Path, split: str = "val", device: str = "0", imgsz: int = 640) -> dict:
    bind_gpu(device)
    configure_cuda_determinism(allow_tf32=False)

    from ultralytics import RTDETR
    from ultralytics.cfg import get_cfg
    from ultralytics.data.utils import check_det_dataset
    from ultralytics.models.rtdetr.val import RTDETRDataset

    det = RTDETR(str(weights))
    model = det.model.to("cuda").float().eval().fuse(verbose=False)
    data_dict = check_det_dataset(str(data_yaml))
    hyp = get_cfg()
    hyp.imgsz = imgsz
    ds = RTDETRDataset(
        img_path=data_dict[split],
        imgsz=imgsz,
        batch_size=1,
        augment=False,
        hyp=hyp,
        rect=False,
        cache=None,
        data=data_dict,
    )

    head = model.model[-1]
    layers = head.decoder.layers
    ndl = len(layers)

    buckets = {
        "<8": {"gt": 0, "r50": 0, "r75": 0, "r85": 0, "center_err": [], "dw": [], "dh": [], "bloat": 0},
        "[8,16)": {"gt": 0, "r50": 0, "r75": 0, "r85": 0, "center_err": [], "dw": [], "dh": [], "bloat": 0},
        "[16,32)": {"gt": 0, "r50": 0, "r75": 0, "r85": 0, "center_err": [], "dw": [], "dh": [], "bloat": 0},
        ">=32": {"gt": 0, "r50": 0, "r75": 0, "r85": 0, "center_err": [], "dw": [], "dh": [], "bloat": 0},
    }
    layer_ious = [[] for _ in range(ndl + 1)]  # Enc + Layer 1..ndl

    preds_base, preds_oc, preds_owh, preds_obox, gts_all = [], [], [], [], []

    with torch.inference_mode():
        for idx in range(len(ds)):
            item = ds[idx]
            img = item["img"].unsqueeze(0).to("cuda", dtype=torch.float32) / 255.0
            gt_xywh = item["bboxes"].cpu().numpy() * float(imgsz)  # [M, 4] in pixels

            layer_refs = []
            hooks = []
            try:
                for lyr in layers:
                    hooks.append(
                        lyr.register_forward_pre_hook(
                            lambda _m, args, sink=layer_refs: sink.append(args[1].detach().cpu().numpy()[0] * float(imgsz))
                        )
                    )
                y, _ = model(img)
            finally:
                for h in hooks:
                    h.remove()

            out_np = y.detach().cpu().numpy()[0]  # [300, 4+nc]
            pred_boxes = out_np[:, :4] * float(imgsz)
            pred_scores = out_np[:, 4:].max(axis=-1)
            layer_refs.append(pred_boxes)  # final layer ndl

            base_arr = np.concatenate([pred_boxes, pred_scores[:, None]], axis=-1)
            oc_arr = base_arr.copy()
            owh_arr = base_arr.copy()
            obox_arr = base_arr.copy()

            if len(gt_xywh) > 0:
                iou_mat = _box_iou_xywh_np(pred_boxes, gt_xywh)  # [300, M]
                for gi in range(len(gt_xywh)):
                    gx, gy, gw, gh = gt_xywh[gi]
                    short_side = min(gw, gh)
                    bname = "<8" if short_side < 8 else ("[8,16)" if short_side < 16 else ("[16,32)" if short_side < 32 else ">=32"))
                    b = buckets[bname]
                    b["gt"] += 1

                    # Best matched IoU among all 300 queries across stages
                    best_q = int(np.argmax(iou_mat[:, gi]))
                    best_iou = float(iou_mat[best_q, gi])
                    if best_iou >= 0.50:
                        b["r50"] += 1
                    if best_iou >= 0.75:
                        b["r75"] += 1
                    if best_iou >= 0.85:
                        b["r85"] += 1
                    if best_iou >= 0.50:
                        px, py, pw, ph = pred_boxes[best_q]
                        b["center_err"].append(float(np.hypot(px - gx, py - gy)))
                        b["dw"].append(float(pw - gw))
                        b["dh"].append(float(ph - gh))
                        if pw > gw and ph > gh:
                            b["bloat"] += 1

                    for st_i, st_boxes in enumerate(layer_refs):
                        st_iou = float(_box_iou_xywh_np(st_boxes, gt_xywh[gi : gi + 1]).max())
                        layer_ious[st_i].append(st_iou)

                # Counterfactual oracle replacement for boxes with IoU >= 0.1
                for qi in range(len(pred_boxes)):
                    gi = int(np.argmax(iou_mat[qi]))
                    if iou_mat[qi, gi] >= 0.1:
                        oc_arr[qi, :2] = gt_xywh[gi, :2]
                        owh_arr[qi, 2:4] = gt_xywh[gi, 2:4]
                        obox_arr[qi, :4] = gt_xywh[gi, :4]

            preds_base.append(base_arr)
            preds_oc.append(oc_arr)
            preds_owh.append(owh_arr)
            preds_obox.append(obox_arr)
            gts_all.append(gt_xywh)

    bucket_summary = {}
    for k, b in buckets.items():
        n_gt = max(b["gt"], 1)
        n_m = max(len(b["dw"]), 1)
        bucket_summary[k] = {
            "gt_count": b["gt"],
            "R@0.50": round(b["r50"] / n_gt, 4) if b["gt"] else None,
            "R@0.75": round(b["r75"] / n_gt, 4) if b["gt"] else None,
            "R@0.85": round(b["r85"] / n_gt, 4) if b["gt"] else None,
            "median_center_err_px": round(float(np.median(b["center_err"])), 3) if b["center_err"] else None,
            "mean_dw_px": round(float(np.mean(b["dw"])), 3) if b["dw"] else None,
            "mean_dh_px": round(float(np.mean(b["dh"])), 3) if b["dh"] else None,
            "wh_simultaneous_bloat_rate": round(b["bloat"] / n_m, 4) if b["dw"] else None,
        }

    ap_base = _compute_coco_ap(preds_base, gts_all)
    ap_oc = _compute_coco_ap(preds_oc, gts_all)
    ap_owh = _compute_coco_ap(preds_owh, gts_all)
    ap_obox = _compute_coco_ap(preds_obox, gts_all)

    stage_names = ["Enc"] + [f"Layer{i+1}" for i in range(ndl)]
    layer_prog = {
        sname: round(float(np.mean(vals)), 5) if vals else 0.0
        for sname, vals in zip(stage_names, layer_ious)
    }

    return {
        "weights": str(weights),
        "split": split,
        "images": len(ds),
        "scale_buckets": bucket_summary,
        "oracle_decomposition": {
            "baseline": ap_base,
            "oracle_center": ap_oc,
            "oracle_wh": ap_owh,
            "oracle_box": ap_obox,
        },
        "decoder_layer_matched_iou": layer_prog,
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--split", choices=("val", "test"), default="val")
    p.add_argument("--device", default="0")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    res = diagnose(args.weights.resolve(), args.data.resolve(), split=args.split, device=args.device, imgsz=args.imgsz)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(f"[SAVED] {args.out}")
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
