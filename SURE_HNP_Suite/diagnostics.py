"""Single-class validation diagnostics, based only on stored, postprocessed boxes."""

import json
import math
from collections import Counter

import numpy as np

BUCKETS = ((0, 8), (8, 16), (16, 32), (32, 96), (96, math.inf))


def save_batch(path, batch, preds, probe=None):
    """The host stretches RT-DETR images to a square. Save GT and predictions in input pixels."""
    from ultralytics.utils.ops import xywh2xyxy

    h, w = batch["img"].shape[-2:]
    gt = xywh2xyxy(batch["bboxes"].float().cpu()).numpy() * [w, h, w, h]
    ids = batch["batch_idx"].reshape(-1).cpu().numpy()
    with path.open("a", encoding="utf-8") as f:
        for i, pred in enumerate(preds):
            entry = dict(
                image=str(batch["im_file"][i]),
                input_hw=[h, w],
                original_hw=list(map(int, batch["ori_shape"][i])),
                gt_xyxy=gt[ids == i].tolist(),
                pred_xyxy_score=pred[:, :5].float().cpu().tolist(),
            )
            if probe is not None:
                entry["probe"] = probe[i]
            f.write(json.dumps(entry, allow_nan=False) + "\n")


def stored(path):
    with path.open(encoding="utf8") as f:
        for line in f:
            yield json.loads(line)


def error_counts(gt, pred, cutoff=0.25):
    """Score-ordered one-to-one IOU50 matching. Three mutually exclusive FP types."""
    keep = pred[pred[:, 4] >= cutoff]
    keep = keep[np.argsort(-keep[:, 4], kind="stable")]
    taken = np.zeros(len(gt), dtype=bool)
    totals = Counter(tp=0, duplicate=0, localization=0, background=0)
    gt_area = np.prod(np.maximum(gt[:, 2:] - gt[:, :2], 0), axis=1)
    for box in keep[:, :4]:
        overlap = np.maximum(np.minimum(gt[:, 2:], box[2:]) - np.maximum(gt[:, :2], box[:2]), 0)
        intersection = np.prod(overlap, axis=1)
        union = gt_area + np.prod(np.maximum(box[2:] - box[:2], 0)) - intersection
        iou = intersection / np.maximum(union, 1.0e-10)
        candidate = np.where(taken, -1.0, iou)
        if candidate.max(initial=0) >= 0.5:
            taken[candidate.argmax()] = True
            totals["tp"] += 1
        elif iou.max(initial=0) >= 0.5:
            totals["duplicate"] += 1
        elif iou.max(initial=0) >= 0.1:
            totals["localization"] += 1
        else:
            totals["background"] += 1
    totals.update(fp=len(keep) - int(taken.sum()), fn=int((~taken).sum()))
    return totals, taken


def coco_metrics(path, original):
    """True COCO bbox evaluation with maxDets 100. Never present resized bins as COCO small/medium/large."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    images = []
    annotations = []
    predictions = []
    for i, row in enumerate(stored(path), 1):
        h, w = row["input_hw"]
        oh, ow = row["original_hw"] if original else (h, w)
        images.append(dict(id=i, height=oh, width=ow))

        def bbox(b):
            x, y, x2, y2 = b[:4]
            return [x * ow / w, y * oh / h, (x2 - x) * ow / w, (y2 - y) * oh / h]

        for g in row["gt_xyxy"]:
            xywh = bbox(g)
            annotations.append(
                dict(
                    image_id=i,
                    id=len(annotations) + 1,
                    bbox=xywh,
                    category_id=1,
                    area=xywh[2] * xywh[3],
                    iscrowd=0,
                )
            )
        for d in sorted(row["pred_xyxy_score"], key=lambda b: -b[4])[:100]:
            predictions.append(dict(image_id=i, bbox=bbox(d), category_id=1, score=d[4]))
    gt = COCO()
    gt.dataset = dict(info={}, images=images, categories=[dict(id=1, name="object")], annotations=annotations)
    gt.createIndex()
    if predictions:
        dt = gt.loadRes(predictions)
    else:
        dt = COCO()
        dt.dataset = dict(gt.dataset, annotations=[])
        dt.createIndex()
    ev = COCOeval(gt, dt, "bbox")
    if not original:
        ev.params.areaRngLbl = [f"{lo}-{hi}" for lo, hi in BUCKETS]
        ev.params.areaRng = [[lo**2, math.nextafter(float(hi**2), 0)] for lo, hi in BUCKETS]
    ev.evaluate()
    ev.accumulate()
    results = {}
    for j, (label, area) in enumerate(zip(ev.params.areaRngLbl, ev.params.areaRng)):
        data = ev.eval["precision"][:, :, 0, j, -1]
        valid = data[data >= 0.0]
        count = sum(area[0] <= a["area"] <= area[1] for a in annotations)
        results[label] = dict(instances=count, ap=float(valid.mean()) if len(valid) else None)
    return results


def diagnostics(path, coco=False):
    tally = Counter()
    sizes = {f"{lo}-{hi}": dict(instances=0, hits=0) for lo, hi in BUCKETS}
    for row in stored(path):
        gt = np.array(row["gt_xyxy"]).reshape(-1, 4)
        pred = np.array(row["pred_xyxy_score"]).reshape(-1, 5)
        totals, hits = error_counts(gt, pred)
        tally.update(totals)
        side = np.sqrt(np.prod(gt[:, 2:] - gt[:, :2], axis=1))
        for lo, hi in BUCKETS:
            mask = (side >= lo) & (side < hi)
            bins = sizes[f"{lo}-{hi}"]
            bins["instances"] += int(mask.sum())
            bins["hits"] += int(hits[mask].sum())
    for item in sizes.values():
        item["recall"] = item["hits"] / item["instances"] if item["instances"] else None
    result = dict(score_cutoff=0.25, iou=0.5, errors=dict(tally), input_px=sizes)
    if coco:
        result.update(coco_original_bbox=coco_metrics(path, True), coco_input_px=coco_metrics(path, False))
    return result
