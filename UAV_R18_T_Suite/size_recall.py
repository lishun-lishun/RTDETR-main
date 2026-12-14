"""Validation-only resolution diagnostic. No changes to native AP or saved weights."""
import csv
from statistics import median

import torch

from ultralytics.models.rtdetr.val import RTDETRValidator
from ultralytics.utils.metrics import box_iou
from ultralytics.utils.ops import xywh2xyxy


class SizeRecall:
    """Top-10 confidence-ordered matching for a single class, before grouping by GT size."""

    bounds = (0, 8, 16, 32)

    def __init__(self):
        self.totals = [0] * 4
        self.hits = {0.5: [0] * 4, 0.75: [0] * 4}
        self.errors = [[] for _ in self.bounds]

    def add(self, xywh, predictions):
        # All coordinates are in resized input pixels. Predictions are native
        # postprocessed [x1,y1,x2,y2,score,class] sorted by decreasing confidence.
        if not len(xywh):
            return
        short = xywh[:, 2:].amin(1)
        bins = torch.bucketize(short, short.new_tensor(self.bounds[1:]), right=True).tolist()
        for i in bins:
            self.totals[i] += 1
        boxes = predictions[:10, :4]
        overlap = box_iou(boxes, xywh2xyxy(xywh))
        for threshold, counts in self.hits.items():
            scores = overlap.clone()
            for box, scores_for_box in zip(boxes, scores):
                value, index = scores_for_box.max(0)
                if value < threshold:
                    continue
                i = bins[index.item()]
                counts[i] += 1
                scores[:, index] = -1  # a GT can be matched once at this IoU
                if threshold == 0.5:
                    delta = (box[:2] + box[2:]) * 0.5 - xywh[index, :2]
                    self.errors[i].append(float(delta.norm() / short[index].clamp_min(1e-6)))

    def rows(self):
        for i, total in enumerate(self.totals):
            yield dict(short_side_min_inclusive=self.bounds[i],
                       short_side_max_exclusive=self.bounds[i + 1] if i < 3 else None,
                       instances=total, hits50=self.hits[0.5][i], hits75=self.hits[0.75][i],
                       recall50_top10=self.hits[0.5][i] / total if total else None,
                       recall75_top10=self.hits[0.75][i] / total if total else None,
                       median_center_error_over_short_side_iou50=median(self.errors[i]) if self.errors[i] else None)


class SizeValidator(RTDETRValidator):
    def init_metrics(self, model):
        super().init_metrics(model)
        self.sizes = SizeRecall()

    def update_metrics(self, preds, batch):
        super().update_metrics(preds, batch)
        # Transfer the annotations and only ten boxes per image. Never mutate
        # native stats and do not include diagnostic work in forward timing.
        ids = batch["batch_idx"].cpu()
        gt = batch["bboxes"].float().cpu() * self.args.imgsz
        for i, pred in enumerate(preds):
            self.sizes.add(gt[ids == i], pred[:10].float().cpu())

    def finalize_metrics(self):
        super().finalize_metrics()
        rows = list(self.sizes.rows())
        self.save_dir.mkdir(exist_ok=True, parents=True)
        with (self.save_dir / "size_recall.csv").open("w", encoding="utf-8-sig", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
