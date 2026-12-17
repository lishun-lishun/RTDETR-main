"""Collect COCO area AP from the same predictions as the local RT-DETR metrics."""
from __future__ import annotations

from ultralytics.models.rtdetr.val import RTDETRValidator


class CocoBoxes:
    """Single class, original image coordinates. Retain empty images and unmatched detections."""
    def __init__(self):
        self.images, self.annotations, self.detections = [], [], []

    def add(self, hw, labels, preds, side):
        h, w = map(int, hw)
        index = len(self.images) + 1
        self.images.append(dict(id=index, height=h, width=w))
        for x, y, bw, bh in labels:  # normalized xywh center
            box = [(x - bw / 2) * w, (y - bh / 2) * h, bw * w, bh * h]
            self.annotations.append(dict(id=len(self.annotations) + 1, image_id=index, category_id=1,
                                         bbox=box, area=box[2] * box[3], iscrowd=0))
        # Already sorted by RTDETRValidator.postprocess. COCO's maxDets[-1] is 100.
        for x1, y1, x2, y2, score, cls in preds[:100]:
            if cls != 0:
                raise ValueError("Expected only UAV class 0")
            box = [x1 * w / side, y1 * h / side, (x2 - x1) * w / side, (y2 - y1) * h / side]
            self.detections.append(dict(image_id=index, category_id=1, bbox=box, score=score))

    def evaluate(self):
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval

        gt = COCO()
        gt.dataset = dict(info={}, images=self.images, categories=[dict(id=1, name="UAV")],
                          annotations=self.annotations)
        gt.createIndex()
        if self.detections:
            dt = gt.loadRes(self.detections)
        else:
            dt = COCO()
            dt.dataset = dict(gt.dataset, annotations=[])
            dt.createIndex()
        ev = COCOeval(gt, dt, "bbox")
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
        keys = ("COCO_AP50_95", "COCO_AP50", "COCO_AP75", "AP_small", "AP_medium", "AP_large")
        result = {k: float(v) if v >= 0 else None for k, v in zip(keys, ev.stats[:6])}
        for label, (low, high) in zip(ev.params.areaRngLbl, ev.params.areaRng):
            result["GT_" + label] = sum(low <= x["area"] <= high for x in self.annotations)
        return dict(images=len(self.images), **result)


class AreaValidator(RTDETRValidator):
    def init_metrics(self, model):
        super().init_metrics(model)
        self.coco_boxes = CocoBoxes()

    def update_metrics(self, preds, batch):
        super().update_metrics(preds, batch)
        ids = batch["batch_idx"].cpu()
        boxes = batch["bboxes"].detach().float().cpu()
        for i, pred in enumerate(preds):
            self.coco_boxes.add(batch["ori_shape"][i], boxes[ids == i].tolist(),
                                pred[:100].float().cpu().tolist(), self.args.imgsz)

    def finalize_metrics(self):
        super().finalize_metrics()
        self.metrics.area_results = self.coco_boxes.evaluate()
