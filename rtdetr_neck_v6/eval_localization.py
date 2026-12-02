"""Compare final-box coverage and top-score localization on the validation split."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ultralytics import RTDETR
from ultralytics.models.rtdetr.val import RTDETRValidator
from ultralytics.utils.metrics import box_iou
from ultralytics.utils.ops import xywh2xyxy


class LocalizationValidator(RTDETRValidator):
    def init_metrics(self, model):
        super().init_metrics(model)
        self.coverage = {
            group: {"images": 0, "any_75": 0, "first_75": 0, "any_85": 0, "first_85": 0}
            for group in ("short_lt16", "short_ge16")
        }

    def update_metrics(self, preds, batch):
        super().update_metrics(preds, batch)
        for img, detections in enumerate(preds):
            select = batch["batch_idx"] == img
            targets = batch["bboxes"][select]
            if len(targets) != 1:
                continue
            box = targets * self.args.imgsz
            group = "short_lt16" if box[0, 2:].min().item() < 16 else "short_ge16"
            counts = self.coverage[group]
            counts["images"] += 1
            if len(detections):
                # RTDETRValidator orders detections by descending confidence.
                ious = box_iou(xywh2xyxy(box).float(), detections[:, :4].float())[0]
                matching = detections[:, 5] == batch["cls"][select].item()
                best, first = (ious * matching).max().item(), (ious[0] * matching[0]).item()
                for level in (75, 85):
                    counts[f"any_{level}"] += int(best >= level / 100)
                    counts[f"first_{level}"] += int(first >= level / 100)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", nargs="+", required=True, type=Path)
    parser.add_argument("--data", default="dataset/DUT-Anti-UAV.yaml")
    parser.add_argument("--device", default="0")
    parser.add_argument("--batch", type=int, default=8)
    args = parser.parse_args()
    for path in args.weights:
        detector = RTDETR(str(path))
        validator = LocalizationValidator(args=dict(task="detect", mode="val", split="val", imgsz=640,
                                                   data=args.data, device=args.device, batch=args.batch,
                                                   half=False, workers=0, plots=False, verbose=False))
        validator(model=detector.model)
        box = validator.metrics.box
        print(json.dumps(dict(weights=str(path), split="val", ap50=box.map50, ap75=box.map75,
                              ap50_95=box.map, single_target_coverage=validator.coverage)), flush=True)


if __name__ == "__main__":
    main()
