"""RTDETRValidator that keeps the evaluated model reachable and can collect predictions for per-scale metrics."""

import numpy as np

from ultralytics.models.rtdetr.val import RTDETRValidator


class SSGValidator(RTDETRValidator):
    collect = None  # list to append dict(box xywh normalized, score, gt xywh normalized, file, shape) per image

    def init_metrics(self, model):
        self.ssg_model = model  # AutoBackend or the model itself; its SSG heads hold the usage counters
        super().init_metrics(model)

    def update_metrics(self, preds, batch):
        super().update_metrics(preds, batch)
        if self.collect is not None:
            for si, pred in enumerate(preds):
                gt = batch["bboxes"][batch["batch_idx"] == si].cpu().numpy()
                p = pred.detach().cpu().numpy().astype(np.float64)
                xy = p[:, :4] / self.args.imgsz  # postprocess gives xyxy in input pixels
                xywh = np.concatenate([(xy[:, :2] + xy[:, 2:]) / 2, xy[:, 2:] - xy[:, :2]], 1)
                self.collect.append(dict(box=xywh, score=p[:, 4], gt=gt,
                                         file=batch["im_file"][si], shape=tuple(batch["ori_shape"][si])))
