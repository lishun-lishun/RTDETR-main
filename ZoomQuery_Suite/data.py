"""Dataset and validator that carry the original-resolution frame and its exact map to the 640 input.

For every sample the pipeline records T (3x3), mapping original-frame pixels to the augmented 640 input:
    T = Flip_h @ Flip_v @ M_affine @ D_stretch
in continuous pixel coordinates, the same convention the label transforms use. The 640 image, its labels
and the random-number streams are identical to the native RTDETRDataset (checked by the unit tests), so a
ZoomQuery run sees exactly the same augmentations as its paired E0 run.

Only the transforms of the locked recipe are mirrored: stretch resize, RandomPerspective, RandomHSV and
RandomFlip. Mosaic, MixUp and CopyPaste are 0 in anti_detr_default. If albumentations is installed, its
rare (p=0.01) blur / gray / CLAHE steps act on the 640 image only.
"""

import random

import cv2
import numpy as np
import torch

from ultralytics.data.augment import Compose, Format, RandomFlip, RandomHSV, RandomPerspective
from ultralytics.models.rtdetr.val import RTDETRDataset, RTDETRValidator

from .core import CTX


class _RecordingPerspective(RandomPerspective):
    """RandomPerspective that also composes its affine matrix into labels['zq_T']."""

    def affine_transform(self, img, border):
        img, M, s = super().affine_transform(img, border)
        self._zq_M = M
        return img, M, s

    def __call__(self, labels):
        T = labels.get("zq_T")
        labels = super().__call__(labels)
        if T is not None:
            labels["zq_T"] = self._zq_M @ T
        return labels


class _RecordingFlip(RandomFlip):
    """RandomFlip that records whether it flipped, without changing the random stream."""

    def __call__(self, labels):
        state = random.getstate()
        flip = random.random() < self.p  # the native call draws exactly one number, in either direction
        random.setstate(state)
        h, w = labels["img"].shape[:2]
        labels = super().__call__(labels)
        if flip and "zq_T" in labels:
            F = np.eye(3)
            if self.direction == "horizontal":
                F[0, 0], F[0, 2] = -1.0, w
            else:
                F[1, 1], F[1, 2] = -1.0, h
            labels["zq_T"] = F @ labels["zq_T"]
        return labels


def _hsv(img, r):
    hue, sat, val = cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2HSV))
    x = np.arange(0, 256, dtype=r.dtype)
    lut_hue = ((x * r[0]) % 180).astype(img.dtype)
    lut_sat = np.clip(x * r[1], 0, 255).astype(img.dtype)
    lut_val = np.clip(x * r[2], 0, 255).astype(img.dtype)
    im_hsv = cv2.merge((cv2.LUT(hue, lut_hue), cv2.LUT(sat, lut_sat), cv2.LUT(val, lut_val)))
    cv2.cvtColor(im_hsv, cv2.COLOR_HSV2BGR, dst=img)


class _RecordingHSV(RandomHSV):
    """RandomHSV that applies the same random gains to the original frame (same single draw as native)."""

    def __call__(self, labels):
        native = labels.get("zq_native")
        if native is None:
            return super().__call__(labels)
        if self.hgain or self.sgain or self.vgain:
            r = np.random.uniform(-1, 1, 3) * [self.hgain, self.sgain, self.vgain] + 1
            _hsv(labels["img"], r)
            _hsv(native, r)
        return labels


class _Finalize:
    """Last step before Format: original frame to an RGB CHW uint8 tensor, T to float32."""

    def __call__(self, labels):
        native = labels.pop("zq_native")
        labels["zq_native"] = torch.from_numpy(np.ascontiguousarray(native[:, :, ::-1].transpose(2, 0, 1)))
        labels["zq_T"] = torch.from_numpy(np.asarray(labels.pop("zq_T"), dtype=np.float32))
        return labels


_SWAP = ((RandomPerspective, _RecordingPerspective), (RandomFlip, _RecordingFlip), (RandomHSV, _RecordingHSV))


def _patch(t, seen):
    if id(t) in seen:
        return
    seen.add(id(t))
    for native, recording in _SWAP:
        if type(t) is native:
            t.__class__ = recording
    for child in getattr(t, "transforms", []) or []:
        _patch(child, seen)
    pre = getattr(t, "pre_transform", None)
    if pre is not None:
        _patch(pre, seen)


class ZoomDataset(RTDETRDataset):
    """RTDETRDataset that also returns `zq_native` (3,H,W uint8 RGB) and `zq_T` (3,3) per sample."""

    def __init__(self, *args, zoom_native=True, **kwargs):
        self.zoom_native = bool(zoom_native)
        self._zq_native = None
        super().__init__(*args, **kwargs)

    def build_transforms(self, hyp=None):
        transforms = super().build_transforms(hyp)
        if self.zoom_native:
            if not isinstance(transforms.transforms[-1], Format):
                raise RuntimeError("Expected Format as the last transform")
            _patch(transforms, set())
            transforms.transforms.insert(len(transforms.transforms) - 1, _Finalize())
            if self.augment and (hyp.degrees or hyp.shear or hyp.perspective or hyp.mosaic or hyp.mixup):
                # T stays exact for any affine, but mosaic / mixup combine several frames
                if hyp.mosaic or hyp.mixup:
                    raise ValueError("ZoomQuery needs mosaic=0 and mixup=0")
        return transforms

    def load_image(self, i, rect_mode=False):
        """Same pixels and buffering as BaseDataset.load_image; also keeps the decoded original frame."""
        if not self.zoom_native:
            return super().load_image(i, rect_mode)
        if rect_mode:
            raise ValueError("RT-DETR stretches images; rect_mode is not supported")
        f = self.im_files[i]
        native = cv2.imread(f)  # BGR
        if native is None:
            raise FileNotFoundError(f"Image Not Found {f}")
        self._zq_native = native
        if self.ims[i] is not None:
            return self.ims[i], self.im_hw0[i], self.im_hw[i]
        h0, w0 = native.shape[:2]
        im = native
        if not (h0 == w0 == self.imgsz):
            im = cv2.resize(native, (self.imgsz, self.imgsz), interpolation=cv2.INTER_LINEAR)
        if self.augment:
            self.ims[i], self.im_hw0[i], self.im_hw[i] = im, (h0, w0), im.shape[:2]
            self.buffer.append(i)
            if len(self.buffer) >= self.max_buffer_length:
                j = self.buffer.pop(0)
                self.ims[j], self.im_hw0[j], self.im_hw[j] = None, None, None
        return im, (h0, w0), im.shape[:2]

    def get_image_and_label(self, index):
        label = super().get_image_and_label(index)
        if self.zoom_native:
            native = self._zq_native
            self._zq_native = None
            if label["img"] is native:  # an imgsz x imgsz original: keep the two buffers separate
                native = native.copy()
            h0, w0 = native.shape[:2]
            h, w = label["img"].shape[:2]
            label["zq_native"] = native
            label["zq_T"] = np.diag([w / w0, h / h0, 1.0])
        return label


def set_context(batch, device, source):
    """Publish the zoom evidence of a preprocessed batch for the next head forward."""
    if source == "native":
        if "zq_native" not in batch:
            raise RuntimeError("ZoomQuery(native) needs a ZoomDataset batch")
        images = [x.to(device, non_blocking=True) for x in batch["zq_native"]]
        T = torch.stack(list(batch["zq_T"])).to(device)
    else:  # the 640 input itself: same module, no extra pixels
        images = list(batch["img"])
        T = torch.eye(3, device=batch["img"].device).expand(len(images), 3, 3).contiguous()
    CTX.set(images, T, scale=255.0 if source == "native" else 1.0)


class ZoomValidator(RTDETRValidator):
    """RTDETRValidator that feeds the zoom evidence and can optionally collect predictions."""

    zoom_source = None  # 'native', 'input' or None (native E0 model)
    collect = None  # list to append (pred xyxy normalized, conf, gt xywh normalized) per image

    def build_dataset(self, img_path, mode="val", batch=None):
        return ZoomDataset(img_path=img_path, imgsz=self.args.imgsz, batch_size=batch, augment=False,
                           hyp=self.args, rect=False, cache=self.args.cache or None,
                           prefix=f"{mode}: ", data=self.data, zoom_native=self.zoom_source == "native")

    def init_metrics(self, model):
        self.zq_model = model  # keeps the evaluated model reachable for its zoom counters
        super().init_metrics(model)

    def preprocess(self, batch):
        CTX.clear()
        batch = super().preprocess(batch)
        if self.zoom_source:
            set_context(batch, self.device, self.zoom_source)
        return batch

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
