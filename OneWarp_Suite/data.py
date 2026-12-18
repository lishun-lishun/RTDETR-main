"""Training augmentation with one interpolation, as at evaluation.

Native RT-DETR training resizes the frame to 640x640 (bilinear) and then warps it again (bilinear) in
RandomPerspective. Evaluation only resizes, so evaluation images are sharper than anything seen in training and
small boxes come out too large (reports/psdn_g0_20261218/README.md).

Here the resize S and the random affine M are composed and the source frame is sampled once with M @ S. M, the
boxes, every random draw and all later transforms are those of the native pipeline; only pixel values differ.
The network input is still the stretched 640x640 frame, and nothing changes at evaluation or inference.
"""

import cv2
import numpy as np

from ultralytics.data.augment import Compose, RandomPerspective
from ultralytics.models.rtdetr.val import RTDETRDataset


def resize_matrix(src_hw, dst_hw):
    """Pixel-index map of cv2.resize: dst + 0.5 = (src + 0.5) * ratio."""
    ry, rx = dst_hw[0] / src_hw[0], dst_hw[1] / src_hw[1]
    return np.array([[rx, 0, 0.5 * rx - 0.5], [0, ry, 0.5 * ry - 0.5], [0, 0, 1]], dtype=np.float64)


class OneWarpPerspective(RandomPerspective):
    """RandomPerspective that draws M exactly as the parent does but samples the source frame."""

    def __call__(self, labels):
        self.source = labels.pop("source")
        try:
            return super().__call__(labels)
        finally:
            self.source = None

    def affine_transform(self, img, border):
        if tuple(border) != (0, 0) or self.perspective:
            raise ValueError("OneWarp supports plain affine augmentation without mosaic")
        _, M, s = super().affine_transform(img, border)  # draws the random numbers and builds M; its blank output is unused
        full = M.astype(np.float64) @ resize_matrix(self.source.shape[:2], img.shape[:2])
        out = cv2.warpAffine(self.source, full[:2], dsize=self.size, flags=cv2.INTER_LINEAR, borderValue=(114, 114, 114))
        return out, M, s


class OneWarpDataset(RTDETRDataset):
    """RTDETRDataset whose training images are interpolated once. Use it for training only."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.rect or any(im is not None for im in self.ims):
            raise ValueError("OneWarpDataset needs uncached, non-rect training")

    def build_transforms(self, hyp=None):
        if not self.augment:
            raise ValueError("OneWarpDataset is for training only")
        if hyp.mosaic or hyp.mixup or hyp.copy_paste or hyp.perspective:
            raise ValueError("OneWarp requires mosaic, mixup, copy_paste and perspective to be 0")
        out = super().build_transforms(hyp)
        n = 0
        for t in walk(out):
            if type(t) is RandomPerspective:
                t.__class__ = OneWarpPerspective  # same parameters, same position in the pipeline
                n += 1
        if n != 1:
            raise RuntimeError(f"Expected one RandomPerspective, found {n}")
        return out

    def load_image(self, i, rect_mode=False):
        """Return the source frame, its shape and the 640 shape the labels refer to."""
        fn = self.npy_files[i]
        im = np.load(fn) if fn.exists() else cv2.imread(self.im_files[i])
        if im is None:
            raise FileNotFoundError(f"Image Not Found {self.im_files[i]}")
        return im, im.shape[:2], (self.imgsz, self.imgsz)

    def get_image_and_label(self, index):
        label = super().get_image_and_label(index)
        label["source"] = label["img"]
        label["img"] = np.zeros((*label["resized_shape"], 3), np.uint8)  # stand-in: only its shape is used
        return label


def walk(t):
    if isinstance(t, Compose):
        for c in t.transforms:
            yield from walk(c)
    else:
        yield t
