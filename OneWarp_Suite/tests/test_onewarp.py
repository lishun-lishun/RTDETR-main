"""python -m unittest OneWarp_Suite.tests.test_onewarp -v   (CPU, synthetic images in a temporary folder)"""

import random
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from OneWarp_Suite.data import OneWarpDataset, OneWarpPerspective, resize_matrix, walk  # noqa: E402
from OneWarp_Suite.specs import EXPERIMENTS, PAIRS  # noqa: E402
from OneWarp_Suite.tools.evaluate import decide  # noqa: E402
from UAV_Scratch_8_Suite.train_single_exp import recipe  # noqa: E402
from ultralytics.data.augment import RandomPerspective  # noqa: E402
from ultralytics.models.rtdetr.val import RTDETRDataset  # noqa: E402
from ultralytics.utils import DEFAULT_CFG_DICT, IterableSimpleNamespace  # noqa: E402

SIZES = [(1080, 1920), (720, 1280), (360, 640), (640, 640), (409, 615), (500, 281)]


def scene(h, w, seed=0):
    rng = np.random.default_rng(seed)
    im = cv2.resize(rng.integers(60, 200, (9, 16, 3), np.uint8), (w, h), interpolation=cv2.INTER_CUBIC)
    cv2.rectangle(im, (int(w * .40), int(h * .45)), (int(w * .46) - 1, int(h * .52) - 1), (10, 10, 10), -1)
    return im


def hyp(**kw):
    return IterableSimpleNamespace(**{**DEFAULT_CFG_DICT, **recipe(), **kw})


class OneWarpTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        (root / "images/train").mkdir(parents=True)
        (root / "labels/train").mkdir(parents=True)
        for k, (h, w) in enumerate(SIZES):
            cv2.imwrite(str(root / f"images/train/{k}.png"), scene(h, w, k))
            (root / f"labels/train/{k}.txt").write_text("0 0.43 0.485 0.06 0.07\n")
        cls.kw = dict(img_path=str(root / "images/train"), imgsz=640, batch_size=2, rect=False, cache=None, prefix="",
                      data=dict(names={0: "uav"}, nc=1))
        cls.old = RTDETRDataset(augment=True, hyp=hyp(), **cls.kw)
        cls.new = OneWarpDataset(augment=True, hyp=hyp(), **cls.kw)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def item(self, ds, i, seed):
        random.seed(seed), np.random.seed(seed), torch.manual_seed(seed)
        out = ds[i]
        return out, (random.random(), np.random.rand(), torch.rand(1).item())

    def test_identity_is_the_evaluation_resize(self):
        for h, w in SIZES:
            im = scene(h, w)
            a = cv2.resize(im, (640, 640), interpolation=cv2.INTER_LINEAR).astype(int)
            b = cv2.warpAffine(im, resize_matrix((h, w), (640, 640))[:2], (640, 640), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REPLICATE).astype(int)
            self.assertLessEqual(np.abs(a - b).max(), 1, (h, w))  # one grey level: rounding only

    def test_same_boxes_rng_and_keys(self):
        for i in range(len(SIZES)):
            for seed in range(8):
                (a, ra), (b, rb) = self.item(self.old, i, seed), self.item(self.new, i, seed)
                self.assertEqual(ra, rb)
                self.assertEqual(list(a), list(b))
                self.assertTrue(torch.equal(a["bboxes"], b["bboxes"]))
                self.assertTrue(torch.equal(a["cls"], b["cls"]))
                self.assertEqual((a["img"].shape, a["img"].dtype, a["ori_shape"], a["resized_shape"]),
                                 (b["img"].shape, b["img"].dtype, b["ori_shape"], b["resized_shape"]))

    def test_geometry_follows_the_matrix(self):
        """Centroid of a blob, in both pipelines, against the position given by M."""
        gy, gx = np.mgrid[:640, :640]
        for h, w in SIZES:
            yy, xx = np.mgrid[:h, :w].astype(np.float64)
            for seed in range(6):
                cx, cy = np.random.default_rng(seed).uniform(0.35, 0.65, 2) * (w, h)
                blob = 200 * np.exp(-(((xx - cx) / (6 * w / 640)) ** 2 + ((yy - cy) / (6 * h / 640)) ** 2) / 2)
                src = np.repeat(np.rint(blob).astype(np.uint8)[..., None], 3, 2)
                small = cv2.resize(src, (640, 640), interpolation=cv2.INTER_LINEAR)
                for cls in (RandomPerspective, OneWarpPerspective):
                    t = cls(degrees=0.0, translate=0.1, scale=0.5, shear=0.0, perspective=0.0)
                    t.size, t.source = (640, 640), src
                    random.seed(seed)
                    img, M, s = t.affine_transform(small, (0, 0))
                    x, y, _ = M @ resize_matrix((h, w), (640, 640)) @ [cx, cy, 1]
                    o = img[..., 0] * ((gx - x) ** 2 + (gy - y) ** 2 < (30 * s) ** 2)
                    err = max(abs((o * gx).sum() / o.sum() - x), abs((o * gy).sum() / o.sum() - y))
                    self.assertLess(err, 0.05, (cls.__name__, h, w, seed))

    def test_native_640_source_is_unchanged(self):
        i = SIZES.index((640, 640))  # no resize exists, so both pipelines interpolate once and must agree exactly
        for seed in range(4):
            self.assertTrue(torch.equal(self.item(self.old, i, seed)[0]["img"], self.item(self.new, i, seed)[0]["img"]))

    def test_wiring_and_guards(self):
        kinds = lambda d: [type(t) for t in walk(d.transforms) if isinstance(t, RandomPerspective)]
        self.assertEqual((kinds(self.old), kinds(self.new)), ([RandomPerspective], [OneWarpPerspective]))
        for bad in (dict(mosaic=1.0), dict(mixup=0.1), dict(copy_paste=0.1), dict(perspective=1e-4)):
            with self.assertRaises(ValueError):
                OneWarpDataset(augment=True, hyp=hyp(**bad), **self.kw)
        with self.assertRaises(ValueError):
            OneWarpDataset(augment=False, hyp=hyp(), **self.kw)

    def test_pairs_and_decision(self):
        for a, b in PAIRS:
            self.assertEqual(EXPERIMENTS[a]["seed"], EXPERIMENTS[b]["seed"])
            self.assertEqual((EXPERIMENTS[a]["one_warp"], EXPERIMENTS[b]["one_warp"]), (False, True))
        res = {n: dict(native=dict(ap5095=65.0), filter=dict(ap5095=65.9)) for n in EXPERIMENTS}
        self.assertTrue(decide(res)["adopt"].startswith("A"))
        for _, b in PAIRS:
            res[b]["native"]["ap5095"] = 66.2
        self.assertTrue(decide(res)["adopt"].startswith("B"))


if __name__ == "__main__":
    unittest.main()
