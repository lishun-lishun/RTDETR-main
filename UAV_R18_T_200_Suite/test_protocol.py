"""Boundary, selection, metrics, and reporting regression tests. No formal jobs or test data."""
import contextlib
import io
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from .protocol import NAMES, WEIGHTS, check_sources, read_rows, selected, settings
from .report import convergence, retention, stages
from .train import ValidationLog


def example(delta=0):
    rows = []
    for e in range(1, 201):
        ap = e / 400 + (delta if e <= 150 else -delta)
        rows.append(dict(epoch=e, AP50_95=ap, AP50=ap + 0.2, AP75=ap + 0.1, fitness=ap + 0.02,
                         Precision=0.9, Recall=0.85, seconds=1))
    return rows


class ComparisonTests(unittest.TestCase):
    def test_locked(self):
        check_sources()
        cfg = settings()
        for k, value in dict(epochs=200, batch=8, gradient_accumulation=1, amp=False, resume=False,
                             pretrained=False, patience=0, lr0=1e-4, lrf=1.0, warmup_epochs=2000,
                             momentum=0.9, warmup_bias_lr=0.0, seed=0, mosaic=0.0, imgsz=640).items():
            self.assertEqual(cfg[k], value)

    def test_milestones_and_window(self):
        data = {key: example() for key in NAMES}
        points, peaks, windows = stages(data)
        self.assertEqual([p["epoch"] for p in points if p["model"] == "T8"], [50, 100, 150, 200])
        self.assertEqual(len(peaks), 3 * 4 * 2 * 6)
        self.assertEqual([r["epoch"] for r in peaks if r["scope"] == "stage" and r["model"] == "T1"
                          and r["maximized"] == "AP75"], [50, 100, 150, 200])
        self.assertEqual(windows[-1]["first"], 181)
        self.assertAlmostEqual(windows[-1]["AP50_95_mean"], 190.5 / 400)
        self.assertAlmostEqual(windows[-1]["AP50_95_std"], math.sqrt(399 / 12) / 400)

    def test_same_target_and_reversal(self):
        a, b = convergence({"R18": example(), "T1": example(0.02)})
        self.assertLess(b["first_5epoch_mean_at_target"], a["first_5epoch_mean_at_target"])
        self.assertAlmostEqual(b["mean20_delta150_pp"], 2)
        self.assertAlmostEqual(b["mean20_delta200_pp"], -2)
        self.assertEqual(retention(b["mean20_delta150_pp"], b["mean20_delta200_pp"]), "前期领先未保持")

    def test_checkpoint_ties_cutoff_and_late_improvement(self):
        for final_improvement in [False, True]:
            with tempfile.TemporaryDirectory() as path:
                root = Path(path)
                (root / "weights").mkdir()
                live = root / "weights/best.pt"
                callback = ValidationLog(root, False)
                trainer = SimpleNamespace(stop=False, best=live, best_fitness=-1, epochs=200)
                rows = []
                for e in range(1, 201):
                    # Raw AP peaks at 99. Native fitness ties at 120 and 150.
                    ap, ap50 = (0.6, 0.8)
                    if e == 99:
                        ap = 0.61
                    if e in (120, 150):
                        ap50 = 0.95
                    if final_improvement and e == 151:
                        ap = 0.62
                    trainer.epoch = e - 1
                    trainer.fitness = round(.1 * ap50 + .9 * ap, 5)
                    trainer.validator = SimpleNamespace(metrics=SimpleNamespace(box=SimpleNamespace(
                        mp=.9, mr=.9, map50=ap50, map75=.7, map=ap)))
                    rows.append(dict(epoch=e, fitness=trainer.fitness))
                    if trainer.fitness >= trainer.best_fitness:
                        trainer.best_fitness = trainer.fitness
                        live.write_text(str(e))
                    callback.begin(trainer)
                    callback.record(trainer)
                self.assertEqual((live.parent / WEIGHTS[0]).read_text(), "150")
                expected = 151 if final_improvement else 150
                self.assertEqual(live.read_text(), str(expected))
                self.assertEqual(list(selected(rows).values()), [150, expected, 200])
                self.assertEqual(len(read_rows(root / "validation.csv", 200)), 200)

    def test_bad_history_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "results.csv"
            for text in ("epoch,x\n1,2\n1,3\n", "epoch,x\n1,2\n2,nan\n", "epoch,x\n1,0\n"):
                path.write_text(text)
                with self.assertRaises(ValueError):
                    read_rows(path, 2)

    def test_coco_original_pixels_and_empty_bins(self):
        from ultralytics import RTDETR  # noqa: F401
        from .metrics import CocoBoxes
        coco = CocoBoxes()
        with contextlib.redirect_stdout(io.StringIO()):
            # A 1/32 normalized square in a 640 input spans 20px there.
            # The original 1280 square image makes it a 40px medium instance.
            coco.add((1280, 1280), [[.5, .5, 1/32, 1/32]], [[310, 310, 330, 330, .9, 0]], 640)
            result = coco.evaluate()
            self.assertAlmostEqual(result["AP_medium"], 1)
            self.assertIsNone(result["AP_small"])
            self.assertIsNone(result["AP_large"])
            coco = CocoBoxes()
            for side in (16, 48, 128):
                half = side / 2
                coco.add((640, 640), [[.5, .5, side/640, side/640]],
                         [[320-half, 320-half, 320+half, 320+half, .9, 0]], 640)
            metrics = coco.evaluate()
        for k in ("AP_small", "AP_medium", "AP_large", "COCO_AP50_95", "COCO_AP75"):
            self.assertAlmostEqual(metrics[k], 1)


if __name__ == "__main__":
    unittest.main()
