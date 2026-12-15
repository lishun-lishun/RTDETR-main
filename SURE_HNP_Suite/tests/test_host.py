"""Integration regressions for this RT-DETR fork. Use a fresh scratch model on CPU."""

import unittest
from pathlib import Path

import numpy as np
import torch

from SURE_HNP_Suite.diagnostics import error_counts
from SURE_HNP_Suite.tools.host_smoke import batch, compare
from SURE_HNP_Suite.training import config_path, paired_model


class HostTests(unittest.TestCase):
    def test_original_and_identity_loss(self):
        base, sha = paired_model(config_path("E0"))
        identity, paired = paired_model(config_path("E1"))
        self.assertEqual(sha, paired)
        x = torch.rand(2, 3, 128, 128)
        with torch.no_grad():
            compare(base.eval()(x), identity.eval()(x))
        for m in (base, identity):
            m.train()
            torch.manual_seed(29)
            total, items = m(batch(x, 19))
            if m is base:
                native = total.detach()
                logs = items.detach()
                self.assertFalse(hasattr(m, "sure_last_metrics"))
                self.assertEqual(type(m.criterion.matcher).__name__, "HungarianMatcher")
            else:
                torch.testing.assert_close(items, logs, atol=0, rtol=0)
                torch.testing.assert_close(total, native + 0.1 * m.sure_last_metrics["probe"])
                self.assertEqual(type(m.criterion), type(base.criterion))
                self.assertEqual(type(m.criterion.matcher), type(base.criterion.matcher))
                self.assertEqual(len(items), 3)
                total.backward()
                self.assertGreater(m.model[6].probe.head.weight.grad.norm().item(), 0.0)
                self.assertIsNone(m.model[6].cache)

    def test_existing_cdg_when_installed(self):
        from ultralytics.nn import tasks

        if not hasattr(tasks, "cdg_loss_wrapper"):
            self.skipTest("CDG is not installed in this checkout")
        cfg = Path(__file__).resolve().parents[2] / "CDG_DETR_Suite/configs/generated/E7_CDG_DETR.yaml"
        m = tasks.RTDETRDetectionModel(str(cfg), nc=1, verbose=False).train()
        total, items = m(batch(torch.rand(2, 3, 128, 128), 19))
        self.assertTrue(torch.isfinite(total))
        self.assertEqual(items.shape, (3,))
        self.assertTrue(hasattr(m, "cdg_last_metrics"))
        self.assertFalse(hasattr(m, "sure_last_metrics"))
        total.backward()

    def test_diagnostics_exclusive_errors(self):
        gt = np.array([[0, 0, 10, 10], [20, 20, 24, 24]])
        pred = np.array(
            [
                [0, 0, 10, 10, 0.9],
                [0, 0, 10, 10, 0.8],
                [0, 0, 5, 5, 0.7],
                [25, 25, 30, 30, 0.6],
                [20, 20, 24, 24, 0.2],
            ]
        )
        counts, _ = error_counts(gt, pred)
        self.assertEqual(dict(counts), dict(tp=1, duplicate=1, localization=1, background=1, fp=3, fn=1))
