"""A probe is an offline diagnostic. Verify GT alignment, ties and mode ordering."""

import json
import tempfile
import unittest
from pathlib import Path

import torch

from SURE_HNP_Suite.modules.sure_core import MODES, SureHNP
from SURE_HNP_Suite.proxy import compare_proxy, probe_rows
from SURE_HNP_Suite.tools.generate import SETTINGS


class ProxyTests(unittest.TestCase):
    def test_collision_and_empty_image(self):
        tap = SureHNP(4, 4, use_utility=True).eval()
        x = torch.rand(2, 4, 9, 9)
        batch = dict(
            bboxes=torch.tensor([[0.9, 0.9, 0.05, 0.06], [0.1, 0.1, 0.01, 0.01], [0.91, 0.91, 0.02, 0.02]]),
            batch_idx=torch.tensor([0, 0, 0]),
        )
        before = tap(x)
        a, b = probe_rows(tap, x, batch, SETTINGS)
        torch.testing.assert_close(before, tap(x), rtol=0, atol=0)
        self.assertEqual([i["gt_index"] for i in a["targets"]], [1])
        self.assertEqual(b["targets"], [])
        self.assertEqual(len(b["negative_yx"]), 16)
        self.assertAlmostEqual(sum(a["targets"][0]["q"]), 1.0, places=6)
        self.assertIsNone(tap.cache)

    def test_mode_order_and_undefined_agreement(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for i, mode in enumerate((*MODES, "learned")):
                (root / mode).mkdir()
                row = dict(
                    image="test",
                    gt_xyxy=[[0, 0, 10, 10]],
                    pred_xyxy_score=[[0, 0, (i + 1) * 2, 10, 0.9]],
                    probe=dict(
                        targets=[dict(gt_index=0, q=[0.1, 0.2, 0.3, 0.4], confidence=1.0)],
                        grid_hw=[3, 3],
                        negative_yx=[[1, 1], [2, 1]],
                    ),
                )
                (root / mode / "predictions.jsonl").write_text((json.dumps(row) + "\n") * 2, encoding="utf-8")
            r = compare_proxy(root)
            self.assertAlmostEqual(r["within_gt_pearson_q_vs_best_iou_top10"], 1)
            self.assertEqual(r["winner_agreement"], 1)
            self.assertEqual(r["border_fraction"], 0.5)
            for mode in MODES:
                row["pred_xyxy_score"] = []
                (root / mode / "predictions.jsonl").write_text((json.dumps(row) + "\n") * 2, encoding="utf-8")
            r = compare_proxy(root)
            self.assertIsNone(r["within_gt_pearson_q_vs_best_iou_top10"])
            self.assertIsNone(r["winner_agreement"])
