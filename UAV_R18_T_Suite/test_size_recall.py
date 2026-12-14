"""Unit tests for per-size coverage, independent of the native AP calculation."""
import unittest

import torch

from .size_recall import SizeRecall


class SizeTests(unittest.TestCase):
    def test_bins_and_unique_matching(self):
        gt = torch.tensor([[5., 5, 6, 6], [24, 24, 8, 8], [61, 61, 16, 28], [100, 100, 32, 60]])
        pred = torch.tensor([[2., 2, 8, 8, .95, 0], [2, 2, 8, 8, .90, 0], [22, 20, 30, 28, .8, 0]])
        sizes = SizeRecall()
        sizes.add(gt, pred)
        rows = list(sizes.rows())
        self.assertEqual([r['instances'] for r in rows], [1] * 4)
        self.assertEqual([r['hits50'] for r in rows], [1, 1, 0, 0])
        self.assertEqual([r['hits75'] for r in rows], [1, 0, 0, 0])
        self.assertAlmostEqual(rows[1]['median_center_error_over_short_side_iou50'], .25)

    def test_limit_and_empty_bins(self):
        gt = torch.tensor([[5., 5, 6, 6]])
        pred = torch.zeros(11, 6)
        pred[10, :4] = torch.tensor([2., 2, 8, 8])
        sizes = SizeRecall()
        sizes.add(gt[:0], pred)
        sizes.add(gt, pred)
        sizes.add(gt, pred[:0])
        rows = list(sizes.rows())
        self.assertEqual(rows[0]['instances'], 2)
        self.assertEqual(rows[0]['recall50_top10'], 0)
        self.assertIsNone(rows[1]['recall75_top10'])
        self.assertIsNone(rows[0]['median_center_error_over_short_side_iou50'])


if __name__ == "__main__":
    unittest.main()
