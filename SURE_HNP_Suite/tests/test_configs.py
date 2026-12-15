import unittest
from pathlib import Path

import yaml

from SURE_HNP_Suite.tools.generate import generate
from SURE_HNP_Suite.tools.install import patch

P = Path(__file__).resolve().parents[1]


class Tests(unittest.TestCase):
    def test_graph(self):
        base = yaml.safe_load((P / "configs/native_r18_reference.yaml").read_bytes())
        cfgs = generate(base)
        self.assertEqual(len(cfgs), 14)
        self.assertEqual(cfgs["E0_R18_Baseline"], base)
        for k, c in cfgs.items():
            self.assertEqual(c, yaml.safe_load((P / "configs/generated" / f"{k}.yaml").read_bytes()))
            rows = c["backbone"] + c["head"]
            self.assertEqual(len(rows), 27 if k.startswith("E0_") else 28)
            for i, (f, n, m, a) in enumerate(rows):
                for j in f if isinstance(f, list) else [f]:
                    self.assertTrue(i == 0 and j == -1 or 0 <= (j if j >= 0 else i + j) < i)
            if not k.startswith("E0_"):
                self.assertEqual(rows[6][2], "SureTap" if k.startswith("E1_") else "SureHNP")
                self.assertEqual(rows[18][0], 6)
                self.assertEqual(rows[-1][0], [20, 23, 26])
                self.assertEqual(rows[-1][3], base["head"][-1][3])
                self.assertEqual(rows[7][0], -1)
                # Host head reads y[j] directly; all decoder sources must be explicitly saved.
                saved = {
                    j % i
                    for i, (f, n, m, a) in enumerate(rows)
                    for j in (f if isinstance(f, list) else [f])
                    if j != -1
                }
                self.assertTrue(set(rows[-1][0]) <= saved)

    def test_drift(self):
        base = yaml.safe_load((P / "configs/native_r18_reference.yaml").read_bytes())
        base["head"][-1][3][-1] = 6
        self.assertRaises(ValueError, generate, base)

    def test_patch(self):
        s = """class RTDETRDetectionModel(DetectionModel):\n    def loss(self, batch, preds=None):\n        return 1\ndef parse_model():\n    for i in range(3):\n        if m in (Classify, Conv, ConvTranspose, GhostConv, Other):\n            pass\n        else:\n            pass\n"""
        out = patch(s)
        self.assertEqual(patch(out), out)
        self.assertIn("@sure_loss_wrapper", out)
        compile(out, "fixture", "exec")
        self.assertRaises(ValueError, patch, s.replace("preds=None", "xyz=None"))


if __name__ == "__main__":
    unittest.main()
