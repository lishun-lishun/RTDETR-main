#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""FP64 algebraic invertibility, FGBG anti-confusion module fusion, & AuxHardBgSepLoss unit tests."""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
REPO_ROOT = HERE.parent
os.environ.setdefault("YOLO_CONFIG_DIR", str(REPO_ROOT / ".yolo"))
os.environ.setdefault("MPLCONFIGDIR", str(REPO_ROOT / ".yolo"))
for _fb in (
    str(HERE),
    str(REPO_ROOT),
    str(REPO_ROOT / ".pypkg"),
    r"E:\envs\my_env\Lib\site-packages",
    r"E:\envs\isaaclab\Lib\site-packages",
    r"E:\envs\RareCLIP\Lib\site-packages",
):
    if os.path.isdir(_fb) and _fb not in sys.path:
        sys.path.append(_fb)

import torch
from torch import nn
from torch.nn import functional as F

from Exp32_Spatial_Backbone.fgbg_backbone import (
    BgPrototypeSubtractor,
    CenterSurroundSuppressor,
    FreqOrientHaarTransition,
    LocalSingularityHaarTransition,
    SemGateHaarFoldTransition,
    compute_fgbg_hard_sep_loss,
)
from Exp32_Spatial_Backbone.spatial_ops import (
    PhaseRepDown,
    SpatialPreservingStem,
    haar,
    inverse_haar,
    phase_code,
    phases,
)


class TestSpatialAndFGBGOps(unittest.TestCase):
    def test_haar_and_phase_invertibility_fp64(self):
        x = torch.randn(2, 18, 16, 18, dtype=torch.float64)
        torch.testing.assert_close(inverse_haar(haar(x)), x, atol=1e-12, rtol=1e-12)
        torch.testing.assert_close(phase_code(phases(x)), F.pixel_unshuffle(x, 2), atol=0.0, rtol=0.0)
        torch.testing.assert_close(F.pixel_shuffle(phase_code(phases(x)), 2), x, atol=0.0, rtol=0.0)

    def test_sps_invertibility_and_fusion_fp64(self):
        m = SpatialPreservingStem().double().eval()
        x = torch.randn(2, 3, 64, 64, dtype=torch.float64, requires_grad=True)
        y = m(x)
        self.assertEqual(tuple(y.shape), (2, 64, 16, 16))
        torch.testing.assert_close(F.pixel_shuffle(y[:, :48], 4), x, rtol=0.0, atol=0.0)
        y.mean().backward()
        self.assertTrue(torch.isfinite(x.grad).all())

        m.train()
        m.switch_to_deploy()
        m.eval()
        with torch.no_grad():
            torch.testing.assert_close(m(x), y, atol=1e-12, rtol=1e-12)

    def test_phase_rep_down_odd_even_fp64(self):
        for h, w in [(16, 18), (17, 19), (16, 19), (19, 16)]:
            m = PhaseRepDown(nn.Conv2d(3, 6, 3, 2, 1, bias=False), nn.BatchNorm2d(6)).double()
            with torch.no_grad():
                m.phase_bn.weight.uniform_(-1.0, 1.0)
                m.phase_bn.bias.uniform_(-1.0, 1.0)
            for _ in range(3):
                m(torch.randn(2, 3, h, w, dtype=torch.float64)).mean().backward()
            m.eval()
            x = torch.randn(2, 3, h, w, dtype=torch.float64)
            with torch.no_grad():
                y = m(x)
                m.train()
                m.switch_to_deploy()
                m.switch_to_deploy()
                m.eval()
                torch.testing.assert_close(m(x), y, atol=1e-12, rtol=1e-12)

    def test_fgbg_submodules_fusion_fp64(self):
        f_p2 = torch.randn(2, 18, 32, 32, dtype=torch.float64)
        f_p3 = torch.randn(2, 36, 16, 16, dtype=torch.float64)
        f_p4 = torch.randn(2, 72, 8, 8, dtype=torch.float64)
        for mod, args in (
            (SemGateHaarFoldTransition(18, 36, 72).double(), (f_p2, f_p3, f_p4)),
            (LocalSingularityHaarTransition(18, 36).double(), (f_p2, f_p3, f_p4)),
            (FreqOrientHaarTransition(18, 36).double(), (f_p2, f_p3, f_p4)),
            (CenterSurroundSuppressor(36).double(), (f_p3,)),
            (BgPrototypeSubtractor(36).double(), (f_p3,)),
        ):
            mod.train()
            mod(*args).mean().backward()
            mod.eval()
            with torch.no_grad():
                y_ref = mod(*args)
                mod.train()
                mod.switch_to_deploy()
                mod.switch_to_deploy()
                mod.eval()
                torch.testing.assert_close(mod(*args), y_ref, atol=1e-12, rtol=1e-12)

    def test_aux_hard_bg_sep_loss_uses_ultralytics_bboxes(self):
        p3 = torch.randn(2, 36, 16, 16, dtype=torch.float32, requires_grad=True)
        batch = {
            "bboxes": torch.tensor([[0.25, 0.25, 0.12, 0.12], [0.70, 0.70, 0.10, 0.10]], dtype=torch.float32),
            "gt_groups": [1, 1],
        }
        loss = compute_fgbg_hard_sep_loss(p3, batch)
        self.assertGreater(loss.item(), 0.0)
        loss.backward()
        self.assertIsNotNone(p3.grad)
        self.assertGreater(p3.grad.abs().sum().item(), 0.0)


if __name__ == "__main__":
    unittest.main()
