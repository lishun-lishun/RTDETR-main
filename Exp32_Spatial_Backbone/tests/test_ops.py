#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""FP64 algebraic invertibility & deploy-fusion equivalence unit tests for `Exp32_Spatial_Backbone.spatial_ops`."""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
REPO_ROOT = HERE.parent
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

from spatial_ops import (
    PhaseRepDown,
    SpatialPreservingStem,
    haar,
    inverse_haar,
    phase_code,
    phases,
)


class TestSpatialOps(unittest.TestCase):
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

        # Also verify `switch_to_deploy()` works safely even if module was left in `train()` mode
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
                # Test safe fusion from train() mode (simulating Ultralytics AutoBackend order)
                m.train()
                m.switch_to_deploy()
                m.switch_to_deploy()  # idempotency
                m.eval()
                torch.testing.assert_close(m(x), y, atol=1e-12, rtol=1e-12)


if __name__ == "__main__":
    unittest.main()
