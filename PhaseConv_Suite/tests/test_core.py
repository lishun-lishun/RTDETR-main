"""python -m unittest PhaseConv_Suite.tests.test_core -v   (tensors on the CPU; the AMP test uses CUDA when PHASECONV_CUDA=1)"""

import copy
import io
import os
import sys
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from PhaseConv_Suite import core  # noqa: E402
from PhaseFDR_Suite.tests.test_phase_fdr import SIZE, batch, native, overlapping_targets  # noqa: E402

SHARED, PHASE, ALL = dict(front="shared"), dict(front="phase", merge="odd"), dict(front="phase_all", merge="odd")
FULL = dict(PHASE, slim=True, tdn=True, fdr=True, lqe=True)


def build(cfg, seed=0):
    m = native(seed)
    core.attach(m, cfg, seed)
    return m


def randomize(m):
    """Move Wo away from We and P away from zero, as training does."""
    g = torch.Generator().manual_seed(5)
    with torch.no_grad():
        for n, p in m.named_parameters():
            if n.endswith(".odd") or "phase_out" in n:
                p.add_(0.02 * torch.randn(p.shape, generator=g))
    return m


class OperatorTest(unittest.TestCase):
    def setUp(self):
        self.layer = build(ALL).model[4].blocks[0].branch2a.eval()
        self.x = torch.rand(6, 64, 20, 20)

    def test_special_cases(self):
        m, x = self.layer, self.x
        c = lambda t: F.conv2d(t, m.conv.weight, None, 1, 1)
        self.assertTrue(torch.allclose(m.mix(x), c(x), atol=1e-5))  # Wo = We: separate phases
        m.odd.data.zero_()
        mean = c((x[:3] + x[3:]) / 2)
        self.assertTrue(torch.allclose(m.mix(x), torch.cat([mean, mean]), atol=1e-5))  # Wo = 0: average, then convolve

    def test_exchange(self):
        m, x = self.layer, self.x
        m.odd.data.normal_()
        swap = lambda t: torch.cat(t.chunk(2)[::-1])
        self.assertTrue(torch.allclose(m(swap(x)), swap(m(x)), atol=1e-5))


class ModelTest(unittest.TestCase):
    def test_starts_as_the_average_of_two_phases(self):
        x = torch.rand(2, 3, SIZE, SIZE)
        ref = native().eval()
        with torch.no_grad():
            front = lambda z: torch.nn.Sequential(*ref.model[:6])(z)
            want = (front(x) + front(F.pad(x, (1, 0, 1, 0), mode="replicate")[:, :, :SIZE, :SIZE])) / 2
            for cfg in (SHARED, dict(SHARED, merge="odd"), PHASE, ALL):
                m = build(cfg).eval()
                got = torch.nn.Sequential(*m.model[:6])(x)
                self.assertTrue(torch.allclose(got, want, atol=2e-4), (got - want).abs().max())
                self.assertEqual(m(x)[0].shape, (2, 300, 5))

    def test_native_weights_and_random_stream(self):
        torch.random.default_generator.manual_seed(3)
        a = native(3)
        after = torch.rand(1)
        for cfg in (SHARED, PHASE, FULL):
            b = native(3)
            core.attach(b, cfg, 3)
            self.assertEqual(torch.rand(1), after)
            s = b.state_dict()
            self.assertTrue(all(torch.equal(v, s[k]) for k, v in a.state_dict().items() if k in s))

    def test_gradients(self):
        for cfg in (dict(slim=True), SHARED, PHASE, ALL, FULL):
            m = build(cfg)
            b = overlapping_targets(m, batch(), (1, 2))
            m.train()
            m.loss(b)[0].backward()
            missing = [n for n, p in m.named_parameters() if p.grad is None or not torch.isfinite(p.grad).all()]
            self.assertEqual(missing, [])
            if str(cfg.get("front")).startswith("phase"):
                self.assertEqual(sum(isinstance(q, core.PhaseConvNorm) for q in m.modules()), 5 if cfg["front"] == "phase" else 12)
                self.assertTrue(all(p.grad.abs().sum() > 0 for n, p in m.named_parameters() if n.endswith(".odd") or "phase_out" in n))

    def test_fuse_and_checkpoint(self):
        x = torch.rand(1, 3, SIZE, SIZE)
        for cfg in (SHARED, PHASE, ALL, FULL):
            m = randomize(build(cfg))
            m.train()
            with torch.no_grad():  # give BN statistics of its own
                for _ in range(2):
                    torch.nn.Sequential(*m.model[:6])(torch.rand(4, 3, 160, 160))
            m.eval()
            f = io.BytesIO()
            torch.save(dict(model=copy.deepcopy(m).half()), f)
            f.seek(0)
            r = torch.load(f, weights_only=False)["model"].float()
            self.assertEqual(r.front_cfg, m.front_cfg)
            front = lambda n: torch.nn.Sequential(*n.model[:6])(x)
            with torch.no_grad():
                a = front(m)
                self.assertLess((front(r) - a).abs().max().item(), 0.05 * a.abs().max().item())
                m.fuse(verbose=False)
                self.assertFalse(any(hasattr(q, "norm") for q in m.model[:6].modules() if isinstance(q, core.ConvNormLayer)))
                self.assertLess((front(m) - a).abs().max().item(), 1e-3 * a.abs().max().item())
                self.assertTrue(torch.isfinite(m(x)[0]).all())

    def test_bad_settings(self):
        for cfg in ({}, dict(front="x"), dict(merge="odd"), dict(unknown=1), dict(front="shared", lqe=True)):
            with self.assertRaises(ValueError):
                core.attach(native(), cfg)

    @unittest.skipUnless(os.environ.get("PHASECONV_CUDA") == "1", "needs a free GPU")
    def test_cuda_precision(self):
        x = torch.rand(2, 3, SIZE, SIZE).cuda()
        m = randomize(build(FULL)).cuda().eval()
        with torch.no_grad():
            m.fuse(verbose=False)
            a = m(x)[0]
            b = m.half()(x.half())[0]
        self.assertTrue(torch.isfinite(b).all())
        self.assertLess((a[..., 4].amax(1) - b[..., 4].float().amax(1)).abs().max().item(), 0.02)


if __name__ == "__main__":
    unittest.main()
