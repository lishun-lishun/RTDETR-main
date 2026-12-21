"""python -m unittest PhaseSplit_Suite.tests.test_core -v   (tensors on the CPU; the FP16 test uses CUDA when PHASESPLIT_CUDA=1)"""

import copy
import io
import os
import sys
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from PhaseFDR_Suite.tests.test_phase_fdr import SIZE, batch, native, overlapping_targets  # noqa: E402
from PhaseSplit_Suite import core  # noqa: E402

PT, XT, QT = (dict(psc=2, tdn=True), dict(psc=2, same_phase=True, tdn=True), dict(psc=4, tdn=True))
FULL = dict(PT, fdr=True, lqe=True)


def build(cfg, seed=0):
    m = native(seed)
    core.attach(m, cfg, seed)
    return m


def layers(front):
    return [*front.stem] + [c for b in front.blocks for c in (b.branch2a, b.branch2b, b.short) if c is not None]


def native_layers(m):
    blocks = [b for i in (4, 5) for b in m.model[i].blocks]
    short = lambda b: None if b.shortcut else getattr(b.short, "conv", b.short) if isinstance(b.short, torch.nn.Sequential) else b.short
    return [*m.model[:3]] + [c for b in blocks for c in (b.branch2a, b.branch2b, short(b)) if c is not None]


def as_native(front):
    """The native R18 front with the kernels of `front`: the b rows read the b channels only, so they are zero elsewhere."""
    m = native()
    a, b = layers(front), native_layers(m)
    assert len(a) == len(b) == 13
    for s, t in zip(a, b):
        w, na = torch.zeros_like(t.conv.weight), s.conv_a.out_channels
        w[:na], w[na:, -s.conv_b.in_channels:] = s.conv_a.weight.data, s.conv_b.weight.data
        t.conv.weight.data = w
        for k in ("weight", "bias", "running_mean", "running_var"):
            getattr(t.norm, k).data = torch.cat([getattr(s.norm_a, k).data, getattr(s.norm_b, k).data])
    return torch.nn.Sequential(*m.model[:6])


def shift(x):
    return F.pad(x, (0, 1, 0, 1), mode="replicate")[:, :, 1:, 1:]


def close(a, b, tol=1e-4):
    return (a - b).abs().max().item() <= tol * b.abs().max().item()


class FrontTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.x = torch.rand(2, 3, 160, 160)

    def warm(self, ratio, same):
        f = build(dict(psc=ratio, same_phase=same)).model[0]
        with torch.no_grad():
            for _ in range(3):
                f(torch.rand(4, 3, 96, 96))
        return f.eval()

    def test_equals_native_layers_on_both_phases(self):
        for ratio in (2, 4):
            f = self.warm(ratio, False)
            n = as_native(f).eval()
            g = copy.deepcopy(f)
            g.same_phase = True
            na = 128 - 128 // ratio
            with torch.no_grad():
                p0, p1 = n(self.x), n(shift(self.x))
                self.assertTrue(close(g(self.x), p0))
                self.assertTrue(close(f(self.x), torch.cat([p0[:, :na], (p0[:, na:] + p1[:, na:]) / 2], 1)))
                self.assertGreater((p0[:, na:] - p1[:, na:]).abs().max(), 1e-3)  # the phases differ

    def test_training_mode_control(self):
        """The control equals the native layers with BN in training mode, and equals two copies of the same phase, gradients included."""
        f = build(XT).model[0].train()
        n = as_native(f).train()
        g = copy.deepcopy(f)
        g.same_phase, g.views = False, lambda x: torch.cat([x, x])
        a, b, c = f(self.x), g(self.x), n(self.x)
        self.assertTrue(close(b, a) and close(c, a))
        w = torch.rand_like(a)
        (a * w).sum().backward()
        (b * w).sum().backward()
        for (k, p), q in zip(f.named_parameters(), g.parameters()):
            self.assertTrue(close(q.grad, p.grad, 1e-2), k)

    def test_compute(self):
        def count(m):
            t = [0, 0]

            def hook(l, _, o):
                t[0] += o.numel() * l.in_channels * l.kernel_size[0] ** 2
                t[1] += o.numel()
            hs = [l.register_forward_hook(hook) for l in m.modules() if isinstance(l, torch.nn.Conv2d)]
            with torch.no_grad():
                m(self.x)
            [h.remove() for h in hs]
            return t
        base = count(torch.nn.Sequential(*native().eval().model[:6]))
        for ratio, macs, act in ((2, 1.0, 1.5), (4, .875, 1.25)):
            got = count(build(dict(psc=ratio)).eval().model[0])
            self.assertAlmostEqual(got[0] / base[0], macs, delta=.01)
            self.assertAlmostEqual(got[1] / base[1], act, places=6)


class ModelTest(unittest.TestCase):
    def test_native_weights_random_stream_and_pairing(self):
        a = native(3)
        after = torch.rand(1)
        for cfg in (PT, XT, QT, FULL, dict(tdn=True)):
            b = native(3)
            core.attach(b, cfg, 3)
            self.assertEqual(torch.rand(1), after)
            s = b.state_dict()
            kept = [k for k in a.state_dict() if k in s]
            self.assertTrue(all(torch.equal(a.state_dict()[k], s[k]) for k in kept))
            self.assertTrue({k.split(".")[1] for k in kept} >= {"6", "7", "9", "14", "19", "28" if len(b.model) > 28 else "26"})
        p, x = build(PT, 3).state_dict(), build(XT, 3).state_dict()
        self.assertTrue(p.keys() == x.keys() and all(torch.equal(p[k], x[k]) for k in p))  # the control starts from the same weights
        self.assertFalse(torch.equal(build(PT, 4).model[0].stem[0].conv_a.weight, p["model.0.stem.0.conv_a.weight"]))

    def test_native_bn_settings(self):
        bn = [(m.eps, m.momentum) for m in build(FULL).modules() if isinstance(m, torch.nn.BatchNorm2d)]
        self.assertEqual(set(bn), {(1e-3, .03)})

    def test_gradients(self):
        for cfg in (PT, XT, QT, FULL):
            m = build(cfg)
            b = overlapping_targets(m, batch(), (1, 2))
            m.train()
            m.loss(b)[0].backward()
            self.assertEqual([n for n, p in m.named_parameters() if p.grad is None or not torch.isfinite(p.grad).all()], [])
            self.assertTrue(all(p.grad.abs().sum() > 0 for p in m.model[0].parameters()))

    def test_fuse_and_checkpoint(self):
        x = torch.rand(1, 3, SIZE, SIZE)
        for cfg in (PT, XT, QT, FULL):
            m = build(cfg).train()
            with torch.no_grad():
                for _ in range(3):
                    m.model[0](torch.rand(4, 3, 96, 96))
            m.eval()
            f = io.BytesIO()
            torch.save(dict(model=copy.deepcopy(m).half()), f)
            f.seek(0)
            r = torch.load(f, weights_only=False)["model"].float()
            self.assertEqual(r.front_cfg, m.front_cfg)
            with torch.no_grad():
                a = m.model[0](x)
                self.assertTrue(close(r.model[0](x), a, .05))
                self.assertEqual(m(x)[0].shape, (1, 300, 5))
                m.fuse(verbose=False)
                self.assertFalse(any(isinstance(q, torch.nn.BatchNorm2d) for q in m.model[0].modules()))
                self.assertTrue(close(m.model[0](x), a, 1e-3))
                self.assertTrue(torch.isfinite(m(x)[0]).all())

    def test_bad_settings(self):
        for cfg in ({}, dict(psc=3), dict(psc=True), dict(same_phase=True, tdn=True), dict(unknown=1), dict(psc=2, lqe=True)):
            with self.assertRaises(ValueError):
                core.attach(native(), cfg)
        with self.assertRaises(TypeError):
            core.attach(build(PT), PT)

    @unittest.skipUnless(os.environ.get("PHASESPLIT_CUDA") == "1", "needs a free GPU")
    def test_cuda_precision(self):
        x = torch.rand(2, 3, SIZE, SIZE).cuda()
        for cfg in (PT, QT):
            m = build(cfg).cuda().eval()
            with torch.no_grad():
                m.fuse(verbose=False)
                a = m(x)[0]
                b = m.half()(x.half())[0]
            self.assertTrue(torch.isfinite(b).all())
            self.assertLess((a[..., 4].amax(1) - b[..., 4].float().amax(1)).abs().max().item(), 0.02)


if __name__ == "__main__":
    unittest.main()
