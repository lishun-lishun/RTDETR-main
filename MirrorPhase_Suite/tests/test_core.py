"""python -m unittest MirrorPhase_Suite.tests.test_core -v   (tensors on the CPU; the FP16 test uses CUDA when MIRROR_CUDA=1)"""

import copy
import io
import os
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from MirrorPhase_Suite import core  # noqa: E402
from PhaseFDR_Suite.tests.test_phase_fdr import SIZE, batch, native, overlapping_targets  # noqa: E402

MIRROR, NECK = dict(front="mirror"), dict(tdn=True, bottom_up=True)
CASES = (MIRROR, dict(front="shared"), dict(MIRROR, tdn=True), dict(MIRROR, **NECK), dict(front="shared", tdn=True, global16=True),
         dict(MIRROR, tdn=True, bottom_up=True, global16=True))


def build(cfg, seed=0):
    m = native(seed)
    core.attach(m, cfg, seed)
    return m


def randomize(m):
    """Move the zero-initialised outputs away from zero, as training does."""
    g = torch.Generator().manual_seed(5)
    with torch.no_grad():
        for n, p in m.named_parameters():
            if any(k in n for k in (".out4.", ".out5.", ".global16.out.", "mirror_map")):
                p.add_(0.02 * torch.randn(p.shape, generator=g))
    return m


def front(m, x):
    return torch.nn.Sequential(*m.model[:6])(x)


class FrontTest(unittest.TestCase):
    def test_sampling_positions(self):
        """Un-mirrored and rolled, the second copy sits on the grid of the image shifted by (1, 1)."""
        m, ref = build(MIRROR).eval(), native().eval()
        for q in (m, ref):
            short = [p for n, p in q.model[5].blocks[0].named_parameters() if n.startswith("short") and p.ndim == 4]
            self.assertEqual(len(short), 1)
            short[0].data.zero_()  # the average-pool shortcut is off-centre, see core.py
            # mirror-symmetric filters: mirroring then changes nothing but the grid
            for p in q.model[:6].modules():
                if isinstance(p, torch.nn.Conv2d) and p.kernel_size == (3, 3):
                    p.weight.data = (p.weight.data + p.weight.data.flip(3)) / 2
        m.model[5].mirror_map.weight.data.copy_(torch.eye(128)[:, :, None, None])
        x = torch.rand(2, 3, SIZE, SIZE)
        with torch.no_grad():
            want = (front(ref, x) + front(ref, core.shift(x, 1, 1))) / 2
            got = front(m, x)
        self.assertLess((got - want)[..., 8:-8].abs().max().item(), 1e-4)  # away from the padded border

    def test_mirror_equivariance(self):
        """With filters that come in mirrored pairs, mirroring the image mirrors the merged map and exchanges the pairs."""
        m, x = build(MIRROR), torch.rand(1, 128, 6, 6)
        p = m.model[5].mirror_map.weight[:, :, 0, 0]
        self.assertTrue(torch.equal(p @ p, torch.eye(128)))  # an exchange is its own inverse
        self.assertFalse(torch.equal(p, torch.eye(128)))
        self.assertTrue(torch.equal(torch.einsum("ij,bjhw->bihw", p, x)[:, :64], x[:, 64:]))


class ModelTest(unittest.TestCase):
    def test_necks_start_as_tdn(self):
        x = torch.rand(2, 3, SIZE, SIZE)
        with torch.no_grad():
            want = build(dict(MIRROR, tdn=True)).eval()(x)[0]
            for extra in (dict(bottom_up=True), dict(global16=True)):
                m = build(dict(MIRROR, tdn=True, **extra)).eval()
                self.assertTrue(torch.equal(m(x)[0], want))
                self.assertFalse(torch.equal(randomize(m)(x)[0], want))

    def test_native_weights_and_random_stream(self):
        torch.random.default_generator.manual_seed(3)
        a = native(3)
        after = torch.rand(1)
        for cfg in CASES:
            b = native(3)
            core.attach(b, cfg, 3)
            self.assertEqual(torch.rand(1), after)
            s = b.state_dict()
            self.assertTrue(all(torch.equal(v, s[k]) for k, v in a.state_dict().items()
                                if k in s and not k.startswith(("model.22.", "model.25."))))

    def test_gradients(self):
        for cfg in CASES:
            m = randomize(build(cfg))
            b = overlapping_targets(m, batch(), (1, 2))
            m.train()
            for _ in range(2):  # the lateral handed over inside the neck must not survive a step
                m.zero_grad()
                m.loss(b)[0].backward()
            bad = [n for n, p in m.named_parameters() if p.grad is None or not torch.isfinite(p.grad).all()]
            self.assertEqual(bad, [])
            new = [p for n, p in m.named_parameters() if any(k in n for k in ("mirror_map", "down3", "fuse4", "down4", "fuse5", "out4", "out5", "global16"))]
            self.assertTrue(all(p.grad.abs().sum() > 0 for p in new))

    def test_fuse_and_checkpoint(self):
        x = torch.rand(1, 3, SIZE, SIZE)
        for cfg in CASES:
            m = randomize(build(cfg)).train()
            with torch.no_grad():  # give BN statistics of its own
                for _ in range(2):
                    m.loss(overlapping_targets(m, batch(), (1, 2)))
            m.eval()
            f = io.BytesIO()
            torch.save(dict(model=copy.deepcopy(m)), f)
            f.seek(0)
            r = torch.load(f, weights_only=False)["model"]
            self.assertEqual(r.front_cfg, m.front_cfg)
            with torch.no_grad():
                a = m(x)[0]
                self.assertTrue(torch.equal(r(x)[0], a))
                r.fuse(verbose=False)
                self.assertFalse(any(isinstance(q, torch.nn.BatchNorm2d) for q in r.model[:20].modules()))
                feats = [[], []]
                for q, out in ((m, feats[0]), (r, feats[1])):
                    h = q.model[19].register_forward_hook(lambda _, i, o, out=out: out.append(o))
                    q(x)
                    h.remove()
                p, q = feats[0][0], feats[1][0]
                self.assertLess((p - q).abs().max().item(), 1e-3 * p.abs().max().item())

    def test_bad_settings(self):
        for cfg in ({}, dict(front="x"), dict(front="mirror", bottom_up=True), dict(global16=True), dict(unknown=1)):
            with self.assertRaises(ValueError):
                core.attach(native(), cfg)

    @unittest.skipUnless(os.environ.get("MIRROR_CUDA") == "1", "needs a free GPU")
    def test_cuda_precision(self):
        x = torch.rand(2, 3, SIZE, SIZE).cuda()
        m = randomize(build(CASES[-1])).cuda().eval()
        with torch.no_grad():
            m.fuse(verbose=False)
            a = m(x)[0]
            b = m.half()(x.half())[0]
        self.assertTrue(torch.isfinite(b).all())
        self.assertLess((a[..., 4].amax(1) - b[..., 4].float().amax(1)).abs().max().item(), 0.02)


if __name__ == "__main__":
    unittest.main()
