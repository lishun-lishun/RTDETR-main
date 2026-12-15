"""Local mathematical tests; --host checks the patched repository core on CPU/CUDA."""

import argparse
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from SURE_HNP_Suite.modules.mug_math import (
    effective_gates,
    marginal_kl,
    marginal_targets,
    route_probabilities,
)


class MathTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)

    def test_factorized(self):
        z = torch.randn(3, 2, 7, 9, requires_grad=True)
        p = route_probabilities(z)
        torch.testing.assert_close(p.sum(1), torch.ones_like(p[:, 0]))
        torch.testing.assert_close(effective_gates(p), z.sigmoid())
        (effective_gates(p) * torch.randn_like(z)).sum().backward()
        self.assertTrue(torch.isfinite(z.grad).all())

    def test_init_and_extremes(self):
        p = route_probabilities(torch.zeros(2, 2, 4, 4))
        torch.testing.assert_close(p, torch.full_like(p, 0.25))
        x = torch.tensor([[-1000.0, 1000.0], [1000.0, -1000.0]], requires_grad=True)
        t = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
        l = marginal_kl(x, t)
        self.assertTrue(torch.isfinite(l).all())
        l.sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())

    def test_target_and_shift(self):
        ell = torch.rand(30, 4, requires_grad=True)
        q, t, g, gap, c = marginal_targets(ell)
        torch.testing.assert_close(t, torch.stack((q[:, 1] + q[:, 3], q[:, 2] + q[:, 3]), 1))
        q2, t2, g2, _, _ = marginal_targets(ell + 10)
        torch.testing.assert_close(t, t2, atol=2e-6, rtol=2e-6)
        self.assertFalse(t.requires_grad)
        torch.testing.assert_close(t, (g / 0.3).sigmoid())

    def test_joint_kl_decomposition(self):
        q, t, _, _, _ = marginal_targets(torch.rand(21, 4))
        z = torch.randn(21, 2, requires_grad=True)
        p = route_probabilities(z[:, :, None, None]).squeeze(-1).squeeze(-1)
        pq = route_probabilities(torch.logit(t)[:, :, None, None]).squeeze(-1).squeeze(-1)
        joint = (q * (q.log() - p.log())).sum(1)
        mi = (q * (q.log() - pq.log())).sum(1)
        m = marginal_kl(z, t).sum(1)
        torch.testing.assert_close(joint, mi + m, atol=4e-7, rtol=2e-6)
        a = torch.autograd.grad(joint.sum(), z, retain_graph=True)[0]
        b = torch.autograd.grad(m.sum(), z)[0]
        torch.testing.assert_close(a, b, atol=2e-7, rtol=2e-6)

    def test_confidence_symmetry(self):
        ell = torch.tensor(
            [[0.2, 1.0, 1.0, 0.2], [0.4, 0.1, 0.4, 0.1], [0.4, 0.4, 0.1, 0.1], [0.4, 0.4, 0.4, 0.4]]
        )
        _, t, _, _, c = marginal_targets(ell, confidence="per_gate")
        torch.testing.assert_close(t[0], torch.tensor([0.5, 0.5]))
        torch.testing.assert_close(c[0], torch.zeros(2))
        self.assertGreater(float(t[1, 0]), 0.5)
        self.assertEqual(float(c[1, 1]), 0)
        self.assertGreater(float(t[2, 1]), 0.5)
        self.assertEqual(float(c[2, 0]), 0)
        self.assertEqual(float(c[3].sum()), 0)

    def test_no_q_gradient(self):
        ell = torch.rand(4, 4, requires_grad=True)
        z = torch.randn(4, 2, requires_grad=True)
        _, t, _, _, c = marginal_targets(ell)
        l = (marginal_kl(z, t) * c).sum()
        l.backward()
        self.assertIsNone(ell.grad)
        torch.testing.assert_close(z.grad, (z.detach().sigmoid() - t) * c)

    def test_shared_original_confidence(self):
        ell = torch.tensor([[0.0, 0.01, 0.0, 0.0], [0.0, 0.02, 0.0, 0.0], [0.0, 0.1, 0.0, 0.0]])
        _, _, _, gap, c = marginal_targets(ell)
        expected = (gap / 0.05).clamp(0, 1) * (gap >= 0.0125)
        torch.testing.assert_close(c[:, 0], expected)
        torch.testing.assert_close(c[:, 1], expected)

    def test_output_equivalence(self):
        x, u, v = (torch.randn(2, 8, 5, 5) for _ in range(3))
        z = torch.randn(2, 2, 5, 5)
        p = route_probabilities(z)
        direct = x + z[:, 0:1].sigmoid() * u + z[:, 1:2].sigmoid() * v
        mixed = sum(p[:, i : i + 1] * y for i, y in enumerate((x, x + u, x + v, x + u + v)))
        torch.testing.assert_close(direct, mixed, atol=1e-6, rtol=1e-5)

    def test_fp16_input(self):
        z = torch.randn(5, 2, dtype=torch.float16, requires_grad=True)
        ell = torch.rand(5, 4, dtype=torch.float16)
        _, t, _, _, c = marginal_targets(ell)
        loss = (marginal_kl(z, t) * c).sum()
        loss.backward()
        self.assertEqual(loss.dtype, torch.float32)
        self.assertTrue(torch.isfinite(z.grad).all())


def host(repo, device):
    sys.path.insert(0, str(repo.resolve()))
    from SURE_HNP_Suite.modules.sure_core import (
        SureHNP,
        auxiliary_loss,
        set_route,
        strip_aux,
    )
    from SURE_HNP_Suite.tools.generate import materialize
    from SURE_HNP_Suite.training import EpochMetrics

    cfgs = materialize(check=True)
    assert len(cfgs) == 14
    for scale in (False, True):
        for util in (False, True):
            for confidence in ("shared", "per_gate") if util else ("shared",):
                m = SureHNP(128, 16, "marginal", scale, util, 0.1, 32).to(device).train()
                m.capture = True
                m.epoch = 19
                x = torch.randn(2, 128, 12, 12, device=device, requires_grad=True)
                y = m(x)
                batch = {
                    "bboxes": torch.tensor([[0.4, 0.5, 0.02, 0.03], [0.7, 0.7, 0.2, 0.1]], device=device),
                    "batch_idx": torch.tensor([0, 1], device=device),
                }
                l, metrics = auxiliary_loss(m, batch, {"mug_confidence": confidence})
                (y.square().mean() + l).backward()
                assert m.route_head.out_channels == 2 and torch.isfinite(m.route_head.weight.grad).all()
                e = EpochMetrics()
                e.add(dict(metrics, native=1.0, auxiliary=float(l.detach())))
                assert len(e.summary()["gate_image_var"]) == 2
                m.capture = False
                m.cache = None
                m.eval()
                set_route(m, "00")
                torch.testing.assert_close(m(x.detach()), x.detach())
                set_route(m, None)
                ref = m(x.detach())
                strip_aux(m)
                torch.testing.assert_close(ref, m(x.detach()))
                print("host passed:", scale, util, confidence)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--host", type=Path)
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    r = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(MathTests))
    if not r.wasSuccessful():
        sys.exit(1)
    if a.host:
        host(a.host, a.device)
