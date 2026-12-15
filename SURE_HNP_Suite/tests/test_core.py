import unittest

import torch
import torch.nn.functional as F
from torch import nn

from SURE_HNP_Suite.modules.sure_core import (
    RingDW,
    SureHNP,
    SureTap,
    auxiliary_loss,
    ring_mean,
    select_points,
    set_route,
    strip_aux,
    sure_loss_wrapper,
)

torch.set_num_threads(2)


def batch(kind="normal"):
    boxes = {
        "normal": [[0.5, 0.5, 0.02, 0.04], [0.8, 0.7, 0.25, 0.2]],
        "empty": [],
        "collision": [[0.5, 0.5, 0.01, 0.01], [0.51, 0.51, 0.02, 0.02]],
        "large": [[0.5, 0.5, 1.0, 1.0]],
        "edge": [[0.0, 1.0, 0.01, 0.01]],
    }[kind]
    return {"bboxes": torch.tensor(boxes).reshape(-1, 4), "batch_idx": torch.tensor([0] * len(boxes))}


class Tests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)

    def test_ring_support(self):
        for r, n in [(2, 16), (3, 24)]:
            m = RingDW(4, r)
            self.assertEqual(m.weight.numel(), 4 * n)
            with torch.no_grad():
                m.weight.fill_(1.0)
            x = torch.zeros(1, 4, 11, 11)
            x[:, :, 5, 5] = 1
            out = m(x)
            self.assertEqual(out.count_nonzero().item(), 4 * n)
            self.assertEqual(out[0, 0, 5, 5].item(), 0)
            out.sum().backward()
            self.assertTrue((m.weight.grad != 0).all())

    def test_ring_mean_constant(self):
        for r in (2, 3):
            torch.testing.assert_close(ring_mean(torch.ones(2, 3, 9, 11), r), torch.ones(2, 3, 9, 11))

    def test_route_equal_initial(self):
        x = torch.randn(2, 8, 9, 11)
        m = SureHNP(8, width=4, use_scale=True, use_utility=True).eval()
        z = m.norm(m.project(x))
        p, _, _ = m._weights(z)
        torch.testing.assert_close(p, torch.full_like(p, 0.25))
        torch.testing.assert_close(m(x), x + 0.1 * m.out(0.5 * m.near(z) + 0.5 * m.far(z)))

    def test_interventions(self):
        x = torch.randn(1, 8, 9, 11)
        m = SureHNP(8, 4).eval()
        z = m.norm(m.project(x))
        a, b = m.near(z), m.far(z)
        for mode, expected in [
            ("00", x),
            ("10", x + 0.1 * m.out(a)),
            ("01", x + 0.1 * m.out(b)),
            ("11", x + 0.1 * m.out(a + b)),
        ]:
            set_route(m, mode)
            torch.testing.assert_close(m(x), expected)
        m.train()
        self.assertRaises(RuntimeError, m, x)

    def test_candidate_sample_equivalence(self):
        m = SureHNP(8, 4)
        x = torch.randn(2, 8, 9, 11)
        z = m.norm(m.project(x))
        a = m.near(z)
        b = m.far(z)
        idx = (torch.tensor([0, 1]), torch.tensor([1, 3]), torch.tensor([4, 6]))
        bb, yy, xx = idx
        torch.testing.assert_close(
            m.out(a + b)[bb, :, yy, xx],
            F.linear(a[bb, :, yy, xx], m.out.weight[:, :, 0, 0])
            + F.linear(b[bb, :, yy, xx], m.out.weight[:, :, 0, 0]),
        )

    def test_all_variants_grad(self):
        for m in [
            SureTap(8),
            SureHNP(8, 4, "fixed"),
            SureHNP(8, 4, "static"),
            SureHNP(8, 4),
            SureHNP(8, 4, use_scale=True),
            SureHNP(8, 4, use_utility=True),
            SureHNP(8, 4, use_scale=True, use_utility=True),
        ]:
            m.train()
            m.capture = True
            m.epoch = 25
            for kind in ("normal", "empty", "collision", "large", "edge"):
                m.zero_grad(set_to_none=True)
                x = torch.randn(2, 8, 9, 11, requires_grad=True)
                out = m(x)
                extra, metrics = auxiliary_loss(m, batch(kind), {})
                loss = out.square().mean() + extra
                loss.backward()
                self.assertTrue(torch.isfinite(loss))
                self.assertTrue(torch.isfinite(x.grad).all())
                self.assertTrue(
                    all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
                )
                if kind == "empty":
                    self.assertEqual(metrics["n_pos"], 0)
                if kind == "collision":
                    self.assertEqual(metrics["n_geo"], 0)

    def test_scale_target(self):
        b, y, x, obj, geo, t = select_points(
            torch.tensor([[0.5, 0.5, 0.02, 0.08]]), torch.tensor([0]), torch.zeros(1, 10, 10)
        )
        self.assertAlmostEqual(float(t[geo, 2:].mean()), float(torch.tensor(0.04).log2()), places=5)

    def test_ignore_neg(self):
        b, y, x, obj, geo, t = select_points(
            torch.tensor([[0.5, 0.5, 0.4, 0.4]]), torch.tensor([0]), torch.zeros(1, 10, 10)
        )
        neg = obj == 0
        self.assertTrue(
            ((((x[neg] + 0.5) / 10 - 0.5).abs() > 0.3) | (((y[neg] + 0.5) / 10 - 0.5).abs() > 0.3)).all()
        )

    def test_strip(self):
        x = torch.randn(2, 8, 9, 11)
        for m in (SureTap(8), SureHNP(8, 4, use_scale=True, use_utility=True)):
            m.eval()
            a = m(x)
            n = sum(p.numel() for p in m.parameters())
            strip_aux(m)
            torch.testing.assert_close(a, m(x))
            self.assertLess(sum(p.numel() for p in m.parameters()), n)

    def test_wrapper_cleanup_and_loss_shape(self):
        class Mock(nn.Module):
            def __init__(self):
                super().__init__()
                self.yaml = {"sure_hnp": {"probe_weight": 0.1}}
                self.tap = SureHNP(8, 4, use_utility=True)

            @sure_loss_wrapper
            def loss(self, b, preds=None):
                x = self.tap(b["x"])
                loss = x.square().mean()
                return loss, torch.zeros(3)

        m = Mock()
        b = batch()
        b["x"] = torch.randn(2, 8, 9, 11)
        loss, items = m.loss(b)
        loss.backward()
        self.assertEqual(len(items), 3)
        self.assertIsNone(m.tap.cache)
        self.assertFalse(m.tap.capture)
        b["bboxes"] = torch.tensor([[0.5, 0.5, -1.0, 1.0], [0.2, 0.2, 0.1, 0.1]])
        self.assertRaises(ValueError, m.loss, b)
        self.assertIsNone(m.tap.cache)
        self.assertFalse(m.tap.capture)
        m.eval()
        m.loss(b)
        self.assertIsNone(m.tap.cache)

    def test_utility_gradient_is_router_not_probe(self):
        m = SureHNP(8, 4, use_utility=True)
        m.capture = True
        m.epoch = 30
        x = torch.randn(2, 8, 9, 11, requires_grad=True)
        m(x)
        loss, metrics = auxiliary_loss(
            m, batch(), {"probe_weight": 0.0, "scale_weight": 0.0, "utility_weight": 1.0, "min_gap": 1e-7}
        )
        loss.backward()
        self.assertGreater(m.route_head.weight.grad.abs().sum().item(), 0)
        self.assertTrue(all(p.grad.abs().sum() == 0 for p in m.probe.parameters()))

    def test_cpu_autocast(self):
        m = SureHNP(8, 4, use_scale=True, use_utility=True)
        m.capture = True
        m.epoch = 20
        x = torch.randn(2, 8, 9, 11)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            y = m(x)
            a, _ = auxiliary_loss(m, batch(), {})
            l = y.float().square().mean() + a
        l.backward()
        self.assertTrue(torch.isfinite(l))
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in m.parameters()))


if __name__ == "__main__":
    unittest.main()
