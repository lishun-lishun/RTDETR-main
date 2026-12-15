"""V2 routing, pairing, confidence and evaluation invariants."""

import unittest
from unittest.mock import patch

import torch
import yaml

from SURE_HNP_Suite.modules.mug_math import marginal_kl, marginal_targets
from SURE_HNP_Suite.modules.sure_core import (
    SureHNP,
    auxiliary_loss,
    balanced_mean,
    probe_errors,
    set_route,
    strip_aux,
)
from SURE_HNP_Suite.training import EpochMetrics, config_path


class MarginalTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(73)
        self.x = torch.randn(3, 8, 11, 13)
        self.batch = {
            "bboxes": torch.tensor([[0.1, 0.4, 0.03, 0.05], [0.74, 0.9, 0.2, 0.2]]),
            "batch_idx": torch.tensor([0, 2]),
        }

    def test_matrix_and_paired_modules(self):
        for i, ref, delta in [(8, 4, 66), (9, 5, 68), (10, 6, 66), (11, 7, 68), (12, 6, 66), (13, 7, 68)]:
            configs = [yaml.safe_load(config_path(f"E{j}").read_bytes()) for j in [i, ref]]
            cfg, v1 = configs
            self.assertEqual(cfg["backbone"][6][3][2], "marginal")
            self.assertEqual(
                cfg["sure_hnp"].get("mug_confidence", "shared"), "shared" if i < 12 else "per_gate"
            )
            models = []
            for config in configs:
                torch.manual_seed(290)
                models.append(SureHNP(*config["backbone"][6][3]))
            new, old = models
            self.assertEqual(new.route_head.out_channels, 2)
            self.assertEqual(
                sum(p.numel() for p in old.parameters()) - sum(p.numel() for p in new.parameters()), delta
            )
            for name, p in old.state_dict().items():
                if not name.startswith("route_head."):
                    torch.testing.assert_close(p, new.state_dict()[name], atol=0, rtol=0)
            cfg["backbone"][6][3][2] = "dynamic"
            cfg["sure_hnp"].pop("mug_confidence", None)
            self.assertEqual(cfg, v1)

    def test_deployment_skips_joint_and_keeps_scale(self):
        m = SureHNP(8, 4, "marginal", True, True).eval()
        with torch.no_grad():
            z = m.norm(m.project(self.x))
            p, _, l = m._weights(z)
            torch.testing.assert_close(l.sigmoid(), torch.full_like(l, 0.5))
            torch.testing.assert_close(p, torch.full_like(p, 0.25))
            m.route_head.weight.normal_(std=0.4)
            m.route_head.bias.copy_(torch.tensor([0.25, -0.5]))
            _, _, l = m._weights(z)
            a, b = l.sigmoid().chunk(2, 1)
            expected = self.x + m.alpha * m.out(a * m.near(z) + b * m.far(z))
            with patch("SURE_HNP_Suite.modules.sure_core.route_probabilities", side_effect=AssertionError):
                torch.testing.assert_close(m(self.x), expected)
                strip_aux(m)
                self.assertIsNone(m.probe)
                self.assertIsNotNone(m.scale_head)
                torch.testing.assert_close(m(self.x), expected)

    def test_actual_gate_moments_and_interventions(self):
        m = SureHNP(8, 4, "marginal", True, True)
        with torch.no_grad():
            m.route_head.weight.normal_(std=0.6)
            m.capture = True
            m(self.x)
            g = m.cache[-1].sigmoid()
            _, stats = auxiliary_loss(m, self.batch, {})
            meter = EpochMetrics()
            meter.add(stats)
            summary = meter.summary()
            torch.testing.assert_close(
                torch.tensor(summary["gate_image_var"]), g.mean((2, 3)).var(0, unbiased=False)
            )
            torch.testing.assert_close(
                torch.tensor(summary["gate_spatial_var"]), g.var((2, 3), unbiased=False).mean(0)
            )
            m.capture = False
            m.cache = None
            m.eval()
            z = m.norm(m.project(self.x))
            for mode in ("00", "10", "01", "11", "mean", "shuffle"):
                set_route(m, mode, record=True)
                torch.manual_seed(200)
                actual = m(self.x)
                if mode == "mean":
                    v = g.mean((2, 3), keepdim=True)
                elif mode == "shuffle":
                    torch.manual_seed(200)
                    v = g.flatten(2)[:, :, torch.randperm(11 * 13)].reshape_as(g)
                else:
                    v = torch.tensor([int(i) for i in mode]).float()[None, :, None, None]
                a, b = v.chunk(2, 1)
                torch.testing.assert_close(
                    actual, self.x + 0.1 * m.out(a * m.near(z) + b * m.far(z)), rtol=1e-5, atol=1e-6
                )
                torch.testing.assert_close(
                    torch.tensor([m.last_stats["near_mean"], m.last_stats["far_mean"]]), v.mean((0, 2, 3))
                )

    def test_no_utility_gradient_to_probe_or_ring(self):
        for scheme in ("shared", "per_gate"):
            m = SureHNP(8, 4, "marginal", True, True)
            m.capture = True
            m.epoch = 19
            with torch.no_grad():
                m.route_head.weight.normal_(std=0.2)
                m.out.weight.mul_(10.0)
            m(self.x)
            cfg = {"mug_confidence": scheme}
            loss, stats, terms = auxiliary_loss(m, self.batch, cfg, return_terms=True)
            torch.testing.assert_close(loss, sum(terms.values()))
            x, r1, r2, scale, logits = m.cache
            b, y, j, obj, geo, _, cls, box = probe_errors(m, x, r1, r2, self.batch, cfg)
            _, t, _, _, c = marginal_targets(cls + box * geo[:, None], confidence=scheme)
            want = 0.1 * balanced_mean((c * marginal_kl(logits[b, :, y, j], t)).sum(1), obj)
            torch.testing.assert_close(terms["utility"], want)
            torch.testing.assert_close(torch.tensor(stats["mug_active"]), (c > 0).float().mean(0))
            self.assertGreater(want.item(), 0.0)
            terms["utility"].backward()
            for mod in (m.near, m.far, m.out, m.probe):
                self.assertTrue(all(p.grad is None for p in mod.parameters()))
            for mod in (m.descriptor, m.route_head, m.scale_head):
                self.assertGreater(
                    mod[0].weight.grad.norm() if mod is m.descriptor else mod.weight.grad.norm(), 0.0
                )

    def test_validation_proxy_uses_the_configured_confidence(self):
        from SURE_HNP_Suite.proxy import probe_rows
        from SURE_HNP_Suite.tools.generate import SETTINGS

        tap = SureHNP(8, 4, "marginal", True, True).eval()
        with torch.no_grad():
            tap.out.weight.mul_(20)
        rows = probe_rows(tap, self.x, self.batch, dict(SETTINGS, mug_confidence="per_gate"))
        seen = 0
        for row in rows:
            for point in row["targets"]:
                seen += 1
                gain = torch.tensor(point["mug_gain"])
                expected = (gain.abs() / 0.05).clamp(0, 1) * (gain.abs() >= 0.0125)
                torch.testing.assert_close(torch.tensor(point["mug_confidence"]), expected)
                torch.testing.assert_close(torch.tensor(point["mug_target"]), (gain / 0.3).sigmoid())
                self.assertEqual(point["confidence_policy"], "per_gate")
        self.assertEqual(seen, 2)

    def test_sample_and_image_denominators(self):
        meter = EpochMetrics()
        for n, images, x in [(4, 1, 0.2), (1, 3, 0.8)]:
            meter.add(
                dict(
                    n_pos=n,
                    n_geo=n,
                    n_neg=0,
                    images=images,
                    mug_target=[x, 1 - x],
                    gate_mean=[x, x],
                    gate_image_second=[x * x, x * x],
                )
            )
        r = meter.summary()
        self.assertAlmostEqual(r["mug_target"][0], 0.32)
        self.assertAlmostEqual(r["gate_mean"][0], 0.65)
        self.assertAlmostEqual(r["gate_image_var"][0], 0.0675)
