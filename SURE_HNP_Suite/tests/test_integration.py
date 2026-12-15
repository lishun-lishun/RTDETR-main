"""Independent formula, checkpoint and ablation invariants."""

import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

from SURE_HNP_Suite.modules.sure_core import (
    SureHNP,
    auxiliary_loss,
    balanced_mean,
    ring_mean,
    select_points,
    set_route,
    strip_aux,
    utility_targets,
)
from SURE_HNP_Suite.tools.generate import BASE, materialize
from SURE_HNP_Suite.tools.install import patch
from SURE_HNP_Suite.training import EpochMetrics, config_path


class Integration(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(11)

    def test_host_layout_and_patch(self):
        self.assertEqual(len(materialize(check=True)), 14)
        self.assertEqual(BASE.read_text(encoding="utf8"), config_path("E0").read_text(encoding="utf8"))
        src = (Path(__file__).resolve().parents[2] / "ultralytics/nn/tasks.py").read_text(encoding="utf-8")
        self.assertEqual(patch(src), src)
        other = src.replace("@sure_loss_wrapper", "@unknown_loss_wrapper")
        with self.assertRaises(ValueError):
            patch(other)

    def test_e0_copy_and_git_line_endings(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            materialize(out=out)
            copy = out / config_path("E0").name
            self.assertEqual(copy.read_bytes(), BASE.read_bytes())
            copy.write_bytes(BASE.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
            materialize(out=out, check=True)
            copy.write_bytes(copy.read_bytes() + b"# unexpected change\n")
            with self.assertRaises(ValueError):
                materialize(out=out, check=True)

    def test_ring_border_against_direct_average(self):
        x = torch.randn(2, 4, 5, 8)
        for r in (2, 3):
            expected = torch.zeros_like(x)
            for i in range(5):
                for j in range(8):
                    samples = [
                        x[:, :, u, v] for u in range(5) for v in range(8) if max(abs(i - u), abs(j - v)) == r
                    ]
                    expected[:, :, i, j] = torch.stack(samples).mean(0)
            torch.testing.assert_close(ring_mean(x, r), expected)

    def test_masks_hard_negatives_and_conflicting_targets(self):
        boxes = torch.tensor(
            [[0.0, 0.2, 0.04, 0.02], [0.01, 0.201, 0.08, 0.02], [0.8, 0.5, 0.3, 0.2]], requires_grad=True
        )
        scores = torch.randn(2, 15, 21)
        b, y, x, obj, geo, t = select_points(boxes, torch.zeros(3), scores)
        self.assertFalse(t.requires_grad)
        self.assertEqual(int(geo.sum()), 1)
        self.assertEqual(int(obj.sum()), 2)
        neg = (b == 0) & (obj == 0)
        self.assertEqual(int(neg.sum()), 24)
        self.assertEqual(int((b == 1).sum()), 16)
        yy, xx = torch.meshgrid((torch.arange(15) + 0.5) / 15, (torch.arange(21) + 0.5) / 21, indexing="ij")
        valid = torch.ones(15, 21, dtype=torch.bool)
        for cx, cy, w, h in boxes:
            valid &= ((xx - cx).abs() > w / 2 + 1 / 21) | ((yy - cy).abs() > h / 2 + 1 / 15)
        torch.testing.assert_close(scores[0, y[neg], x[neg]], scores[0][valid].topk(24).values)
        with self.assertRaises(ValueError):
            select_points(boxes, torch.tensor([0.0, 0.5, 0.0]), scores)

    def test_kl_threshold_and_detach(self):
        losses = torch.tensor([[0.0, 0.0, 0.0, d] for d in (0.01, 0.0125, 0.025, 0.1)], requires_grad=True)
        q, _, c = utility_targets(losses)
        self.assertFalse(q.requires_grad or c.requires_grad)
        torch.testing.assert_close(c, torch.tensor([0.0, 0.25, 0.5, 1.0]))
        torch.testing.assert_close(q, (-losses.detach() / 0.3).softmax(1))
        logits = torch.randn_like(q, requires_grad=True)
        kl = F.kl_div(logits.log_softmax(-1), q, reduction="none").sum(1)
        loss = balanced_mean(kl * c, torch.tensor([1, 0, 0, 0]))
        manual = (q * (q.log() - logits.log_softmax(-1))).sum(1) * c
        torch.testing.assert_close(loss, manual[1:].sum() / 6)
        loss.backward()
        self.assertIsNone(losses.grad)
        torch.testing.assert_close(logits.grad, (logits.softmax(-1) - q) * c[:, None] / 6)

    def test_four_modes_and_weighted_sum(self):
        tap = SureHNP(8, 4, use_utility=True, use_scale=True)
        tap.capture = True
        x = torch.randn(2, 8, 9, 14)
        with torch.no_grad():
            tap.route_head.weight.normal_(std=0.2)
        soft = tap(x)
        base, r1, r2, scale, logits = tap.cache
        p = logits.softmax(1)
        dense = torch.stack(
            [base, base + 0.1 * tap.out(r1), base + 0.1 * tap.out(r2), base + 0.1 * tap.out(r1 + r2)], 1
        )
        torch.testing.assert_close(soft, (dense * p[:, :, None]).sum(1))
        batch = {
            "bboxes": torch.tensor([[0.251, 0.62, 0.01, 0.02], [0.77, 0.71, 0.14, 0.31]]),
            "batch_idx": torch.tensor([0, 1]),
        }
        scores = tap.probe(x.permute(0, 2, 3, 1))[..., 0]
        b, y, j, o, valid, t = select_points(batch["bboxes"], batch["batch_idx"], scores)
        raw = tap.probe(dense.permute(0, 3, 4, 1, 2)[b, y, j])
        bce = F.binary_cross_entropy_with_logits(raw[:, :, 0], o[:, None].expand(-1, 4), reduction="none")
        box = F.smooth_l1_loss(raw[:, :, 1:], t[:, None].expand(-1, 4, -1), reduction="none", beta=0.25).mean(
            -1
        )
        probe = (bce[o == 1].mean() + bce[o == 0].mean()) * 0.5 + box[valid].mean()
        scl = F.smooth_l1_loss(scale[b, 0, y, j][valid], t[valid, 2:].mean(1), beta=0.5)
        q, gap, conf = utility_targets(bce + box * valid[:, None])
        kl = (q * (q.log() - p[b, :, y, j].log())).sum(1) * conf
        route = (kl[o == 1].mean() + kl[o == 0].mean()) * 0.5
        for step, strength in [(0, 0.0), (9, 0.0), (10, 0.1), (18, 0.9), (19, 1.0), (31, 1.0)]:
            tap.epoch = step
            loss, metrics = auxiliary_loss(tap, batch, {})
            self.assertAlmostEqual(metrics["route_strength"], strength)
            torch.testing.assert_close(loss, 0.1 * (probe + scl + strength * route), rtol=1e-5, atol=1.0e-6)

    def test_intervention_and_strip(self):
        tap = SureHNP(8, 4, use_scale=True).eval()
        with torch.no_grad():
            tap.route_head.weight.normal_()
        x = torch.randn(2, 8, 9, 9)
        set_route(tap, None, True)
        learned = tap(x)
        means = tap.last_stats["mode_mean"]
        for mode in ("mean", "shuffle"):
            set_route(tap, mode, True)
            self.assertFalse(torch.allclose(learned, tap(x)))
            torch.testing.assert_close(torch.tensor(means), torch.tensor(tap.last_stats["mode_mean"]))
        strip_aux(tap)
        self.assertTrue(hasattr(tap, "scale_head") and tap.probe is None and tap.override is None)
        torch.testing.assert_close(learned, tap(x), rtol=0, atol=0)

    def test_epoch_not_last_batch(self):
        meter = EpochMetrics()
        for count, value, n in [(8, 2, 3), (2, 4, 1)]:
            meter.add(
                dict(
                    images=count,
                    n_pos=n,
                    n_geo=n,
                    n_neg=4,
                    probe=value,
                    p_mean=[value] * 4,
                    p_image_second=[value**2] * 4,
                    scale_mae_log2=value,
                    route_by_size={"8-16": dict(count=n, near=value, far=0.0)},
                )
            )
        avg = meter.summary()
        self.assertAlmostEqual(avg["probe"], 2.4)
        self.assertAlmostEqual(avg["scale_mae_log2"], 2.5)
        self.assertAlmostEqual(avg["route_by_size"]["8-16"]["near"], 2.5)
        self.assertAlmostEqual(avg["p_image_var"][0], 0.64)
        self.assertEqual(avg["n_pos"], 4)
