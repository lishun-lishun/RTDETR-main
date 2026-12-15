"""CPU regression tests for the R18 lift experiment matrix."""
import argparse
from collections import deque
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import torch

from UAV_R18_Lift_Suite import specs
from UAV_R18_Lift_Suite.backbones import ContextRotation, PairedDown, R18LiftPyramid, ScaleLift
from UAV_R18_Lift_Suite.effects import contrasts, subsets
from UAV_Scratch_8_Suite import train_queue
from UAV_Scratch_8_Suite.model import build, digest, validate_graph
from UAV_Scratch_8_Suite.train_single_exp import recipe


class LiftTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(min(4, torch.get_num_threads()))

    def test_matrix_and_recipe(self):
        self.assertEqual(specs.select("all"), specs.select("R18,A,B,C,AB,AC,BC,ABC"))
        self.assertEqual(specs.select("controls"), specs.select("route,untied,gain,free"))
        self.assertEqual(specs.select("full"), [specs.canonical(f"{i:02d}") for i in range(12)])
        for bad in ("01,a", "ABC,07", "CA", "A,"):
            with self.assertRaises(ValueError):
                specs.select(bad)
        for name in specs.EXPERIMENTS:
            specs.model_file(name)
        locked = recipe()
        self.assertEqual((locked["epochs"], locked["batch"], locked["imgsz"]), (150, 8, 640))
        self.assertFalse(any(locked[k] for k in ("pretrained", "amp", "cos_lr", "resume", "half")))
        self.assertEqual((locked["seed"], locked["warmup_epochs"], locked["lrf"]), (0, 2000, 1.0))
        self.assertTrue(locked["deterministic"])

    def test_interactions(self):
        values = {s: 70 + ("A" in s) + 2 * ("B" in s) - 4 * ("AB" in s) for s in subsets("ABC")}
        effects = {k: (avg, pairs) for k, avg, pairs in contrasts(values)}
        self.assertEqual(effects["A"], (-1, {"R18": 1, "B": -3, "C": 1, "BC": -3}))
        self.assertEqual(effects["AB"], (-4, {"R18": -4, "C": -4}))
        self.assertEqual(effects["ABC"][0], 0)
        values.pop("A")
        with self.assertRaises(ValueError):
            list(contrasts(values))

    def test_one_experiment_per_gpu(self):
        with TemporaryDirectory() as tmp:
            args = argparse.Namespace(project=Path(tmp), dataset="DUT-Anti-UAV", data=None,
                                      smoke=False, force_restart=False, execute=True)
            jobs = specs.select("all")
            workers = [Mock(pid=i, **{"poll.return_value": 0}) for i in range(8)]
            devices = list(map(str, range(8)))
            with patch.object(train_queue.subprocess, "Popen", side_effect=workers) as spawn, \
                    patch.object(train_queue.time, "sleep") as sleep, patch("builtins.print"):
                rc = train_queue.dispatch(args, Path(tmp), deque(jobs), devices, specs)
            self.assertEqual(rc, 0)
            self.assertEqual(spawn.call_count, 8)
            sleep.assert_called_once()
            for i, call in enumerate(spawn.call_args_list):
                cmd = call.args[0]
                self.assertEqual(cmd[cmd.index("--exp") + 1], jobs[i])
                self.assertEqual(cmd[cmd.index("--device") + 1], "0")
                self.assertEqual(call.kwargs["env"]["CUDA_VISIBLE_DEVICES"], str(i))
                self.assertIn("--execute", cmd)
                self.assertNotIn("--force-restart", cmd)

    @torch.no_grad()
    def test_neutral_context_equals_native_baseline(self):
        base = build(specs.R18, specs).eval()
        name = specs.canonical("C")
        changed = build(name, specs).eval()
        self.assertEqual(digest(validate_graph(base, specs.R18, specs)), digest(validate_graph(changed, name, specs)))
        actual = changed.model[0]
        # Exercise the actual model parser and the complete stem, including the max-pool.
        image = torch.randn(2, 3, 96, 128)
        z = image
        native = []
        for i, layer in enumerate(base.model[:8]):
            z = layer(z)
            if i >= 5:
                native.append(z)
        torch.testing.assert_close(actual(image), tuple(native), rtol=0, atol=0)

    @torch.no_grad()
    def test_controls_start_at_matched_functions(self):
        x = torch.randn(2, 3, 96, 128)
        for main, control in (("A", "free"), ("B", "untied"), ("C", "gain")):
            with self.subTest(control=control):
                torch.manual_seed(0)
                expected = R18LiftPyramid(main).eval()(x)
                torch.manual_seed(0)
                torch.testing.assert_close(R18LiftPyramid(control).eval()(x), expected, rtol=0, atol=0)

    @torch.no_grad()
    def test_paired_dc_detail_and_deployment(self):
        layer = PairedDown(8)
        weight = layer.kernel().view(8, 2, 8, 2, 2)
        means = weight.mean((-1, -2), keepdim=True)
        torch.testing.assert_close(means[:, 0], means[:, 1])
        torch.testing.assert_close((weight - means)[:, 0], -(weight - means)[:, 1])
        x = torch.randn(3, 8, 24, 20)
        layer.train()(x)
        expected = layer.eval()(x)
        layer.switch_to_deploy()
        layer.switch_to_deploy()
        self.assertEqual(list(layer.children()), [layer.deploy])
        torch.testing.assert_close(expected, layer(x))

    def test_analysis_adjoint_and_inverse(self):
        for tied in (True, False):
            layer = ScaleLift(8, tied=tied).double()
            x = torch.randn(2, 8, 16, 12, dtype=torch.float64, requires_grad=True)
            y = torch.randn(2, 16, 8, 6, dtype=torch.float64, requires_grad=True)
            if tied:
                torch.testing.assert_close((layer.analysis(x)*y).sum(), (x*layer.predict(y)).sum())
            else:
                with torch.no_grad():
                    layer.independent.add_(0.01)
            rx, ry = layer.inverse(*layer(x, y))
            torch.testing.assert_close((rx, ry), (x, y), rtol=0, atol=1e-12)
            (rx.sum() + ry.sum()).backward()
            for p in (x, y):
                torch.testing.assert_close(p.grad, torch.ones_like(p))

    @torch.no_grad()
    def test_rotation_is_not_gain(self):
        layer = ContextRotation().double()
        fine = torch.randn(2, 128, 8, 12, dtype=torch.float64)
        deep = torch.randn(2, 512, 2, 3, dtype=torch.float64)
        torch.testing.assert_close(layer(fine, deep), fine)
        layer.angle.weight.normal_()
        rotated = layer(fine, deep)
        self.assertGreater((rotated - fine).abs().max().item(), 0.1)

        def norms(x):
            return x.reshape(2, 64, 2, 8, 12).square().sum(2)

        torch.testing.assert_close(norms(rotated), norms(fine), rtol=0, atol=1e-12)

    def test_all_paths_receive_gradients(self):
        for variant in filter(None, specs.EXPERIMENTS.values()):
            with self.subTest(variant=variant):
                torch.manual_seed(0)
                net = R18LiftPyramid(variant).train()
                y = net(torch.randn(2, 3, 96, 128))
                self.assertEqual([v.shape[1:] for v in y], [(128, 12, 16), (256, 6, 8), (512, 3, 4)])
                sum(v.mean() for v in y).backward()
                for key, p in net.named_parameters():
                    self.assertIsNotNone(p.grad, key)
                    self.assertTrue(torch.isfinite(p.grad).all(), key)
                if net.rotate:
                    self.assertGreater(net.rotate.angle.weight.grad.abs().sum().item(), 0)


if __name__ == "__main__":
    unittest.main()
