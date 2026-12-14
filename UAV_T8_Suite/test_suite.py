"""Run from the repo root with python -m unittest UAV_T8_Suite.test_suite."""
import argparse
import tempfile
import unittest
from collections import deque
from pathlib import Path
from unittest.mock import Mock, patch

import torch

from UAV_R18_T_Suite.backbones import R18TPyramid
from UAV_Scratch_8_Suite import train_queue
from UAV_Scratch_8_Suite.train_single_exp import recipe
from UAV_T8_Suite import specs
from UAV_T8_Suite.backbones import T8Pyramid, pool


class T8Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(min(4, torch.get_num_threads()))

    def test_graph_and_recipe(self):
        self.assertEqual(specs.select("all"), [specs.canonical(f"V{i}") for i in range(1, 9)])
        self.assertEqual(len(specs.select("full")), 10)
        with self.assertRaises(ValueError):
            specs.select("V2,v2")
        for name in specs.EXPERIMENTS:
            specs.model_file(name)
            if name != specs.R18:
                self.assertEqual(specs.spec(name)["head"], specs.spec("T8_MeanDetail")["head"])
        locked = recipe()
        self.assertEqual((locked["epochs"], locked["batch"], locked["imgsz"]), (150, 8, 640))
        self.assertFalse(any(locked[k] for k in ("pretrained", "amp", "cos_lr", "resume", "half")))

    def test_dispatch(self):
        for slots in (1, 8):
            with self.subTest(slots=slots), tempfile.TemporaryDirectory() as tmp:
                args = argparse.Namespace(project=Path(tmp), dataset="DUT-Anti-UAV", data=None,
                                          smoke=False, force_restart=False, execute=True)
                jobs = specs.select("all")
                workers = [Mock(pid=i, **{"poll.return_value": 0}) for i in range(8)]
                devices = list(map(str, range(slots)))
                counts = []
                with patch.object(train_queue.subprocess, "Popen", side_effect=workers) as spawn, \
                     patch.object(train_queue.time, "sleep", side_effect=lambda _: counts.append(spawn.call_count)), \
                     patch("builtins.print"):
                    rc = train_queue.dispatch(args, Path(tmp), deque(jobs), devices, specs)
                self.assertEqual(rc, 0)
                self.assertEqual(counts, list(range(slots, 9, slots)))
                for i, call in enumerate(spawn.call_args_list):
                    cmd = call.args[0]
                    self.assertEqual(cmd[cmd.index("--exp") + 1], jobs[i])
                    self.assertEqual(cmd[cmd.index("--device") + 1], "0")
                    self.assertEqual(call.kwargs["env"]["CUDA_VISIBLE_DEVICES"], str(i % slots))
                    self.assertIn("--execute", cmd)
                    self.assertNotIn("--force-restart", cmd)

    def test_backprop_all_parameters(self):
        for variant in specs.CANDIDATES.values():
            with self.subTest(variant=variant):
                torch.manual_seed(0)
                net = T8Pyramid(variant).train()
                y = net(torch.randn(2, 3, 96, 128))
                self.assertEqual([v.shape[1:] for v in y], [(128, 12, 16), (256, 6, 8), (512, 3, 4)])
                sum(v.square().mean() for v in y).backward()
                for key, p in net.named_parameters():
                    self.assertIsNotNone(p.grad, key)
                    self.assertTrue(torch.isfinite(p.grad).all(), key)

    @torch.no_grad()
    def test_neutral_initial_conditions(self):
        x = torch.randn(2, 3, 96, 128)
        torch.manual_seed(0)
        expected = R18TPyramid("T8").eval()(x)
        for variant in ("V1", "V2", "V3"):
            torch.manual_seed(0)
            torch.testing.assert_close(T8Pyramid(variant).eval()(x), expected)

    @torch.no_grad()
    def test_v6_mean_before_relu(self):
        net = T8Pyramid("V6").eval()
        for i, layer in enumerate((net.r3, net.r4)):
            x = torch.randn(2, 128 << i, 16, 12)
            layer.act = torch.nn.Identity()
            out, low = net.stage(x, layer, i)
            torch.testing.assert_close(pool(out), low, atol=1e-6, rtol=1e-6)

    @torch.no_grad()
    def test_v7_folding_after_bn_updates(self):
        net = T8Pyramid("V7")
        x = torch.randn(2, 3, 96, 128)
        net.train()(x)
        expected = net.eval()(x)
        for layer in (net.r3, net.r4):
            layer.branch2a.switch_to_deploy()
            layer.branch2a.switch_to_deploy()
            self.assertEqual(sum(isinstance(m, torch.nn.Conv2d) for m in layer.branch2a.modules()), 1)
        torch.testing.assert_close(net(x), expected, rtol=1e-4, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
