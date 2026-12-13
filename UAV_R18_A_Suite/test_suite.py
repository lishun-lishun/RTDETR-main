"""Run with python -m unittest UAV_R18_A_Suite.test_suite. No CUDA or model files needed."""
import argparse
import os
import tempfile
import unittest
from collections import deque
from pathlib import Path
from unittest.mock import patch

import torch
import yaml
from torch.nn import functional as F

from UAV_Scratch_8_Suite.model import build, digest, validate_graph
from UAV_Scratch_8_Suite.specs import R18, R18_YAML
from UAV_Scratch_8_Suite.train_queue import dispatch, gpu_list
from UAV_Scratch_8_Suite.train_single_exp import recipe
from . import specs
from .backbones import R18APyramid


class BackboneTests(unittest.TestCase):
    def test_no_pretraining_and_native_head(self):
        from ultralytics.nn.tasks import RTDETRDetectionModel

        native = yaml.safe_load(R18_YAML.read_text(encoding="utf-8"))
        native["nc"] = 1
        self.assertEqual(specs.spec(R18), native)
        hashes = set()
        with (patch.object(torch, "load", side_effect=AssertionError("unexpected checkpoint")),
              patch.object(torch.hub, "load_state_dict_from_url", side_effect=AssertionError("unexpected download")),
              patch.object(RTDETRDetectionModel, "load", side_effect=AssertionError("unexpected transfer"))):
            for name in specs.EXPERIMENTS:
                with self.subTest(name=name):
                    model = build(name, specs)
                    head = validate_graph(model, name, specs)
                    self.assertEqual([head[i].conv.in_channels for i in (0, 4, 9)], [512, 256, 128])
                    self.assertEqual(head[1].fc1.out_features, 1024)
                    hashes.add(digest(head))
                    self.assertFalse(any("HRNet" in type(m).__name__ for m in model.modules()))
                    model.eval().fuse(verbose=False)
                    self.assertEqual(sum(p.numel() for p in model.parameters()), 19_873_044)
        self.assertEqual(len(hashes), 1)

    @torch.no_grad()
    def test_exchange_factorial(self):
        images = torch.randn(2, 3, 96, 128)
        base = build(R18, specs).eval().model
        low = base[:5](images)
        x = base[5].blocks[0](low)
        upper = base[6].blocks[0](x)
        p4 = base[6].blocks[1](upper)
        p5 = base[7](p4)
        b = base[5].blocks[1]
        for i in range(1, 5):
            with self.subTest(variant=i):
                body = build(specs.canonical(f"A{i}"), specs).eval().model[0]
                left = F.pixel_unshuffle(low[:, :16], 2) if i in (2, 4) else x[:, :64]
                right = F.pixel_shuffle(upper, 2) if i in (3, 4) else x[:, 64:]
                p3 = F.relu(x + b.branch2b(b.branch2a(torch.cat([left, right], 1))))
                torch.testing.assert_close(body(images), (p3, p4, p5))

    def test_transition_projections(self):
        a5 = R18APyramid("A5").p3.blocks[0].short.conv
        self.assertEqual((a5.groups, a5.kernel_size, a5.stride), (4, (2, 2), (2, 2)))
        self.assertEqual(a5.weight.numel(), 128 * 64)
        a6 = R18APyramid("A6").p3.blocks[0].short.pool
        self.assertEqual((a6.kernel_size, a6.stride, a6.padding, a6.count_include_pad), (3, 2, 1, False))
        ramp = torch.arange(8.).expand(1, 1, 8, 8)
        torch.testing.assert_close(a6(ramp)[..., 0, :], torch.tensor([[[0.5, 2., 4., 6.]]]))

    def test_profiler_budget(self):
        key = specs.canonical("A5")
        reference = dict(gflops=58.0, counter="torch.utils.flop_counter")
        value = reference["gflops"] - 2 * 64 * 80 * 80 / 1e9
        self.assertTrue(specs.valid_budget(key, 19_873_044, 58.0, reference))
        self.assertFalse(specs.valid_budget(key, 19_873_044, value, reference))
        reference["counter"] = "thop (approximate)"
        self.assertTrue(specs.valid_budget(key, 19_873_044, value, reference))
        self.assertFalse(specs.valid_budget(specs.canonical("A6"), 19_873_044, value, reference))
        self.assertFalse(specs.valid_budget(key, 19_873_043, 58.0, reference))

    @torch.no_grad()
    def test_paired_bias_and_directional_coordinates(self):
        pair = R18APyramid("A7").stem[2].eval()
        pair.norm.running_mean.normal_()
        pair.norm.bias.normal_()
        x = torch.randn(2, 32, 9, 9)
        y = pair(x)
        pair.switch_to_deploy()
        pair.switch_to_deploy()
        torch.testing.assert_close(y, pair(x), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(pair.conv.bias[48:], -pair.conv.bias[32:48])
        torch.testing.assert_close(pair.conv.weight[48:], -pair.conv.weight[32:48])
        ref = build(R18, specs).model[5].blocks[0].branch2a.conv.weight
        a8 = build(specs.canonical("A8"), specs).model[0].p3.blocks[0].branch2a
        torch.testing.assert_close(a8.effective_weight(), ref, rtol=0, atol=1e-7)
        p = a8.project(ref)
        torch.testing.assert_close(a8.project(p), p, rtol=0, atol=1e-7)
        self.assertFalse(torch.equal(ref, a8.conv.weight))

    def test_gradients(self):
        for key in specs.select("all"):
            with self.subTest(name=key):
                torch.manual_seed(0)
                body = R18APyramid(specs.EXPERIMENTS[key])
                features = body(torch.rand(2, 3, 96, 96))
                self.assertEqual([f.shape[1:] for f in features], [(128, 12, 12), (256, 6, 6), (512, 3, 3)])
                sum(f.square().mean() for f in features).backward()
                for name, parameter in body.named_parameters():
                    grad = parameter.grad
                    self.assertTrue(grad is not None and torch.isfinite(grad).all() and grad.abs().max() > 0, name)


class LauncherTests(unittest.TestCase):
    def test_recipe_and_selection(self):
        from UAV_10Backbones_Suite.train_single_exp import load_base_cfg_overrides
        self.assertEqual(recipe(), dict(load_base_cfg_overrides(), gradient_accumulation=1, half=False, resume=False))
        self.assertEqual(recipe(True), dict(recipe(), epochs=2))
        self.assertEqual(specs.select("all"), [specs.canonical(f"A{i}") for i in range(1, 9)])
        self.assertEqual(specs.select("R18"), [R18])
        with self.assertRaises(ValueError):
            specs.select("A1,a1")
        with self.assertRaises(ValueError):
            specs.select("A9")

    def test_dispatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            parent = Path(tmp).resolve()
            args = argparse.Namespace(project=parent, smoke=False, force_restart=False, execute=True,
                                      dataset="DUT-Anti-UAV", data=None)
            with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0,1,2,3,4,5,6,7"}):
                devices = gpu_list("0,1,2,3,4,5,6,7")
            with patch("subprocess.Popen") as launch, patch("time.sleep") as step, patch("builtins.print"):
                launch.return_value.poll.return_value = 0
                step.side_effect = lambda _: self.assertEqual(launch.call_count, 8)
                self.assertEqual(dispatch(args, parent, deque(specs.select("all")), devices, specs), 0)
                step.assert_called_once()
                for i, call in enumerate(launch.call_args_list):
                    cmd = call.args[0]
                    self.assertEqual(Path(cmd[2]), specs.SUITE / "train_single_exp.py")
                    self.assertEqual(cmd[cmd.index("--exp") + 1], specs.canonical(f"A{i + 1}"))
                    self.assertEqual(cmd[cmd.index("--device") + 1], "0")
                    self.assertEqual(call.kwargs["env"]["CUDA_VISIBLE_DEVICES"], str(i))
                    self.assertIn("--execute", cmd)
                    self.assertNotIn("--smoke", cmd)


if __name__ == "__main__":
    unittest.main()
