"""CPU-only contract and numerical tests. No network access or existing weights required."""
import argparse
import os
import tempfile
import unittest
from collections import deque
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn
import yaml

from .backbones import IsoFold, Layer, ScaleKernel, ScratchPyramid
from .model import build, digest, validate_graph
from .specs import EXPERIMENTS, R18, R18_YAML, canonical, model_file, select
from .train_queue import dispatch, gpu_list
from .train_single_exp import prepare, recipe


class ArchitectureTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

    def test_original_graph_and_initialization(self):
        reference = yaml.safe_load(R18_YAML.read_text(encoding="utf-8"))
        reference["nc"] = 1
        self.assertEqual(yaml.safe_load(model_file(R18).read_text(encoding="utf-8")), reference)
        hashes = set()
        # Import first so the test covers model construction, not optional library startup.
        from ultralytics.nn.tasks import RTDETRDetectionModel
        with patch.object(torch, "load", side_effect=AssertionError("Checkpoint read")), \
                patch.object(torch.hub, "load_state_dict_from_url", side_effect=AssertionError("Download")), \
                patch.object(RTDETRDetectionModel, "load", side_effect=AssertionError("Weight transfer")):
            for name in EXPERIMENTS:
                with self.subTest(name=name):
                    model = build(name)
                    head = validate_graph(model, name)
                    hashes.add(digest(head))
                    self.assertEqual([m.conv.in_channels for m in (head[0], head[4], head[9])], [512, 256, 128])
                    self.assertEqual(head[1].fc1.out_features, 1024)
                    self.assertFalse(any("HRNet" in type(m).__name__ for m in model.modules()))
        self.assertEqual(len(hashes), 1)

    def test_variant_initializations_match_controls(self):
        def init(variant):
            torch.manual_seed(0)
            return digest(ScratchPyramid(variant))
        self.assertEqual(init("bridge"), init("plain"))
        self.assertEqual(init("compact"), init("null"))

    def test_bridge_and_background_constraints(self):
        layer = Layer(32, 128, 4, 4, constraint="quadrants")
        q = layer.effective_weight().reshape(128, 32, 2, 2, 2, 2)
        self.assertLess(float(q.detach().sum((3, 5)).abs().max()), 1e-6)
        layer = Layer(64, 128, 3, 2, constraint="rows_columns")
        k = layer.effective_weight()[96:].detach()
        for axis in (-1, -2):
            self.assertLess(float(k.sum(axis).abs().max()), 1e-6)
        background = torch.randn(1, 64, 3, 1) + torch.randn(1, 64, 1, 3)
        self.assertLess(float(nn.functional.conv2d(background, k).abs().max()), 1e-5)

    def test_iso_gradient_and_inversion(self):
        fold = IsoFold().double()
        q = fold.matrix()
        torch.testing.assert_close(q.T @ q, torch.eye(128, dtype=q.dtype), rtol=0., atol=1e-12)
        x = torch.randn(2, 32, 12, 8, dtype=torch.float64, requires_grad=True)
        y = fold(x)
        g = torch.randn_like(y)
        torch.testing.assert_close(x.norm(), y.norm())
        y.backward(g)
        torch.testing.assert_close(g.norm(), x.grad.norm())

    def test_shared_spatial_private_dc(self):
        mod = ScaleKernel()
        kernels = [mod.kernel(i) for i in range(2)]
        for i, k in enumerate(kernels):
            torch.testing.assert_close(k.sum((-1, -2), keepdim=True), mod.dc[i])
        torch.testing.assert_close(*(k-k.mean((-1, -2), keepdim=True) for k in kernels))
        self.assertIsNot(mod.norms[0], mod.norms[1])

    def test_backward_and_deployment(self):
        for variant in list(EXPERIMENTS.values())[1:]:
            with self.subTest(variant=variant):
                body = ScratchPyramid(variant)
                x = torch.randn(2, 3, 96, 96)
                features = body(x)
                self.assertEqual([tuple(f.shape[1:]) for f in features], [(128, 12, 12), (256, 6, 6), (512, 3, 3)])
                sum(f.square().mean() for f in features).backward()
                for key, p in body.named_parameters():
                    self.assertTrue(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().max() > 0, key)
                body.eval()
                with torch.no_grad():
                    before = body(x)
                    for _ in range(2):
                        for m in body.modules():
                            if hasattr(m, "switch_to_deploy"):
                                m.switch_to_deploy()
                        torch.testing.assert_close(body(x), before, rtol=1e-4, atol=2e-5)
                self.assertFalse(any(isinstance(m, nn.BatchNorm2d) for m in body.modules()))


class ProtocolTests(unittest.TestCase):
    def test_recipe(self):
        from UAV_10Backbones_Suite.train_single_exp import load_base_cfg_overrides
        self.assertEqual(recipe(), dict(load_base_cfg_overrides(), gradient_accumulation=1, half=False, resume=False))
        self.assertEqual(recipe(True), dict(recipe(), epochs=2))
        self.assertEqual(recipe()["momentum"], 0.9)
        self.assertFalse(recipe()["amp"] or recipe()["cos_lr"] or recipe()["pretrained"])
        with patch("UAV_Scratch_8_Suite.train_single_exp.yaml.safe_load", return_value={"amp": True}):
            with self.assertRaises(ValueError):
                recipe()

    def test_archive_never_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            parent = Path(tmp).resolve()
            run = prepare(parent, R18, False)
            (run / "results.csv").write_text("old", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                prepare(parent, R18, False)
            prepare(parent, R18, True)
            self.assertFalse(any(run.iterdir()))
            self.assertEqual(next((parent / "_previous").glob("*/results.csv")).read_text(), "old")

    def test_eight_concurrent_jobs(self):
        ids = "0,1,2,3,4,5,6,7"
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": ids}):
            parent = Path(tmp).resolve()
            args = argparse.Namespace(project=parent, smoke=False, force_restart=False, execute=True,
                                      dataset="DUT-Anti-UAV", data=None)
            with patch("subprocess.Popen") as launch, patch("time.sleep") as step, patch("builtins.print"):
                launch.return_value.poll.return_value = 0
                step.side_effect = lambda _: self.assertEqual(launch.call_count, 8)
                self.assertEqual(dispatch(args, parent, deque(select("all")), gpu_list(ids)), 0)
                step.assert_called_once()
                for idx, call in enumerate(launch.call_args_list):
                    cmd = call.args[0]
                    self.assertEqual(cmd[cmd.index("--exp")+1], canonical(f"{idx:02d}"))
                    self.assertEqual(cmd[cmd.index("--device")+1], "0")
                    self.assertEqual(call.kwargs["env"]["CUDA_VISIBLE_DEVICES"], str(idx))
                    self.assertIn("--execute", cmd)
                    self.assertNotIn("--smoke", cmd)
            with self.assertRaises(ValueError):
                select("00,00")
            with self.assertRaises(ValueError):
                gpu_list("0,0")


if __name__ == "__main__":
    unittest.main()
