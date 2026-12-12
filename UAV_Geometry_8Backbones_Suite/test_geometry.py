"""CPU-only regression tests. No dataset, CUDA or pretrained downloads needed."""
import os
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

import torch
import yaml
from torch.nn import functional as F

from UAV_Geometry_8Backbones_Suite import backbones as b
from UAV_Geometry_8Backbones_Suite import train_queue as queue
from UAV_Geometry_8Backbones_Suite.install import install
from UAV_Geometry_8Backbones_Suite.runtime import bind_gpu
from UAV_Geometry_8Backbones_Suite.specs import (
    CLASSES, EXPERIMENTS, HRNET, R18, ROOT, model_file, model_yaml, select,
)
from UAV_Geometry_8Backbones_Suite.train_single_exp import (
    prepare_run, recipe, run_lock, verify_args, verify_results,
)


class GeometryTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(72)
        torch.set_num_threads(2)

    def test_shapes_backward_and_twice_fused(self):
        x = torch.rand(2, 3, 64, 64)
        for name in CLASSES:
            with self.subTest(name=name):
                m = getattr(b, name)()
                out = m(x)
                self.assertEqual([t.shape[1:] for t in out], [(128, 8, 8), (256, 4, 4), (512, 2, 2)])
                sum(t.square().mean() for t in out).backward()
                for k, p in m.named_parameters():
                    self.assertIsNotNone(p.grad, k)
                    self.assertTrue(torch.isfinite(p.grad).all(), k)
                with torch.no_grad():
                    before = m.eval()(x)
                    after = m.fuse().fuse()(x)
                    torch.testing.assert_close(before, after, rtol=1e-4, atol=1e-5)
                    self.assertFalse(any(isinstance(l, (b.CenteredKernel, torch.nn.BatchNorm2d))
                                         for l in m.modules()))

    def test_k01_sibling_exits(self):
        m = b.K01_LatePyramidNet().eval()
        x = torch.randn(1, 64, 16, 16)
        before = m.features(x)
        with torch.no_grad():
            m.s4[0].conv.weight.zero_()
        after = m.features(x)
        self.assertFalse(torch.equal(before[1], after[1]))
        torch.testing.assert_close(before[2], after[2])

    def test_k02_cell_consistency(self):
        m = b.K02_MeanConsistentNet()
        x = torch.randn(1, 96, 8, 12)
        mean = F.avg_pool2d(x, 2)
        target = torch.randn_like(mean)
        out = m.correct(x, mean, target)
        torch.testing.assert_close(F.avg_pool2d(out, 2), torch.lerp(mean, target, m.alpha.sigmoid()))
        torch.testing.assert_close(out[..., ::2, ::2] - out[..., 1::2, 1::2],
                                   x[..., ::2, ::2] - x[..., 1::2, 1::2])

    def test_k03_extrema(self):
        x = torch.randn(2, 16, 8, 12)
        pos, neg = b.K03_BipolarNet.extrema(x)
        torch.testing.assert_close((pos, neg), b.K03_BipolarNet.extrema(x + 2))
        torch.testing.assert_close((neg, pos), b.K03_BipolarNet.extrema(-x))

    def test_k04_inverse(self):
        x = torch.randn(2, 128, 8, 8)
        block = b.Coupling(128).eval()
        torch.testing.assert_close(block.inverse(block(x)), x)

    def test_k05_covariance(self):
        m = b.K05_CovarianceNet()
        z = torch.randn(2, 16, 8, 8)
        self.assertTrue(m.suppress(z).norm() <= z.norm())
        torch.testing.assert_close(m.suppress(z), m.suppress(z + 1))
        torch.testing.assert_close(m.suppress(torch.ones_like(z)), torch.zeros_like(z))

    def test_k06_commutator(self):
        m = b.K06_ScaleCommutatorNet()
        m.phi = torch.nn.Conv2d(96, 96, 1)
        x = torch.randn(1, 96, 8, 8)
        self.assertLess(m.commutator(x, F.avg_pool2d(x, 2)).abs().max(), 1e-5)

    def test_k07_moments(self):
        layer = b.CenteredKernel(8, 16)
        w = layer.projected()
        axis = torch.arange(4) - 1.5
        for a in (axis, axis[:, None]):
            self.assertLess((w * a).sum((-2, -1)).abs().max(), 1e-6)

    def test_k08_edge_conservation(self):
        for h, w in ((1, 1), (2, 3), (7, 9)):
            x = torch.randn(2, 16, h, w)
            y = b.K08_TransportNet.transport(x, torch.randn(2, 5, h, w))
            torch.testing.assert_close(x.sum((-2, -1)), y.sum((-2, -1)), atol=1e-5, rtol=1e-5)


class ProtocolTests(unittest.TestCase):
    def test_native_graph(self):
        self.assertEqual(len(EXPERIMENTS), 10)
        baseline = yaml.safe_load((ROOT / "UAV_Q2_8Backbones_Suite/configs/00_Baseline_R18.yaml").read_text(
            encoding="utf-8"))
        for name in EXPERIMENTS:
            cfg = yaml.safe_load(model_file(name).read_text(encoding="utf-8"))
            self.assertEqual(cfg, yaml.safe_load(model_yaml(name)))
            if name == HRNET:
                self.assertEqual(cfg["backbone"][0][-1], [False])
            if name == R18:
                self.assertEqual(cfg["backbone"], baseline["backbone"])
            for src, _, _, _ in cfg["head"]:
                if isinstance(src, list) and name != R18:
                    src[:] = [s + 4 if s >= 0 else s for s in src]
            for node in cfg["head"]:
                if isinstance(node[0], int) and node[0] >= 0 and name != R18:
                    node[0] += 4
            self.assertEqual(cfg["head"], baseline["head"])

    def test_recipe_exact_and_fail_closed(self):
        cfg = yaml.safe_load((ROOT / "ultralytics/cfg/anti_detr_default.yaml").read_text(encoding="utf-8"))
        for k in ("micro_batch", "test_batch"):
            cfg.pop(k)
        cfg.update(plots=True, momentum=0.937, gradient_accumulation=1, resume=False, half=False)
        self.assertEqual(recipe(), cfg)
        self.assertEqual(recipe(True), dict(cfg, epochs=2))
        with tempfile.TemporaryDirectory() as td:
            run = Path(td) / R18
            run.mkdir()
            for key, bad in (("amp", True), ("cos_lr", True), ("seed", False),
                             ("lrf", 0.1), ("warmup_epochs", 3), ("deterministic", False)):
                (run / "args.yaml").write_text(yaml.safe_dump(dict(cfg, model=R18, **{key: bad})))
                with self.assertRaises(RuntimeError):
                    verify_args(run)

    def test_restart_removes_only_requested_child(self):
        with tempfile.TemporaryDirectory() as td:
            parent = Path(td).resolve()
            run = prepare_run(parent, R18)
            keep = prepare_run(parent, HRNET) / "results.csv"
            keep.write_text("unchanged")
            (run / "results.csv").write_text("epoch\n1\n2\n1\n2\n")
            (run / "args.yaml").write_text(yaml.safe_dump(dict(recipe(True), model=R18)))
            with self.assertRaises(RuntimeError):
                verify_results(run, True)
            with self.assertRaises(RuntimeError):
                prepare_run(parent, R18)
            with self.assertRaises(ValueError):
                prepare_run(parent, "..", force=True)
            with run_lock(parent, R18):
                with self.assertRaises(RuntimeError):
                    with run_lock(parent, R18):
                        self.fail("Duplicate run lock acquired")
            self.assertFalse(list(prepare_run(parent, R18, force=True).iterdir()))
            self.assertEqual(keep.read_text(), "unchanged")

    def test_install_repeatedly(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "tasks.py"
            path.write_text("from ultralytics.nn.modules.exp28_plus import HRNetRepStarFast\n"
                            "def parser():\n    for m in []:\n        if False: pass\n"
                            "        elif m is HRNetFeature:\n            pass\n")
            self.assertTrue(install(path))
            before = path.read_bytes()
            self.assertFalse(install(path))
            self.assertEqual(before, path.read_bytes())

    def test_queue_masks_and_single_worker_per_card(self):
        from contextlib import redirect_stdout
        from io import StringIO
        seen = []
        class Child:
            def __init__(self, cmd, **kwargs):
                self.pid = len(seen)
                seen.append((kwargs["env"]["CUDA_VISIBLE_DEVICES"], cmd[cmd.index("--exp") + 1]))
                self.cmd = cmd

            def poll(self):
                return int(self.pid == 2)

        with tempfile.TemporaryDirectory() as td, patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(ValueError):
                queue.gpu_list("1,1")
            with self.assertRaises(ValueError):
                select("K01,K01_LatePyramidNet")
            args = Namespace(project=Path(td), data=None, dataset="DUT-Anti-UAV", gpus="0,1,2,3,4,5,6,7",
                             only="all", execute=True, force_restart=False, smoke=False)
            with patch.object(queue.subprocess, "Popen", Child), patch.object(queue.time, "sleep"), redirect_stdout(StringIO()):
                self.assertEqual(queue.run(args), 1)
            self.assertEqual(seen, [(str(i % 8), e) for i, e in enumerate(EXPERIMENTS)])
            os.environ["CUDA_VISIBLE_DEVICES"] = "6"
            self.assertEqual(bind_gpu("0"), "6")
            self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "6")


if __name__ == "__main__":
    unittest.main()
