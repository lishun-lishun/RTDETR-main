"""CPU unit checks. Run from repository root: python -m unittest UAV_B4_Neck_Suite.test_suite -v"""
import argparse
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import yaml

from UAV_B4_Neck_Suite.install import BRANCH, HOOK, TASKS, install
from UAV_B4_Neck_Suite.necks import CellFusion, Detail, expand, mean
from UAV_B4_Neck_Suite.specs import B4_YAML, CANDIDATES, NAMES, ROOT, config, output, select
from UAV_B4_Neck_Suite.train_queue import command, environment, gpu_list, gpu_slots, run
from UAV_B4_Neck_Suite.train_single_exp import prepare, recipe
from ultralytics.nn.modules.block import RepC3


class NeckTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.coarse = torch.randn(2, 32, 5, 7)
        self.native = torch.randn(2, 32, 10, 14)
        self.block = RepC3(64, 32, n=3, e=.5).eval()

    def test_unchanged_control(self):
        result = CellFusion(self.block, "N01")([self.coarse, self.native])
        base = self.block(torch.cat((expand(self.coarse), self.native), 1))
        torch.testing.assert_close(result, self.native + base)

    def test_invariants_and_gradients(self):
        detail = Detail()
        torch.testing.assert_close(mean(detail(self.native)), torch.zeros_like(self.coarse))
        for code in CANDIDATES:
            with self.subTest(code=code):
                x = self.native.clone().requires_grad_()
                y = self.coarse.clone().requires_grad_()
                f = CellFusion(self.block, code)
                f.zero_grad(set_to_none=True)
                z = f([y, x])
                self.assertEqual(z.shape, x.shape)
                if code in ("N02", "N03", "N06", "N07", "N08"):
                    torch.testing.assert_close(detail(z), detail(x), atol=1e-6, rtol=1e-5)
                if code == "N04":
                    self.assertTrue((z * x >= 0).all())
                    self.assertTrue((z.abs() <= 2 * x.abs()).all())
                z.square().mean().backward()
                for t in [x, y, *f.parameters()]:
                    self.assertIsNotNone(t.grad)
                    self.assertTrue(torch.isfinite(t.grad).all())
                    self.assertGreater(float(t.grad.abs().max()), 0)

    def test_summary_response(self):
        native = self.native + expand(torch.randn_like(self.coarse))
        for code in ("N02", "N03"):
            f = CellFusion(self.block, code)
            delta = f([self.coarse, native]) - native
            before = f([self.coarse, self.native]) - self.native
            if code == "N03":  # adding a cell constant leaves peak-minus-mean unchanged
                torch.testing.assert_close(delta, before, atol=1e-6, rtol=1e-5)
            else:
                self.assertFalse(torch.allclose(delta, before))


class SuiteTests(unittest.TestCase):
    def test_eight_configs_and_original(self):
        self.assertEqual(select("all"), CANDIDATES)
        self.assertEqual(len(select("all")), 8)
        self.assertEqual(len(select("with_base")), 9)
        base = yaml.safe_load(B4_YAML.read_text(encoding="utf-8"))
        self.assertEqual(base["backbone"][0][3], [True])
        for code in CANDIDATES:
            self.assertEqual(yaml.safe_load(config(code).read_text(encoding="utf-8")), dict(base, b4_neck=code))
        with self.assertRaises(ValueError):
            select("N01,n01")

    def test_recipe(self):
        from UAV_10Backbones_Suite.train_single_exp import ANTI_DETR_RECIPE
        original = recipe()
        self.assertEqual(original, ANTI_DETR_RECIPE)
        self.assertEqual(recipe(True), dict(original, epochs=2))
        for k, v in dict(epochs=150, batch=8, imgsz=640, momentum=.9, amp=False, cos_lr=False,
                         warmup_epochs=2000, lrf=1., pretrained=False, deterministic=True, seed=0).items():
            self.assertEqual(original[k], v)

    def test_gpu_mapping(self):
        args = argparse.Namespace(project=ROOT, dataset="DUT-Anti-UAV", data=None, smoke=False,
                                  force_restart=True, execute=True)
        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0,1,2,3,4,5,6,7"}):
            ids = gpu_list("0,1,2,3,4,5,6,7")
            for i, code in enumerate(CANDIDATES):
                env = environment(ids[i])
                cmd = command(args, code)
                self.assertEqual(env["CUDA_VISIBLE_DEVICES"], str(i))
                self.assertEqual(cmd[cmd.index("--device")+1], "0")
                self.assertEqual(cmd[cmd.index("--exp")+1], code)
                self.assertIn("--execute", cmd)
            with self.assertRaises(ValueError):
                gpu_list("0,0")

    def test_shared_gpu_jobs_start_in_first_wave(self):
        ids = "0,2,3,4,5,6,7"
        base = "UAV_B4_Neck_Suite.train_queue."
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": ids}):
            with self.assertRaises(ValueError):
                gpu_slots(ids, "1")
            args = argparse.Namespace(project=Path(directory), dataset="DUT-Anti-UAV", data=None, smoke=False,
                                      force_restart=True, execute=True, gpus=ids, share_gpu="7", only="all")
            with patch(base + "dataset_config", return_value={"path": directory}), patch("builtins.print"), \
                    patch(base + "subprocess.Popen") as spawn, patch(base + "time.sleep") as tick:
                spawn.return_value.poll.return_value = 0
                tick.side_effect = lambda _: self.assertEqual(spawn.call_count, 8)
                self.assertEqual(run(args), 0)
                tick.assert_called_once()
                self.assertEqual(spawn.return_value.poll.call_count, 8)
                workers = []
                for call in spawn.call_args_list:
                    cmd = call.args[0]
                    workers.append((cmd[cmd.index("--exp")+1], call.kwargs["env"]["CUDA_VISIBLE_DEVICES"]))
                    self.assertEqual(cmd[cmd.index("--device")+1], "0")
                    self.assertIn("--execute", cmd)
                self.assertEqual(workers, list(zip(CANDIDATES, "02345677")))
                self.assertEqual(len(list(Path(directory).rglob("*.log"))), 8)

    def test_restart_is_scoped_and_preserves_old_csv(self):
        with tempfile.TemporaryDirectory() as directory:
            parent = output(Path(directory), "DUT-Anti-UAV", False)
            old = parent / NAMES["N02"]
            old.mkdir(parents=True)
            (old / "results.csv").write_text("old", encoding="utf-8")
            keep = parent / NAMES["N01"]
            keep.mkdir()
            run, resume = prepare(parent, "N02", True, {"epochs": 150})
            self.assertIsNone(resume)
            self.assertEqual(run, old)
            self.assertEqual(list(run.iterdir()), [])
            self.assertTrue(keep.is_dir())
            self.assertEqual(next((parent / "_previous").glob("*/results.csv")).read_text(), "old")

    def test_registration_idempotent(self):
        install()
        with tempfile.TemporaryDirectory() as directory:
            for newline in ("\r\n", "\n"):
                target = Path(directory) / "tasks.py"
                text = TASKS.read_text(encoding="utf-8").replace(BRANCH, "").replace(HOOK, "")
                target.write_bytes(text.replace("\n", newline).encode("utf-8"))
                install(target, apply=True)
                first = target.read_bytes()
                install(target, apply=True)
                self.assertEqual(first, target.read_bytes())
                self.assertEqual(target.read_text(encoding="utf-8"), TASKS.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
