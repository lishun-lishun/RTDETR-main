"""python -m unittest BalanceConv_Suite.tests.test_core -v   (CPU tensors; the FP16 test uses CUDA when BALANCE_CUDA=1)"""

import contextlib
import copy
import io
import math
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from BalanceConv_Suite import core  # noqa: E402
from BalanceConv_Suite.specs import ARMS, EXPERIMENTS, resolve  # noqa: E402
from BalanceConv_Suite.tools import compare  # noqa: E402
from PhaseFDR_Suite.tests.test_phase_fdr import SIZE, batch, native, overlapping_targets  # noqa: E402

BALANCE = dict(balance="backbone")
CASES = dict({k: c for k, c in ARMS.items() if c}, balance_only=BALANCE)


def build(cfg, seed=0):
    m = native(seed)
    core.attach(m, cfg, seed)
    return m


def balanced(m):
    return {n: c for n, c in m.named_modules() if type(c) is core.BalancedConv2d}


class OperatorTest(unittest.TestCase):
    def test_detail_gain(self):
        """g = 0 keeps the image; g = -1 is the low-pass filter; a flat image never changes; the axes are independent."""
        x = torch.rand(2, 3, 32, 32, dtype=torch.float64)
        self.assertTrue(torch.equal(core.detail_gain(x, torch.zeros(2, 2)), x))
        k = torch.tensor([1.0, 2, 1], dtype=torch.float64) / 4
        want = F.conv2d(F.pad(x, (1, 1, 0, 0), mode="replicate"), k.view(1, 1, 1, 3).expand(3, 1, 1, 3), groups=3)
        got = core.detail_gain(x, torch.tensor([[-1.0, 0.0]]).expand(2, 2))
        self.assertLess((got - want).abs().max(), 1e-12)
        want = F.conv2d(F.pad(want, (0, 0, 1, 1), mode="replicate"), k.view(1, 1, 3, 1).expand(3, 1, 3, 1), groups=3)
        self.assertLess((core.detail_gain(x, -torch.ones(2, 2)) - want).abs().max(), 1e-12)
        flat = torch.full((1, 3, 16, 16), 0.3)
        self.assertLess((core.detail_gain(flat, torch.ones(1, 2)) - flat).abs().max(), 1e-6)

    def test_gain_only_in_training(self):
        c = core.balance_(nn.Conv2d(3, 8, 3, 2, 1, bias=False), gain=(0.0, 1.0), seed=4)
        x = torch.rand(4, 3, 32, 32)
        want = F.conv2d(x, c.weight, stride=2, padding=1)
        state = torch.random.get_rng_state()
        a, b = c.train()(x), c(x)
        self.assertFalse(torch.equal(a, want) or torch.equal(a, b))
        self.assertTrue(torch.equal(torch.random.get_rng_state(), state))  # the default stream is not touched
        self.assertTrue(torch.equal(c.eval()(x), want))
        again = core.balance_(nn.Conv2d(3, 8, 3, 2, 1, bias=False), gain=(0.0, 1.0), seed=4)
        again.latent.data.copy_(c.latent)
        self.assertTrue(torch.equal(again.train()(x), a))  # reproducible from the seed

    def test_equal_relative_speed(self):
        """One AdamW step turns every balanced layer by the same angle; the native layers differ by an order of magnitude."""
        def turn(m, names):
            before = {n: dict(m.named_modules())[n].weight.detach().clone() for n in names}
            opt = torch.optim.AdamW(m.parameters(), lr=1e-4, weight_decay=0)
            g = torch.Generator().manual_seed(0)
            for p in m.parameters():
                p.grad = torch.randn(p.shape, generator=g)
            opt.step()
            return [((dict(m.named_modules())[n].weight - before[n]).norm() / before[n].norm()).item() for n in names]

        m = build(BALANCE)
        names = [n for n, c in balanced(m).items() if c.kernel_size == (3, 3)]
        self.assertEqual(len(names), 3 + 16)
        a, b = turn(m, names), turn(native(), names)
        self.assertLess(max(a) / min(a), 1.1)
        self.assertGreater(max(b) / min(b), 12)


class ModelTest(unittest.TestCase):
    def test_native_function_at_initialisation(self):
        """Balance and gain keep the outputs of the model they are put on, and the default random stream."""
        x = torch.rand(2, 3, SIZE, SIZE)
        for name, cfg in CASES.items():
            ref = native(3)
            after = torch.rand(1)
            m = build(cfg, 3)
            self.assertTrue(torch.equal(torch.rand(1), after), name)
            with torch.no_grad():
                a, b = ref.eval()(x)[0], m.eval()(x)[0]
            self.assertLess((a[..., 4].amax(1) - b[..., 4].amax(1)).abs().max(), 1e-4, name)
            self.assertEqual(sum(p.numel() for p in m.parameters()), sum(p.numel() for p in ref.parameters()), name)

    def test_common_latent_size(self):
        for scope, count in (("stem", 3), ("backbone", 23)):
            m = build(dict(balance=scope))
            c = balanced(m)
            self.assertEqual(len(c), count)
            for n, k in c.items():
                self.assertAlmostEqual(k.latent.std().item() * math.sqrt(3 * 512 * 9), 1.0, delta=0.12, msg=n)
                self.assertGreaterEqual(k.scale, 1.0)

    def test_train_step(self):
        for name, cfg in CASES.items():
            m = build(cfg).train()
            for groups in ((1, 2), (0, 0)):
                b = batch(groups)
                if sum(groups):
                    b = overlapping_targets(m, b, groups)
                m.zero_grad()
                loss = m.loss(b)[0]
                self.assertTrue(torch.isfinite(loss), name)
                loss.backward()
            m.zero_grad()
            m.loss(overlapping_targets(m, batch(), (1, 2)))[0].backward()
            bad = [n for n, p in m.named_parameters() if p.grad is None or not torch.isfinite(p.grad).all()]
            self.assertEqual(bad, [], name)

    def test_native_loss(self):
        b = batch()
        torch.manual_seed(0)
        want = native(3).train().loss(b)[1]
        torch.manual_seed(0)
        got = build(BALANCE, 3).train().loss(b)[1]
        self.assertLess((got - want).abs().max(), 1e-3)

    def test_ema_checkpoint_fuse_and_merge(self):
        x = torch.rand(1, 3, SIZE, SIZE)
        for name, cfg in CASES.items():
            m = build(cfg).train()
            opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
            for _ in range(2):  # weights, BN statistics and the generator all leave their start
                opt.zero_grad()
                m.loss(overlapping_targets(m, batch(), (1, 2)))[0].backward()
                opt.step()
            ema = copy.deepcopy(m).eval()
            f = io.BytesIO()
            torch.save(dict(ema=ema), f)
            f.seek(0)
            r = torch.load(f, weights_only=False)["ema"]
            self.assertEqual((type(r), r.balance_cfg), (core.BalancedModel, m.balance_cfg), name)
            with torch.no_grad():
                a = ema(x)[0]
                self.assertTrue(torch.equal(r(x)[0], a), name)
                p = core.merge(copy.deepcopy(r))
                self.assertFalse(balanced(p))
                self.assertTrue(torch.equal(p(x)[0], a), name)
                r.fuse(verbose=False)
                self.assertFalse(balanced(r))
                self.assertLess((a[..., 4].amax(1) - r(x)[0][..., 4].amax(1)).abs().max().item(), 1e-3, name)

    def test_merged_weights_load_into_native_r18(self):
        m = build(ARMS["QG_Balance_DetailGain"], 2)
        ref, state = native(2), core.merge(copy.deepcopy(m)).state_dict()
        self.assertEqual(set(state), set(ref.state_dict()))
        self.assertTrue(all((v.float() - state[k].float()).abs().max() < 1e-7 for k, v in ref.state_dict().items()))

    def test_bad_settings(self):
        for cfg in ({}, dict(balance="neck"), dict(gain=(0.5, 0.1)), dict(gain=(-2, 0)), dict(unknown=1)):
            with self.assertRaises(ValueError):
                core.attach(native(), cfg)

    @unittest.skipUnless(os.environ.get("BALANCE_CUDA") == "1", "needs a free GPU")
    def test_cuda_precision(self):
        x = torch.rand(2, 3, SIZE, SIZE).cuda()
        for cfg in CASES.values():
            m = build(cfg).cuda().train()
            m.loss(batch(device="cuda"))[0].backward()  # the generator lives on the GPU
            m.eval()
            with torch.no_grad():
                m.fuse(verbose=False)
                a = m(x)[0]
                b = m.half()(x.half())[0]
            self.assertTrue(torch.isfinite(b).all())
            self.assertLess((a[..., 4].amax(1) - b[..., 4].float().amax(1)).abs().max().item(), 0.02)


class CompareTest(unittest.TestCase):
    """compare.py on small invented results.csv files: B is flat at 60 / 90, the arm leads by the given amounts"""

    def write(self, root, name, epochs, ap, ap50, tail=""):
        d = root / "runs/BalanceConv/round_main" / f"{name}_native_e200"
        d.mkdir(parents=True)
        lines = ["                  epoch,       metrics/mAP50(B),    metrics/mAP50-95(B),                 lr/pg0"]
        lines += [f"{e:>23d},{ap50 / 100:>23.5g},{ap / 100:>23.5g},                 0.0001" for e in range(1, epochs + 1)]
        (d / "results.csv").write_text("\n".join(lines) + "\n" + tail, encoding="utf-8")

    def run_tool(self, root, *args):
        out = io.StringIO()
        with mock.patch.object(compare, "ROOT", root), mock.patch.object(sys, "argv", ["compare.py", *args]), contextlib.redirect_stdout(out):
            code = compare.main()
        return code, out.getvalue()

    def test_every_seed_counts(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            for s, d, d50 in ((8, 1.0, 0.5), (9, 0.4, -0.3), (10, 0.7, 0.1)):
                self.write(root, f"B_Baseline_s{s}", 20, 60, 90)
                self.write(root, f"QG_Balance_DetailGain_s{s}", 20, 60 + d, 90 + d50, tail="                     21,                 0.9")
            code, text = self.run_tool(root)
            self.assertEqual(code, 0)
            self.assertIn("epochs 11-20: AP50:95 +0.70 +- 0.30 (3 of 3 seeds above 0), AP50 +0.10 +- 0.40 (2 of 3 seeds above 0)", text)
            self.assertNotIn("at epoch 21", text)  # the unfinished last line is ignored
            code, text = self.run_tool(root, "--judge", "QG_Balance_DetailGain", "--epochs", "11", "20")
            self.assertEqual((code, "-> GOOD" in text), (0, True), text)
            self.write(root, "B_Baseline_s11", 20, 60, 90)
            self.write(root, "QG_Balance_DetailGain_s11", 12, 61, 91)
            self.assertEqual(self.run_tool(root, "--judge", "QG_Balance_DetailGain", "--epochs", "11", "20")[0], 3)  # seed 11 is not there yet

    def test_ap50_must_not_fall(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            for s in (8, 9):
                self.write(root, f"B_Baseline_s{s}", 10, 60, 90)
                self.write(root, f"QG_Balance_DetailGain_s{s}", 10, 61, 89.8)
            code, text = self.run_tool(root, "--judge", "QG_Balance_DetailGain", "--epochs", "1", "10")
            self.assertEqual((code, "NOT GOOD" in text), (0, True), text)


class SpecsTest(unittest.TestCase):
    def test_registry(self):
        self.assertEqual(resolve("QG_s9"), "QG_Balance_DetailGain_s9")
        self.assertEqual(resolve("G_s8"), "G_DetailGain_s8")
        self.assertEqual(resolve("B_s8"), "B_Baseline_s8")
        self.assertIsNone(EXPERIMENTS["B_Baseline_s8"]["cfg"])
        for cfg in CASES.values():
            core.settings(cfg)


if __name__ == "__main__":
    unittest.main()
