"""python -m unittest SizeWise_Suite.tests.test_core -v   (CPU tensors; the FP16 test uses CUDA when SIZEWISE_CUDA=1)"""

import copy
import io
import os
import sys
import unittest
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from BalanceConv_Suite.core import BalancedConv2d  # noqa: E402
from PhaseFDR_Suite.tests.test_phase_fdr import SIZE, batch, native, overlapping_targets  # noqa: E402
from SizeWise_Suite import core  # noqa: E402
from SizeWise_Suite.specs import ARMS, EXPERIMENTS, resolve  # noqa: E402

SHAPES = [[80, 80], [40, 40], [20, 20]]
CASES = dict({k: c for k, c in ARMS.items() if c}, topdown=dict(neck="topdown", decoder="sizewise"), detail=dict(neck="detail"),
             full=dict(balance="backbone", gain=(0.0, 1.0), neck="topdown+detail", decoder="sizewise"),
             shared=dict(neck="shared", decoder="sizewise"), topdown_shared=dict(neck="topdown+shared"))


def build(cfg, seed=0):
    m = native(seed)
    core.attach(m, cfg, seed)
    return m


def square(px, x=0.5):
    return torch.tensor([[[x, 0.5, px / 640, px / 640]]])


def trained(m, steps=2):
    """Weights, BN statistics and the generator all leave their start."""
    opt = torch.optim.AdamW(m.train().parameters(), lr=1e-3)
    for _ in range(steps):
        opt.zero_grad()
        m.loss(overlapping_targets(m, batch(), (1, 2)))[0].backward()
        opt.step()
    return m


class DecoderTest(unittest.TestCase):
    def test_log_size(self):
        for px, want in ((8, 0.0), (32, 0.5), (128, 1.0)):
            self.assertTrue(torch.allclose(core.log_size(square(px)), torch.tensor([[[0.5, 0.5, want, want]]]), atol=1e-5))

    def test_fitting_level(self):
        """Four cells of a level: 32 px at stride 8, 64 px at 16, 128 px at 32; smaller and larger boxes use the ends. The level follows
        the pixels, not the image size."""
        for px, want in ((4, 0.0), (32, 0.0), (48, 0.585), (64, 1.0), (128, 2.0), (400, 2.0)):
            self.assertAlmostEqual(core.fitting_level(core.log_size(square(px)), SHAPES).item(), want, delta=1e-3, msg=str(px))
        half = [[40, 40], [20, 20], [10, 10]]  # a 320 px image: a box of the same relative size has half the pixels
        self.assertAlmostEqual(core.fitting_level(core.log_size(square(128)), half).item(), 1.0, delta=1e-3)

    def test_step_is_measured_in_sides(self):
        d = torch.tensor([[[0.5, -0.25, 0.0, 0.0]]])
        for px in (8, 64):
            for x in (0.2, 0.5):
                ref = square(px, x)
                out = core.step(ref, d)
                self.assertTrue(torch.allclose((out - ref)[..., :2] * 640 / px, d[..., :2], atol=1e-4))
                self.assertTrue(torch.allclose(out[..., 2:], ref[..., 2:]))
        ref = square(8).requires_grad_()  # the size learns from the size output only, as in the native decoder
        core.step(ref, d)[..., :2].sum().backward()
        self.assertEqual(ref.grad[..., 2:].abs().max().item(), 0.0)

    def test_level_prior(self):
        """Untrained level weights: P3 for small boxes, P5 for large ones; gamma = 0 is the native attention."""
        m = build(dict(decoder="sizewise")).eval()
        a = m.model[-1].decoder.layers[0].cross_attn
        value = torch.cat([torch.full((1, h * w, 256), float(i)) for i, (h, w) in enumerate(SHAPES)], 1)
        read = lambda ref: a(torch.zeros(1, 1, 256), ref, core.fitting_level(core.log_size(ref), SHAPES), value, SHAPES).mean().item()
        a.value_proj, a.output_proj = nn.Identity(), nn.Identity()
        with torch.no_grad():
            a.attention_weights.weight.zero_(), a.attention_weights.bias.zero_(), a.sampling_offsets.bias.zero_()
            for px in (8, 48, 64, 256):  # mean level that is read = mean under exp(-(l - level)^2)
                level = core.fitting_level(core.log_size(square(px)), SHAPES).item()
                p = torch.softmax(-(torch.arange(3.0) - level) ** 2, 0)
                self.assertAlmostEqual(read(square(px)), (p @ torch.arange(3.0)).item(), delta=1e-4, msg=str(px))
            kept = copy.deepcopy(a)
            kept.merge()
            for px in (8, 48, 256):
                ref = square(px)
                q, level = torch.randn(1, 1, 256), core.fitting_level(core.log_size(ref), SHAPES)
                self.assertTrue(torch.allclose(a(q, ref, level, value, SHAPES), kept(q, ref, level, value, SHAPES), atol=1e-5))
            a.gamma.zero_()
            self.assertAlmostEqual(read(square(8)), 1.0, delta=1e-4)


class NeckTest(unittest.TestCase):
    def test_detail_keeps_every_sample(self):
        """The new branch alone can rebuild S2 at stride 8: 4 x 64 channels, a bijection."""
        layer = build(dict(neck="detail")).model[core.S3_LATERAL]
        self.assertEqual((layer.detail.conv.in_channels, layer.detail.conv.out_channels), (4 * 64, 256))
        x = torch.rand(1, 64, 16, 16)
        self.assertTrue(torch.equal(nn.functional.pixel_shuffle(nn.functional.pixel_unshuffle(x, 2), 2), x))

    def test_topdown_reads(self):
        """The decoder gets X3, Y4 and Y5 of the native top-down path."""
        m = build(dict(neck="topdown")).eval()
        seen = {}
        for i in (19, core.Y4, core.Y5):
            m.model[i].register_forward_hook(lambda _, __, out, i=i: seen.__setitem__(i, out))
        got = []
        m.model[-1].register_forward_pre_hook(lambda _, args: got.extend(args[0]))
        with torch.no_grad():
            m(torch.rand(1, 3, SIZE, SIZE))
        for x, i in zip(got, (19, core.Y4, core.Y5), strict=True):
            self.assertTrue(torch.equal(x, seen[i]), i)


class ModelTest(unittest.TestCase):
    def test_start(self):
        """Native parameters keep their values and the default random stream is not advanced."""
        for name, cfg in CASES.items():
            ref = native(3)
            after = torch.rand(1)
            m = build(cfg, 3)
            self.assertTrue(torch.equal(torch.rand(1), after), name)
            plain = core.balance.merge(copy.deepcopy(m)).state_dict()
            parts, moved = (cfg.get("neck") or "").split("+"), ()
            if "topdown" in parts:
                moved += tuple(f"model.{i}." for i in core.PAN)
            if "detail" in parts:
                moved += (f"model.{core.S3_LATERAL}.",)
            if "shared" in parts:  # these layers now hold the kernels of the layer they share with
                moved += tuple(f"model.{i}." for i in (10, 14, 22, 23, 25)) + (".input_proj.",)
            for k, v in ref.state_dict().items():
                if not any(p in k for p in moved):
                    self.assertLess((plain[k].float() - v.float()).abs().max().item(), 1e-6, f"{name} {k}")

    def test_structure(self):
        """Every requested part is there, nothing else is."""
        for name, cfg in CASES.items():
            m = build(cfg)
            layers, head = m.model, m.model[-1]
            want = dict(core.DEFAULTS, **cfg)
            parts = (want["neck"] or "").split("+")
            self.assertEqual(m.size_cfg, {k: list(v) if isinstance(v, tuple) else v for k, v in want.items()}, name)
            self.assertEqual(sum(type(c) is BalancedConv2d for c in m.modules()), 23 if want["balance"] else 0, name)
            self.assertEqual({type(layers[i]) is nn.Identity for i in core.PAN}, {"topdown" in parts}, name)
            self.assertEqual(type(layers[core.S3_LATERAL]) is core.DetailLateral, "detail" in parts, name)
            self.assertEqual(layers[19].cv1.conv.weight is layers[14].cv1.conv.weight, "shared" in parts, name)
            kind = "SizeWise" if want["decoder"] else "native"
            self.assertEqual((type(head) is core.SizeWiseHead, type(head.decoder) is core.SizeWiseDecoder), (kind == "SizeWise",) * 2, name)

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

    def test_loss_is_native(self):
        for name, cfg in CASES.items():
            m = build(cfg).eval()
            self.assertIs(type(m.init_criterion()), type(native().init_criterion()), name)
            with torch.no_grad():
                total, parts = m.loss(batch())
            self.assertTrue(torch.isfinite(total), name)
            self.assertEqual(len(parts), 3)

    def test_ema_checkpoint_fuse_and_merge(self):
        x = torch.rand(1, 3, SIZE, SIZE)
        for name, cfg in CASES.items():
            ema = copy.deepcopy(trained(build(cfg))).eval()
            f = io.BytesIO()
            torch.save(dict(ema=ema), f)
            f.seek(0)
            r = torch.load(f, weights_only=False)["ema"]
            self.assertEqual((type(r), r.size_cfg), (core.SizeWiseModel, ema.size_cfg), name)
            with torch.no_grad():
                a = ema(x)[0]
                self.assertTrue(torch.equal(r(x)[0], a), name)
                r.fuse(verbose=False)
                self.assertFalse([1 for c in r.modules() if type(c) is BalancedConv2d], name)
                kept = [n for n, c in r.named_modules() if type(c) is nn.BatchNorm2d]  # native: only the decoder projections keep theirs
                self.assertEqual((len(kept), {"input_proj" in n for n in kept}), (3, {True}), name)
                self.assertFalse([n for n, _ in r.named_parameters() if n.endswith("gamma")], name)
                self.assertLess((a[..., 4].amax(1) - r(x)[0][..., 4].amax(1)).abs().max().item(), 1e-3, name)

    def test_bad_settings(self):
        for cfg in ({}, dict(neck="pan"), dict(neck="detail+topdown"), dict(decoder="fdr"), dict(balance="neck"), dict(unknown=1)):
            with self.assertRaises(ValueError):
                core.attach(native(), cfg)
        with self.assertRaises(TypeError):
            core.attach(build(ARMS["D_Decoder"]), ARMS["D_Decoder"])

    @unittest.skipUnless(os.environ.get("SIZEWISE_CUDA") == "1", "needs a free GPU")
    def test_cuda_precision(self):
        x = torch.rand(2, 3, SIZE, SIZE).cuda()
        for name, cfg in CASES.items():
            m = build(cfg).cuda().train()
            m.loss(batch(device="cuda"))[0].backward()
            m.eval()
            with torch.no_grad():
                m.fuse(verbose=False)
                a = m(x)[0]
                b = m.half()(x.half())[0]
            self.assertTrue(torch.isfinite(b).all(), name)
            self.assertLess((a[..., 4].amax(1) - b[..., 4].float().amax(1)).abs().max().item(), 0.02, name)


class SpecsTest(unittest.TestCase):
    def test_registry(self):
        self.assertEqual(resolve("QGD_s9"), "QGD_BackboneDecoder_s9")
        self.assertEqual(resolve("D_s8"), "D_Decoder_s8")
        self.assertIsNone(EXPERIMENTS["B_Baseline_s8"]["cfg"])
        for cfg in CASES.values():
            core.settings(cfg)


if __name__ == "__main__":
    unittest.main()
