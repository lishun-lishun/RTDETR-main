"""Unit tests for UAV_Frontier_R18_Suite.

Covers: native R18 bit-exactness, output contract, shared Neck/Decoder init across all 8 models,
deployed budget <= R18, exact DEConv / BN reparameterization, band partition of unity,
gradient flow through every new module, empty-label batches, EMA + checkpoint roundtrip,
and the 200-epoch locked recipe.
"""
from __future__ import annotations

import copy
import io
import unittest

import torch
from torch import nn

from ultralytics.nn.tasks import RTDETRDetectionModel

from UAV_Frontier_R18_Suite import specs
from UAV_Frontier_R18_Suite.backbones import (
    FRONTIER_VARIANTS,
    DenseDEConv3x3,
    FrontierR18Pyramid,
    dyadic_upsample_2x,
    smooth_bands,
)
from UAV_Frontier_R18_Suite.model import backbone_of, build, deploy, digest, validate_graph


def make_batch(bs=2, boxes=((0, 0.5, 0.5, 0.02, 0.02), (1, 0.3, 0.6, 0.03, 0.02)), size=320):
    torch.manual_seed(1)
    img = torch.rand(bs, 3, size, size)
    if boxes:
        t = torch.tensor(boxes, dtype=torch.float32)
        bidx, bb = t[:, 0].long(), t[:, 1:]
    else:
        bidx, bb = torch.zeros(0, dtype=torch.long), torch.zeros(0, 4)
    return {"img": img, "bboxes": bb, "batch_idx": bidx, "cls": torch.zeros(len(bidx), 1)}


def calibrate(model, size=320):
    model.eval()
    for layer in model.modules():
        if isinstance(layer, nn.BatchNorm2d):
            layer.momentum = 0.5
            layer.train()
    with torch.no_grad():
        model.predict(torch.rand(2, 3, size, size, generator=torch.Generator().manual_seed(7)))
    model.eval()
    return model


class TestContract(unittest.TestCase):
    def test_registry(self):
        self.assertEqual(len(specs.EXPERIMENTS), 8)
        self.assertEqual(sorted(specs.EXPERIMENTS.values()), sorted(FRONTIER_VARIANTS))
        self.assertEqual(specs.select("all")[:2], ["00_Baseline_R18", "07_F7_AeroVSetNet"])

    def test_default_recipe_locks_200_epochs(self):
        from UAV_Frontier_R18_Suite.train_single_exp import DEFAULT_EPOCHS, recipe
        self.assertEqual(DEFAULT_EPOCHS, 200)
        full = recipe(smoke=False)
        self.assertEqual(full["epochs"], 200)
        self.assertEqual(full["patience"], 0)
        self.assertFalse(full["amp"])
        self.assertFalse(full["pretrained"])
        self.assertEqual(recipe(smoke=True)["epochs"], 2)

    def test_r18_matches_native_bit_for_bit(self):
        torch.random.default_generator.manual_seed(0)
        native = RTDETRDetectionModel(str(specs.NATIVE_R18_YAML), nc=1, verbose=False).eval()
        ours = build("00_Baseline_R18").eval()
        self.assertEqual(sum(p.numel() for p in native.parameters()), sum(p.numel() for p in ours.parameters()))
        x = torch.rand(1, 3, 320, 320, generator=torch.Generator().manual_seed(42))
        with torch.no_grad():
            self.assertTrue(torch.equal(native.predict(x)[0], ours.predict(x)[0]))

    def test_output_shapes(self):
        x = torch.rand(1, 3, 640, 640)
        for v in FRONTIER_VARIANTS:
            with torch.no_grad():
                p3, p4, p5 = FrontierR18Pyramid(v).eval()(x)
            self.assertEqual(tuple(p3.shape), (1, 128, 80, 80), v)
            self.assertEqual(tuple(p4.shape), (1, 256, 40, 40), v)
            self.assertEqual(tuple(p5.shape), (1, 512, 20, 20), v)

    def test_shared_head_init_across_all_models(self):
        hashes = {n: digest(validate_graph(build(n), n, specs)) for n in specs.EXPERIMENTS}
        self.assertEqual(len(set(hashes.values())), 1, hashes)

    def test_deployed_backbone_budget_below_r18(self):
        ref = None
        for v in FRONTIER_VARIANTS:
            m = FrontierR18Pyramid(v)
            m.eval()
            m.switch_to_deploy()
            n = sum(p.numel() for p in m.parameters())
            if v == "R18":
                ref = n
            self.assertLessEqual(n, ref, v)


class TestOperators(unittest.TestCase):
    def test_band_partition_of_unity_and_zero_dc(self):
        x = torch.randn(2, 8, 21, 17)
        b_l, b_m, b_h = smooth_bands(x)
        torch.testing.assert_close(b_l + b_m + b_h, x, rtol=0, atol=1e-5)
        c = torch.full((1, 4, 13, 11), 3.7)
        _, cm, ch = smooth_bands(c)
        self.assertLess(float(cm.abs().max()), 1e-5)
        self.assertLess(float(ch.abs().max()), 1e-5)

    def test_dyadic_upsample_even_points_exact(self):
        x = torch.randn(1, 3, 6, 5)
        y = dyadic_upsample_2x(x)
        torch.testing.assert_close(y[:, :, ::2, ::2], x)

    def test_deconv_zero_dc_and_exact_fold(self):
        torch.manual_seed(3)
        m = DenseDEConv3x3(16, 32)
        self.assertLess(float(m._cdc_kernel().sum((-2, -1)).abs().max()), 1e-5)
        self.assertLess(float(m._xdc_kernel().sum((-2, -1)).abs().max()), 1e-6)
        m.train()
        with torch.no_grad():
            for _ in range(3):
                m(torch.randn(4, 16, 20, 20))
        m.eval()
        x = torch.randn(2, 16, 20, 20)
        with torch.no_grad():
            y0 = m(x).clone()
            m.switch_to_deploy()
            y1 = m(x)
        torch.testing.assert_close(y0, y1, rtol=1e-5, atol=1e-5)


class TestModelLevel(unittest.TestCase):
    def test_gradients_reach_every_new_module(self):
        batch = make_batch()
        for name in specs.EXPERIMENTS:
            if name == specs.R18:
                continue
            m = build(name).train()
            total, _ = m.loss(batch)
            self.assertTrue(torch.isfinite(total), name)
            total.backward()
            body = backbone_of(m)
            dead = [n for n, p in body.named_parameters() if p.requires_grad and (p.grad is None)]
            self.assertFalse(dead, f"{name}: parameters without gradients {dead[:5]}")

    def test_empty_label_batch(self):
        m = build("07_F7_AeroVSetNet").train()
        total, _ = m.loss(make_batch(boxes=()))
        self.assertTrue(torch.isfinite(total))
        total.backward()

    def test_fuse_keeps_decoder_inputs(self):
        for name in ("03_F3_DenseDEConv_R18", "07_F7_AeroVSetNet"):
            m = calibrate(build(name))
            x = torch.rand(1, 3, 320, 320, generator=torch.Generator().manual_seed(9))
            fb, fa = [], []
            h = m.model[-1].register_forward_pre_hook(lambda _m, a: fb.extend([t.clone() for t in a[0]]))
            with torch.no_grad():
                m.predict(x)
            h.remove()
            n_before = sum(p.numel() for p in m.parameters())
            deploy(m)
            h = m.model[-1].register_forward_pre_hook(lambda _m, a: fa.extend([t.clone() for t in a[0]]))
            with torch.no_grad():
                m.predict(x)
            h.remove()
            self.assertLess(sum(p.numel() for p in m.parameters()), n_before)
            for a, b in zip(fb, fa):
                rel = float((a - b).abs().max() / a.abs().max().clamp_min(1e-5))
                self.assertLess(rel, 1e-4, f"{name}: rel={rel}")

    def test_ema_and_checkpoint_roundtrip(self):
        from ultralytics.utils.torch_utils import ModelEMA
        m = build("07_F7_AeroVSetNet")
        ema = ModelEMA(m)
        ema.update(m)
        buf = io.BytesIO()
        torch.save({"model": copy.deepcopy(ema.ema).half()}, buf)
        buf.seek(0)
        loaded = torch.load(buf, weights_only=False)["model"].float()
        self.assertIsInstance(backbone_of(loaded), FrontierR18Pyramid)
        deploy(loaded)


if __name__ == "__main__":
    unittest.main()
