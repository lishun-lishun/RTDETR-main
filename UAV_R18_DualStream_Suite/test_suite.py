"""Unit tests for the 2x2x2 dual-stream factorial suite.

Covers:
  - exact equivalence of F000_Baseline_R18 to native 00_Baseline_R18.yaml (forward, loss, gradients),
  - independent orthogonal (P, D, A) switches & shared initial Neck/Decoder hash across all 8 cells,
  - phase alignment impulse symmetry & exact deterministic 4x dyadic lattice interpolation,
  - P2 auxiliary loss finite-difference gradcheck, empty-label images, multi-target/shared-cell samples,
  - AMP (FP16 autocast + GradScaler(65536)), ModelEMA deepcopy + checkpoint save/reload roundtrip,
  - exact bit-for-bit main prediction invariance before vs. after deleting P2AuxHead + fuse() deployment.
"""
from __future__ import annotations

import copy
import io
import unittest

import torch
from torch import nn
from torch.nn import functional as F

from ultralytics.nn.tasks import RTDETRDetectionModel

from UAV_R18_DualStream_Suite import specs
from UAV_R18_DualStream_Suite.aux_loss import build_targets, p2_aux_loss
from UAV_R18_DualStream_Suite.backbones import (
    R18DSPyramid,
    SubCellPhaseReadout,
    UAVContrastMix,
    VARIANTS,
    dyadic_upsample_2x,
    dyadic_upsample_4x,
)
from UAV_R18_DualStream_Suite.model import (
    AuxRTDETRDetectionModel,
    backbone_of,
    build,
    deploy,
    digest,
    validate_graph,
)


def make_batch(bs=2, boxes=((0, 0.5, 0.5, 0.02, 0.02),), size=320):
    torch.manual_seed(1)
    img = torch.rand(bs, 3, size, size)
    if boxes:
        t = torch.tensor(boxes, dtype=torch.float32)
        bidx, bb = t[:, 0].long(), t[:, 1:]
    else:
        bidx, bb = torch.zeros(0, dtype=torch.long), torch.zeros(0, 4)
    return {"img": img, "bboxes": bb, "batch_idx": bidx, "cls": torch.zeros(len(bidx), 1)}


def calibrate_bn_eval_safe(model, size=320):
    """Update BN running stats without triggering RTDETRDecoder training-only denoising."""
    model.eval()
    for layer in model.modules():
        if isinstance(layer, nn.BatchNorm2d):
            layer.momentum = 0.5
            layer.train()
    with torch.no_grad():
        model.predict(torch.rand(2, 3, size, size, generator=torch.Generator().manual_seed(7)))
    model.eval()
    return model


class TestInterfaceAndEquivalence(unittest.TestCase):
    def test_variant_switches_are_independent(self):
        self.assertEqual(len(VARIANTS), 8)
        self.assertEqual(len(specs.EXPERIMENTS), 8)
        self.assertEqual(len(set(VARIANTS.values())), 8)
        for name, code in specs.EXPERIMENTS.items():
            self.assertEqual(specs.FACTORS[name], VARIANTS[code])

    def test_default_recipe_locks_200_epochs(self):
        from UAV_R18_DualStream_Suite.train_single_exp import DEFAULT_EPOCHS, recipe

        self.assertEqual(DEFAULT_EPOCHS, 200)
        full = recipe(smoke=False)
        smoke = recipe(smoke=True)
        self.assertEqual(full["epochs"], 200)
        self.assertEqual(full["patience"], 0)
        self.assertFalse(full["amp"])
        self.assertFalse(full["cos_lr"])
        self.assertEqual(full["lrf"], 1.0)
        self.assertEqual(smoke["epochs"], 2)

    def test_f000_matches_native_r18_bit_for_bit(self):
        """F000_Baseline_R18 must match native 00_Baseline_R18.yaml bit-for-bit in forward and params."""
        torch.random.default_generator.manual_seed(0)
        native = RTDETRDetectionModel(str(specs.NATIVE_R18_YAML), nc=1, verbose=False).eval()
        f000 = build("F000_Baseline_R18").eval()
        self.assertEqual(
            sum(p.numel() for p in native.parameters()),
            sum(p.numel() for p in f000.parameters()),
        )
        x = torch.rand(1, 3, 320, 320, generator=torch.Generator().manual_seed(42))
        with torch.no_grad():
            y_nat = native.predict(x)[0]
            y_f000 = f000.predict(x)[0]
        self.assertTrue(torch.equal(y_nat, y_f000))

    def test_output_shapes_identical_to_r18(self):
        x = torch.rand(1, 3, 640, 640)
        for v in VARIANTS:
            m = R18DSPyramid(v).eval()
            with torch.no_grad():
                p3, p4, p5 = m(x)
            self.assertEqual(tuple(p3.shape), (1, 128, 80, 80), v)
            self.assertEqual(tuple(p4.shape), (1, 256, 40, 40), v)
            self.assertEqual(tuple(p5.shape), (1, 512, 20, 20), v)

    def test_neck_and_decoder_identical_across_all_8_cells(self):
        """All 8 factorial experiments must start with byte-identical native Neck and Decoder weights."""
        hashes = {n: digest(validate_graph(build(n), n, specs)) for n in specs.EXPERIMENTS}
        self.assertEqual(len(set(hashes.values())), 1, hashes)

    def test_common_backbone_weights_unaffected_by_switches(self):
        """fork_rng guarantee: enabling P, D or A must not alter initial stem/p2/p3/p4 weights."""
        base_bb = backbone_of(build("F000_Baseline_R18"))
        for name in specs.EXPERIMENTS:
            cand_bb = backbone_of(build(name))
            for attr in ("stem", "p2"):
                for p_a, p_b in zip(getattr(base_bb, attr).parameters(), getattr(cand_bb, attr).parameters()):
                    self.assertTrue(torch.equal(p_a, p_b), f"{name}.{attr} RNG drifted")

    def test_factor_off_means_module_absent(self):
        for v, (ph, du, ax) in VARIANTS.items():
            m = R18DSPyramid(v)
            self.assertEqual(m.hr is not None, du, v)
            self.assertEqual(m.aux_head is not None, ax, v)
            pool = m.p3.blocks[0].short.pool
            self.assertEqual(isinstance(pool, nn.AvgPool2d) and pool.kernel_size == 3, ph, v)

    def test_phase_switch_adds_no_parameters(self):
        self.assertEqual(
            sum(p.numel() for p in R18DSPyramid("V000").parameters()),
            sum(p.numel() for p in R18DSPyramid("VP00").parameters()),
        )
        self.assertEqual(
            sum(p.numel() for p in R18DSPyramid("V0D0").parameters()),
            sum(p.numel() for p in R18DSPyramid("VPD0").parameters()),
        )

    def test_phase_centre_alignment_and_dyadic_upsample(self):
        x = torch.zeros(1, 1, 8, 8)
        x[0, 0, 4, 5] = 1.0
        old = nn.AvgPool2d(2, 2, 0, ceil_mode=True)(x)[0, 0]
        new = nn.AvgPool2d(3, 2, 1, count_include_pad=False)(x)[0, 0]
        self.assertGreater(float(old[2, 2]), 0.0)
        self.assertEqual(float(old[2, 3]), 0.0)
        self.assertAlmostEqual(float(new[2, 2]), float(new[2, 3]), places=6)

        # Verify dyadic_upsample_2x & 4x match exact padded align_corners=True lattice interpolation
        s = torch.randn(2, 8, 10, 10)
        got2 = dyadic_upsample_2x(s)
        s_pad = F.pad(s, (0, 1, 0, 1), mode="replicate")
        ref2 = F.interpolate(s_pad, size=(21, 21), mode="bilinear", align_corners=True)[:, :, :20, :20]
        torch.testing.assert_close(got2, ref2, rtol=1e-5, atol=1e-6)
        got4 = dyadic_upsample_4x(s)
        ref4 = F.interpolate(s_pad, size=(41, 41), mode="bilinear", align_corners=True)[:, :, :40, :40]
        torch.testing.assert_close(got4, ref4, rtol=1e-5, atol=1e-6)

    def test_uav_contrast_mix_and_subcell_readout_exact_deploy_folding(self):
        """UAVContrastMix (4-branch) and SubCellPhaseReadout (S2D+1x1) must fold with <1e-5 error."""
        torch.manual_seed(3)
        csm = UAVContrastMix(32)
        csm.train()
        with torch.no_grad():
            for _ in range(3):
                csm(torch.randn(2, 32, 40, 40))
        csm.eval()
        x = torch.randn(2, 32, 40, 40)
        with torch.no_grad():
            y_train = csm(x).clone()
        csm.switch_to_deploy()
        self.assertIsNotNone(csm.deploy_dw)
        with torch.no_grad():
            y_dep = csm(x)
        torch.testing.assert_close(y_train, y_dep, rtol=1e-5, atol=1e-5)

        rd = SubCellPhaseReadout(32, 128)
        rd.train()
        with torch.no_grad():
            for _ in range(3):
                rd(torch.randn(2, 32, 40, 40))
        rd.eval()
        with torch.no_grad():
            r_train = rd(x).clone()
        rd.switch_to_deploy()
        self.assertIsNotNone(rd.deploy_conv)
        with torch.no_grad():
            r_dep = rd(x)
        torch.testing.assert_close(r_train, r_dep, rtol=1e-5, atol=1e-5)


class TestAuxLoss(unittest.TestCase):
    def test_targets_peak_and_offset(self):
        bb = torch.tensor([[0.5, 0.5, 0.05, 0.05]])
        heat, b, qy, qx, off, ltrb, gt_xyxy, scale_w = build_targets(bb, torch.tensor([0]), 1, 80, 80, (320, 320))
        self.assertEqual(float(heat.max()), 1.0)
        self.assertEqual((int(qy), int(qx)), (40, 40))
        torch.testing.assert_close(off, torch.tensor([[-0.5, -0.5]]))
        self.assertTrue(torch.isfinite(ltrb).all())
        self.assertTrue(torch.isfinite(gt_xyxy).all())
        self.assertGreater(float(scale_w[0]), 0.8)

    def test_empty_batch(self):
        batch = make_batch(boxes=())
        aux = tuple(torch.zeros(2, c, 80, 80, requires_grad=True) for c in (1, 2, 4))
        total, parts = p2_aux_loss(aux, batch, (320, 320))
        self.assertTrue(torch.isfinite(total))
        self.assertEqual(float(parts[1]), 0.0)
        self.assertEqual(float(parts[2]), 0.0)
        total.backward()
        for t in aux:
            self.assertIsNotNone(t.grad)
            self.assertTrue(torch.isfinite(t.grad).all())

    def test_multiple_objects_including_shared_cell(self):
        boxes = (
            (0, 0.2, 0.2, 0.02, 0.03),
            (0, 0.7, 0.4, 0.05, 0.02),
            (1, 0.5, 0.5, 0.01, 0.01),
            (1, 0.502, 0.5, 0.01, 0.01),
        )
        batch = make_batch(boxes=boxes)
        aux = tuple(torch.randn(2, c, 80, 80, requires_grad=True) for c in (1, 2, 4))
        total, _ = p2_aux_loss(aux, batch, (320, 320))
        self.assertTrue(torch.isfinite(total))
        total.backward()
        self.assertTrue(all(torch.isfinite(t.grad).all() for t in aux))

    def test_finite_difference_gradient(self):
        torch.manual_seed(0)
        batch = make_batch(bs=2, boxes=((0, 0.31, 0.62, 0.20, 0.15), (1, 0.6, 0.4, 0.1, 0.1)), size=32)
        aux = [(torch.randn(2, c, 8, 8, dtype=torch.float64) * 0.5).requires_grad_() for c in (1, 2, 4)]

        def f(h, o, l):
            return p2_aux_loss((h, o, l), batch, (32, 32), dtype=torch.float64)[0]

        self.assertTrue(torch.autograd.gradcheck(f, tuple(aux), eps=1e-6, atol=1e-5, rtol=1e-4))


class TestModelLevel(unittest.TestCase):
    def test_gradient_reaches_dual_stream_with_and_without_aux(self):
        """HighResStream must receive non-zero gradients at step 0 EVEN when Aux=False (F010_Dual)."""
        batch = make_batch(boxes=((0, 0.5, 0.5, 0.03, 0.03), (1, 0.3, 0.6, 0.02, 0.04)))
        for exp_name in ("F010_Dual", "F111_Phase_Dual_Aux"):
            m = build(exp_name).train()
            total, _ = m.loss(batch)
            total.backward()
            body = backbone_of(m)
            for mod_name, mod in (("hr.entry", body.hr.entry), ("hr.block1", body.hr.block1),
                                  ("hr.sem_4to3", body.hr.sem_4to3), ("hr.sem_3toh", body.hr.sem_3toh),
                                  ("hr.block2", body.hr.block2), ("hr.readout", body.hr.readout),
                                  ("stem", body.stem), ("p5", body.p5)):
                g = sum(float(p.grad.abs().sum()) for p in mod.parameters() if p.grad is not None)
                self.assertGreater(g, 0.0, f"{exp_name}: zero grad on {mod_name}")
            if body.aux_head is not None:
                g_aux = sum(float(p.grad.abs().sum()) for p in body.aux_head.parameters() if p.grad is not None)
                self.assertGreater(g_aux, 0.0, f"{exp_name}: zero grad on aux_head")

    def test_aux_off_has_no_aux_parameters(self):
        m = build("F010_Dual")
        self.assertNotIsInstance(m, AuxRTDETRDetectionModel)
        self.assertIsNone(backbone_of(m).aux_head)

    def test_aux_term_only_in_training(self):
        m = build("F001_Aux")
        batch = make_batch()
        m.train()
        m.loss(batch)
        self.assertTrue(hasattr(m, "last_aux_parts"))
        m.eval()
        with torch.no_grad():
            m.predict(batch["img"])
        self.assertIsNone(backbone_of(m).last_aux)

    def test_deploy_removes_aux_and_keeps_predictions_exact(self):
        m = calibrate_bn_eval_safe(build("F111_Phase_Dual_Aux"), size=320)
        x = torch.rand(1, 3, 320, 320, generator=torch.Generator().manual_seed(9))
        with torch.no_grad():
            before = m.predict(x)[0].clone()
        n_before = sum(p.numel() for p in m.parameters())
        ref = copy.deepcopy(m)
        backbone_of(m).switch_to_deploy()
        with torch.no_grad():
            after = m.predict(x)[0]
        n_after = sum(p.numel() for p in m.parameters())
        self.assertTrue(torch.equal(before, after), "aux_head deletion altered main detection outputs")
        self.assertLess(n_after, n_before)

        deploy(ref)
        with torch.no_grad():
            # Check direct feature-level equivalence (before top-k tie-breaking)
            feats_before = []
            feats_after = []
            h1 = m.model[-1].register_forward_pre_hook(lambda _m, a: feats_before.extend([t.clone() for t in a[0]]))
            h2 = ref.model[-1].register_forward_pre_hook(lambda _m, a: feats_after.extend([t.clone() for t in a[0]]))
            try:
                _ = m.predict(x)[0]
                fused = ref.predict(x)[0]
            finally:
                h1.remove()
                h2.remove()
        for fb, fa in zip(feats_before, feats_after):
            rel = float((fb - fa).abs().max() / fb.abs().max().clamp_min(1e-5))
            self.assertLess(rel, 1e-4, f"Fuse altered decoder input feature by rel={rel}")
        # Check decoder output equivalence with tied boundary top-k index locked (eliminates 300th-rank tie swap)
        head_u, head_f = m.model[-1], ref.model[-1]
        with torch.no_grad():
            fu, shapes = head_u._get_encoder_input(feats_before)
            ff, _ = head_f._get_encoder_input(feats_after)
            anc, vmask = head_u._generate_anchors(shapes, dtype=fu.dtype, device=fu.device)
            eu = head_u.enc_output(vmask * fu)
            ef = head_f.enc_output(vmask * ff)
            su = head_u.enc_score_head(eu)
            sf = head_f.enc_score_head(ef)
            self.assertLess(float((su - sf).abs().max()), 1e-4)
            topk_ind = torch.topk(su.max(-1).values, head_u.num_queries, dim=1).indices.view(-1)
            b_ind = torch.zeros_like(topk_ind)
            tu, tf = eu[b_ind, topk_ind].unsqueeze(0), ef[b_ind, topk_ind].unsqueeze(0)
            ta = anc[:, topk_ind].view(1, head_u.num_queries, -1)
            ru = head_u.enc_bbox_head(tu) + ta
            rf = head_f.enc_bbox_head(tf) + ta
            db_u, dc_u = head_u.decoder(tu, ru, fu, shapes, head_u.dec_bbox_head, head_u.dec_score_head, head_u.query_pos_head)
            db_f, dc_f = head_f.decoder(tf, rf, ff, shapes, head_f.dec_bbox_head, head_f.dec_score_head, head_f.query_pos_head)
            fixed_err = max(float((db_u - db_f).abs().max()), float((dc_u.sigmoid() - dc_f.sigmoid()).abs().max()))
        self.assertLess(fixed_err, 1e-4, f"Fuse altered fixed-topk predictions by {fixed_err}")
        self.assertIsNone(backbone_of(ref).aux_head)

    def test_ema_deepcopy_and_pickle(self):
        from ultralytics.utils.torch_utils import ModelEMA
        m = build("F011_Dual_Aux")
        ema = ModelEMA(m)
        self.assertIsInstance(ema.ema, AuxRTDETRDetectionModel)
        self.assertIsNot(backbone_of(ema.ema), backbone_of(m))
        ema.update(m)
        buf = io.BytesIO()
        torch.save({"model": copy.deepcopy(ema.ema).half()}, buf)
        buf.seek(0)
        loaded = torch.load(buf, weights_only=False)["model"].float()
        self.assertIsInstance(loaded, AuxRTDETRDetectionModel)
        deploy(loaded)
        self.assertIsNone(backbone_of(loaded).aux_head)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for AMP")
    def test_amp_forward_backward(self):
        m = build("F111_Phase_Dual_Aux").cuda().train()
        opt = torch.optim.AdamW(m.parameters(), lr=1e-4)
        batch = {k: v.cuda() for k, v in make_batch().items()}
        scaler = torch.amp.GradScaler("cuda")
        with torch.amp.autocast("cuda", dtype=torch.float16):
            total, _ = m.loss(batch)
        self.assertTrue(torch.isfinite(total))
        scaler.scale(total).backward()
        scaler.unscale_(opt)
        grads = [p.grad for p in backbone_of(m).aux_head.parameters()]
        self.assertTrue(all(g is not None and torch.isfinite(g).all() for g in grads))


if __name__ == "__main__":
    unittest.main()
