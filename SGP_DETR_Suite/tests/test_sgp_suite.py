"""Comprehensive unit & mathematical invariant tests for SGP_DETR_Suite."""
from __future__ import annotations

import copy
import io
import unittest

import torch
import torch.nn as nn

from SGP_DETR_Suite._env import bootstrap_env

bootstrap_env()

from SGP_DETR_Suite.backbone import HRPCBackbone, ZeroPhasePolyphaseClampReadout
from SGP_DETR_Suite.criterion import compute_udbr_box_terms
from SGP_DETR_Suite.decoder import BSDDecoder, BSDMSDeformAttn
from SGP_DETR_Suite.neck import AnisoDeconvRepBlock, DPADNeck
from SGP_DETR_Suite.pretrained import load_resnet18d_into_sgp_detector, verify_pretrained_stats
from SGP_DETR_Suite.specs import ALL_ORDER, model_file
from ultralytics.nn.tasks import RTDETRDetectionModel
from ultralytics.utils.metrics import bbox_iou


def _perturb_bns(module: nn.Module, seed: int = 77) -> None:
    g = torch.Generator(device="cpu").manual_seed(seed)
    with torch.no_grad():
        for m in module.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.weight.copy_(torch.randn(m.num_features, generator=g, dtype=m.weight.dtype) * 0.2 + 0.8)
                m.bias.copy_(torch.randn(m.num_features, generator=g, dtype=m.bias.dtype) * 0.1)
                m.running_mean.copy_(torch.randn(m.num_features, generator=g, dtype=m.running_mean.dtype) * 0.3)
                m.running_var.copy_(torch.rand(m.num_features, generator=g, dtype=m.running_var.dtype) * 0.7 + 0.5)


def _mock_resnet18d_sd(seed: int = 101) -> dict:
    g = torch.Generator(device="cpu").manual_seed(seed)
    sd = {}

    def add_conv_bn(c_name: str, bn_name: str, cout: int, cin: int, k: int):
        sd[f"{c_name}.weight"] = torch.randn(cout, cin, k, k, generator=g) * 0.05
        sd[f"{bn_name}.weight"] = torch.rand(cout, generator=g) + 0.5
        sd[f"{bn_name}.bias"] = torch.randn(cout, generator=g) * 0.05
        sd[f"{bn_name}.running_mean"] = torch.randn(cout, generator=g) * 0.2
        sd[f"{bn_name}.running_var"] = torch.rand(cout, generator=g) * 0.5 + 0.7

    add_conv_bn("conv1.0", "conv1.1", 32, 3, 3)
    add_conv_bn("conv1.3", "conv1.4", 32, 32, 3)
    add_conv_bn("conv1.6", "bn1", 64, 32, 3)

    dims = ((1, 64, 64), (2, 64, 128), (3, 128, 256), (4, 256, 512))
    for st, cin, cout in dims:
        add_conv_bn(f"layer{st}.0.conv1", f"layer{st}.0.bn1", cout, cin, 3)
        add_conv_bn(f"layer{st}.0.conv2", f"layer{st}.0.bn2", cout, cout, 3)
        if st > 1:
            add_conv_bn(f"layer{st}.0.downsample.1", f"layer{st}.0.downsample.2", cout, cin, 1)
        add_conv_bn(f"layer{st}.1.conv1", f"layer{st}.1.bn1", cout, cout, 3)
        add_conv_bn(f"layer{st}.1.conv2", f"layer{st}.1.bn2", cout, cout, 3)
    return sd


class TestSGPSuite(unittest.TestCase):
    def test_01_zero_phase_and_zero_dc_invariants(self):
        ro = ZeroPhasePolyphaseClampReadout(64, 128, mode="full")
        k = ro.clamp_template[0, 0]
        self.assertAlmostEqual(float(k.sum().item()), 0.0, places=6)
        coords = torch.arange(4, dtype=torch.float32)
        gy, gx = torch.meshgrid(coords, coords, indexing="ij")
        self.assertAlmostEqual(float((k * (gx - 1.5)).sum().item()), 0.0, places=6)
        self.assertAlmostEqual(float((k * (gy - 1.5)).sum().item()), 0.0, places=6)

        aniso = AnisoDeconvRepBlock(128, mode="aniso2nd")
        for buf in (aniso.k_xx, aniso.k_yy):
            k2 = buf[0, 0]
            self.assertAlmostEqual(float(k2.sum().item()), 0.0, places=6)
            c3 = torch.arange(-1, 2, dtype=torch.float32)
            yy, xx = torch.meshgrid(c3, c3, indexing="ij")
            self.assertAlmostEqual(float((k2 * xx).sum().item()), 0.0, places=6)
            self.assertAlmostEqual(float((k2 * yy).sum().item()), 0.0, places=6)

    def test_02_fp64_algebraic_folding_exactness(self):
        torch.manual_seed(0)
        x_p2 = torch.randn(2, 64, 40, 40, dtype=torch.float64)
        for mode in ("full", "haar2x2_only", "conv3x3_control"):
            ro = ZeroPhasePolyphaseClampReadout(64, 128, mode=mode).double().eval()
            _perturb_bns(ro)
            with torch.no_grad():
                y_train = ro(x_p2)
                ro.switch_to_deploy()
                y_deploy = ro(x_p2)
            diff = float((y_train - y_deploy).abs().max().item())
            self.assertLess(diff, 1e-12, f"Readout mode={mode} FP64 fuse diff={diff}")

        x_p3 = torch.randn(2, 128, 32, 32, dtype=torch.float64)
        for mode in ("aniso2nd", "iso_cdc", "plain_rep"):
            blk = AnisoDeconvRepBlock(128, mode=mode).double().eval()
            _perturb_bns(blk)
            with torch.no_grad():
                y_train = blk(x_p3)
                blk.switch_to_deploy()
                y_deploy = blk(x_p3)
            diff = float((y_train - y_deploy).abs().max().item())
            self.assertLess(diff, 1e-12, f"AnisoDeconv mode={mode} FP64 fuse diff={diff}")

    def test_03_first_iteration_nonzero_gradients(self):
        torch.manual_seed(0)
        bb = HRPCBackbone(p5_channels=256).train()
        self.assertEqual(float(bb.fovea_alpha.abs().max().item()), 0.0)
        x = torch.randn(2, 3, 128, 128)
        # Verify h_mod == h1 at t=0
        with torch.no_grad():
            h1 = bb.p2_b0(bb.pool(bb.stem(x)))
            x1 = bb.p3_b0(h1)
            u1 = bb.p4_b0(x1)
            s4 = torch.nn.functional.interpolate(bb.sem_4to2(u1), size=h1.shape[-2:], mode="bilinear", align_corners=False)
            h_mod = h1 * (1.0 + torch.tanh(bb.fovea_alpha) * s4)
            self.assertTrue(torch.equal(h_mod, h1))

        opt = torch.optim.AdamW(bb.parameters(), lr=1e-2)
        p3, p4, p5 = bb(x)
        loss = p3.square().mean() + p4.square().mean() + p5.square().mean()
        loss.backward()
        self.assertIsNotNone(bb.fovea_alpha.grad)
        self.assertTrue(torch.isfinite(bb.fovea_alpha.grad).all())
        self.assertGreater(float(bb.fovea_alpha.grad.norm().item()), 0.0)
        self.assertGreater(float(bb.readout_23.conv_poly.weight.grad.norm().item()), 0.0)
        opt.step()

        # Step 2: sem_4to2 receives non-zero gradient immediately once alpha != 0
        opt.zero_grad()
        p3, p4, p5 = bb(x)
        (p3.square().mean() + p4.square().mean() + p5.square().mean()).backward()
        self.assertIsNotNone(bb.sem_4to2.conv.weight.grad)
        self.assertGreater(float(bb.sem_4to2.conv.weight.grad.norm().item()), 0.0)

    def test_04_readout_pan_gradient_isolation_in_dpad(self):
        torch.manual_seed(0)
        neck = DPADNeck([128, 256, 256], out_ch=256, mid_ch=128, drop_prob=0.0, pan_decoupled=True).train()
        feats = [torch.randn(2, 128, 32, 32), torch.randn(2, 256, 16, 16), torch.randn(2, 256, 8, 8)]

        # Loss ONLY on F4 and F5 must give identically zero gradient to geo_beta
        _, f4, f5 = neck(feats)
        loss_pan = f4.square().mean() + f5.square().mean()
        loss_pan.backward()
        self.assertTrue(neck.geo_beta.grad is None or float(neck.geo_beta.grad.abs().max().item()) == 0.0)

        # Loss on F3 must give non-zero gradient to geo_beta
        neck.zero_grad()
        f3, _, _ = neck(feats)
        f3.square().mean().backward()
        self.assertIsNotNone(neck.geo_beta.grad)
        self.assertGreater(float(neck.geo_beta.grad.norm().item()), 0.0)

    def test_05_theorems_bsd_anchors_diff_and_udbr_debiasing(self):
        dec = BSDDecoder(nc=1, ch=(256, 256, 256), hd=256, nq=300, ndp=4, nh=8, ndl=3)
        anchors, valid = dec._generate_anchors([[80, 80], [40, 40], [20, 20]])
        self.assertTrue(bool(valid[:, :6400].all().item()), "All 6400 P3 anchors should be valid (no border drop)")
        # Rectangular check (192x256 => 24x32, 12x16, 6x8)
        rect_a, rect_v = dec._generate_anchors([[24, 32], [12, 16], [6, 8]])
        self.assertEqual(rect_a.shape[1], 24 * 32 + 12 * 16 + 6 * 8)
        self.assertTrue(bool(rect_v.all().item()))

        # BSDMSDeformAttn signed differential contrast: constant map vs 8x8 step box
        attn = BSDMSDeformAttn(d_model=256, n_levels=3, n_heads=8, n_points=4, signed_diff=True).eval()
        with torch.no_grad():
            # Force heads 4..7 to pure differential mode with identity value/output projs
            attn.value_proj.weight.copy_(torch.eye(256))
            attn.value_proj.bias.zero_()
            attn.output_proj.weight.copy_(torch.eye(256))
            attn.output_proj.bias.zero_()
            attn.edge_role_logits_bias_view.copy_(torch.tensor([10.0, -10.0, -10.0]).repeat(4 * 3))
            attn.sem_attn_weights_bias_view.fill_(-100.0)

            shapes = [[80, 80], [40, 40], [20, 20]]
            total_tok = sum(h * w for h, w in shapes)
            q = torch.zeros(1, 1, 256)
            ref = torch.tensor([[[[0.5, 0.5, 8.0 / 640.0, 8.0 / 640.0]]]])  # 8x8 px target at center

            v_const = torch.ones(1, total_tok, 256)
            out_const = attn(q, ref, v_const, shapes)
            # Heads 4..7 occupy channels 128..256; constant background -> exact 0 contrast!
            self.assertLess(float(out_const[0, 0, 128:].abs().max().item()), 1e-5)

            # Build 8x8 step target in P3 (cells 39..41, 39..41 -> pixels ~312..328)
            v_step = torch.zeros(1, total_tok, 256)
            p3 = torch.zeros(1, 80, 80, 256)
            p3[:, 39:41, 39:41, :] = 1.0
            v_step[:, :6400, :] = p3.view(1, 6400, 256)
            out_step = attn(q, ref, v_step, shapes)
            self.assertGreater(float(out_step[0, 0, 128:].abs().max().item()), 0.1)

        # Theorem 2 numerical proof: center jitter bloats standard GIoU, UDBR shape loss stays unbiased
        torch.manual_seed(0)
        gt_w, gt_h = 10.0 / 640.0, 10.0 / 640.0
        jitter = (torch.rand(1024, 2) * 2.0 - 1.0) * (1.5 / 640.0)  # +-1.5 px center uncertainty
        gt = torch.tensor([0.5, 0.5, gt_w, gt_h]).unsqueeze(0).expand(1024, 4)

        def optimize_wh(mode: str, offset_tensor: torch.Tensor):
            log_wh = nn.Parameter(torch.log(torch.tensor([gt_w, gt_h])))
            opt = torch.optim.Adam([log_wh], lr=0.01)
            for _ in range(500):
                opt.zero_grad()
                wh = torch.exp(log_wh).unsqueeze(0).expand(len(offset_tensor), 2)
                pred = torch.cat([0.5 + offset_tensor, wh], dim=-1)
                if mode == "iou":
                    loss = (1.0 - bbox_iou(pred, gt[:len(offset_tensor)], xywh=True, GIoU=False)).mean()
                elif mode == "giou":
                    loss = (1.0 - bbox_iou(pred, gt[:len(offset_tensor)], xywh=True, GIoU=True)).mean()
                else:
                    _, l_shape, _, _ = compute_udbr_box_terms(pred, gt[:len(offset_tensor)])
                    loss = l_shape
                loss.backward()
                opt.step()
            return (torch.exp(log_wh).detach() * 640.0).tolist()

        w_iou_rand, _ = optimize_wh("iou", jitter)
        w_giou_rand, _ = optimize_wh("giou", jitter)
        w_udbr_rand, _ = optimize_wh("udbr", jitter)
        self.assertGreater(w_iou_rand, 10.10, f"Expected random-jitter IoU bloat > 10.10 px, got {w_iou_rand:.3f}")
        self.assertGreater(w_giou_rand, 10.10, f"Expected random-jitter GIoU bloat > 10.10 px, got {w_giou_rand:.3f}")
        self.assertLess(abs(w_udbr_rand - 10.0), 0.05, f"Expected UDBR unbiased ~10.0 px, got {w_udbr_rand:.3f}")

        fixed_off = torch.full((64, 2), 1.5 / 640.0)
        w_giou_fix, _ = optimize_wh("giou", fixed_off)
        w_udbr_fix, _ = optimize_wh("udbr", fixed_off)
        self.assertGreater(w_giou_fix, 11.0, f"Expected fixed-offset GIoU bloat > 11.0 px, got {w_giou_fix:.3f}")
        self.assertLess(abs(w_udbr_fix - 10.0), 0.05, f"Expected UDBR unbiased ~10.0 px, got {w_udbr_fix:.3f}")

    def test_06_all_14_configs_forward_loss_fuse_ema_pickle_and_pretrained(self):
        sd = _mock_resnet18d_sd()
        stats = verify_pretrained_stats(sd)
        self.assertGreater(stats["bn_mean_nonzero"], 0)

        x = torch.randn(2, 3, 256, 256)
        batch_nonempty = {
            "img": torch.randn(2, 3, 256, 256),
            "cls": torch.tensor([[0.0], [0.0], [0.0]]),
            "bboxes": torch.tensor([
                [0.5, 0.5, 10.0 / 256.0, 10.0 / 256.0],
                [0.25, 0.25, 8.0 / 256.0, 12.0 / 256.0],
                [0.75, 0.75, 24.0 / 256.0, 18.0 / 256.0],
            ]),
            "batch_idx": torch.tensor([0.0, 0.0, 1.0]),
        }
        batch_empty = {
            "img": torch.randn(2, 3, 256, 256),
            "cls": torch.zeros((0, 1)),
            "bboxes": torch.zeros((0, 4)),
            "batch_idx": torch.zeros((0,)),
        }

        for name in ALL_ORDER:
            with self.subTest(exp=name):
                m = RTDETRDetectionModel(str(model_file(name)), nc=1, verbose=False)
                if name == "M000_Baseline_R18":
                    self.assertEqual(sum(p.numel() for p in m.parameters()), 20083028)

                # Test pretrained mapping on key models (M000, M100, M111)
                if name in ("M000_Baseline_R18", "M100_HRPC", "M111_SGP_DETR"):
                    info = load_resnet18d_into_sgp_detector(m, sd, src_label="mock", sha256="mock")
                    self.assertEqual(info["mapped_tensors"], 110)

                # Non-empty & empty GT loss + backward
                m.train()
                for b in (batch_nonempty, batch_empty):
                    m.zero_grad()
                    total, items = m.loss(b)
                    self.assertTrue(torch.isfinite(total).item())
                    self.assertEqual(items.numel(), 3)
                    total.backward()

                # ModelEMA deepcopy check (verifies no lingering graph tensors)
                ema_copy = copy.deepcopy(m)
                del ema_copy

                # Fuse + save/reload check
                m.eval()
                with torch.no_grad():
                    y_pre = m(x)[0]
                    m.fuse(verbose=False)
                    y_post = m(x)[0]
                    self.assertTrue(torch.isfinite(y_post).all().item())
                    self.assertEqual(y_post.shape, (2, 300, 5))
                    if name == "M000_Baseline_R18":
                        self.assertEqual(sum(p.numel() for p in m.parameters()), 19873044)

                    buf = io.BytesIO()
                    torch.save({"model": m}, buf)
                    buf.seek(0)
                    reloaded = torch.load(buf, map_location="cpu", weights_only=False)["model"]
                    y_reload = reloaded(x)[0]
                    self.assertTrue(torch.allclose(y_post, y_reload, atol=1e-6, rtol=1e-5))

                # AMP CUDA forward+backward check for M111_SGP_DETR
                if name == "M111_SGP_DETR" and torch.cuda.is_available():
                    m_cuda = RTDETRDetectionModel(str(model_file(name)), nc=1, verbose=False).cuda().train()
                    b_cuda = {k: v.cuda() for k, v in batch_nonempty.items()}
                    with torch.amp.autocast("cuda", enabled=True):
                        tot_amp, _ = m_cuda.loss(b_cuda)
                    self.assertTrue(torch.isfinite(tot_amp).item())
                    tot_amp.backward()


if __name__ == "__main__":
    unittest.main()
