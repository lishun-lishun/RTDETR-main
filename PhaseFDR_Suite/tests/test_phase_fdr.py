"""python -m unittest PhaseFDR_Suite.tests.test_phase_fdr -v   (CPU; the AMP / FP16 inference tests also use CUDA)"""

import copy
import io
import math
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from PhaseFDR_Suite import core  # noqa: E402
from PhaseFDR_Suite.specs import ARMS, BASE, EXPERIMENTS, ROUNDS, TDN_ROUNDS, members, resolve  # noqa: E402
from ultralytics.nn.tasks import RTDETRDetectionModel  # noqa: E402
from ultralytics.utils import DEFAULT_CFG  # noqa: E402

FULL = ARMS["PFL_PSD_FDR_LQE"]
SIZE = 320


def native(seed=0):
    torch.random.default_generator.manual_seed(seed)
    m = RTDETRDetectionModel(str(BASE), nc=1, verbose=False)
    m.args = DEFAULT_CFG
    return m


def build(cfg, seed=0):
    m = native(seed)
    if cfg:
        core.attach(m, cfg, seed)
    return m


def overlapping_targets(m, b, groups):
    """Put the targets near boxes the untrained model predicts: FGL is weighted by IoU and is zero without overlap."""
    mode = m.training
    with torch.no_grad():
        y = m.eval()(b["img"])[0]
    m.train(mode)
    out = []
    for i, k in enumerate(groups):
        ok = y[i][((y[i, :, :2] - 0.5).abs() < 0.35).all(1) & (y[i, :, 2] < 0.15)]
        keep = []
        for q in ok:
            if all((q[:2] - o[:2]).abs().max() > 0.2 for o in keep) and len(keep) < k:
                keep.append(q)
        assert len(keep) == k
        out += [torch.cat([q[:2] + 0.004, q[2:4] * torch.tensor([0.8, 0.9])]) for q in keep]
    b["bboxes"] = torch.stack(out)
    return b


def batch(groups=(1, 2), device="cpu", size=SIZE):
    """groups = number of targets per image."""
    g = torch.Generator().manual_seed(1)
    n = sum(groups)
    box = torch.cat([torch.rand(n, 2, generator=g) * 0.6 + 0.2, torch.rand(n, 2, generator=g) * 0.03 + 0.01], 1)
    idx = torch.cat([torch.full((k,), i) for i, k in enumerate(groups)]) if n else torch.zeros(0)
    return dict(img=torch.rand(len(groups), 3, size, size, generator=g).to(device), cls=torch.zeros(n, 1).to(device),
                bboxes=box.to(device), batch_idx=idx.float().to(device))


class PSDTest(unittest.TestCase):
    def test_sampling_grid_is_the_native_one(self):
        """With the low-pass replaced by a unit impulse the PSD stem must equal the native stem exactly."""
        x = torch.rand(2, 3, SIZE, SIZE)
        for mode in ("full", "first"):
            a, b = native().eval(), build(dict(psd=mode)).eval()
            for m in b.modules():
                if hasattr(m, "psd_kernel"):
                    m.psd_kernel.zero_()
                    m.psd_kernel[:, :, 1, 1] = 1
            with torch.no_grad():
                for i in range(5):
                    ya, yb = (m.model[i](x if i == 0 else y) for m, y in ((a, x if i == 0 else ya), (b, x if i == 0 else yb)))
                    self.assertTrue(torch.allclose(ya, yb, atol=1e-5), (mode, i))

    def test_low_pass(self):
        k = core.blur_kernel(1)
        self.assertEqual(k.sum().item(), 1)
        flat = core._sample(torch.ones(1, 1, 16, 16), k)[..., 1:-1, 1:-1]
        self.assertTrue(torch.equal(flat, torch.ones_like(flat)))
        stripes = torch.tensor([1.0, -1.0]).repeat(8).expand(1, 1, 16, 16)  # highest frequency: must vanish
        self.assertLess(core._sample(stripes, k)[..., 1:-1, 1:-1].abs().max().item(), 1e-6)

    def test_less_phase_dependence(self):
        """The stride-4 output at a blob must change less when the image moves by 1-3 px."""
        yy, xx = torch.meshgrid(torch.arange(96.0), torch.arange(96.0), indexing="ij")
        blob = lambda s: (0.8 - 0.6 * torch.exp(-((xx - 48 - s) ** 2 + (yy - 48 - s) ** 2) / 8)).expand(1, 3, 96, 96)
        out = {}
        for n, cfg in (("native", None), ("first", dict(psd="first")), ("full", dict(psd="full"))):
            m, y = build(cfg).eval(), {}
            with torch.no_grad():
                for s in range(4):
                    v = blob(s)
                    for i in range(4):
                        v = m.model[i](v)
                    p = torch.full((1, 1, 1, 2), 2 * (48.5 + s) / 96 - 1)
                    y[s] = torch.nn.functional.grid_sample(v, p, align_corners=False).flatten()
            out[n] = np.mean([((y[s] - y[0]).norm() / y[0].norm()).item() for s in (1, 2, 3)])
        self.assertLess(out["full"], 0.6 * out["native"], out)
        self.assertLess(out["first"], out["native"], out)

    def test_no_parameters_added(self):
        count = lambda m: sum(p.numel() for p in m.parameters())
        self.assertEqual(count(native()), count(build(dict(psd="full"))))


class TDNTest(unittest.TestCase):
    def test_decoder_inputs(self):
        """P3 is the native one bit for bit; levels 2 and 3 are one token each; nothing of the PAN is left."""
        a, b, x, seen = native().eval(), build(dict(tdn=True)).eval(), torch.rand(2, 3, SIZE, SIZE), {}
        for n, m in (("a", a), ("b", b)):
            m.model[-1].register_forward_pre_hook(lambda mod, i, n=n: seen.__setitem__(n, i[0]))
        mem = []
        b.model[-1].enc_output.register_forward_pre_hook(lambda mod, i: mem.append(i[0].shape[1]))
        with torch.no_grad():
            a(x), b(x)
        self.assertTrue(torch.equal(seen["a"][0], seen["b"][0]))
        self.assertEqual([tuple(t.shape) for t in seen["b"]], [(2, 256, SIZE // 8, SIZE // 8), (2, 256, 1, 1), (2, 256, 1, 1)])
        self.assertEqual(mem, [(SIZE // 8) ** 2 + 2])
        self.assertFalse(torch.equal(seen["b"][1][0], seen["b"][1][1]))  # depends on the image
        self.assertFalse(any(k.startswith(("model.20.", "model.21.", "model.23.", "model.24.")) for k in b.state_dict()))
        count = lambda m: sum(p.numel() for p in m.parameters())
        self.assertLess(count(b), count(a) - 2_000_000)

    def test_tokens_do_not_depend_on_the_batch(self):
        """The reason for LayerNorm: a token must be the same alone and inside a batch, also in training mode."""
        m = build(dict(tdn=True)).train()
        f = torch.rand(8, 256, 10, 10)
        for i in (22, 25):
            self.assertTrue(torch.allclose(m.model[i](f)[:1], m.model[i](f[:1]), atol=1e-5))
        self.assertFalse(any(isinstance(q, torch.nn.BatchNorm2d) for q in m.model[-1].input_proj[1:].modules()))

    def test_half_and_fuse(self):
        for cfg in (dict(tdn=True), dict(FULL, tdn=True)):
            m, x = build(cfg).eval(), torch.rand(1, 3, SIZE, SIZE)
            r = copy.deepcopy(m).half().float()
            with torch.no_grad():
                y = m(x)[0]
                self.assertTrue(torch.isfinite(r(x)[0]).all())
                m.fuse(verbose=False)
                z = m(x)[0]
            key = lambda t: t[0][t[0, :, 4].argsort(descending=True)]
            self.assertLess((key(y)[:50] - key(z)[:50]).abs().max().item(), 2e-3)


class FDRTest(unittest.TestCase):
    def test_weighting_and_round_trip(self):
        w = core.weighting()
        self.assertEqual(len(w), 33)
        self.assertTrue(torch.all(w[1:] > w[:-1]) and torch.allclose(w, -w.flip(0)) and w[16] == 0)
        g = torch.Generator().manual_seed(0)
        ref = torch.cat([torch.rand(500, 2, generator=g) * 0.5 + 0.25, torch.rand(500, 2, generator=g) * 0.1 + 0.005], 1)
        gt = torch.cat([ref[:, :2] + (torch.rand(500, 2, generator=g) - 0.5) * 0.6 * ref[:, 2:],
                        ref[:, 2:] * (torch.rand(500, 2, generator=g) * 0.6 + 0.7)], 1)
        t = core.target_distribution(ref, gt, w, 4.0)
        self.assertTrue(torch.allclose(t.sum(-1), torch.ones(500, 4)) and ((t > 0).sum(-1) <= 2).all() and (t >= 0).all())
        self.assertLess((core.decode(ref, (t + 1e-30).log(), w, 4.0) - gt).abs().max().item() * 640, 0.02)
        far = core.target_distribution(ref[:1], ref[:1] * torch.tensor([1, 1, 9.0, 9.0]), w, 4.0)  # beyond the range
        self.assertTrue(torch.isfinite(far).all() and (far.argmax(-1) == 32).all())

    def test_fgl_gradient_moves_the_edges_to_the_target(self):
        w = core.weighting()
        ref, gt = torch.tensor([[0.5, 0.5, 0.02, 0.03]]), torch.tensor([[0.503, 0.496, 0.024, 0.026]])
        lg = torch.zeros(1, 4, 33, requires_grad=True)
        t = core.target_distribution(ref, gt, w, 4.0)
        for _ in range(400):
            g, = torch.autograd.grad(-(t * lg.log_softmax(-1)).sum(), lg)
            lg = (lg - 2 * g).detach().requires_grad_()
        self.assertLess((core.decode(ref, lg, w, 4.0) - gt).abs().max().item() * 640, 0.05)

    def test_initial_boxes_and_scores(self):
        x = torch.rand(1, 3, SIZE, SIZE)
        a, b, c = native().eval(), build(dict(fdr=True)).eval(), build(dict(fdr=True, lqe=True)).eval()
        a.model[-1].decoder.training = b.model[-1].decoder.training = True
        with torch.no_grad():
            (ab, *_), (bb, *_), yc = a(x)[1], b(x)[1], c(x)[0]
        self.assertTrue(torch.allclose(ab[0], bb[0], atol=1e-6))  # layer 0 equals the native layer 0
        self.assertTrue(torch.allclose(bb[0], bb[2], atol=1e-6))  # zero residual: every layer starts at the reference
        b.model[-1].decoder.training = False
        with torch.no_grad():
            self.assertTrue(torch.allclose(b(x)[0], yc, atol=1e-5))  # LQE starts neutral
        self.assertEqual(yc.shape, (1, 300, 5))


class LossTest(unittest.TestCase):
    def step(self, m, b):
        m.train()
        torch.random.default_generator.manual_seed(5)
        loss, items = m.loss(b)
        loss.backward()
        return loss, items

    def test_every_parameter_gets_a_finite_gradient(self):
        for arm, cfg in ARMS.items():
            for groups in ((1, 2), (0, 3)):  # with and without an empty image
                m = build(cfg)
                loss, _ = self.step(m, batch(groups))
                self.assertTrue(math.isfinite(loss.item()))
                bad = [k for k, p in m.named_parameters() if p.grad is None or not torch.isfinite(p.grad).all()]
                self.assertEqual(bad, [], (arm, groups))

    def test_batch_without_targets(self):
        m = build(FULL)
        loss, _ = self.step(m, batch((0, 0)))
        self.assertTrue(math.isfinite(loss.item()))
        self.assertEqual(sorted(m.criterion.last), ["loss_bbox_ref", "loss_fgl", "loss_giou_ref"])
        self.assertTrue(all(v == 0 for v in m.criterion.last.values()))

    def forward_state(self, cfg=FULL, groups=(1, 2)):
        """Distributions as leaves, so that gradients show which queries each term supervises."""
        m = build(cfg).train()
        b = overlapping_targets(m, batch(groups), groups)
        m.criterion = m.init_criterion()
        targets = dict(cls=b["cls"].long().view(-1), bboxes=b["bboxes"], batch_idx=b["batch_idx"].long(), gt_groups=list(groups))
        torch.random.default_generator.manual_seed(5)
        box, score, eb, es, meta = m.predict(b["img"], batch=targets)
        st = m.criterion.state
        leaf = dict(logits=[v.detach().requires_grad_() for v in st["logits"]], anchor=st["anchor"],
                    ref_box=st["ref_box"].detach().requires_grad_())
        (db, ob), (ds, os_) = (t.split(meta["dn_num_split"], 2) for t in (box, score))
        m.criterion.state = leaf
        loss = m.criterion((torch.cat([eb[None], ob]), torch.cat([es[None], os_])), targets, db, ds, meta)
        return m, loss, leaf, meta

    def test_fgl_reaches_matched_and_denoising_queries(self):
        groups = (1, 2)
        m, loss, leaf, meta = self.forward_state(groups=groups)
        nd = meta["dn_num_split"][0]
        self.assertEqual(sorted(k for k in loss if "fgl" in k or "_ref" in k),
                         ["loss_bbox_ref", "loss_bbox_ref_dn", "loss_fgl", "loss_fgl_dn", "loss_giou_ref", "loss_giou_ref_dn"])
        for layer in range(3):
            g, = torch.autograd.grad(loss["loss_fgl"], leaf["logits"][layer], retain_graph=True)
            used = g.abs().flatten(2).sum(-1) > 0
            self.assertEqual(used[:, :nd].sum().item(), 0)
            self.assertEqual(used[:, nd:].sum(1).tolist(), list(groups))  # one query per target
            g, = torch.autograd.grad(loss["loss_fgl_dn"], leaf["logits"][layer], retain_graph=True)
            used = g.abs().flatten(2).sum(-1) > 0
            self.assertEqual(used[:, nd:].sum().item(), 0)
            want = torch.zeros_like(used)
            for i, p in enumerate(meta["dn_pos_idx"]):
                want[i, p] = True
            self.assertTrue(torch.equal(used, want))  # all positive denoising queries and no negative one
            self.assertGreater(int(want.sum()), 100)

    def test_fgl_matches_a_direct_computation(self):
        """Recompute both FGL terms with explicit loops and the assignment of each decoder layer."""
        groups = (1, 2)
        m = build(FULL).train()
        b = overlapping_targets(m, batch(groups), groups)
        with torch.no_grad():  # non-trivial distributions
            for h in m.model[-1].decoder.fdr_heads:
                torch.nn.init.normal_(h.layers[-1].weight, std=0.05, generator=torch.Generator().manual_seed(2))
        m.criterion = c = m.init_criterion()
        targets = dict(cls=b["cls"].long().view(-1), bboxes=b["bboxes"], batch_idx=b["batch_idx"].long(), gt_groups=list(groups))
        torch.random.default_generator.manual_seed(5)
        with torch.no_grad():
            box, score, eb, es, meta = m.predict(b["img"], batch=targets)
            st, w = c.state, core.weighting()
            (db, ob), (ds, os_) = (t.split(meta["dn_num_split"], 2) for t in (box, score))
            loss = c((torch.cat([eb[None], ob]), torch.cat([es[None], os_])), targets, db, ds, meta)
            nd, gt = meta["dn_num_split"][0], b["bboxes"]
            first = [0, groups[0]]

            def direct(assign, boxes, off):
                tot = 0.0
                for layer in range(3):
                    pairs = assign(layer)
                    for i, q, g in pairs:
                        a, lp = st["anchor"][i, off + q], st["logits"][layer][i, off + q].log_softmax(-1)
                        gc, ac = core.corners(gt[g]), core.corners(a)
                        for e, (sgn, side) in enumerate(((-1, a[2]), (-1, a[3]), (1, a[2]), (1, a[3]))):
                            d = float((gc[e] - ac[e]) * sgn / side * 4)
                            d = min(max(d, float(w[0])), float(w[-1]))
                            r = max(int(torch.searchsorted(w, torch.tensor(d))), 1)
                            f = (d - float(w[r - 1])) / float(w[r] - w[r - 1])
                            iou = core.bbox_iou(boxes[layer][i, q][None], gt[g][None]).item()
                            tot -= iou * (float(lp[e, r - 1]) * (1 - f) + float(lp[e, r]) * f) / len(pairs)
                return 0.15 * tot

            def matched(layer):
                mm = c.matcher(ob[layer].contiguous(), os_[layer].contiguous(), gt, targets["cls"], list(groups))
                return [(i, int(q), int(g)) for i, (qs, gs) in enumerate(mm) for q, g in zip(qs, gs)]

            def dn(layer):
                return [(i, int(q), first[i] + k % groups[i]) for i, p in enumerate(meta["dn_pos_idx"]) for k, q in enumerate(p)]
            self.assertAlmostEqual(direct(matched, ob, nd), loss["loss_fgl"].item(), delta=2e-4 * loss["loss_fgl"].item())
            self.assertAlmostEqual(direct(dn, db, 0), loss["loss_fgl_dn"].item(), delta=2e-4 * loss["loss_fgl_dn"].item())

    def test_reference_box_has_its_own_supervision(self):
        m, loss, leaf, meta = self.forward_state()
        nd = meta["dn_num_split"][0]
        for k, part in (("_ref", slice(nd, None)), ("_ref_dn", slice(0, nd))):
            g, = torch.autograd.grad(loss["loss_bbox" + k] + loss["loss_giou" + k], leaf["ref_box"], retain_graph=True)
            other = g.clone()
            other[:, part] = 0
            self.assertTrue(g.abs().sum() > 0 and other.abs().sum() == 0)
        # and it is the only gradient of that head: without the two terms it would receive none
        m = build(FULL).train()
        crit = m.criterion = m.init_criterion()
        group = crit._group
        crit._group = lambda *a: {k: v for k, v in group(*a).items() if "_ref" not in k}
        m.loss(batch())[0].backward()
        self.assertTrue(all(p.grad is None or not p.grad.any() for p in m.model[-1].dec_bbox_head.parameters()))

    def test_native_terms_are_unchanged(self):
        """PSD-free FDR at init: the terms on the encoder proposals and on layer 0 are those of the native model."""
        out = []
        for cfg in (None, dict(fdr=True)):
            m, b = build(cfg).train(), batch()
            t = dict(cls=b["cls"].long().view(-1), bboxes=b["bboxes"], batch_idx=b["batch_idx"].long(), gt_groups=[1, 2])
            torch.random.default_generator.manual_seed(5)
            with torch.no_grad():
                out.append(m.predict(b["img"], batch=t))
        for k in (0, 1):
            self.assertTrue(torch.allclose(out[0][k][0], out[1][k][0], atol=1e-6))
        for k in (2, 3):
            self.assertTrue(torch.equal(out[0][k], out[1][k]))

    def test_validation_loss_and_state_cleanup(self):
        m = build(FULL)
        _, items = self.step(m, batch())
        self.assertEqual(len(items), 3)
        self.assertIsNone(m.criterion.state)
        self.assertIsNone(m.model[-1].decoder.fdr_state)
        m.eval()
        with torch.no_grad():
            b = batch()
            self.assertTrue(math.isfinite(m.loss(b, m(b["img"]))[0].item()))


class PrecisionAndStateTest(unittest.TestCase):
    def test_decode_is_fp32_everywhere(self):
        w = core.weighting()
        g = torch.Generator().manual_seed(0)
        ref = torch.cat([torch.rand(2000, 2, generator=g) * 0.6 + 0.2, torch.rand(2000, 2, generator=g) * 0.02 + 0.005], 1)
        lg = -(w - torch.randn(2000, 4, 1, generator=g) * 0.4) ** 2 * 6
        want = core.decode(ref, lg, w, 4.0)
        for dev in ["cpu"] + ["cuda"] * torch.cuda.is_available():
            with torch.autocast(dev, dtype=torch.bfloat16 if dev == "cpu" else torch.float16):
                y = core.decode(ref.to(dev), lg.half().to(dev), w.to(dev), 4.0)
            self.assertEqual(y.dtype, torch.float32)
            self.assertLess((y.cpu() - want).abs().max().item() * 640, 0.02)

    @unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
    def test_amp_and_half_models(self):
        m = build(FULL).cuda().train()
        dtypes, plain = [], core.decode
        core.decode = lambda ref, lg, w, s: dtypes.append((ref.dtype, w.dtype)) or plain(ref, lg, w, s)
        try:
            with torch.autocast("cuda", dtype=torch.float16):
                loss, _ = m.loss(batch(device="cuda"))
            torch.amp.GradScaler("cuda", init_scale=256.0).scale(loss).backward()
            self.assertTrue(math.isfinite(loss.item()))
            self.assertEqual([k for k, p in m.named_parameters() if p.grad is None or not torch.isfinite(p.grad).all()], [])
            m.eval()
            x = batch(device="cuda")["img"]
            with torch.no_grad():
                a = m(x)[0]
                b = copy.deepcopy(m).half()(x.half())[0]
        finally:
            core.decode = plain
        self.assertEqual(set(dtypes), {(torch.float32, torch.float32)})
        self.assertEqual(b.dtype, torch.float32)  # boxes are not rounded to FP16 on the way out
        self.assertTrue(torch.isfinite(b).all())

    def test_checkpoint_round_trip_and_fuse(self):
        m = build(FULL)
        LossTest().step(m, batch())  # leaves a criterion and gradients behind, as in training
        with torch.no_grad():
            for h in m.model[-1].decoder.fdr_heads:
                torch.nn.init.normal_(h.layers[-1].weight, std=0.1)
        m.eval()
        ema = copy.deepcopy(m)
        buf = io.BytesIO()
        torch.save(dict(ema=copy.deepcopy(ema).half()), buf)  # Trainer.save_model
        buf.seek(0)
        r = torch.load(buf, weights_only=False)["ema"].float().eval()
        self.assertTrue(torch.equal(r.model[-1].decoder.fdr_w, core.weighting()))
        self.assertEqual(r.phase_cfg, core.settings(FULL))
        self.assertFalse(any("psd_kernel" in k or "fdr_w" in k for k in m.state_dict()))
        x = torch.rand(1, 3, SIZE, SIZE)
        with torch.no_grad():
            y = m(x)[0]
            m.fuse(verbose=False)
            z = m(x)[0]
        key = lambda t: t[0][t[0, :, 4].argsort(descending=True)]
        self.assertLess((key(y)[:50] - key(z)[:50]).abs().max().item(), 2e-3)
        self.assertFalse(hasattr(m.model[0], "norm"))

    def test_native_weights_and_rng_are_untouched(self):
        for arm, cfg in ARMS.items():
            a = native(1)
            rng = torch.get_rng_state()
            b = build(cfg, 1)
            self.assertTrue(torch.equal(rng, torch.get_rng_state()), arm)
            sa, sb = a.state_dict(), b.state_dict()
            self.assertTrue(all(torch.equal(sa[k], v) for k, v in sb.items() if k in sa), arm)
        x, y = build(FULL, 0).state_dict(), build(FULL, 0).state_dict()
        self.assertTrue(all(torch.equal(x[k], y[k]) for k in x))

    def test_guards(self):
        for bad in (dict(), dict(psd="half"), dict(lqe=True), dict(fdr=True, reg_max=31), dict(foo=1)):
            with self.assertRaises(ValueError):
                core.settings(bad)
        with self.assertRaises(TypeError):
            core.attach(build(FULL), FULL)


class RegistryTest(unittest.TestCase):
    def test_rounds(self):
        self.assertEqual(members("1"), ["B_Baseline_s0", "B_Baseline_s1", "P_PSD_s0", "P_PSD_s1"])
        self.assertEqual(ARMS["P_PSD"], dict(psd="full"))
        self.assertEqual(len(members("2")), 6)
        self.assertEqual(len(members("2b")), 6)
        self.assertEqual(members("2x2"), ["B_Baseline_s2", "B_Baseline_s3", "P_PSD_s2", "P_PSD_s3", "FL_FDR_LQE_s2",
                                          "FL_FDR_LQE_s3", "PFL_PSD_FDR_LQE_s2", "PFL_PSD_FDR_LQE_s3"])
        self.assertTrue(set(members("2x2")) <= set(EXPERIMENTS))
        self.assertEqual([EXPERIMENTS[n]["cfg"] for n in members("2x2")[::2]],
                         [None, dict(psd="full"), dict(fdr=True, lqe=True), dict(psd="full", fdr=True, lqe=True)])
        for r in TDN_ROUNDS:
            names = members(r)
            self.assertEqual((len(names), len(set(names))), (8, 8))
            self.assertTrue(set(names) <= set(EXPERIMENTS))
            self.assertFalse({EXPERIMENTS[n]["seed"] for n in names} & {0, 1, 2, 3})  # W was chosen on these
            for a, b in TDN_ROUNDS[r][0]:
                self.assertEqual(ARMS[b], dict(ARMS[a] or {}, tdn=True))
        for r in ROUNDS:
            self.assertTrue(set(members(r)) <= set(EXPERIMENTS))
        for n in EXPERIMENTS:
            self.assertEqual(resolve(n), n)
            self.assertEqual(resolve(n.split("_")[0] + n[-3:]), n)


if __name__ == "__main__":
    unittest.main()
