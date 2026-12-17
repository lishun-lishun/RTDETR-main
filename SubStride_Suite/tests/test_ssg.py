"""Configs, paired init (CPU and, when a GPU is present, CUDA RNG isolation), exact native equivalence at init,
what the footprint floor does and does not guarantee, point-coverage statistics, band-pass, metrics with
background images, gradients, deploy fusion, EMA copy and checkpoint round trip.

python -m unittest SubStride_Suite.tests.test_ssg -v
"""

import copy
import io
import sys
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from UAV_Scratch_8_Suite.model import digest  # noqa: E402
from ultralytics.nn.tasks import RTDETRDetectionModel  # noqa: E402
from SubStride_Suite import core  # noqa: E402
from SubStride_Suite.specs import BASE, EXPERIMENTS, GENERATED  # noqa: E402
from SubStride_Suite.tools.generate import materialize  # noqa: E402

IMG = 160
CFGS = [dict(fine="s2"), dict(fine="pixel"), dict(fine="pixel", band=True), dict(fine="s2", band=True)]


def native(seed=0):
    torch.manual_seed(seed)
    return RTDETRDetectionModel(str(BASE), nc=1, verbose=False)


def ssg(seed=0, **cfg):
    m = native(seed)
    core.attach(m, cfg, seed, imgsz=IMG)
    return m


def batch(bs=2):
    g = torch.Generator().manual_seed(123)
    return dict(img=torch.rand(bs, 3, IMG, IMG, generator=g), batch_idx=torch.tensor([0.0, 1.0, 1.0]),
                cls=torch.zeros(3, 1),
                bboxes=torch.tensor([[0.30, 0.40, 0.03, 0.02], [0.70, 0.20, 0.05, 0.04], [0.20, 0.80, 0.30, 0.25]]))


def loss_of(model, b, seed=7):
    model.train()
    torch.manual_seed(seed)  # denoising groups draw from the global RNG
    total, items = model.loss(dict(b))
    return total, items


def open_outputs(model, scale=0.02):
    """Give the zero-initialised fine outputs a value so that every new parameter is on the gradient path."""
    g = torch.Generator().manual_seed(3)
    with torch.no_grad():
        for br in model.model[-1].ssg_fine:
            br.out.weight.copy_(torch.randn(br.out.weight.shape, generator=g) * scale)
            br.query_proj.weight.copy_(torch.randn(br.query_proj.weight.shape, generator=g) * scale)


class Configs(unittest.TestCase):
    def test_generated_match_specs_and_native_bytes(self):
        cfgs = materialize(check=True)
        self.assertEqual(set(cfgs), set(EXPERIMENTS))
        raw = BASE.read_bytes().replace(b"\r\n", b"\n")
        for name, spec in EXPERIMENTS.items():
            saved = (GENERATED / f"{name}.yaml").read_bytes().replace(b"\r\n", b"\n")
            if spec["ssg"] is None:
                self.assertEqual(saved, raw, name)
            else:
                block = yaml.safe_load(saved)["ssg"]
                self.assertEqual(block, core.settings(spec["ssg"]), name)
                self.assertEqual({k: v for k, v in yaml.safe_load(saved).items() if k != "ssg"}, yaml.safe_load(raw))

    def test_settings_reject_inconsistent_blocks(self):
        for bad in (dict(band=True), dict(fine="native"), dict(), dict(floor=True, kappa=0), dict(foo=1)):
            with self.assertRaises(ValueError, msg=bad):
                core.settings(bad)

    def test_switches_cover_every_mechanism(self):
        blocks = [core.settings(s["ssg"]) for s in EXPERIMENTS.values() if s["ssg"] is not None]
        self.assertIn(dict(core.DEFAULTS, floor=True), blocks)  # C-floor alone
        full = core.settings(dict(fine="pixel", band=True, floor=True))
        for key, off in (("fine", "s2"), ("band", False), ("floor", False)):
            self.assertIn(dict(full, **{key: off}), blocks, key)


class Init(unittest.TestCase):
    def test_native_parameters_and_rng_match_e0(self):
        ref = native(0)
        torch.manual_seed(0)
        RTDETRDetectionModel(str(BASE), nc=1, verbose=False)
        after_ref = torch.random.get_rng_state()
        for cfg in CFGS + [dict(floor=True)]:
            torch.manual_seed(0)
            m = RTDETRDetectionModel(str(BASE), nc=1, verbose=False)
            core.attach(m, cfg, 0, imgsz=IMG)
            self.assertTrue(torch.equal(torch.random.get_rng_state(), after_ref), cfg)
            sd, rsd = m.state_dict(), ref.state_dict()
            self.assertEqual(digest(native(0)), digest(ref))
            for k, v in rsd.items():
                self.assertTrue(torch.equal(sd[k], v), (cfg, k))
            extra = set(sd) - set(rsd)
            self.assertTrue(all(".ssg_" in k for k in extra), extra)

    @unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
    def test_attach_leaves_cuda_rng_untouched(self):
        # CUDA already initialised (in-process): CPU and every CUDA generator are exactly as before attach().
        torch.cuda.init()
        for cfg in CFGS + [dict(floor=True), dict(fine="pixel", band=True, floor=True)]:
            torch.manual_seed(0)  # CPU + all CUDA generators, like init_seeds()
            m = RTDETRDetectionModel(str(BASE), nc=1, verbose=False)
            cpu, cuda = torch.random.get_rng_state(), torch.cuda.get_rng_state_all()
            core.attach(m, cfg, 0, imgsz=IMG)
            self.assertTrue(torch.equal(torch.random.get_rng_state(), cpu), cfg)
            after = torch.cuda.get_rng_state_all()
            self.assertTrue(len(after) == len(cuda) and all(torch.equal(a, b) for a, b in zip(after, cuda)), cfg)

    @unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
    def test_training_entry_keeps_one_noise_stream(self):
        # The trainer's order in a fresh process: init_seeds(), then the model is built (paired_model). Native
        # and SSG experiments must leave CPU and CUDA in the same state, so the GPU denoising noise is the same
        # sequence in every arm. (Importing ultralytics already initialises CUDA, so the c672a8f code reseeded
        # the live CUDA generator directly; isolated_rng also never touches a not-yet-initialised CUDA.)
        import os
        import subprocess

        child = (
            "import hashlib, sys, warnings\n"
            "warnings.filterwarnings('ignore')\n"
            "sys.path.insert(0, sys.argv[1])\n"
            "from pathlib import Path\n"
            "import torch, yaml\n"
            "from ultralytics.utils.torch_utils import init_seeds\n"
            "from SubStride_Suite.tools.train_one import paired_model\n"
            "cfg = Path(sys.argv[2])\n"
            "init_seeds(1)\n"
            "paired_model(cfg, yaml.safe_load(cfg.read_text(encoding='utf-8')).get('ssg'), 0)\n"
            "h = lambda t: hashlib.sha256(t.cpu().numpy().tobytes()).hexdigest()\n"
            "print('RNG', h(torch.random.get_rng_state()), h(torch.cuda.get_rng_state()),"
            " h(torch.rand(64, device='cuda')), h(torch.randint_like(torch.zeros(64, device='cuda'), 0, 2)))\n")
        out = {}
        for name in ("S0_R18_Baseline", "S1_Floor_Only", "S2_SSG_Full"):
            r = subprocess.run([sys.executable, "-c", child, str(ROOT), str(GENERATED / f"{name}.yaml")],
                               capture_output=True, text=True, env=dict(os.environ), timeout=600)
            line = [s for s in r.stdout.splitlines() if s.startswith("RNG ")]
            self.assertTrue(line, r.stderr[-2000:])
            out[name] = line[-1].split()[1:]
        self.assertEqual(out["S1_Floor_Only"], out["S0_R18_Baseline"])
        self.assertEqual(out["S2_SSG_Full"], out["S0_R18_Baseline"])

    def test_new_modules_depend_on_seed_only(self):
        a, b, c = ssg(0, fine="pixel", band=True), ssg(0, fine="pixel", band=True), ssg(1, fine="pixel", band=True)
        ka = {k: v for k, v in a.state_dict().items() if ".ssg_" in k}
        kb = {k: v for k, v in b.state_dict().items() if ".ssg_" in k}
        kc = {k: v for k, v in c.state_dict().items() if ".ssg_" in k}
        self.assertTrue(all(torch.equal(ka[k], kb[k]) for k in ka))
        self.assertFalse(all(torch.equal(ka[k], kc[k]) for k in ka))

    def test_parameter_budget(self):
        base = sum(p.numel() for p in native(0).parameters())
        for cfg in CFGS:
            extra = core.new_params(ssg(0, **cfg))
            self.assertLess(extra / base, 0.025, cfg)  # < 2.5 % of R18


class Equivalence(unittest.TestCase):
    def test_eval_outputs_equal_native_without_floor(self):
        x = batch()["img"]
        ref = native(0).eval()
        with torch.no_grad():
            y0 = ref(x)[0]
        for cfg in CFGS:
            m = ssg(0, **cfg).eval()
            with torch.no_grad():
                y = m(x)[0]
            self.assertTrue(torch.equal(y, y0), cfg)

    def test_training_loss_equals_native_without_floor(self):
        b = batch()
        t0, i0 = loss_of(native(0), b)
        for cfg in CFGS:
            t, i = loss_of(ssg(0, **cfg), b)
            self.assertTrue(torch.equal(t, t0) and torch.equal(i, i0), cfg)

    def test_floor_changes_outputs(self):
        x = batch()["img"]
        with torch.no_grad():
            y0 = native(0).eval()(x)[0]
            y = ssg(0, floor=True).eval()(x)[0]
        self.assertFalse(torch.equal(y, y0))


SHAPES = [(IMG // s, IMG // s) for s in (8, 16, 32)]


def cross_points(floor, wh=1e-6, offsets=None, nq=6):
    """Run the last decoder layer's cross-attention on synthetic queries whose reference boxes have size `wh`
    (normalized) and return (loc bs,nq,nh,nl,np,2, aw, refer). `offsets` = "zero" or "same" overrides the
    learnable offsets: all zero, or one shared non-zero offset for every point."""
    m = ssg(0, floor=True) if floor else native(0)
    head = core.trace_mode(m, IMG) if not floor else m.model[-1]
    attn = head.decoder.layers[-1].cross_attn
    with torch.no_grad():
        if offsets == "zero":
            attn.sampling_offsets.weight.zero_()
            attn.sampling_offsets.bias.zero_()
        elif offsets == "same":
            attn.sampling_offsets.weight.zero_()
            attn.sampling_offsets.bias.copy_(torch.tensor([0.7, -0.4]).repeat(attn.sampling_offsets.bias.numel() // 2))
    g = torch.Generator().manual_seed(5)
    query = torch.randn(1, nq, 256, generator=g)
    centre = torch.rand(1, nq, 2, generator=g) * 0.6 + 0.2
    refer = torch.cat([centre, torch.full((1, nq, 2), float(wh))], -1)
    value = torch.randn(1, sum(h * w for h, w in SHAPES), 256, generator=g)
    head.ssg_trace = []
    with torch.no_grad():
        head._cross(attn, query, refer, value, SHAPES, last=True)
    t = [t for t in head.ssg_trace if t["layer"] == "sampling"][0]
    del head.ssg_trace
    return t["loc"], t["aw"], refer, attn.n_points


class Mechanisms(unittest.TestCase):
    def test_floor_lower_bounds_the_footprint_scale(self):
        # What the floor guarantees: for a FIXED offset pattern (here the native grid initialisation, |dp|_inf = k
        # for point k) the pattern is never shrunk below kappa * stride. At init the outermost point of each axis
        # is exactly half the floored footprint from the centre, for every box size.
        for wh in (1e-6, 0.01, 0.3):
            loc, _, refer, n = cross_points(True, wh)
            for lvl, (h, w) in enumerate(SHAPES):
                reach = (loc[:, :, :, lvl] - refer[:, :, None, None, :2]).abs().amax(dim=(2, 3))  # bs, nq, 2
                eff = torch.sqrt(refer[..., 2:] ** 2 + torch.tensor([1 / w, 1 / h]) ** 2) * 0.5
                self.assertTrue(torch.allclose(reach, eff, atol=1e-6), (wh, lvl))
                self.assertTrue(torch.all(eff >= torch.tensor([0.5 / w, 0.5 / h]) - 1e-9))  # >= kappa * stride / 2
        # without the floor a tiny box puts every point inside one cell on every level
        loc, _, refer, _ = cross_points(False, 1e-6)
        self.assertLess(float((loc - refer[:, :, None, None, None, :2]).abs().max()), 1e-5)

    def test_floor_bounds_the_scale_not_the_points(self):
        # What the floor does NOT guarantee: p = c + dp / N * b / 2, so dp -> 0 collapses every point onto the
        # centre (and a shared dp onto one point) however large b is. Spread needs a bound on dp itself.
        from SubStride_Suite import coverage

        for mode in ("zero", "same"):
            loc, aw, refer, n = cross_points(True, 1e-6, offsets=mode)
            for lvl, shape in enumerate(SHAPES):
                for q in range(loc.shape[1]):
                    pts = loc[0, q, :, lvl].reshape(-1, 2).numpy()
                    c = refer[0, q, :2].numpy()
                    cov = coverage.point_coverage(pts, c, aw[0, q, :, lvl].reshape(-1).numpy(), shape)
                    self.assertEqual(cov["extent"], 0.0, (mode, lvl))
                    self.assertEqual(cov["min_gap"], 0.0, (mode, lvl))
                    self.assertLessEqual(cov["cells"], 4)  # one bilinear kernel
                    if mode == "zero":
                        self.assertEqual(cov["radius"], 0.0)

    def test_coverage_statistics_on_known_patterns(self):
        import numpy as np

        from SubStride_Suite import coverage

        H = W = 20
        cc = lambda i, j: np.array([(j + 0.5) / W, (i + 0.5) / H])  # centre of cell (row i, col j)
        lattice = np.array([cc(i, j) for i in range(5, 8) for j in range(5, 8)])  # 3x3 cells, one stride apart
        cov = coverage.point_coverage(lattice, cc(6, 6), np.full(9, 1 / 9), (H, W))
        self.assertEqual(cov["cells"], 9)
        self.assertAlmostEqual(cov["eff_cells"], 9.0, places=6)
        self.assertAlmostEqual(cov["nn_gap"], 1.0, places=6)
        self.assertAlmostEqual(cov["min_gap"], 1.0, places=6)
        self.assertAlmostEqual(cov["extent"], 2.0, places=6)
        self.assertAlmostEqual(cov["radius"], 1.0, places=6)
        same = coverage.point_coverage(np.repeat(cc(3, 4)[None], 8, 0), cc(3, 4), np.full(8, 0.125), (H, W))
        self.assertEqual((same["cells"], same["extent"], same["min_gap"], same["radius"]), (1, 0.0, 0.0, 0.0))
        self.assertAlmostEqual(same["eff_cells"], 1.0, places=6)
        corner = coverage.point_coverage(np.array([[0.5, 0.5]]), np.array([0.5, 0.5]), np.ones(1), (H, W))
        self.assertEqual(corner["cells"], 4)
        self.assertAlmostEqual(corner["eff_cells"], 4.0, places=6)
        outside = coverage.point_coverage(np.array([[-0.2, 0.5], [0.5, 0.5]]), np.array([0.5, 0.5]), np.ones(2), (H, W))
        self.assertEqual(outside["cells"], 4)  # zero padding reaches no cell
        # the learnable part is recovered with the footprint divided out
        c, scale, n = np.array([0.4, 0.6]), np.array([0.05, 0.02]), 4
        dp = np.array([[1.0, 0.0], [0.0, -2.0], [3.0, 3.0], [-4.0, 0.5]])
        got = coverage.point_coverage(c + dp / n * scale * 0.5, c, np.full(4, 0.25), (H, W), scale, n)
        self.assertAlmostEqual(got["offset"], float(np.median(np.abs(dp).max(-1))), places=6)
        np.testing.assert_allclose(coverage.floored_scale([0.0, 0.0], (H, W), True, 1.0), [1 / W, 1 / H])
        np.testing.assert_allclose(coverage.floored_scale([0.3, 0.1], (H, W), False, 1.0), [0.3, 0.1])

    def test_band_is_orthogonal_to_the_stride8_grid(self):
        band = core.LaplacianFineLevel(8, 16).eval()
        p3 = torch.randn(2, 16, 5, 5)
        block_const = F.interpolate(torch.randn(2, 8, 5, 5), size=(10, 10), mode="nearest")
        self.assertLess(float(band(block_const, p3).abs().max()), 1e-6)  # anything a 2x2 grid holds is removed
        g = torch.randn(2, 8, 10, 10)
        out = band(g, p3)
        self.assertLess(float(F.avg_pool2d(out, 2).abs().max()), 1e-6)  # zero mean on every 2x2 block
        low = F.interpolate(F.avg_pool2d(g, 2), size=(10, 10), mode="nearest")
        self.assertLess(float((out * low).sum((2, 3)).abs().max()), 1e-4)  # <band, P g> = 0
        gate = F.interpolate(torch.sigmoid(band.sem(p3)), size=(10, 10), mode="nearest")
        self.assertTrue(torch.allclose(out, (g - low) * gate, atol=1e-6))
        with self.assertRaises(ValueError):
            band(torch.randn(1, 8, 10, 10), torch.randn(1, 16, 4, 4))

    def test_pixel_fold_is_lossless(self):
        tap = core.PixelPolyphaseTap(16)
        x = torch.rand(1, 3, 32, 32)
        self.assertTrue(torch.equal(F.pixel_shuffle(tap.fold(x), 4), x))

    def test_pixel_tap_needs_the_model_input(self):
        m = ssg(0, fine="pixel").eval()
        self.assertIsInstance(m, core.SSGModel)
        head = m.model[-1]
        feats = [torch.zeros(1, 256, IMG // s, IMG // s) for s in (8, 16, 32)]
        with self.assertRaises(RuntimeError):
            head(feats)
        with torch.no_grad():
            m(batch(1)["img"][:1])
        self.assertIsNone(head.ssg_pixels)  # never left holding the input

    def test_trace_mode_keeps_native_outputs(self):
        x = batch()["img"]
        ref = native(0).eval()
        with torch.no_grad():
            y0 = ref(x)[0]
            head = core.trace_mode(ref, IMG)
            head.ssg_trace = []
            y = ref(x)[0]
        self.assertTrue(torch.equal(y, y0))
        layers = [t["layer"] for t in head.ssg_trace]
        self.assertEqual(layers, [-1, 0, 1, "sampling", 2])

    def test_fine_level_used_and_counted(self):
        m = ssg(0, fine="pixel", band=True, floor=True).eval()
        with torch.no_grad():
            m(batch()["img"])
        st = core.summarize_stats(core.take_stats(m))
        self.assertEqual(st["forwards"], 1)
        self.assertEqual(core.take_stats(m)["forwards"], 0)  # counters reset


class Metrics(unittest.TestCase):
    def test_bins_without_detections_score_zero(self):
        from SubStride_Suite import metrics

        import numpy as np

        gt = np.array([[0.5, 0.5, 0.01, 0.01], [0.3, 0.3, 0.2, 0.2]])
        rec = [dict(gt=gt, box=np.array([[0.3, 0.3, 0.2, 0.2]]), score=np.array([0.9]))]
        rows = {r["bin"]: r for r in metrics.scale_table(rec)}
        self.assertEqual(rows["[0,8)"]["ap5095"], 0.0)  # its GT has no detection in range
        self.assertGreater(rows["[64,inf)"]["ap50"], 0.99)
        self.assertEqual(metrics.evaluate([dict(gt=gt, box=np.zeros((0, 4)), score=np.zeros(0))]).max(), 0.0)

    def test_background_images_count_as_false_positives(self):
        # Images without GT but with detections used to raise IndexError (gm empty, gm[np.maximum(mt, 0)]).
        # They must neither crash nor be skipped: their detections are false positives, as in the validator.
        import numpy as np

        from SubStride_Suite import metrics
        from ultralytics.utils.metrics import ap_per_class

        rng = np.random.default_rng(0)
        recs = []
        for i in range(60):
            ng = 0 if i % 4 == 0 else int(rng.integers(1, 4))  # every 4th image is background
            g = np.c_[rng.uniform(0.1, 0.9, (ng, 2)), rng.uniform(0.005, 0.2, (ng, 2))]
            b = g + rng.normal(0, 0.004, g.shape)
            nf = int(rng.integers(0, 4)) if i % 7 else 0  # some images have no detection at all
            b = np.r_[b, np.c_[rng.uniform(0.1, 0.9, (nf, 2)), rng.uniform(0.005, 0.2, (nf, 2))]]
            recs.append(dict(gt=g, box=b, score=rng.uniform(0.01, 1, len(b))))
        self.assertTrue(any(not len(r["gt"]) and len(r["box"]) for r in recs))
        ours = metrics.evaluate(recs)
        with_det = [r for r in recs if len(r["box"])]
        tp = np.concatenate([metrics.match(metrics.iou(r["gt"], r["box"])) >= 0 if len(r["gt"])
                             else np.zeros((len(r["box"]), len(metrics.TH)), bool) for r in with_det])
        conf = np.concatenate([r["score"] for r in with_det])
        ref = ap_per_class(tp, conf, np.zeros(len(conf)), np.zeros(sum(len(r["gt"]) for r in recs)),
                           names={0: "UAV"})[5]
        np.testing.assert_allclose(ours, np.asarray(ref).reshape(-1), atol=1e-9)  # same as Ultralytics
        self.assertLess(ours.mean(), metrics.evaluate([r for r in recs if len(r["gt"])]).mean())  # FPs counted
        metrics.scale_table(recs), metrics.size_bias(recs), metrics.fit_calibration(recs)  # no crash anywhere
        # per bin, a background detection counts only when its own size is inside the bin
        gt = dict(gt=np.array([[0.5, 0.5, 0.01, 0.01]]), box=np.array([[0.5, 0.5, 0.01, 0.01]]), score=np.array([0.5]))
        fp = lambda s: dict(gt=np.zeros((0, 4)), box=np.array([[0.2, 0.2, s, s]]), score=np.array([0.9]))
        self.assertAlmostEqual(metrics.evaluate([gt, fp(0.2)], 0, 8)[0], metrics.evaluate([gt], 0, 8)[0])
        self.assertLess(metrics.evaluate([gt, fp(0.01)], 0, 8)[0], metrics.evaluate([gt], 0, 8)[0])
        empty = dict(gt=np.zeros((0, 4)), box=np.zeros((0, 4)), score=np.zeros(0))
        np.testing.assert_allclose(metrics.evaluate([gt, empty]), metrics.evaluate([gt]))


class Training(unittest.TestCase):
    def test_every_new_parameter_gets_a_gradient(self):
        for cfg in (dict(fine="pixel", band=True, floor=True), dict(fine="s2", band=True)):
            m = ssg(0, **cfg)
            open_outputs(m)
            total, _ = loss_of(m, batch())
            total.backward()
            for n, p in m.named_parameters():
                if ".ssg_" in n:
                    self.assertIsNotNone(p.grad, n)
                    self.assertTrue(torch.isfinite(p.grad).all(), n)
                    self.assertGreater(float(p.grad.abs().sum()), 0.0, n)

    def test_zero_init_still_trains_the_output_projection(self):
        m = ssg(0, fine="pixel", band=True, floor=True)
        total, _ = loss_of(m, batch())
        total.backward()
        outs = [br.out.weight.grad for br in m.model[-1].ssg_fine]
        self.assertTrue(all(g is not None and float(g.abs().sum()) > 0 for g in outs))

    def test_deploy_fusion_keeps_outputs(self):
        m = ssg(0, fine="pixel", band=True, floor=True)
        open_outputs(m)
        loss_of(m, batch())  # one training forward so the BatchNorm statistics are not the identity
        m.eval()
        x = batch()["img"]
        with torch.no_grad():
            y = m(x)[0]
            m.fuse(verbose=False)
            yf = m(x)[0]
        # is_fused() also counts LayerNorms, so check the BatchNorms directly: none left in the SSG modules
        # (the native head keeps its input_proj BatchNorms, in native R18 too)
        left = [n for n, v in m.named_modules() if isinstance(v, torch.nn.BatchNorm2d)]
        self.assertTrue(left and all(".input_proj." in n for n in left), left)
        self.assertTrue(torch.allclose(y, yf, atol=1e-4), float((y - yf).abs().max()))

    def test_ema_copy_and_checkpoint_round_trip(self):
        m = ssg(0, fine="pixel", band=True, floor=True)
        open_outputs(m)
        m.eval()
        x = batch()["img"]
        with torch.no_grad():
            y = m(x)[0]
        self.assertEqual(m.model[-1].ssg_stats["forwards"], 1)
        ema = copy.deepcopy(m)
        self.assertEqual(ema.model[-1].ssg_stats["forwards"], 0)  # copies never carry counters
        buf = io.BytesIO()
        torch.save(dict(model=ema), buf)
        buf.seek(0)
        back = torch.load(buf, weights_only=False)["model"].eval()
        self.assertIsInstance(back, core.SSGModel)
        self.assertIsInstance(back.model[-1], core.SSGDecoder)
        with torch.no_grad():
            self.assertTrue(torch.equal(ema(x)[0], y))
            self.assertTrue(torch.equal(back(x)[0], y))


if __name__ == "__main__":
    unittest.main()
