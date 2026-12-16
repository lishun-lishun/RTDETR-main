"""CPU tests: configs, paired init, exact native equivalence at init, footprint floor, band-pass, gradients,
EMA copy and checkpoint round trip.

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


class Mechanisms(unittest.TestCase):
    def test_floor_never_lets_points_collapse_below_one_cell(self):
        m = ssg(0, floor=True).eval()
        head = m.model[-1]
        head.ssg_trace = []
        with torch.no_grad():
            m(batch()["img"])
        loc = [t for t in head.ssg_trace if t["layer"] == "sampling"][0]["loc"]  # bs, nq, nh, nl, np, 2
        boxes = [t for t in head.ssg_trace if t["layer"] == head.decoder.eval_idx - 1 or t["layer"] == -1]
        refer = boxes[-1]["box"]  # reference boxes of the last layer
        shapes = [(IMG // s, IMG // s) for s in (8, 16, 32)]
        offs = head.decoder.layers[-1].cross_attn
        for lvl, (h, w) in enumerate(shapes):
            spread = (loc[:, :, :, lvl] - refer[:, :, None, None, :2]).abs().amax(dim=(2, 3))  # bs, nq, 2
            raw = (refer[..., 2:] * 0.5).clamp_min(1e-9)
            eff = torch.sqrt(refer[..., 2:] ** 2 + torch.tensor([1 / w, 1 / h]) ** 2) * 0.5
            self.assertTrue(torch.all(spread <= eff * offs.sampling_offsets.bias.abs().max() / offs.n_points + 1e-6))
            self.assertTrue(torch.all(eff >= raw))
        del head.ssg_trace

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
