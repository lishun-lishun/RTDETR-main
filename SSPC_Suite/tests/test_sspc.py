"""Configs, paired init and RNG isolation, exact native equivalence at init (outputs and loss, every arm),
measured-anchor arithmetic, scale-code range, local scale covariance of SSConv, gradient paths, deploy fusion,
EMA copy and checkpoint round trip.

python -m unittest SSPC_Suite.tests.test_sspc -v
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
from SSPC_Suite import core  # noqa: E402
from SSPC_Suite.specs import BASE, EXPERIMENTS, GENERATED, resolve  # noqa: E402
from SSPC_Suite.tools.generate import materialize  # noqa: E402

IMG = 160
ARMS = [s["sspc"] for s in EXPERIMENTS.values() if s["sspc"] is not None]
CFGS = ARMS + [dict(m1="select", backbone=False), dict(m1="select", prior=False, m3="code")]


def native(seed=0):
    torch.manual_seed(seed)
    return RTDETRDetectionModel(str(BASE), nc=1, verbose=False)


def sspc(cfg, seed=0):
    m = native(seed)
    core.attach(m, cfg, seed)
    return m


def batch(bs=2):
    g = torch.Generator().manual_seed(123)
    return dict(img=torch.rand(bs, 3, IMG, IMG, generator=g), batch_idx=torch.tensor([0.0, 1.0, 1.0]),
                cls=torch.zeros(3, 1),
                bboxes=torch.tensor([[0.30, 0.40, 0.03, 0.02], [0.70, 0.20, 0.05, 0.04], [0.20, 0.80, 0.30, 0.25]]))


def loss_of(model, b, seed=7):
    model.train()
    torch.manual_seed(seed)  # denoising groups draw from the global RNG
    return model.loss(dict(b))


def open_paths(model, scale=0.05):
    """Give gamma, b and E a value so that every new parameter is on the gradient path."""
    g = torch.Generator().manual_seed(3)
    with torch.no_grad():
        for m in core.sites(model).values():
            m.gamma.copy_(torch.randn(m.gamma.shape, generator=g) * scale)
        head = model.model[-1]
        if hasattr(head, "sspc_b"):
            head.sspc_b.copy_(torch.randn(head.sspc_b.shape, generator=g) * 0.3)
        if hasattr(head, "sspc_write"):
            head.sspc_write.weight.copy_(torch.randn(head.sspc_write.weight.shape, generator=g) * scale)


class Configs(unittest.TestCase):
    def test_generated_match_specs_and_native_bytes(self):
        cfgs = materialize(check=True)
        self.assertEqual(set(cfgs), set(EXPERIMENTS))
        raw = BASE.read_bytes().replace(b"\r\n", b"\n")
        for name, spec in EXPERIMENTS.items():
            saved = (GENERATED / f"{name}.yaml").read_bytes().replace(b"\r\n", b"\n")
            if spec["sspc"] is None:
                self.assertEqual(saved, raw, name)
            else:
                y = yaml.safe_load(saved)
                self.assertEqual(y["sspc"], core.settings(spec["sspc"]), name)
                self.assertEqual({k: v for k, v in y.items() if k != "sspc"}, yaml.safe_load(raw))

    def test_settings_reject_inconsistent_blocks(self):
        for bad in (dict(), dict(m3="code"), dict(m1="sum", m3="code"), dict(m1="select", neck=False, m3="code"),
                    dict(m1="select", backbone=False, neck=False), dict(m1="max"), dict(foo=1),
                    dict(m1="select", sigma0=0)):
            with self.assertRaises(ValueError, msg=bad):
                core.settings(bad)

    def test_arms(self):
        blocks = [core.settings(a) for a in ARMS]
        m1 = core.settings(dict(m1="select"))
        self.assertIn(m1, blocks)
        self.assertIn(dict(m1, m1="sum"), blocks)
        self.assertIn(dict(m1, m3="code"), blocks)
        self.assertIn(dict(m1, m3="fixed"), blocks)


class Init(unittest.TestCase):
    def test_native_parameters_and_rng_match_e0(self):
        ref = native(0)
        torch.manual_seed(0)
        RTDETRDetectionModel(str(BASE), nc=1, verbose=False)
        after_ref = torch.random.get_rng_state()
        for cfg in CFGS:
            torch.manual_seed(0)
            m = RTDETRDetectionModel(str(BASE), nc=1, verbose=False)
            core.attach(m, cfg, 0)
            self.assertTrue(torch.equal(torch.random.get_rng_state(), after_ref), cfg)
            sd, rsd = m.state_dict(), ref.state_dict()
            for k, v in rsd.items():
                self.assertTrue(torch.equal(sd[k], v), (cfg, k))
            extra = set(sd) - set(rsd)
            self.assertTrue(extra and all("sspc_" in k for k in extra), extra)
        self.assertEqual(digest(native(0)), digest(ref))

    def test_sites_and_param_count(self):
        m = sspc(dict(m1="select", m3="code"))
        self.assertEqual(sorted(core.sites(m)), ["bb5", "bb6", "bb7", "neck14", "neck19", "neck22", "neck25"])
        self.assertEqual([m.model[i].sspc_m1.emit for i in core.NECK_SITES], [False, True, True, True])
        self.assertEqual({k: s.c for k, s in core.sites(m).items()},
                         dict(bb5=128, bb6=256, bb7=512, neck14=128, neck19=128, neck22=128, neck25=128))
        n = core.new_params(m)
        self.assertLess(n, 0.6e6)  # PW dominates: 128^2*5 + 256^2 + 512^2 ~ 0.41 M
        self.assertTrue(all(s.mode == "sum" and s.weight.shape[0] == 4 for s in core.sites(sspc(dict(m1="sum"))).values()))

    def test_selected_placements_have_paired_parameters(self):
        full = sspc(EXPERIMENTS[resolve("A5")]["sspc"])
        reference = full.state_dict()
        for key, bb in (("A8", ["bb6", "bb7"]), ("A9", ["bb7"]), ("A10", [])):
            with self.subTest(key=key):
                cfg = EXPERIMENTS[resolve(key)]["sspc"]
                model = sspc(cfg)
                modules = core.sites(model)
                self.assertEqual(list(modules), bb + ["neck14", "neck19", "neck22", "neck25"])
                self.assertEqual([k for k, m in modules.items() if m.emit], ["neck19", "neck22", "neck25"])
                self.assertTrue(all(m.mode == "select" for m in modules.values()))
                self.assertIsInstance(model, core.SSPCModel)
                self.assertTrue(hasattr(model.model[-1], "sspc_write"))
                for name, value in model.state_dict().items():
                    self.assertTrue(torch.equal(reference[name], value), name)

    def test_exact_native_outputs_and_loss_at_init(self):
        ref = native(0).eval()
        b = batch()
        with torch.no_grad():
            y0 = ref(b["img"])[0]
        l0, i0 = loss_of(ref, b)
        for cfg in CFGS:
            m = sspc(cfg).eval()
            with torch.no_grad():
                self.assertTrue(torch.equal(m(b["img"])[0], y0), cfg)
            l1, i1 = loss_of(m, b)
            self.assertTrue(torch.equal(l1, l0) and torch.equal(i1, i0), cfg)

    def test_measured_anchors_reduce_to_native(self):
        m = sspc(dict(m1="select", m3="code"))
        head = m.model[-1]
        shapes = [[20, 20], [10, 10], [5, 5]]
        nat, valid = head._generate_anchors(shapes)
        q = torch.rand(2, 525, 3)
        a, v = head.measured_anchors(shapes, q, torch.float32, "cpu")
        self.assertTrue(torch.equal(a, nat.expand(2, -1, -1)) and torch.equal(v, valid))
        with torch.no_grad():
            head.sspc_b[1, 0, 0] = 0.7  # P4 width from s_x
            head.sspc_b[2, 1, 3] = -0.4  # P5 height bias
        a, _ = head.measured_anchors(shapes, q, torch.float32, "cpu")
        ok = valid[0, :, 0]
        wh = a[..., 2:].sigmoid()
        w0 = torch.cat([torch.full((400,), 0.05), torch.full((100,), 0.1), torch.full((25,), 0.2)])
        exp_w = w0 * torch.cat([torch.ones(2, 400), (0.7 * q[:, 400:500, 0]).exp(), torch.ones(2, 25)], 1)
        exp_h = w0 * torch.cat([torch.ones(2, 500), torch.full((2, 25), torch.tensor(-0.4).exp().item())], 1)
        torch.testing.assert_close(wh[:, ok, 0], exp_w[:, ok], rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(wh[:, ok, 1], exp_h[:, ok], rtol=1e-5, atol=1e-6)
        self.assertTrue(torch.equal(a[..., :2], nat[..., :2].expand(2, -1, -1)))


class SSConvProps(unittest.TestCase):
    def test_code_range_and_shapes(self):
        m = sspc(dict(m1="select", m3="code")).eval()
        head = m.model[-1]
        seen = []
        orig = head.forward

        def spy(x, batch=None):
            seen.append([c.clone() for c in head.sspc_codes])
            return orig(x, batch)

        head.forward = spy
        with torch.no_grad():
            m(batch()["img"])
        del head.forward
        codes = seen[0]
        self.assertEqual([tuple(c.shape) for c in codes], [(2, 3, 20, 20), (2, 3, 10, 10), (2, 3, 5, 5)])
        for c in codes:
            self.assertTrue(((c >= 0) & (c <= 1 + 1e-6)).all())
        self.assertTrue(all("code" not in s.__dict__ for s in core.sites(m).values()))
        self.assertIsNone(head.sspc_codes)

    def test_dense_5x5_equals_dilated_conv(self):
        torch.manual_seed(0)
        x, w = torch.randn(2, 6, 17, 19), torch.randn(6, 1, 3, 3)
        for dx, dy in core.DILATIONS[1:]:
            ref = F.conv2d(x, w, padding=(dy, dx), dilation=(dy, dx), groups=6)
            torch.testing.assert_close(F.conv2d(x, core._place(w, dx, dy), padding=2, groups=6), ref, rtol=1e-5, atol=1e-5)
        self.assertTrue(torch.allclose(core.gaussian_taps(0.5 * 3 ** 0.5), torch.tensor([0.2533, 0.4934, 0.2533]), atol=1e-4))

    def test_local_scale_covariance(self):
        # A smooth map stretched 2x along x (align_corners: column 2p of the stretched map is column p of the
        # original). With the shared kernel, branch (2,1)/(2,2) on the stretched map equals branch (1,1)/(1,2) on
        # the original, so the selection logit difference moves exactly one scale step along x.
        torch.manual_seed(0)
        conv = core.SSConv(8, "select", prior=False)
        with torch.no_grad():
            conv.select.weight.copy_(torch.randn_like(conv.select.weight))

        def smooth(x, s):
            k = core.gaussian_taps(s, radius=int(3 * s) + 1)
            r, c = len(k) // 2, x.shape[1]
            x = F.conv2d(x, k.view(1, 1, 1, -1).expand(c, 1, 1, -1), padding=(0, r), groups=c)
            return F.conv2d(x, k.view(1, 1, -1, 1).expand(c, 1, -1, 1), padding=(r, 0), groups=c)

        base = smooth(torch.randn(1, 8, 64, 64), 2.5)
        st = F.interpolate(base, size=(64, 127), mode="bilinear", align_corners=True)
        with torch.no_grad():
            yb, ys = conv.branches(base), conv.branches(st)
            cut = (slice(None), slice(None), slice(10, -10), slice(10, -10))
            for i, j in ((0, 1), (2, 3)):  # (1,1)->(2,1), (1,2)->(2,2)
                a, b = yb[i][cut], ys[j][..., ::2][cut]
                self.assertGreater(float(torch.corrcoef(torch.stack([a.flatten(), b.flatten()]))[0, 1]), 0.97)
            lb = conv.select(yb[0]) - conv.select(yb[2])
            ls = conv.select(ys[1]) - conv.select(ys[3])
            r = torch.corrcoef(torch.stack([lb[cut].flatten(), ls[..., ::2][cut].flatten()]))[0, 1]
        self.assertGreater(float(r), 0.97)

    def test_fixed_code_learns_only_level_size(self):
        m = sspc(dict(m1="select", m3="fixed"))
        open_paths(m)
        loss, _ = loss_of(m, batch())
        loss.backward()
        g = m.model[-1].sspc_b.grad
        self.assertFalse(hasattr(m.model[-1], "sspc_write"))
        self.assertTrue(torch.equal(g[..., :3], torch.zeros_like(g[..., :3])))
        self.assertGreater(float(g[..., 3].abs().sum()), 0)


class Gradients(unittest.TestCase):
    def test_every_new_parameter_gets_gradient(self):
        for cfg in (dict(m1="select", m3="code"), dict(m1="sum")):
            m = sspc(cfg)
            open_paths(m)
            loss, _ = loss_of(m, batch())
            loss.backward()
            for n, p in m.named_parameters():
                if "sspc_" in n:
                    self.assertIsNotNone(p.grad, (cfg, n))
                    self.assertGreater(float(p.grad.abs().sum()), 0, (cfg, n))

    def test_zero_init_first_step_reaches_gamma_and_b(self):
        m = sspc(dict(m1="select", m3="code"))
        loss, _ = loss_of(m, batch())
        loss.backward()
        head = m.model[-1]
        self.assertGreater(float(head.sspc_b.grad.abs().sum()), 0)
        self.assertGreater(float(head.sspc_write.weight.grad.abs().sum()), 0)
        self.assertTrue(all(float(s.gamma.grad.abs().sum()) > 0 for s in core.sites(m).values()))


class Deploy(unittest.TestCase):
    def test_fuse_ema_and_checkpoint_round_trip(self):
        m = sspc(dict(m1="select", m3="code"))
        open_paths(m)
        b = batch()
        loss_of(m, b)  # BN running stats away from their init
        m.eval()
        with torch.no_grad():
            y = m(b["img"])[0]
            ema = copy.deepcopy(m)
            self.assertTrue(torch.equal(ema(b["img"])[0], y))
            buf = io.BytesIO()
            torch.save(dict(model=m), buf)
            buf.seek(0)
            loaded = torch.load(buf, weights_only=False)["model"].eval()
            self.assertIs(type(loaded), core.SSPCModel)
            self.assertTrue(torch.equal(loaded(b["img"])[0], y))
            fused = copy.deepcopy(m).fuse(verbose=False)
            self.assertTrue(all(isinstance(s.bn, torch.nn.Identity) for s in core.sites(fused).values()))
            y2 = fused(b["img"])[0]
            # random weights give near-tied scores, so rounding may reorder the top-300 or swap a query at the
            # boundary: compare rows as sets (every fused row has a twin in the unfused output)
            d = torch.cdist(y2, y).min(-1).values
            self.assertGreaterEqual(float((d < 1e-3).float().mean()), 0.99)


if __name__ == "__main__":
    unittest.main()
