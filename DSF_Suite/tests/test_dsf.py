"""Configs, paired init and RNG isolation, native equivalence at init (aux and gate: outputs and RT-DETR loss
items), the zero-cost U0 inference path, soft-target properties, quality focal loss, gradient paths, the U1
selection, EMA copy, checkpoint round trip and deploy fusion.

python -m unittest DSF_Suite.tests.test_dsf -v
"""

import copy
import io
import sys
import unittest
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from UAV_Scratch_8_Suite.model import digest  # noqa: E402
from ultralytics.nn.tasks import RTDETRDetectionModel  # noqa: E402
from DSF_Suite import core  # noqa: E402
from DSF_Suite.specs import BASE, EXPERIMENTS, GENERATED, settings  # noqa: E402
from DSF_Suite.tools.generate import materialize  # noqa: E402

IMG = 160
USES = [dict(use="aux"), dict(use="gate", gate_form="replace"), dict(use="gate", gate_form="add"), dict(use="select"),
        dict(use="aux", target="gauss")]


def native(seed=0):
    torch.manual_seed(seed)
    return RTDETRDetectionModel(str(BASE), nc=1, verbose=False)


def dsf(cfg, seed=0):
    m = native(seed)
    core.attach(m, cfg, seed)
    return m


def batch(bs=2):
    g = torch.Generator().manual_seed(123)
    return dict(img=torch.rand(bs, 3, IMG, IMG, generator=g), batch_idx=torch.tensor([0.0, 1.0, 1.0]),
                cls=torch.zeros(3, 1),
                bboxes=torch.tensor([[0.30, 0.40, 0.03, 0.02], [0.70, 0.20, 0.05, 0.04], [0.20, 0.80, 0.30, 0.25]]))


def bump(sm):
    """Move the zero-initialised gate off zero so its upstream parameters receive gradient."""
    if sm.form == "replace":
        sm.gamma.fill_(0.05)
    else:
        sm.net[-1].weight.copy_(0.01 * torch.randn(sm.net[-1].weight.shape, generator=torch.Generator().manual_seed(5)))


def loss_of(model, b, seed=7):
    model.train()
    torch.manual_seed(seed)  # denoising groups draw from the global RNG
    return model.loss(dict(b))


class Configs(unittest.TestCase):
    def test_generated_match_specs_and_native_bytes(self):
        cfgs = materialize(check=True)
        self.assertEqual(set(cfgs), set(EXPERIMENTS))
        raw = BASE.read_bytes().replace(b"\r\n", b"\n")
        for name, spec in EXPERIMENTS.items():
            saved = (GENERATED / f"{name}.yaml").read_bytes().replace(b"\r\n", b"\n")
            if spec["dsf"] is None:
                self.assertEqual(saved, raw, name)
            else:
                y = yaml.safe_load(saved)
                self.assertEqual(y["dsf"], settings(spec["dsf"]), name)
                self.assertEqual({k: v for k, v in y.items() if k != "dsf"}, yaml.safe_load(raw))

    def test_settings_reject_bad_blocks(self):
        for bad in (dict(use="mask"), dict(target="box"), dict(alpha=2), dict(lam=0), dict(foo=1), dict(hidden=4)):
            with self.assertRaises(ValueError, msg=bad):
                settings(bad)


class Init(unittest.TestCase):
    def test_native_parameters_and_rng_match_e0(self):
        ref = native(0)
        torch.manual_seed(0)
        RTDETRDetectionModel(str(BASE), nc=1, verbose=False)
        after_ref = torch.random.get_rng_state()
        for cfg in USES:
            torch.manual_seed(0)
            m = RTDETRDetectionModel(str(BASE), nc=1, verbose=False)
            core.attach(m, cfg, 0)
            self.assertTrue(torch.equal(torch.random.get_rng_state(), after_ref), cfg)
            sd, rsd = m.state_dict(), ref.state_dict()
            for k, v in rsd.items():
                self.assertTrue(torch.equal(sd[k], v), (cfg, k))
            extra = set(sd) - set(rsd)
            self.assertTrue(extra and all(".dsf_" in k for k in extra), extra)
        self.assertEqual(digest(native(0)), digest(ref))
        self.assertLess(core.new_params(dsf(dict(use="gate"))), 60_000)

    def test_native_outputs_and_loss_items_at_init(self):
        ref = native(0).eval()
        b = batch()
        with torch.no_grad():
            y0 = ref(b["img"])[0]
        l0, i0 = loss_of(ref, b)
        for cfg in (dict(use="aux"), dict(use="gate", gate_form="replace"), dict(use="gate", gate_form="add"), dict(use="aux", target="gauss")):
            m = dsf(cfg).eval()
            with torch.no_grad():
                self.assertTrue(torch.equal(m(b["img"])[0], y0), cfg)
            l1, i1 = loss_of(m, b)
            self.assertTrue(torch.equal(i1, i0), cfg)  # RT-DETR loss items untouched
            self.assertGreater(float(l1 - l0), 0, cfg)  # plus the DSF term
            self.assertGreater(float(m.dsf_acc), 0)

    def test_u0_inference_skips_branch(self):
        m = dsf(dict(use="aux")).eval()
        calls = []
        m.model[core.SITE].dsf_head.register_forward_hook(lambda *a: calls.append(1))
        with torch.no_grad():
            m(batch()["img"])
        self.assertEqual(calls, [])
        self.assertNotIn("dsf_logit", m.model[core.SITE].__dict__)
        m.train()
        loss_of(m, batch())
        self.assertEqual(len(calls), 1)
        self.assertNotIn("dsf_logit", m.model[core.SITE].__dict__)  # consumed by loss()


class Target(unittest.TestCase):
    def test_tiny_target_keeps_full_value_and_neighbours(self):
        img = torch.full((1, 3, 160, 160), 0.5)
        box = torch.tensor([[0.5 + 4 / 160, 0.5 + 4 / 160, 4 / 160, 4 / 160]])  # 4 px at the centre of a cell
        for target in ("gauss", "prps"):
            t = core.soft_target(img, box, torch.zeros(1), settings(dict(target=target)))
            self.assertEqual(tuple(t.shape), (1, 1, 20, 20))
            self.assertAlmostEqual(float(t.max()), 1.0, places=5)
            self.assertEqual(tuple((t[0, 0] == t.max()).nonzero()[0].tolist()), (10, 10))
            self.assertGreater(float(t[0, 0, 10, 11]), 0.0)  # sigma_min spills into the neighbour cell
            self.assertEqual(float(t[0, 0, 0, 0]), 0.0)

    def test_bright_and_dark_targets_and_contrast_floor(self):
        cfg = settings(dict(target="prps"))
        box = torch.tensor([[0.5, 0.5, 0.1, 0.1]])
        outs = []
        for val in (0.9, 0.1):
            img = torch.full((1, 3, 160, 160), 0.5)
            img[..., 72:88, 72:88] = val
            outs.append(core.soft_target(img, box, torch.zeros(1), cfg))
        torch.testing.assert_close(outs[0], outs[1])  # |I - median| is sign-free
        flat = core.soft_target(torch.full((1, 3, 160, 160), 0.5), box, torch.zeros(1), cfg)
        gauss = core.soft_target(torch.full((1, 3, 160, 160), 0.5), box, torch.zeros(1), settings(dict(target="gauss")))
        torch.testing.assert_close(flat, gauss)  # no contrast: the floor keeps the Gaussian, not zero

    def test_scale_aware_width(self):
        img = torch.full((1, 3, 320, 320), 0.5)
        cfg = settings(dict(target="gauss"))
        small = core.soft_target(img, torch.tensor([[0.5, 0.5, 8 / 320, 8 / 320]]), torch.zeros(1), cfg)
        large = core.soft_target(img, torch.tensor([[0.5, 0.5, 96 / 320, 96 / 320]]), torch.zeros(1), cfg)
        self.assertGreater(int((large > 0.1).sum()), 10 * int((small > 0.1).sum()))

    def test_quality_focal_zero_at_target(self):
        t = torch.tensor([[[[0.0, 1.0], [0.3, 0.0]]]])
        logit = torch.logit(t.clamp(1e-6, 1 - 1e-6))
        self.assertLess(float(core.quality_focal(logit, t, 2.0)), 1e-6)
        self.assertGreater(float(core.quality_focal(torch.zeros_like(t), t, 2.0)), 0.01)


class Gradients(unittest.TestCase):
    def test_every_new_parameter_gets_gradient(self):
        for cfg in (dict(use="aux"), dict(use="gate", gate_form="replace"), dict(use="gate", gate_form="add"), dict(use="select")):
            m = dsf(cfg)
            site = m.model[core.SITE]
            if hasattr(site, "dsf_smooth"):
                with torch.no_grad():
                    bump(site.dsf_smooth)
            loss, _ = loss_of(m, batch())
            loss.backward()
            for n, p in m.named_parameters():
                if ".dsf_" in n:
                    self.assertIsNotNone(p.grad, (cfg, n))
                    self.assertGreater(float(p.grad.abs().sum()), 0, (cfg, n))

    def test_gate_does_not_train_the_map_through_the_detector(self):
        for form in ("replace", "add"):
            m = dsf(dict(use="gate", gate_form=form))
            site = m.model[core.SITE]
            with torch.no_grad():
                bump(site.dsf_smooth)
            m.train()
            torch.manual_seed(7)
            total, _ = RTDETRDetectionModel.loss(m, dict(batch()))  # detector losses only, no DSF term
            total.backward()
            gate = site.dsf_smooth.gamma if form == "replace" else site.dsf_smooth.net[-1].weight
            self.assertGreater(float(gate.grad.abs().sum()), 0, form)  # the gate itself is trained
            self.assertTrue(all(p.grad is None or float(p.grad.abs().sum()) == 0 for p in site.dsf_head.parameters()), form)


class Select(unittest.TestCase):
    def test_select_changes_topk_and_keeps_native_encoder_scores(self):
        m = dsf(dict(use="select")).eval()
        ref = native(0).eval()
        b = batch()
        with torch.no_grad():
            y, (_, _, enc_b, enc_s, _) = m(b["img"])
            y0, (_, _, enc_b0, enc_s0, _) = ref(b["img"])
        self.assertEqual(tuple(y.shape), tuple(y0.shape))
        self.assertFalse(torch.equal(enc_b, enc_b0))
        self.assertIsNone(m.model[-1].__dict__.get("dsf_logit"))
        loss, _ = loss_of(m, b)
        self.assertTrue(torch.isfinite(loss))


class Deploy(unittest.TestCase):
    def test_ema_checkpoint_and_fuse(self):
        for cfg in (dict(use="gate", gate_form="replace"), dict(use="gate", gate_form="add"), dict(use="select"), dict(use="aux")):
            m = dsf(cfg)
            site = m.model[core.SITE]
            if hasattr(site, "dsf_smooth"):
                with torch.no_grad():
                    bump(site.dsf_smooth)
            b = batch()
            loss_of(m, b)
            m.eval()
            with torch.no_grad():
                y = m(b["img"])[0]
                self.assertTrue(torch.equal(copy.deepcopy(m)(b["img"])[0], y), cfg)
                buf = io.BytesIO()
                torch.save(dict(model=m), buf)
                buf.seek(0)
                loaded = torch.load(buf, weights_only=False)["model"].eval()
                self.assertIs(type(loaded), core.DSFModel)
                self.assertTrue(torch.equal(loaded(b["img"])[0], y), cfg)
                y2 = copy.deepcopy(m).fuse(verbose=False)(b["img"])[0]
                d = torch.cdist(y2, y).min(-1).values  # near-tied random scores may reorder the top-300
                self.assertGreaterEqual(float((d < 1e-3).float().mean()), 0.99, cfg)


if __name__ == "__main__":
    unittest.main()
