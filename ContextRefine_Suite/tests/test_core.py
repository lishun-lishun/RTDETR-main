"""Unit tests of ContextRefine_Suite (CPU). Run: python -m unittest ContextRefine_Suite.tests.test_core"""
import copy
import io
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ContextRefine_Suite import core  # noqa: E402
from ContextRefine_Suite.modules import PixelAnchoredRefine, size_gate  # noqa: E402
from PhaseFDR_Suite.tests.test_phase_fdr import SIZE, batch, native  # noqa: E402
from PhaseStem_Suite import pcd  # noqa: E402

CFGS = {"m2": dict(m2=True), "m3": dict(m3=True), "m2+m3": dict(m2=True, m3=True), "m3x2": dict(m3=True, steps=2)}


def build(cfg, seed=0):
    m = native(seed)
    core.attach(m, cfg, seed)
    return m


class ContextRefineTest(unittest.TestCase):
    def test_start_equals_native_and_rng_untouched(self):
        x = torch.rand(2, 3, SIZE, SIZE, generator=torch.Generator().manual_seed(3))
        ref = native(0).eval()
        y0 = ref(x)[0]
        for name, cfg in CFGS.items():
            m = native(0)
            before = torch.random.get_rng_state()
            core.attach(m, cfg)
            self.assertTrue(torch.equal(before, torch.random.get_rng_state()), name)
            state, rs = m.state_dict(), ref.state_dict()
            self.assertTrue(all(torch.equal(state[k], v) for k, v in rs.items()), name)
            self.assertTrue(torch.equal(m.eval()(x)[0], y0), name)  # zero-initialised outputs: identical start

    def test_train_loss_appends_refined_layer_and_reaches_new_weights(self):
        m = build(CFGS["m2+m3"]).train()
        bt = batch()
        dec_bboxes = m.predict(bt["img"], batch=dict(cls=bt["cls"].long().view(-1), bboxes=bt["bboxes"], batch_idx=bt["batch_idx"].long(),
                                                       gt_groups=[1, 2]))[0]
        self.assertEqual(dec_bboxes.shape[0], 4)  # 3 native layers + the refined output
        loss, _ = m.loss(bt)
        loss.sum().backward()
        self.assertGreater(m.model[-1].par.out.weight.grad.abs().sum().item(), 0)
        self.assertGreater(m.cr_stc.inject["19"].o.weight.grad.abs().sum().item(), 0)
        self.assertGreater(m.cr_stc.inject["14"].o.weight.grad.abs().sum().item(), 0)
        self.assertIsNone(m.model[-1].image)

    def test_two_stage_par(self):
        one, two = build(CFGS["m3"]), build(CFGS["m3x2"])
        s1, s2 = one.state_dict(), two.state_dict()
        self.assertTrue(all(torch.equal(s2[k], v) for k, v in s1.items()))  # stage 1 starts exactly as with steps=1
        self.assertTrue(set(s2) - set(s1) and all(k.startswith("model.26.par2.") for k in set(s2) - set(s1)))
        self.assertEqual(two.model[-1].par2.floor_px, 8.0)
        two.train()
        bt = batch()
        dec_bboxes = two.predict(bt["img"], batch=dict(cls=bt["cls"].long().view(-1), bboxes=bt["bboxes"],
                                                         batch_idx=bt["batch_idx"].long(), gt_groups=[1, 2]))[0]
        self.assertEqual(dec_bboxes.shape[0], 5)  # 3 native layers + two refinement stages
        loss, _ = two.loss(bt)
        loss.sum().backward()
        self.assertGreater(two.model[-1].par2.out.weight.grad.abs().sum().item(), 0)
        self.assertGreater(two.model[-1].par.out.weight.grad.abs().sum().item(), 0)
        with self.assertRaises(ValueError):
            core.settings(dict(steps=2))  # needs m3

    def test_pcd_peak_plus_par_starts_as_phasestem_x(self):
        from PhaseStem_Suite.core import attach as stem_attach
        x = torch.rand(2, 3, SIZE, SIZE, generator=torch.Generator().manual_seed(4))
        ref = native(0)
        stem_attach(ref, dict(stem="max"), 0)  # PhaseStem arm X
        m = native(0)
        before = torch.random.get_rng_state()
        core.attach(m, dict(m3=True, pcd="peak"))
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
        self.assertEqual(type(m.model[0]).__name__, "PCD")
        self.assertTrue(torch.allclose(m.eval()(x)[0], ref.eval()(x)[0], atol=1e-5))
        rs = ref.state_dict()
        self.assertTrue(all(torch.equal(m.state_dict()[k], v) for k, v in rs.items()))
        twice = native(0)
        pcd.convert(twice.model[0], "peak")
        with self.assertRaises(TypeError):  # the first convolution is already converted
            core.attach(twice, dict(m3=True, pcd="peak"))

    def test_detach_query_blocks_par_gradient_into_decoder(self):
        seen = []
        for flag in (False, True):
            m = build(dict(m3=True, detach_query=flag)).train()
            hook = m.model[-1].par.register_forward_pre_hook(lambda mod, args: seen.append(args[2].requires_grad))
            m.loss(batch())[0].sum().backward()
            hook.remove()
            self.assertGreater(m.model[-1].par.out.weight.grad.abs().sum().item(), 0)
        self.assertEqual(seen, [True, False])

    def test_size_gate_protects_large_boxes(self):
        torch.manual_seed(0)
        par = PixelAnchoredRefine(c=256, nc=1).eval()
        torch.nn.init.normal_(par.out.weight, std=1.0)
        img = torch.rand(1, 3, 640, 640)
        box = torch.tensor([[[0.5, 0.5, 4 / 640, 4 / 640], [0.5, 0.5, 200 / 640, 200 / 640]]])
        with torch.no_grad():
            nb, _ = par(img, box, torch.randn(1, 2, 256), torch.zeros(1, 2, 1))
        rel = ((nb - box).abs() / box[..., 2:].repeat(1, 1, 2)).max(-1).values[0]
        self.assertGreater(rel[0].item(), 1e-2)
        self.assertLess(rel[1].item(), 2e-2)
        self.assertLess(size_gate(torch.tensor(96.0)).item(), 0.06)

    def test_window_floor_reads_a_fixed_pixel_grid(self):
        par = PixelAnchoredRefine()
        img = torch.arange(640.).view(1, 1, 1, 640).expand(1, 3, 640, 640) / 640  # value = x / 640
        box = torch.tensor([[[0.5, 0.5, 2 / 640, 2 / 640]]])
        p, _, win = par.patches(img, box)
        self.assertTrue(torch.allclose(win, torch.tensor(16.0)))
        step = (p[0, 0, 0, 1:] - p[0, 0, 0, :-1]) * 640  # one sample per pixel along x
        self.assertTrue(torch.allclose(step, torch.ones_like(step), atol=1e-4))

    def test_copy_pickle_and_pcd(self):
        m = native(0)
        pcd.convert(m.model[0], "adaptive")  # PCD first, then M2 + M3
        core.attach(m, CFGS["m2+m3"])
        e = copy.deepcopy(m).eval()
        x = torch.rand(1, 3, SIZE, SIZE)
        self.assertTrue(torch.equal(e(x)[0], m.eval()(x)[0]))
        buf = io.BytesIO()
        torch.save(m, buf)
        buf.seek(0)
        r = torch.load(buf, weights_only=False).eval()
        self.assertTrue(torch.equal(r(x)[0], m(x)[0]))

    def test_topk_refines_only_the_most_confident_queries(self):
        m = build(dict(m3=True, topk=10)).eval()
        torch.nn.init.normal_(m.model[-1].par.out.weight, std=1.0)
        x = torch.rand(1, 3, SIZE, SIZE, generator=torch.Generator().manual_seed(5))
        with torch.no_grad():
            _, (bx, sc, *_rest) = m(x)
        native_score = sc[-2, 0, :, 0]
        changed = ((bx[-1] - bx[-2]).abs().sum(-1) > 0)[0]
        self.assertLessEqual(int(changed.sum()), 10)
        self.assertTrue(set(changed.nonzero().view(-1).tolist()) <= set(native_score.topk(10).indices.tolist()))

    def test_settings(self):
        with self.assertRaises(ValueError):
            core.settings(dict(m4=True))
        with self.assertRaises(TypeError):
            core.attach(build(CFGS["m3"]), CFGS["m3"])  # twice


if __name__ == "__main__":
    unittest.main()
