"""python -m unittest PhaseStem_Suite.tests.test_core -v   (CPU)"""

import sys
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from PhaseStem_Suite import core  # noqa: E402
from PhaseStem_Suite.specs import ARMS, EXPERIMENTS  # noqa: E402
from PhaseFDR_Suite.tests.test_phase_fdr import SIZE, batch, native  # noqa: E402
from PhaseStem_Suite import pcd  # noqa: E402


def build(cfg, seed=0):
    m = native(seed)
    core.attach(m, cfg, seed)
    return m


def feats(m, x):
    out = []
    hooks = [m.model[i].register_forward_hook(lambda mod, i, o: out.append(o)) for i in (5, 6, 7)]
    with torch.no_grad():
        m(x)
    for h in hooks:
        h.remove()
    return out


class StructureTest(unittest.TestCase):
    def test_every_arm_keeps_the_native_start(self):
        ref = native(8).state_dict()
        for arm, cfg in ARMS.items():
            if cfg is None:
                continue
            m = build(cfg, 8)
            state = m.state_dict()
            self.assertTrue(all(torch.equal(state[k], v) for k, v in ref.items()), arm)  # paired with B_Baseline_s8
            self.assertTrue(all(k.endswith((".gate_a", ".gate_b")) for k in set(state) - set(ref)), arm)
            self.assertEqual(m.yaml["phase_stem"], core.settings(cfg))

    def test_dense_blur_stem_is_conv_relu_blur(self):
        m = build(dict(stem="blur")).eval()
        c = m.model[0]
        x = torch.rand(2, 3, 64, 64)
        z = F.relu(c.norm(F.conv2d(x, c.conv.weight, None, 1, 1)))
        want = F.conv2d(z, c.psd_kernel, stride=2, padding=1, groups=z.shape[1])
        self.assertTrue(torch.allclose(c(x), want, atol=1e-6))

    def test_max_stem_shape_and_peak(self):
        m = build(dict(stem="max")).eval()
        x = torch.rand(2, 3, 64, 64)
        y = m.model[0](x)
        self.assertEqual(tuple(y.shape), (2, 32, 32, 32))
        z = F.relu(m.model[0].norm(m.model[0].conv(x)))
        self.assertTrue(torch.allclose(y.amax((2, 3)), z.amax((2, 3)), atol=1e-6))  # the strongest response survives

    def test_dual_phase_is_the_mean_of_two_shifted_images(self):
        for dual in ("s21", "s2"):
            m, ref = build(dict(dual=dual)).eval(), native().eval()
            x = torch.rand(1, 3, SIZE, SIZE)
            shifted = F.pad(x, (1, 0, 1, 0), mode="replicate")[:, :, :SIZE, :SIZE]
            stem = lambda t: ref.model[3](ref.model[2](ref.model[1](ref.model[0](t))))
            front = (lambda t: ref.model[4](stem(t))) if dual == "s2" else (lambda t: ref.model[4].blocks[0](stem(t)))
            with torch.no_grad():
                want = (front(x) + front(shifted)) / 2
                if dual == "s2":
                    got = m.model[4](m.model[3](m.model[2](m.model[1](m.model[0](x)))))
                else:
                    got = m.model[4].blocks[0](m.model[3](m.model[2](m.model[1](m.model[0](x)))))
            self.assertTrue(torch.allclose(got, want, atol=1e-5), dual)

    def test_train_loss_and_fused_eval(self):
        for arm, cfg in ARMS.items():
            if cfg is None:
                continue
            m = build(cfg)
            m.train()
            loss, _ = m.loss(batch())
            loss.sum().backward()
            self.assertTrue(torch.isfinite(loss.sum()), arm)
            self.assertTrue(all(p.grad is not None for p in m.model[0].parameters()), arm)
            m.eval()
            x = torch.rand(1, 3, SIZE, SIZE)
            a = feats(m, x)
            m.fuse(verbose=False)
            b = feats(m, x)
            self.assertTrue(all(torch.allclose(p, q, atol=1e-4) for p, q in zip(a, b)), arm)

    def test_pcd_special_cases(self):
        x = torch.rand(2, 3, 64, 64)
        for mode, cfg in (("peak", dict(stem="max")), ("smooth", dict(stem="blur"))):
            ref = build(cfg).eval().model[0]
            m = native().eval().model[0]
            pcd.convert(m, mode)
            self.assertTrue(torch.allclose(m(x), ref(x), atol=1e-6), mode)  # X and S are PCD with a fixed mode
        m = native().eval().model[0]
        pcd.convert(m, "adaptive")
        z = F.relu(m.norm(F.conv2d(x, m.conv.weight, None, 1, 1)))
        p, q = F.max_pool2d(z, 3, 2, 1), F.conv2d(z, m.pcd_kernel, stride=2, padding=1, groups=32)
        self.assertTrue(torch.all(p >= q - 1e-6))  # peakedness D >= 0
        self.assertTrue(torch.allclose(m(x), (p + q) / 2, atol=1e-6))  # zero gate = mean of the branches

    def test_pcd_gate_learns(self):
        m = build(dict(stem="adaptive", down3="adaptive"))
        m.train()
        loss, _ = m.loss(batch())
        loss.sum().backward()
        for layer in (m.model[0], m.model[5].blocks[0].branch2a):
            self.assertTrue(layer.gate_a.grad.abs().sum() > 0 and layer.gate_b.grad.abs().sum() > 0)
        self.assertEqual(sum(p.numel() for n, p in m.named_parameters() if "gate_" in n), 2 * (32 + 128))

    def test_registry(self):
        self.assertTrue(all(v["seed"] in (8, 9, 10, 11) for v in EXPERIMENTS.values()))
        with self.assertRaises(ValueError):
            core.settings(dict(dual="s21", stem="blur"))
        with self.assertRaises(ValueError):
            core.settings({})


if __name__ == "__main__":
    unittest.main()
