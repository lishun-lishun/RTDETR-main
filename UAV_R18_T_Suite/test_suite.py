"""CPU contracts for the T-series. Run python -m unittest UAV_R18_T_Suite.test_suite."""
import unittest
from unittest.mock import patch

import torch
import yaml
from torch.nn import functional as F

from UAV_Scratch_8_Suite.model import build, digest, validate_graph
from UAV_Scratch_8_Suite.specs import R18, R18_YAML
from UAV_Scratch_8_Suite.train_single_exp import recipe

from . import specs
from .backbones import R18TPyramid


class ArchitectureTests(unittest.TestCase):
    @torch.no_grad()
    def test_random_initialization_native_head_and_fused_budgets(self):
        from ultralytics.nn.tasks import RTDETRDetectionModel

        native = yaml.safe_load(R18_YAML.read_text(encoding="utf-8"))
        native["nc"] = 1
        self.assertEqual(specs.spec(R18), native)
        hashes = set()
        image = torch.rand(1, 3, 160, 160)
        with patch.object(torch, "load", side_effect=AssertionError("checkpoint read")), \
                patch.object(torch.hub, "load_state_dict_from_url", side_effect=AssertionError("download")), \
                patch.object(RTDETRDetectionModel, "load", side_effect=AssertionError("transfer")):
            for name, variant in specs.EXPERIMENTS.items():
                with self.subTest(name=name):
                    model = build(name, specs).eval()
                    head = validate_graph(model, name, specs)
                    hashes.add(digest(head))
                    self.assertEqual([head[i].conv.in_channels for i in (0, 4, 9)], [512, 256, 128])
                    self.assertEqual(head[1].fc1.out_features, 1024)
                    self.assertFalse(any("HRNet" in type(m).__name__ for m in model.modules()))
                    model.fuse(verbose=False)
                    body = model.model[:len(native["backbone"])] if name == R18 else model.model[0]
                    flops = []

                    def count(conv, inputs, out):
                        flops.append(2 * conv.weight.numel() * out.shape[-2] * out.shape[-1])

                    hooks = [m.register_forward_hook(count) for m in body.modules()
                             if isinstance(m, torch.nn.Conv2d)]
                    try:
                        pred = model(image)[0]
                    finally:
                        for hook in hooks:
                            hook.remove()
                    self.assertEqual(tuple(pred.shape), (1, 300, 5))
                    self.assertTrue(torch.isfinite(pred).all())
                    # Scale the body convolution FLOPs from 160 to 640, then add the
                    # unchanged fused neck and decoder's 640-square cost measured on R18.
                    params = sum(p.numel() for p in model.parameters())
                    gflops = (sum(flops) * 16 + 24_281_548_800) / 1e9
                    self.assertEqual((params, gflops), specs.BUDGET[variant])
        self.assertEqual(len(hashes), 1)

    def test_feature_dependencies_and_gradients(self):
        # Transitive dependencies between the actual outputs. For example, T2
        # produces P5 first, whereas T3 branches in both directions from P4.
        forward = {(3, 4), (3, 5), (4, 5)}
        # Only in T4_up does the upper message come from the unchanged final P4.
        expected = {"T1": forward, "T2": {(5, 4), (5, 3), (4, 3)}, "T3": {(4, 3), (4, 5)},
                    "T4": {(4, 5)}, "T4_none": {(4, 5)}, "T4_up": {(4, 3), (4, 5)},
                    "T4_down": {(4, 5)}, "T5": forward, "T6": forward, "T7": set(), "T8": set()}
        for variant in specs.EXPERIMENTS.values():
            if variant is None:
                continue
            with self.subTest(variant=variant):
                torch.manual_seed(0)
                body = R18TPyramid(variant)
                features = body(torch.randn(2, 3, 96, 128))
                self.assertEqual([tuple(f.shape) for f in features],
                                 [(2, 128, 12, 16), (2, 256, 6, 8), (2, 512, 3, 4)])
                edges = set()
                for j, out in enumerate(features, 3):
                    grads = torch.autograd.grad(out.sum(), features, retain_graph=True, allow_unused=True)
                    edges.update((i, j) for i, g in enumerate(grads, 3) if i != j and g is not None)
                self.assertEqual(edges, expected[variant])
                sum(f.square().mean() for f in features).backward()
                for name, p in body.named_parameters():
                    self.assertIsNotNone(p.grad, name)
                    self.assertTrue(torch.isfinite(p.grad).all() and p.grad.abs().max() > 0, name)

    @torch.no_grad()
    def test_t4_synchronous_exchange(self):
        # Both messages must use *pre*-exchange features. One direction
        # should therefore leave the other output path unchanged.
        torch.manual_seed(0)
        full = R18TPyramid("T4").eval()
        image = torch.randn(2, 3, 96, 128)
        x = full.d3(full.h0(image))
        y, v = full.y3(x), full.r4(full.d4(x))
        for variant in ("T4_none", "T4_up", "T4_down", "T4"):
            with self.subTest(variant=variant):
                torch.manual_seed(0)
                body = R18TPyramid(variant).eval()
                p3 = full.r3(F.relu(y + full.up43(v)) if variant in ("T4_up", "T4") else y)
                p4 = F.relu(v + full.down34(y)) if variant in ("T4_down", "T4") else v
                torch.testing.assert_close(tuple(body(image)), (p3, p4, full.f5(p4)))

    def test_t8_cellwise_constraint(self):
        x = torch.randn(2, 8, 12, 16, dtype=torch.float64)
        mean, detail = R18TPyramid.split_detail(x)
        torch.testing.assert_close(mean, F.avg_pool2d(x, 2, 2))
        torch.testing.assert_close(F.avg_pool2d(detail, 2), torch.zeros_like(mean), rtol=0, atol=1e-14)
        torch.testing.assert_close(F.interpolate(mean, scale_factor=2, mode="nearest") + detail, x)


class TrainingTests(unittest.TestCase):
    def test_locked_recipe_and_registry(self):
        raw = yaml.safe_load((specs.ROOT / "ultralytics/cfg/anti_detr_default.yaml").read_text(encoding="utf-8"))
        raw.pop("micro_batch")
        raw.pop("test_batch")
        self.assertEqual(recipe(), dict(raw, gradient_accumulation=1, half=False, resume=False, plots=True))
        self.assertEqual(recipe(True), dict(recipe(), epochs=2))
        self.assertFalse(any(recipe()[k] for k in ("amp", "pretrained", "cos_lr", "resume")))
        self.assertEqual(len(specs.EXPERIMENTS), 12)
        self.assertEqual(set(specs.EXPERIMENTS.values()), set(specs.BUDGET))
        candidates = [specs.canonical(f"T{i}") for i in range(1, 9)]
        self.assertEqual(specs.select("candidates"), candidates)
        self.assertEqual(specs.select("all"), candidates + [R18])
        self.assertEqual([specs.EXPERIMENTS[n] for n in specs.select("exchange")],
                         ["T4_none", "T4_up", "T4_down", "T4"])
        for key in ("T4,T4", "T9"):
            with self.assertRaises(ValueError):
                specs.select(key)


if __name__ == "__main__":
    unittest.main()
