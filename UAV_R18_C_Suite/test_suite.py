"""Regression checks must use the initialized detector, not just a standalone backbone."""
import unittest
from unittest.mock import patch

import torch

from UAV_Scratch_8_Suite.model import build, digest, validate_graph
from UAV_Scratch_8_Suite.train_single_exp import recipe
from . import specs


class ScratchTests(unittest.TestCase):
    def test_native_head_and_no_checkpoint(self):
        hashes = set()
        with patch.object(torch, "load", side_effect=AssertionError("checkpoint read")), \
                patch.object(torch.hub, "load_state_dict_from_url", side_effect=AssertionError("download")):
            for name in specs.select("all"):
                model = build(name, specs)
                head = validate_graph(model, name, specs)
                self.assertEqual(head[1].fc1.out_features, 1024)
                hashes.add(digest(head))
        self.assertEqual(len(hashes), 1)
        self.assertFalse(recipe()["pretrained"])
        self.assertEqual(recipe()["epochs"], 150)

    def test_backward_with_detector_initialization(self):
        for name in specs.select("candidates"):
            with self.subTest(name=name):
                body = build(name, specs).train().model[0]
                features = body(torch.randn(2, 3, 96, 128))
                self.assertEqual([tuple(f.shape[1:]) for f in features],
                                 [(128, 12, 16), (256, 6, 8), (512, 3, 4)])
                sum(f.square().mean() for f in features).backward()
                for key, param in body.named_parameters():
                    self.assertIsNotNone(param.grad, key)
                    self.assertTrue(torch.isfinite(param.grad).all(), key)
                    self.assertGreater(param.grad.abs().max().item(), 0, key)

    def test_signed_shortcut_preserves_negative_features(self):
        body = build(specs.canonical("C1"), specs).eval().model[0]
        block = body.p3[1]
        x = -torch.rand(1, 128, 8, 8)
        before = x.clone()
        with torch.no_grad():
            torch.testing.assert_close(block(x), before)
            torch.testing.assert_close(x, before)

    def test_sampling_grid(self):
        late = build(specs.canonical("C2"), specs).model[0]
        context = build(specs.canonical("C3"), specs).model[0]
        for stage in (late.p3, late.p4):
            self.assertEqual(stage[0].fine.conv.stride, (1, 1))
            self.assertEqual(stage[0].reduce.conv.stride, (2, 2))
        for first, second in (context.p3, context.p4):
            self.assertEqual([layer.conv.dilation[0] for layer in
                              (first.branch2a, first.branch2b, second.branch2a, second.branch2b)],
                             [1, 2, 1, 3])


if __name__ == "__main__":
    unittest.main()
