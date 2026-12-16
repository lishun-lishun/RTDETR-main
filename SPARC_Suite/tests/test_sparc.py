"""CPU tests: native equivalence, PTQ properties, CA-DN block, plain checkpoints.

python -m unittest SPARC_Suite.tests.test_sparc -v
"""

import copy
import pickle
import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from SPARC_Suite import core  # noqa: E402
from SPARC_Suite.specs import BASE, EXPERIMENTS, GENERATED  # noqa: E402
from SPARC_Suite.tools.generate import materialize  # noqa: E402
from UAV_Scratch_8_Suite.model import digest  # noqa: E402
from ultralytics.nn.modules.head import RTDETRDecoder  # noqa: E402
from ultralytics.nn.tasks import RTDETRDetectionModel  # noqa: E402

IMG = 160  # 20x20 + 10x10 + 5x5 = 525 positions >= 300 queries


def native(seed=0):
    torch.manual_seed(seed)
    return RTDETRDetectionModel(str(BASE), nc=1, verbose=False)


def batch(bs=2):
    torch.manual_seed(123)
    return dict(img=torch.rand(bs, 3, IMG, IMG),
                batch_idx=torch.tensor([0.0, 1.0, 1.0]),
                cls=torch.zeros(3, 1),
                bboxes=torch.tensor([[0.30, 0.40, 0.03, 0.02], [0.70, 0.20, 0.05, 0.04], [0.20, 0.80, 0.30, 0.25]]))


def loss_of(model, b, seed=7):
    model.train()
    torch.manual_seed(seed)
    total, items = model.loss(dict(b))
    return total, items


class TestSparc(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        materialize(check=False)

    def test_generated_configs(self):
        cfgs = materialize(check=True)
        self.assertEqual(set(cfgs), set(EXPERIMENTS))
        for name, (block, _) in EXPERIMENTS.items():
            self.assertEqual(block is None, "sparc" not in cfgs[name], name)

    def test_same_initialization_as_e0(self):
        ref = digest(native(0))
        for name in ("P1_PTQ", "P3_PTQ_CADN", "P5_CADN_Random"):
            torch.manual_seed(0)
            m = RTDETRDetectionModel(str(GENERATED / f"{name}.yaml"), nc=1, verbose=False)
            self.assertEqual(digest(m), ref, name)
            core.attach(m, m.yaml["sparc"])
            self.assertEqual(digest(m), ref, name)

    def test_inactive_sparc_equals_native_loss(self):
        b = batch()
        ref = native()
        sp = copy.deepcopy(ref)
        core.attach(sp, dict(quality="iou", cadn=dict(enabled=True, start_epoch=3)))  # epoch 0: no clutter
        t0, i0 = loss_of(ref, b)
        t1, i1 = loss_of(sp, b)
        self.assertTrue(torch.equal(t0, t1))
        self.assertTrue(torch.equal(i0, i1))

    def test_eval_forward_unchanged(self):
        ref = native().eval()
        sp = copy.deepcopy(ref)
        core.attach(sp, dict(quality="ptq", cadn=dict(enabled=True, start_epoch=0)))
        sp.model[-1].sparc_epoch = 50
        sp.eval()
        x = torch.rand(1, 3, IMG, IMG)
        with torch.no_grad():
            self.assertTrue(torch.equal(ref(x)[0], sp(x)[0]))

    def test_ptq_properties(self):
        torch.manual_seed(0)
        p = torch.rand(64, 4) * 0.2 + 0.1
        g = p + torch.randn(64, 4) * 0.01
        g[:, 2:] = g[:, 2:].abs() + 1e-3
        iou = core.ptq_iou(p, g, 0.0)
        from ultralytics.utils.metrics import bbox_iou
        self.assertTrue(torch.equal(iou, bbox_iou(p, g, xywh=True)))
        ptq = core.ptq_iou(p, g, 2 / 640)
        self.assertTrue(bool((ptq >= iou - 1e-6).all()))
        self.assertTrue(torch.allclose(core.ptq_iou(p, p, 2 / 640), torch.ones(64, 1), atol=1e-5))
        # a 1 px shift hurts a 6 px box far less after PTQ, a 60 px box barely changes
        tiny = torch.tensor([[0.5, 0.5, 6 / 640, 6 / 640]])
        big = torch.tensor([[0.5, 0.5, 60 / 640, 60 / 640]])
        shift = torch.tensor([[1 / 640, 0.0, 0.0, 0.0]])
        self.assertGreater(float(core.ptq_iou(tiny + shift, tiny, 2 / 640) - core.ptq_iou(tiny + shift, tiny, 0)), 0.08)
        self.assertLess(float(core.ptq_iou(big + shift, big, 2 / 640) - core.ptq_iou(big + shift, big, 0)), 0.005)

    def test_mal_and_ptq_criteria_run(self):
        b = batch()
        for quality in ("ptq", "mal"):
            m = native()
            core.attach(m, dict(quality=quality))
            total, _ = loss_of(m, b)
            self.assertTrue(torch.isfinite(total))
            total.backward()

    def test_mine_clutter_excludes_targets(self):
        shapes = [(4, 4)]
        scores = torch.zeros(1, 16)
        boxes = torch.zeros(1, 16, 4)
        ys, xs = torch.meshgrid(torch.arange(4), torch.arange(4), indexing="ij")
        boxes[0, :, 0] = (xs.flatten() + 0.5) / 4
        boxes[0, :, 1] = (ys.flatten() + 0.5) / 4
        boxes[0, :, 2:] = 0.1
        scores[0, 5] = 0.9  # on the GT
        scores[0, 15] = 0.6  # far peak
        gt = boxes[0, 5:6].clone()
        cfg = dict(core.CADN_DEFAULTS, enabled=True, stride_factor=0.5)  # a 4x4 grid has a stride of 1/4
        valid = torch.ones(16, dtype=torch.bool)
        idx, ok = core.mine_clutter(scores, boxes, valid, shapes, gt, torch.zeros(1), 1, cfg)
        self.assertEqual(int(idx[0, 0]), 15)
        self.assertTrue(bool(ok.all()))
        # a close-up UAV filling the frame leaves no far clutter: slots are marked as padding, not dropped
        huge = torch.tensor([[0.5, 0.5, 0.9, 0.9]])
        idx, ok = core.mine_clutter(scores, boxes, valid, shapes, huge, torch.zeros(1), 2, cfg)
        self.assertEqual(tuple(idx.shape), (1, 2))
        self.assertFalse(bool(ok.any()))

    def test_cadn_block_layout_and_gradients(self):
        b = batch()
        m = native()
        core.attach(m, dict(quality="ptq", cadn=dict(enabled=True, num=4, start_epoch=0, full_epoch=0)))
        head = m.model[-1]
        head.sparc_epoch = 5
        m.train()
        targets = dict(cls=b["cls"].long().view(-1), bboxes=b["bboxes"], batch_idx=b["batch_idx"].long(), gt_groups=[1, 2])
        torch.manual_seed(3)
        dec_b, dec_s, _, _, meta = m.predict(b["img"], batch=targets)
        nd, nq = meta["dn_num_split"]
        self.assertEqual(meta["sparc_clutter"], 4)
        self.assertEqual(nq, head.num_queries)
        self.assertEqual(dec_b.shape[2], nd + nq)
        self.assertEqual(head.sparc_last["clutter"], 4)
        self.assertEqual(head.sparc_last["clutter_images"], 2)
        # CDN size is 2 * max_gts * groups; the clutter block sits right after it
        cdn = nd - 4
        self.assertEqual(cdn % (2 * 2), 0)
        # rebuild the mask to check isolation
        torch.manual_seed(3)
        feats, shapes = head._get_encoder_input([y for y in self._neck_outputs(m, b["img"])])
        from ultralytics.models.utils.ops import get_cdn_group
        e, bb, mask, mt = get_cdn_group(targets, 1, head.num_queries, head.denoising_class_embed.weight, head.num_denoising,
                                        head.label_noise_ratio, head.box_noise_scale, True)
        _, _, new, mt2 = head._append_clutter(feats, shapes, targets, e, bb, mask, mt, 4, head.sparc_cadn)
        c = slice(cdn, cdn + 4)
        self.assertTrue(bool(new[:cdn, c].all()) and bool(new[c, :cdn].all()))
        self.assertTrue(bool(new[cdn + 4:, :cdn + 4].all()))
        self.assertFalse(bool(new[c, c].any()))
        self.assertTrue(torch.equal(new[:cdn, :cdn], mask[:cdn, :cdn]))
        # full loss with clutter: finite, and the clutter queries reach the shared DN embedding
        m.zero_grad()
        total, _ = loss_of(m, b)
        self.assertTrue(torch.isfinite(total))
        total.backward()
        self.assertGreater(float(head.denoising_class_embed.weight.grad.abs().sum()), 0)

    @staticmethod
    def _neck_outputs(model, img):
        y, x = [], img
        for mod in model.model[:-1]:
            if mod.f != -1:
                x = y[mod.f] if isinstance(mod.f, int) else [x if j == -1 else y[j] for j in mod.f]
            x = mod(x)
            y.append(x if mod.i in model.save else None)
        head = model.model[-1]
        return [y[j] for j in head.f]

    def test_plain_checkpoint(self):
        m = native()
        core.attach(m, dict(quality="ptq", cadn=dict(enabled=True)))
        loss_of(m, batch())  # make sure a criterion exists
        with core.plain(m):
            blob = pickle.dumps(m)
            self.assertIs(type(m.model[-1]), RTDETRDecoder)
            self.assertFalse(hasattr(m, "criterion"))
        self.assertNotIn(b"SPARC_Suite", blob)
        self.assertIsInstance(m.model[-1], core.SparcDecoder)
        self.assertIsInstance(m.criterion, core.SparcCriterion)


if __name__ == "__main__":
    unittest.main()
