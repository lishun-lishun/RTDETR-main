"""python -m unittest ScaleLoop_Suite.tests.test_core -v   (CPU tensors; the FP16 test uses CUDA when SCALELOOP_CUDA=1)"""

import copy
import csv
import io
import os
import sys
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from BalanceConv_Suite.core import BalancedConv2d, fan_in  # noqa: E402
from PhaseFDR_Suite.tests.test_phase_fdr import SIZE, batch, native, overlapping_targets  # noqa: E402
from ScaleLoop_Suite import core  # noqa: E402
from ScaleLoop_Suite.specs import ARMS, EXPERIMENTS, resolve  # noqa: E402
from ScaleLoop_Suite.tools import compare  # noqa: E402

CASES = dict({k: c for k, c in ARMS.items() if c}, tail_only=dict(tail="recurrent"), plain_tail=dict(tail="recurrent", decoder="sizewise"))
SHARED = (("0.branch2b", "0.branch2b"), ("1.branch2a", "1.branch2a"), ("1.branch2b", "1.branch2b"))


def build(cfg, seed=0):
    m = native(seed)
    core.attach(m, cfg, seed)
    return m


def count(m):
    return sum(p.numel() for p in m.parameters())


def optimizer(m, lr=1e-3):
    """Like the native builder: one entry per name."""
    names = [p for x in m.modules() for p in x.parameters(recurse=False)]
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return core.unique_(torch.optim.AdamW(names, lr=lr))


def trained(m, steps=2):
    opt = optimizer(m.train())
    ema = core.UniqueEMA(m)
    for _ in range(steps):
        opt.zero_grad()
        m.loss(overlapping_targets(m, batch(), (1, 2)))[0].backward()
        opt.step()
        ema.update(m)
    return m, ema


def ties(m):
    """The kernel of S3 that S4 and S5 use as well: how many different tensors are there?"""
    blocks = [m.model[i].blocks for i in core.STAGES]
    key = "latent" if type(blocks[0][0].branch2b.conv) is BalancedConv2d else "weight"
    out = [len({id(getattr(b.get_submodule(n).conv, key)) for b in blocks}) for n, _ in SHARED]
    more = [c for b in blocks for x in list(b)[2:] for c in (x.branch2a.conv, x.branch2b.conv)]  # further blocks: no kernels of their own
    return out + [len({id(getattr(c, key)) for c in more} - {id(getattr(blocks[0][1].get_submodule(n).conv, key)) for n in ("branch2a", "branch2b")})] * bool(more)


class TailTest(unittest.TestCase):
    def test_widths_and_sharing(self):
        for name, cfg in CASES.items():
            m = build(cfg)
            tail = dict(core.DEFAULTS, **cfg)["tail"]
            widths = [m.model[i].blocks[-1].branch2b.conv.out_channels for i in core.STAGES]
            self.assertEqual(widths, [128] * 3 if tail else [128, 256, 512], name)
            self.assertEqual(ties(m), ([1] * 3 if tail == "recurrent" else [3] * 3) + [0] * ("depth" in cfg), name)
            entries = {id(p) for i in core.STAGES for x in (m.model[i].blocks[0].branch2a.conv, m.model[i].blocks[0].short.conv.conv) for p in x.parameters()}
            self.assertEqual(len(entries), 6, name)  # every stage keeps its own entry
            norms = [x for i in core.STAGES for x in m.model[i].modules() if isinstance(x, nn.BatchNorm2d)]
            self.assertEqual(len({id(x.weight) for x in norms}), len(norms), name)

    def test_parameters(self):
        """Shared weights count once."""
        for name, want in (("QG_Backbone", 20.08), ("FS_FullSharedNeck", 7.10), ("F_Full", 9.85), ("A1_Backbone", 9.79), ("FNG_FullNoGain", 7.10), ("A1NG_BackboneNoGain", 9.79), ("FNGD_FullDeeper", 7.10), ("A1NGD_BackboneDeeper", 9.79), ("FSW_NarrowTail", 7.99), ("A2_Neck", 17.40), ("A3_Decoder", 20.08), ("A23_NeckDecoder", 17.40), ("A12_BackboneNeck", 7.10), ("A13_BackboneDecoder", 9.79)):
            self.assertAlmostEqual(count(build(ARMS[name])) / 1e6, want, delta=0.01, msg=name)

    def test_arms_without_gain(self):
        """FNG and A1NG are FS and A1 with the same start and the same inference; only the training-time gain is missing."""
        for name, partner in (("FNG_FullNoGain", "FS_FullSharedNeck"), ("A1NG_BackboneNoGain", "A1_Backbone")):
            self.assertEqual(dict(ARMS[name], gain=None), dict(ARMS[partner], gain=None), name)
            self.assertIsNone(ARMS[name]["gain"], name)
            a, b = build(ARMS[name]), build(ARMS[partner])
            p, q = list(a.parameters()), list(b.parameters())
            self.assertTrue(len(p) == len(q) and all(torch.equal(x, y) for x, y in zip(p, q)), name)

    def test_deeper(self):
        """FNGD and A1NGD start from the weights of the same model with two blocks; they add BatchNorms, and a further block is the second one applied again."""
        for name in ("FNGD_FullDeeper", "A1NGD_BackboneDeeper"):
            a, b = build(ARMS[name]), build(dict(ARMS[name], depth=None))
            pa, pb = dict(a.named_parameters()), dict(b.named_parameters())
            self.assertTrue(all(torch.equal(v, pa[k]) for k, v in pb.items()), name)
            self.assertEqual(sorted(set(pa) - set(pb)), sorted(f"model.{i}.blocks.2.branch2{x}.norm.{w}" for i in core.STAGES for x in "ab" for w in ("weight", "bias")))
            self.assertEqual(count(a) - count(b), 3 * 2 * 2 * core.WIDTH)
            a.eval()
            x = torch.rand(1, core.WIDTH, 20, 20)
            for i in core.STAGES:
                blocks = a.model[i].blocks
                self.assertEqual([len(blocks), len(b.model[i].blocks)], [3, 2])
                with torch.no_grad():
                    self.assertTrue(torch.equal(blocks[2](blocks[1](x)), blocks[1](blocks[1](x))))
                for y, z in ((blocks[1].branch2a, blocks[2].branch2a), (blocks[1].branch2b, blocks[2].branch2b)):
                    self.assertEqual((y.norm.eps, y.norm.momentum, y.conv.scale), (z.norm.eps, z.norm.momentum, z.conv.scale))
        self.assertEqual(ARMS["FNGD_FullDeeper"], dict(ARMS["FNG_FullNoGain"], depth=(3, 3, 3)))
        self.assertEqual(ARMS["A1NGD_BackboneDeeper"], {k: ARMS["FNGD_FullDeeper"][k] for k in ("balance", "gain", "depth", "tail")})
        m = build(dict(tail="recurrent", depth=(2, 3, 4)))
        self.assertEqual([len(m.model[i].blocks) for i in core.STAGES], [2, 3, 4])

    def test_old_settings_unchanged(self):
        """Checkpoints of the other arms compare their settings on resume: no new key may appear there."""
        for name, cfg in ARMS.items():
            if cfg:
                self.assertEqual(set(core.settings(cfg)) - {"depth"}, {"balance", "gain", "neck", "decoder", "tail"}, name)
                self.assertEqual("depth" in core.settings(cfg), name in ("FNGD_FullDeeper", "A1NGD_BackboneDeeper"), name)
        import json

        for name in ("FNGD_FullDeeper", "A1NGD_BackboneDeeper"):
            cfg = core.settings(ARMS[name])
            self.assertEqual(json.loads(json.dumps(cfg)), cfg)
            self.assertEqual(core.settings(cfg), cfg)

    def test_speed_factors(self):
        """The new stages use the reference of the native R18 (fan-in of its S5), not the one of the narrow model."""
        m = build(ARMS["A1_Backbone"])
        reference = max(fan_in(c) for c in native().model[7].modules() if isinstance(c, nn.Conv2d))
        for i in core.STAGES:
            for c in m.model[i].modules():
                if isinstance(c, nn.Conv2d):
                    self.assertIs(type(c), BalancedConv2d)
                    self.assertAlmostEqual(c.scale, max(1.0, (reference / fan_in(c)) ** 0.5), places=6)

    def test_one_stage_three_times(self):
        """Behind their entries, S4 and S5 compute what S3 computes when the BatchNorms agree."""
        m = build(dict(tail="recurrent")).eval()
        a, b = m.model[5].blocks, m.model[7].blocks
        for n in ("branch2a", "branch2b"):
            b[1].get_submodule(n).norm.load_state_dict(a[1].get_submodule(n).norm.state_dict())
            b[1].get_submodule(n).norm.eps = a[1].get_submodule(n).norm.eps
        x = torch.rand(1, 128, 20, 20)
        with torch.no_grad():
            self.assertTrue(torch.equal(a[1](x), b[1](x)))


class TrainingTest(unittest.TestCase):
    def test_optimizer_lists_a_shared_weight_once(self):
        m = build(ARMS["FS_FullSharedNeck"])
        ids = [id(p) for g in optimizer(m).param_groups for p in g["params"]]
        self.assertEqual((len(ids), set(ids)), (len(set(ids)), {id(p) for p in m.parameters()}))

    def test_average(self):
        """One step per update for every tensor, whatever the number of its names; identical to the native average without sharing."""
        from ultralytics.utils.torch_utils import ModelEMA

        m = build(ARMS["FS_FullSharedNeck"])
        ema = core.UniqueEMA(m)
        old = {k: v.clone() for k, v in ema.ema.state_dict().items()}
        with torch.no_grad():
            for p in m.parameters():
                p.add_(1.0)
        ema.update(m)
        d = ema.decay(1)
        for k, v in m.state_dict().items():
            if v.is_floating_point():
                self.assertTrue(torch.allclose(ema.ema.state_dict()[k], old[k] * d + v * (1 - d), atol=1e-6), k)
        self.assertEqual(count(ema.ema), count(m))
        q = build(ARMS["QG_Backbone"])
        ours, theirs = core.UniqueEMA(q), ModelEMA(q)
        with torch.no_grad():
            for p in q.parameters():
                p.mul_(1.1)
        for e in (ours, theirs):
            e.update(q)
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(ours.ema.state_dict().values(), theirs.ema.state_dict().values(), strict=True)))

    def test_train_step(self):
        for name, cfg in CASES.items():
            m = build(cfg).train()
            b = batch((0, 0))
            self.assertTrue(torch.isfinite(m.loss(b)[0]), name)
            m.zero_grad()
            m.loss(overlapping_targets(m, batch(), (1, 2)))[0].backward()
            bad = [n for n, p in m.named_parameters() if p.grad is None or not torch.isfinite(p.grad).all()]
            self.assertEqual(bad, [], name)
            self.assertIs(type(m.init_criterion()), type(native().init_criterion()), name)


class ModelTest(unittest.TestCase):
    def test_start(self):
        """What is left of the native model keeps its values, and the default random stream is not advanced."""
        for name, cfg in CASES.items():
            ref = native(3)
            after = torch.rand(1)
            m = build(cfg, 3)
            self.assertTrue(torch.equal(torch.rand(1), after), name)
            plain, full = core.sizewise.balance.merge(copy.deepcopy(m)).state_dict(), dict(core.DEFAULTS, **cfg)
            moved = ()
            if full["tail"]:
                moved += ("model.6.", "model.7.", "model.8.conv.", "model.12.conv.")
            if "detail" in (full["neck"] or ""):
                moved += (f"model.{core.sizewise.S3_LATERAL}.",)
            if "shared" in (full["neck"] or ""):
                moved += tuple(f"model.{i}." for i in (10, 14, 22, 23, 25)) + (".input_proj.",)
            for k, v in ref.state_dict().items():
                if not k.startswith(moved) and not any(p in k for p in moved if p[0] == "."):
                    self.assertLess((plain[k].float() - v.float()).abs().max().item(), 1e-6, f"{name} {k}")

    def test_checkpoint_and_fuse(self):
        """Sharing survives training, averaging, saving, loading, half precision and moving; the fused model agrees with the trained one."""
        x = torch.rand(1, 3, SIZE, SIZE)
        for name, cfg in CASES.items():
            m, ema = trained(build(cfg))
            want = ties(build(cfg)), count(build(cfg))
            for k in (m, ema.ema, copy.deepcopy(ema.ema).half().float()):
                self.assertEqual((ties(k), count(k)), want, name)
            f = io.BytesIO()
            torch.save(dict(ema=ema.ema), f)
            f.seek(0)
            r = torch.load(f, weights_only=False)["ema"]
            self.assertEqual((type(r), r.loop_cfg, ties(r), count(r)), (core.ScaleLoopModel, m.loop_cfg, *want), name)
            with torch.no_grad():
                a = ema.ema.eval()(x)[0]
                self.assertTrue(torch.equal(r.eval()(x)[0], a), name)
                r.fuse(verbose=False)
                self.assertFalse([1 for c in r.modules() if type(c) is BalancedConv2d], name)
                self.assertLess((a[..., 4].amax(1) - r(x)[0][..., 4].amax(1)).abs().max().item(), 1e-3, name)

    def test_bad_settings(self):
        for cfg in ({}, dict(tail="wide"), dict(neck="shared+detail"), dict(unknown=1), dict(tail="recurrent", depth=(3, 3)), dict(tail="recurrent", depth=(1, 2, 2)),
                    dict(tail="recurrent", depth=(3.0, 3, 3)), dict(tail="narrow", depth=(3, 3, 3)), dict(balance="backbone", depth=(3, 3, 3))):
            with self.assertRaises(ValueError):
                core.attach(native(), cfg)
        with self.assertRaises(TypeError):
            core.attach(build(ARMS["A1_Backbone"]), ARMS["A1_Backbone"])

    @unittest.skipUnless(os.environ.get("SCALELOOP_CUDA") == "1", "needs a free GPU")
    def test_cuda_precision(self):
        x = torch.rand(2, 3, SIZE, SIZE).cuda()
        for name in ("FS_FullSharedNeck", "F_Full", "A1_Backbone", "FNGD_FullDeeper", "A1NGD_BackboneDeeper"):
            m = build(ARMS[name]).cuda().train()
            m.loss(batch(device="cuda"))[0].backward()
            m.eval()
            with torch.no_grad():
                m.fuse(verbose=False)
                a, b = m(x)[0], m.half()(x.half())[0]
            self.assertTrue(torch.isfinite(b).all(), name)
            self.assertLess((a[..., 4].amax(1) - b[..., 4].float().amax(1)).abs().max().item(), 0.02, name)


class ToolsTest(unittest.TestCase):
    def test_registry(self):
        self.assertEqual(resolve("FS_s9"), "FS_FullSharedNeck_s9")
        self.assertEqual(resolve("F_s8"), "F_Full_s8")
        self.assertEqual(resolve("A1_s8"), "A1_Backbone_s8")
        self.assertEqual(resolve("A13_s8"), "A13_BackboneDecoder_s8")
        self.assertIsNone(EXPERIMENTS["B_Baseline_s8"]["cfg"])
        self.assertEqual(len({a.split("_", 1)[0] for a in ARMS}), len(ARMS))
        for cfg in CASES.values():
            core.settings(cfg)

    def test_compare(self):
        """Controls of BalanceConv_Suite are found by seed; a run is never its own control."""
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)

            def write(project, name, ap, epochs):
                f = root / project / f"{name}_native_e200" / "results.csv"
                f.parent.mkdir(parents=True)
                with f.open("w", newline="") as h:
                    w = csv.writer(h)
                    w.writerow(["  epoch", *(f"  {k}" for k in compare.METRICS.values())])
                    w.writerows([[e, ap / 100, (ap + 20) / 100] for e in range(1, epochs + 1)])

            for s in (8, 9):
                write("runs/BalanceConv/round_main", f"QG_Balance_DetailGain_s{s}", 60, 200)
                write("runs/BalanceConv/round_main", f"B_Baseline_s{s}", 58, 200)
                write("runs/ScaleLoop/round_main", f"FS_FullSharedNeck_s{s}", 60 + s / 10, 200)
            old, argv = compare.ROOT, sys.argv
            try:
                compare.ROOT = root
                for control, first in (("QG", 0.8), ("B", 2.8)):
                    out = root / f"{control}.json"
                    sys.argv = ["compare.py", "--control", control, "--judge", "FS_FullSharedNeck", "--epochs", "191", "200", "--out", str(out)]
                    self.assertEqual(compare.main(), 0)
                    import json

                    r = json.loads(out.read_text())
                    self.assertAlmostEqual(r["leads"]["8"], first, places=6)
                    self.assertTrue(r["good"])
                    sys.argv = ["compare.py", "--control", control]
                    self.assertEqual(compare.main(), 0)
            finally:
                compare.ROOT, sys.argv = old, argv


if __name__ == "__main__":
    unittest.main()
