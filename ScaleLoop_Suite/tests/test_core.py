"""python -m unittest ScaleLoop_Suite.tests.test_core -v   (CPU tensors; the FP16 test uses CUDA when SCALELOOP_CUDA=1)"""

import copy
import csv
import io
import math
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
from ScaleLoop_Suite import detail_norm as dn  # noqa: E402
from ScaleLoop_Suite import adaptive, parts, shapes, whiten  # noqa: E402
from ScaleLoop_Suite.specs import ARMS, EXPERIMENTS, resolve  # noqa: E402
from ScaleLoop_Suite.tools import compare  # noqa: E402

CASES = dict({k: c for k, c in ARMS.items() if c}, tail_only=dict(tail="recurrent"), plain_tail=dict(tail="recurrent", decoder="sizewise"))
INSIDE = ("FSNC_ShapesNormConv", "A1C_BackboneShapesNormConv")  # normalisation inside the first convolution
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
    key = "latent" if isinstance(blocks[0][0].branch2b.conv, BalancedConv2d) else "weight"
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
            self.assertEqual(len(entries), 9 if "sizes" in cfg else 6, name)  # every stage keeps its own entry, learned sizes of its 3x3 kernel included
            norms = [x for i in core.STAGES for x in m.model[i].modules() if isinstance(x, nn.BatchNorm2d)]
            self.assertEqual(len({id(x.weight) for x in norms}), len(norms), name)

    def test_parameters(self):
        """Shared weights count once."""
        for name, want in (("QG_Backbone", 20.08), ("FS_FullSharedNeck", 7.10), ("F_Full", 9.85), ("A1_Backbone", 9.79), ("FNG_FullNoGain", 7.10), ("FSN_ShapesDetailNorm", 7.12), ("FSL_ShapesLocked", 7.12), ("FSQ_ShapesLockedEarly", 7.12), ("A1NG_BackboneNoGain", 9.79), ("A12NG_BackboneNeckNoGain", 7.10), ("FDN_FullDetailNorm", 7.10), ("FNN_FullNormOnly", 7.10), ("A1N_BackboneNormOnly", 9.79), ("FSNC_ShapesNormConv", 7.12), ("A1C_BackboneShapesNormConv", 9.82), ("FNQ_FullNoEncoder", 6.31), ("FNQFS_FineScene", 6.68), ("FNQSL_SceneOneLayer", 4.42), ("FNQFL_FineOneLayer", 4.06), ("FNQA_FineSceneOneLayer", 4.43), ("FL_Lite", 4.06), ("FLD_LiteOnOff", 4.09), ("FLW_LiteWide", 4.14), ("FLWD_LiteWideOnOff", 4.19), ("FNGD_FullDeeper", 7.10), ("A1NGD_BackboneDeeper", 9.79), ("FSW_NarrowTail", 7.99), ("A2_Neck", 17.40), ("A3_Decoder", 20.08), ("A23_NeckDecoder", 17.40), ("A12_BackboneNeck", 7.10), ("A13_BackboneDecoder", 9.79)):
            self.assertAlmostEqual(count(build(ARMS[name])) / 1e6, want, delta=0.01, msg=name)

    def test_arms_without_gain(self):
        """FNG, A1NG and A12NG are FS, A1 and A12 with the same start and the same inference; only the training-time gain is missing."""
        for name, partner in (("FNG_FullNoGain", "FS_FullSharedNeck"), ("A1NG_BackboneNoGain", "A1_Backbone"), ("A12NG_BackboneNeckNoGain", "A12_BackboneNeck")):
            self.assertEqual(dict(ARMS[name], gain=None), dict(ARMS[partner], gain=None), name)
            self.assertIsNone(ARMS[name]["gain"], name)
            a, b = build(ARMS[name]), build(ARMS[partner])
            p, q = list(a.parameters()), list(b.parameters())
            self.assertTrue(len(p) == len(q) and all(torch.equal(x, y) for x, y in zip(p, q)), name)

    def test_full_without_decoder(self):
        """A12NG is FNG with the native decoder: the settings differ in the decoder alone, every weight that both have starts with the same value,
        and the decoder behind the pyramid is the one of the native R18."""
        self.assertEqual(ARMS["A12NG_BackboneNeckNoGain"], {k: v for k, v in ARMS["FNG_FullNoGain"].items() if k != "decoder"})
        a, b, ref = build(ARMS["A12NG_BackboneNeckNoGain"], 6), build(ARMS["FNG_FullNoGain"], 6), native(6)
        sa, sb = a.state_dict(), b.state_dict()
        self.assertTrue(all(torch.equal(v, sb[k]) for k, v in sa.items() if k in sb and v.shape == sb[k].shape))
        different = {k for k in set(sa) ^ set(sb)} | {k for k in set(sa) & set(sb) if sa[k].shape != sb[k].shape}
        last = len(a.model) - 1
        self.assertTrue(all(k.startswith(f"model.{last}.") for k in different), sorted(different))
        x = torch.rand(1, 3, SIZE, SIZE)
        maps = []
        for m in (a, b):
            m.eval().model[last].register_forward_pre_hook(lambda _, inputs: maps.append(inputs[0]))
            with torch.no_grad():
                m(x)
        self.assertTrue(len(maps) == 2 and all(torch.equal(p, q) for p, q in zip(*maps, strict=True)))  # the same pyramid goes into both decoders
        head, theirs = a.model[last], ref.model[last]
        self.assertEqual([type(m) for m in head.decoder.modules()], [type(m) for m in theirs.decoder.modules()])
        self.assertTrue(all(torch.equal(p, q) for p, q in zip(head.decoder.state_dict().values(), theirs.decoder.state_dict().values(), strict=True)))
        self.assertIsNot(type(b.model[last]), type(theirs))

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

    def test_no_encoder(self):
        """FNQ is FNG with an identity in place of the encoder layer: the same start, the same results behind it, and FNG itself is untouched."""
        self.assertEqual(ARMS["FNQ_FullNoEncoder"], dict(ARMS["FNG_FullNoGain"], context="queries"))
        a, b = build(ARMS["FNQ_FullNoEncoder"]), build(ARMS["FNG_FullNoGain"])
        pa, pb = a.state_dict(), b.state_dict()
        self.assertEqual({k for k in pb if k not in pa}, {k for k in pb if k.startswith("model.9.")})
        self.assertTrue(all(torch.equal(v, pb[k]) for k, v in pa.items()))
        self.assertEqual((type(a.model[core.ENCODER]), type(b.model[core.ENCODER]).__name__), (nn.Identity, "AIFI"))
        x = torch.rand(1, 3, SIZE, SIZE)
        b.model[core.ENCODER].forward = lambda t: t
        with torch.no_grad():
            self.assertTrue(torch.equal(a.eval()(x)[0], b.eval()(x)[0]))

    def test_parts(self):
        """Each part of parts.py alone on FNQ: what is added, what is shared, what stays as it was."""
        full = ARMS["FNQ_FullNoEncoder"]
        ref = build(full)
        want, x = ref.state_dict(), torch.rand(2, 3, SIZE, SIZE)
        for key, value in (("fine", "twice"), ("scene", "answer"), ("steps", "shared")):
            m = build(dict(full, **{key: value}))
            have = m.state_dict()
            self.assertTrue(set(want) <= set(have), key)
            changed, new = {k for k in want if not torch.equal(want[k], have[k])}, set(have) - set(want)
            if key == "fine":
                blocks = m.model[parts.S2].blocks
                self.assertEqual((len(blocks), changed), (3, set()))
                self.assertTrue(all(k.startswith("model.4.blocks.2.") for k in new))
                for n in ("branch2a", "branch2b"):
                    self.assertIs(blocks[2].get_submodule(n).conv.latent, blocks[1].get_submodule(n).conv.latent)
                    self.assertIsNot(blocks[2].get_submodule(n).norm.weight, blocks[1].get_submodule(n).norm.weight)
                self.assertEqual(count(m) - count(ref), 2 * 2 * 64)
                m.eval()
                y = torch.rand(1, 64, 20, 20)
                with torch.no_grad():
                    self.assertTrue(torch.equal(blocks[2](blocks[1](y)), blocks[1](blocks[1](y))))
            elif key == "scene":
                head = m.model[-1]
                self.assertEqual((changed, new), (set(), {f"model.26.scene.{n}.{w}" for n in ("norm", "linear1", "linear2") for w in ("weight", "bias")}))
                self.assertEqual([*head.f], [*ref.model[-1].f, 4, 5, 6, 7])
                m.eval(), ref.eval()
                with torch.no_grad():
                    a = m(x)[0]
                    self.assertTrue(torch.equal(a, ref(x)[0]))  # it starts from FNQ
                    nn.init.normal_(head.scene.linear2.weight, std=0.5)
                    self.assertFalse(torch.equal(a[..., 4], m(x)[0][..., 4]))
                    maps = [torch.rand(2, n, 8, 8) for n in (64, 128, 128, 128)]
                    y = head.scene(maps)
                    self.assertEqual([v.shape for v in y], [(2, 1, 256)] * 2)
                    self.assertTrue(all(torch.equal(p, q) for p, q in zip(copy.deepcopy(head.scene).train()(maps), y)))  # the same in training and at inference
                    self.assertTrue(all(torch.allclose(p, q[1:], atol=1e-5) for p, q in zip(head.scene([v[1:] for v in maps]), y)))  # an image does not see the others
                self.assertIsNone(head.decoder.scene)
            else:
                head = m.model[-1]
                self.assertEqual(new, set())
                self.assertTrue(all(any(f".{part}.{i}." in k for part in ("decoder.layers", "dec_bbox_head", "dec_score_head") for i in (1, 2)) for k in changed))
                first = head.decoder.layers[0]
                for layer in head.decoder.layers[1:]:
                    self.assertTrue(layer.cross_attn is first.cross_attn and layer.self_attn is first.self_attn and layer.linear1 is first.linear1 and layer.linear2 is first.linear2)
                    self.assertTrue(all(getattr(layer, n) is not getattr(first, n) for n in ("norm1", "norm2", "norm3")))
                self.assertEqual([len({id(h) for h in heads}) for heads in (head.dec_bbox_head, head.dec_score_head)], [1, 1])
        both = {"fine": "twice", "scene": "answer", "steps": "shared"}
        for name, keys in (("FNQFS_FineScene", "fine scene"), ("FNQSL_SceneOneLayer", "scene steps"), ("FNQFL_FineOneLayer", "fine steps"), ("FNQA_FineSceneOneLayer", "fine scene steps")):
            self.assertEqual(ARMS[name], dict(full, **{k: both[k] for k in keys.split()}), name)

    def test_stem_and_start(self):
        """The ON/OFF stem and the loop from stride 4 on, on the light model (FL): what is new, what is shared, what stays as it was."""
        lite = ARMS["FL_Lite"]
        self.assertEqual(lite, dict(ARMS["FNQ_FullNoEncoder"], steps="shared"))
        ref = build(lite)
        want = ref.state_dict()
        for name, extra in (("FLD_LiteOnOff", dict(stem="onoff")), ("FLW_LiteWide", dict(start="loop")), ("FLWD_LiteWideOnOff", dict(stem="onoff", start="loop"))):
            self.assertEqual(ARMS[name], dict(lite, **extra), name)
            m = build(ARMS[name])
            layers, have = m.model, m.state_dict()
            touched = ("model.1.", "model.2.") * ("stem" in extra) + (("model.4.", "model.5.blocks.0.branch2a.", "model.5.blocks.0.short.", "model.17.detail.conv.") if "start" in extra else ("model.4.blocks.0.branch2a.", "model.4.blocks.0.short."))
            self.assertTrue(all(k in have and torch.equal(v, have[k]) for k, v in want.items() if not k.startswith(touched)), name)
            self.assertFalse([k for k in have if k not in want and not k.startswith(touched)], name)
            x = torch.rand(2, 3, SIZE, SIZE)
            m.eval()
            with torch.no_grad():
                y = [x]
                for i in range(6):
                    y.append(layers[i](y[-1]))
            self.assertEqual([v.shape[1] for v in y[1:]], [32, 64, 96, 96, 128 if "start" in extra else 64, 128] if "stem" in extra else [32, 32, 64, 64, 128, 128], name)
            self.assertEqual([SIZE // v.shape[2] for v in y[1:]], [2, 2, 2, 2 if "start" in extra else 4, 4, 8], name)
            if "stem" in extra:
                for i, n in ((parts.SECOND, 32), (parts.THIRD, 48)):
                    layer = layers[i]
                    self.assertTrue(torch.equal(layer.bias, torch.zeros(n, 1, 1)))
                    with torch.no_grad():
                        layer.bias += 0.1 * torch.arange(n).view(n, 1, 1)
                        z = layer.conv(y[i])
                        want_z = torch.cat([z.clamp(min=0), (layer.bias - z).clamp(min=0)], 1)
                        self.assertTrue(torch.equal(layer(y[i]), want_z))  # nothing of the response is lost: z = first half - second half + part of the threshold
                        self.assertTrue(torch.allclose(torch.where(z >= layer.bias, z, layer.bias - want_z[:, n:]), z, atol=1e-6))
                    self.assertIs(type(layer.conv.conv), BalancedConv2d)
            if "start" in extra:
                blocks, loop = layers[parts.S2].blocks, layers[5].blocks
                self.assertEqual(len(blocks), 1)
                self.assertIs(blocks[0].branch2b.conv.latent, loop[0].branch2b.conv.latent)
                self.assertIsNot(blocks[0].branch2b.norm.weight, loop[0].branch2b.norm.weight)
                self.assertEqual((type(layers[parts.POOL]), type(blocks[0].short.pool)), (nn.Identity, nn.MaxPool2d))
        with torch.no_grad():
            nn.init.zeros_(m.model[1].conv.norm.weight)  # the threshold of the second sign is trained
        m.train()
        m.loss(overlapping_targets(m, batch(), (1, 2)))[0].backward()
        self.assertTrue(all(m.model[i].bias.grad.abs().sum() > 0 for i in (1, 2)))

    def test_whitened(self):
        """Whitened coordinates (whiten.py): the same weights, the same start, the matrices do what they are for, the inference form is plain."""
        lite, ref = ARMS["FL_Lite"], build(ARMS["FL_Lite"])
        x = torch.rand(2, 3, SIZE, SIZE)
        for name, scope, n in (("FLC_LiteWhite", "backbone", (23, 0)), ("FLCN_LiteWhiteAll", "network", (70, 16))):
            self.assertEqual(ARMS[name], dict(lite, coordinates=scope), name)
            m = build(ARMS[name])
            self.assertEqual(count(m), count(ref), name)
            kinds = [sum(type(c) is k for c in m.modules()) for k in (whiten.WhitenedConv2d, whiten.WhitenedLinear)]
            self.assertEqual(tuple(kinds), n, name)
            with torch.no_grad():
                self.assertTrue(torch.allclose(m.eval()(x)[0], ref.eval()(x)[0], atol=1e-5), name)  # the same function before the first step
            for i in ("19", "15") if scope == "network" else ():
                a, b = (next(c for c in m.model[int(j)].modules() if type(c) is whiten.WhitenedConv2d) for j in (i, {"19": "14", "15": "10"}[i]))
                self.assertIs(a.latent, b.latent)
                self.assertIsNot(a.mix, b.mix)
            m, ema = trained(m, 3)
            self.assertTrue(all(c.seen == c.count and c.seen % 3 == 0 and c.seen > 0 for c in m.modules() if type(c) in (whiten.WhitenedConv2d, whiten.WhitenedLinear)), name)
            self.assertFalse([k for k, p in m.named_parameters() if p.grad is None and "denoising" not in k], name)
            self.assertTrue(all(v.dtype == torch.long for k, v in ema.ema.state_dict().items() if k.endswith(".seen")))
            again = build(ARMS[name])
            again.load_state_dict(m.state_dict())
            m.eval(), again.eval()
            with torch.no_grad():
                want = m(x)[0]
                self.assertTrue(torch.equal(again(x)[0], want), name)
                form = whiten.plain(copy.deepcopy(m))
                self.assertFalse([c for c in form.modules() if type(c) in (whiten.WhitenedConv2d, whiten.WhitenedLinear)])
                # in float32 rounding may change which of two nearly equal queries is chosen, so compare the best scores there and the whole output in float64
                self.assertLess((form(x)[0][..., 4].amax(1) - want[..., 4].amax(1)).abs().max().item(), 1e-4, name)
                exact = copy.deepcopy(m).double()
                self.assertLess((whiten.plain(copy.deepcopy(exact))(x.double())[0] - exact(x.double())[0]).abs().max().item(), 1e-10, name)
                self.assertLess((m.fuse(verbose=False)(x)[0][..., 4].amax(1) - want[..., 4].amax(1)).abs().max().item(), 1e-3, name)  # rounding may change the order of the queries
        self.assertRaises(ValueError, core.settings, dict(ARMS["FNQ_FullNoEncoder"], coordinates="all"))
        self.assertRaises(ValueError, core.settings, dict(ARMS["FS_FullSharedNeck"], coordinates="backbone"))
        self.assertRaises(ValueError, core.settings, dict(decoder="sizewise", coordinates="backbone"))

    def test_whitening(self):
        """Correlated inputs: the kernel sees them with many more effective directions; going on from a state is exact; a bad batch changes nothing."""
        torch.manual_seed(0)
        c = 16
        mix = torch.randn(c, c) @ torch.diag(torch.logspace(0, -2, c))
        smooth = nn.AvgPool2d(3, 1)
        images = lambda: torch.relu(torch.einsum("ij,bjhw->bihw", mix, smooth(torch.randn(4, c, 34, 34))) * 3 + 0.1)
        far = 3 * torch.randn(c)
        tokens = lambda: images().flatten(2).transpose(1, 2) + far
        rank = lambda p: (lambda e: float(e.sum() ** 2 / e.pow(2).sum()))(torch.linalg.eigvalsh(p.T @ p))
        make = (
            (lambda: whiten.whiten_conv_(core.balance_(nn.Conv2d(c, 8, 3, 1, 1, bias=False), 2.0)), images),
            (lambda: whiten.whiten_conv_(core.balance_(nn.Conv2d(c, 8, 1, bias=False), 2.0)), images),
            (lambda: whiten.whiten_linear_(nn.Linear(c, 8)), tokens),
        )
        for new, data in make:
            torch.manual_seed(1)
            one = new().train()
            stop = copy.deepcopy(one)
            batches = [data() for _ in range(240)]
            [one(v) for v in batches]
            [stop(v) for v in batches[:110]]
            on = copy.deepcopy(stop)
            on.count = None
            on.load_state_dict(stop.state_dict())
            [on(v) for v in batches[110:]]
            self.assertTrue(all(torch.equal(v, on.state_dict()[k]) for k, v in one.state_dict().items()))
            v = data()
            k = one.kernel_size[0] if isinstance(one, nn.Conv2d) else 0
            p = (torch.nn.functional.unfold(v, k)[:, :, ::3].transpose(1, 2).reshape(-1, c, k * k) if k else v.reshape(-1, c, 1)).double()
            p = p - p.mean((0, 2), keepdim=True)
            q = torch.einsum("nik,ij->njk", p, one.mix.double()) @ (one.place.double() if k else torch.eye(1).double())
            self.assertGreater(rank(q.flatten(1)), 2 * rank(p.flatten(1)))
            keep = {n: b.clone() for n, b in one.named_buffers() if n != "seen"}
            one(torch.full_like(v, float("nan")))
            self.assertTrue(all(torch.equal(b, one.get_buffer(n)) for n, b in keep.items() if n in ("chan", "near", "mean")))
            if not k:  # the mean of the input does not reach the weights any more
                z = (v - one.shift).reshape(-1, c) @ one.mix
                self.assertLess(z.mean(0).pow(2).sum().item(), 0.05 * z.var(0).sum().item())
            self.assertTrue(torch.allclose(one.merged()(v), one.eval()(v), atol=1e-5))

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


def binomial(x, axis, step=1):
    """An independent [1 2 1]/4 along `axis`."""
    k, c = torch.tensor([1.0, 2, 1], dtype=x.dtype) / 4, x.shape[1]
    pad, shape, dilation = ((step, step, 0, 0), (1, 1, 1, 3), (1, step)) if axis == 3 else ((0, 0, step, step), (1, 1, 3, 1), (step, 1))
    return nn.functional.conv2d(nn.functional.pad(x, pad, mode="replicate"), k.view(shape).expand(c, *shape[1:]), groups=c, dilation=dilation)


def picture(n=2, size=64, seed=0):
    """Smooth random images in 0.2 .. 0.8 with some fine detail."""
    g = torch.Generator().manual_seed(seed)
    x = nn.functional.interpolate(torch.rand(n, 3, size // 4, size // 4, generator=g), size=size, mode="bilinear") + 0.15 * torch.rand(n, 3, size, size, generator=g)
    return 0.2 + 0.6 * x / x.max()


class DetailNormTest(unittest.TestCase):
    @staticmethod
    def ratio(x, lines=False):
        """r from its definition, written independently. lines: only on the rows and columns that the layer reads."""
        y = 255 * (x * torch.tensor([0.299, 0.587, 0.114], dtype=x.dtype).view(1, 3, 1, 1)).sum(1, keepdim=True)
        out = []
        for axis in (3, 2):
            b = binomial(y, axis)
            d, e = y - b, b - binomial(b, axis, 2)
            if lines:
                d, e = (v[:, :, 1::dn.STEP, 4:-4] if axis == 3 else v[:, :, 4:-4, 1:-1:dn.STEP] for v in (d, e))
            out.append((d.square().mean((1, 2, 3)) / e.square().mean((1, 2, 3))).log() / 2)
        return torch.stack(out, 1)

    def test_gain_is_exact(self):
        """One axis at a time the ratio lands on the target; both axes together stay close to it."""
        for target, size in ((-0.3, 256), (-0.1, 384), (0.0, 320)):  # 256 and 384 leave a rest when divided by the step
            x = picture(4, size).double()
            k = dn.gains(x, (target, target))
            self.assertTrue(((k > dn.LOW) & (k < dn.HIGH)).all())
            z = x
            for i, axis in enumerate((3, 2)):
                z = z + k[:, i].view(-1, 1, 1, 1) * (z - binomial(z, axis))
                self.assertLess((self.ratio(z, lines=True)[:, i] - target).abs().max().item(), 1e-9)
            self.assertLess((dn.normalise(x, (target, target)) - z).abs().max().item(), 1e-5)
            self.assertLess((self.ratio(z) - target).abs().max().item(), 0.1)  # the gain along y moves the ratio along x a little

    def test_removes_blur(self):
        """An image and its blurred copy differ in r, hardly after the layer; contrast does not matter."""
        x = picture()
        soft = x
        for axis in (3, 2):
            soft = soft - 0.35 * (soft - binomial(soft, axis))
        before = (self.ratio(x) - self.ratio(soft)).abs()
        a, b = dn.normalise(x), dn.normalise(soft)
        self.assertGreater(before.min().item(), 0.2)
        after = (self.ratio(a) - self.ratio(b)).abs()
        self.assertLess(after[:, 1].max().item(), 0.05)  # the axis that comes last; not zero, because the layer reads every 5th line
        self.assertLess(after[:, 0].max().item(), before.min().item() / 3)
        self.assertLess(((dn.normalise(0.5 * x) - 0.5 * a) / a).abs().max().item(), 1e-3)
        self.assertLess(((a - b).square().mean() / (x - soft).square().mean()).item(), 0.5)  # pixel by pixel the two images come closer as well

    def test_flat_image_and_limits(self):
        flat = torch.full((1, 3, 32, 32), 0.4)
        self.assertLess((dn.normalise(flat) - flat).abs().max().item(), 1e-6)
        for x in (torch.zeros(1, 3, 32, 32), torch.rand(1, 3, 32, 32), (torch.arange(32) % 2).float().expand(1, 3, 32, 32)):
            y = dn.normalise(x)
            self.assertTrue(torch.isfinite(y).all())
            self.assertLess(y.abs().max().item(), 1 + 2 * (2.72**2 - 1))
        self.assertEqual(dn.normalise(flat.half()).dtype, torch.float16)

    def test_same_in_training_and_inference(self):
        """No random numbers and no state; each image is treated on its own; the model equals FNG that reads the normalised image."""
        a, b = build(ARMS["FDN_FullDetailNorm"]), build(ARMS["FNG_FullNoGain"])
        pa, pb = dict(a.named_parameters()), dict(b.named_parameters())
        self.assertTrue(pa.keys() == pb.keys() and all(torch.equal(v, pb[k]) for k, v in pa.items()))
        self.assertEqual(set(a.state_dict()), set(b.state_dict()))
        x, seen = picture(3, SIZE), []
        a.model[0].conv.register_forward_pre_hook(lambda _, v: seen.append(v[0]))
        c = copy.deepcopy(a).train()  # a training pass moves the BatchNorm statistics
        state = torch.get_rng_state()
        with torch.no_grad():
            c.model[0](x)
            a.eval().model[0](x)
            a.model[0](x[1:2])
            self.assertTrue(torch.equal(seen[0], seen[1]))
            self.assertLess((seen[2] - seen[0][1:2]).abs().max().item(), 1e-6)
            self.assertFalse(torch.equal(seen[0], x))
            self.assertTrue(torch.equal(torch.get_rng_state(), state))
            self.assertTrue(torch.equal(a(x)[0], b.eval()(dn.normalise(x))[0]))
            a.fuse(verbose=False)
            b.fuse(verbose=False)
            self.assertTrue(torch.equal(a(x)[0], b(dn.normalise(x))[0]))  # still there after fusing
        self.assertEqual(count(a), count(b))

    def test_ablation_of_the_normalisation(self):
        """FNN and A1N start from the weights of FNG and A1NG and only read the image that FSN reads; FSN has nothing but the learned sizes on top of FNN."""
        x, fsn, norm = picture(2, SIZE), ARMS["FSN_ShapesDetailNorm"], dict(target=(0.024, 0.024), high=math.exp(1.5) - 1)
        self.assertEqual({**ARMS["FNN_FullNormOnly"], "sizes": "learned"}, fsn)
        self.assertEqual({k: v for k, v in ARMS["A1N_BackboneNormOnly"].items() if k != "octave"}, ARMS["A1NG_BackboneNoGain"])
        self.assertEqual(ARMS["A1N_BackboneNormOnly"]["octave"], fsn["octave"])
        seen = []
        c = build(fsn, 6)
        c.model[0].conv.register_forward_pre_hook(lambda _, v: seen.append(v[0]))
        with torch.no_grad():
            c.eval().model[0](x)
        for name, plain in (("FNN_FullNormOnly", "FNG_FullNoGain"), ("A1N_BackboneNormOnly", "A1NG_BackboneNoGain")):
            a, b = build(ARMS[name], 6), build(ARMS[plain], 6)
            pa, pb = dict(a.named_parameters()), dict(b.named_parameters())
            self.assertTrue(pa.keys() == pb.keys() and all(torch.equal(v, pb[k]) for k, v in pa.items()), name)
            a.model[0].conv.register_forward_pre_hook(lambda _, v: seen.append(v[0]))
            a.eval(), b.eval()
            with torch.no_grad():
                y = a(x)[0]
                self.assertTrue(torch.equal(seen[-1], seen[0]), name)
                self.assertTrue(torch.equal(y, b(dn.normalise(x, **norm))[0]), name)
                self.assertFalse(torch.equal(y, b(x)[0]), name)

    def test_normalisation_inside_the_convolution(self):
        """FSNC is FSN: the same start, the same names, and inside the image the same output and the same gradient of every weight of the first layer."""
        fsn, new = ARMS["FSN_ShapesDetailNorm"], ARMS["FSNC_ShapesNormConv"]
        self.assertEqual({**fsn, "inside": True}, new)
        self.assertEqual({**ARMS["A1C_BackboneShapesNormConv"], **ARMS["A2_Neck"], **ARMS["A3_Decoder"]}, new)  # 1 + 2 + 3, nothing else
        a, b = build(fsn, 6), build(new, 6)
        self.assertEqual(list(a.state_dict()), list(b.state_dict()))
        self.assertTrue(all(torch.equal(v, w) for v, w in zip(a.state_dict().values(), b.state_dict().values())))
        a, b = a.model[0].double(), b.model[0].double()
        self.assertEqual((type(a), type(b), a.target, a.high), (dn.DetailNormLayer, dn.NormConvLayer, b.target, b.high))
        with torch.no_grad():
            for m in (a, b):
                m.conv.shape.normal_(0, 0.02, generator=torch.Generator().manual_seed(1))  # sizes as after training
        x = torch.cat([picture(2, SIZE).double(), nn.functional.avg_pool2d(picture(2, SIZE, 1).double(), 3, 1, 1)])  # sharp and blurred
        k = dn.gains(x, a.target, a.high)
        self.assertGreater((k[0] - k[2]).abs().max().item(), 0.05)  # the pictures really get different kernels
        weight, grads, out = torch.randn(4, 32, SIZE // 2 - 2, SIZE // 2 - 2, dtype=torch.float64), [], []
        for m, y in ((a, a.conv(dn.normalise(x, a.target, a.high))), (b, b.respond(x))):
            self.assertEqual(y.shape, (4, 32, SIZE // 2, SIZE // 2))
            out.append(y[..., 1:-1, 1:-1])
            grads.append(torch.autograd.grad((out[-1] * weight).sum(), list(m.conv.parameters())))
        self.assertLess((out[0] - out[1]).abs().max().item(), 1e-6)
        self.assertEqual(len(grads[0]), 2)
        for g, h in zip(*grads):
            self.assertLess(((g - h).norm() / g.norm()).item(), 1e-6)
        b.eval()
        with torch.no_grad():
            self.assertLess((b(x)[2:3] - b(x[2:3])).abs().max().item(), 1e-12)  # every picture on its own

    def test_innovation_1_alone(self):
        """A1C: for inference the neck and the decoder are layer by layer those of the native R18."""
        m, ref = build(ARMS["A1C_BackboneShapesNormConv"]).eval(), native().eval()
        m.fuse(verbose=False)
        ref.fuse(verbose=False)
        sizes = lambda k: {n: tuple(v.shape) for n, v in k.state_dict().items() if int(n.split(".")[1]) >= 8 and n not in ("model.8.conv.weight", "model.12.conv.weight")}
        self.assertEqual(sizes(m), sizes(ref))  # layers 8 and 12 only read fewer channels from the backbone

    def test_old_settings_unchanged(self):
        """Checkpoints of the other arms compare their settings on resume: no new key may appear there."""
        for name, cfg in ARMS.items():
            if cfg:
                self.assertEqual(set(core.settings(cfg)) - {"octave", "inside", "depth", "context", "coordinates", "sizes", "adapt", *parts.CHOICES}, {"balance", "gain", "neck", "decoder", "tail"}, name)
                self.assertEqual({k: v for k, v in core.settings(cfg).items() if k in parts.CHOICES}, {k: v for k, v in cfg.items() if k in parts.CHOICES}, name)
                self.assertEqual("octave" in core.settings(cfg), name in ("FDN_FullDetailNorm", "FSN_ShapesDetailNorm", "FNN_FullNormOnly", "A1N_BackboneNormOnly", *INSIDE), name)
                self.assertEqual("inside" in core.settings(cfg), name in INSIDE, name)
                self.assertEqual("sizes" in core.settings(cfg), name in ("FSN_ShapesDetailNorm", "FSA_ShapesAdaptive", "FSL_ShapesLocked", "FSQ_ShapesLockedEarly", *INSIDE), name)
                self.assertEqual("adapt" in core.settings(cfg), name == "FSA_ShapesAdaptive", name)
                self.assertEqual("depth" in core.settings(cfg), name in ("FNGD_FullDeeper", "A1NGD_BackboneDeeper"), name)
                self.assertEqual("context" in core.settings(cfg), name.startswith(("FNQ", "FL")), name)
                self.assertEqual("coordinates" in core.settings(cfg), name.startswith("FLC"), name)
        import json

        for name in (*INSIDE, "FDN_FullDetailNorm", "FSN_ShapesDetailNorm", "FNN_FullNormOnly", "A1N_BackboneNormOnly", "FSA_ShapesAdaptive", "FSL_ShapesLocked", "FNQ_FullNoEncoder", "FNQA_FineSceneOneLayer", "FLWD_LiteWideOnOff", "FLC_LiteWhite", "FLCN_LiteWhiteAll", "FNGD_FullDeeper", "A1NGD_BackboneDeeper"):
            cfg = core.settings(ARMS[name])
            self.assertEqual(json.loads(json.dumps(cfg)), cfg)
            self.assertEqual(core.settings(cfg), cfg)


class ShapesTest(unittest.TestCase):
    ARM = ARMS["FSN_ShapesDetailNorm"]

    @staticmethod
    def shaped(m):
        return [c for c in m.modules() if isinstance(c, shapes.ShapedConv2d)]

    def test_patterns(self):
        e = shapes.patterns()
        self.assertLess((e @ e.T - torch.eye(9, dtype=e.dtype)).abs().max().item(), 1e-15)
        self.assertEqual({k: v for k, v in self.ARM.items() if k not in ("octave", "sizes")}, ARMS["FNG_FullNoGain"])

    def test_start_is_fng(self):
        """Sizes 0: the network is FNG that reads the normalised image; same weights, same random stream, only the sizes are new."""
        a, b = build(self.ARM, 6), build(ARMS["FNG_FullNoGain"], 6)
        places = self.shaped(a)
        kernels = {id(c.latent): c.shape for c in places}
        self.assertEqual((len(places), len(kernels), len({id(c.shape) for c in places})), (33, 17, 17))
        self.assertTrue(all(c.shape is kernels[id(c.latent)] for c in places))  # a shared kernel has one set of sizes
        self.assertEqual(count(a) - count(b), sum(s.numel() for s in kernels.values()))
        x = picture(2, SIZE)
        with torch.no_grad():
            y = dn.normalise(x, (0.024, 0.024), math.exp(1.5) - 1)
            self.assertFalse(torch.equal(x, y))
            self.assertTrue(torch.equal(a.eval()(x)[0], b.eval()(y)[0]))

    def test_weight(self):
        """The layer against the formula written out, in float32 and from a half precision checkpoint; the plain form is the same function."""
        m = build(self.ARM)
        c = self.shaped(m)[4]
        with torch.no_grad():
            c.shape.normal_(0, 0.03)
            e = shapes.patterns().view(9, 3, 3)
            v, s = c.latent.double(), 1 + math.sqrt(512) * c.shape.double()
            want = c.scale * torch.einsum("oixy,axy,oa,ast->oist", v, e, s, e)
            self.assertLess(((c.weight.double() - want).abs().max() / want.abs().max()).item(), 1e-6)
            half = copy.deepcopy(c).half().float()
            self.assertLess(((half.weight.double() - want).abs().max() / want.abs().max()).item(), 5e-3)
            x = torch.rand(1, c.in_channels, 16, 16)
            self.assertTrue(torch.equal(c(x), c.merged()(x)))
        self.assertFalse(self.shaped(shapes.plain(m)))

    def test_locked(self):
        """Without learned sizes the function of FNG; with any sizes every band keeps its energy factor 1; the bands of one pattern get no gradient."""
        ref = build(ARMS["FNG_FullNoGain"], 6)
        x = picture(1, SIZE)
        for name, many in (("FSL_ShapesLocked", 33), ("FSQ_ShapesLockedEarly", 7)):
            m = build(ARMS[name], 6)
            c = [k for k in self.shaped(m) if type(k) is shapes.LockedConv2d]
            self.assertEqual((len(self.shaped(m)), len(c)), (33, many), name)
            self.assertLess(max(k.change(torch.float32).abs().max().item() for k in c), 1e-6)
            with torch.no_grad():
                self.assertLess((m.eval()(x)[0] - ref.eval()(x)[0])[..., 4].abs().max().item(), 1e-3, name)
                for k in c:
                    k.shape.normal_(0, 0.03)
            s = 1 + c[2].change(torch.float64)
            self.assertGreater((s - 1).abs().max().item(), 0.1)
            for b in shapes.BANDS:
                self.assertLess((s[:, list(b)].square().mean(1) - 1).abs().max().item(), 1e-9)
            c[2].weight.square().sum().backward()
            self.assertEqual(c[2].shape.grad[:, [0, 8]].abs().max().item(), 0)
            self.assertGreater(c[2].shape.grad[:, 1:8].abs().max().item(), 0)
            with torch.no_grad():
                y = torch.rand(1, c[2].in_channels, 16, 16)
                self.assertTrue(torch.equal(c[2](y), c[2].merged()(y)))
            self.assertFalse(self.shaped(shapes.plain(m)))


class AdaptiveTest(unittest.TestCase):
    ARM = ARMS["FSA_ShapesAdaptive"]

    @staticmethod
    def factors(x):
        """ln g without limits from its definition, written independently, from the lines that the layer reads."""
        y = 255 * (x.double() * torch.tensor([0.299, 0.587, 0.114], dtype=torch.float64).view(1, 3, 1, 1)).sum(1)
        out = []
        for z in (y.transpose(1, 2)[:, 1::5], y[:, 1::5]):  # along y, along x
            a, b, c, d, e = (z[:, :, i : z.shape[2] - 4 + i] for i in range(5))
            w, s, k = ((v.square().mean((1, 2)) + adaptive.NOISE).sqrt() for v in ((e + 2 * d - 2 * b - a) / math.sqrt(10), (d - b) / math.sqrt(2), (b - 2 * c + d) / math.sqrt(6)))
            out.append(torch.stack([torch.zeros_like(w), (w / s).log() + adaptive.MIDDLE[0], (w / k).log() + adaptive.MIDDLE[1]], 1))
        return torch.stack(out, 1)

    @staticmethod
    def sized(m, seed=0):
        """Sizes as after training."""
        g = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            for c in ShapesTest.shaped(m):
                c.shape.copy_(0.02 * torch.randn(c.shape.shape, generator=g))
        return m

    def test_start_and_parameters(self):
        """The weights of FSN; the learned sizes are the only new numbers against FNG; the image reaches the first layer unchanged."""
        a, b = build(self.ARM, 6), build(ARMS["FSN_ShapesDetailNorm"], 6)
        pa, pb = dict(a.named_parameters()), dict(b.named_parameters())
        self.assertTrue(pa.keys() == pb.keys() and all(torch.equal(v, pb[k]) for k, v in pa.items()))
        self.assertEqual((set(a.state_dict()), count(a)), (set(b.state_dict()), count(b)))
        self.assertIs(type(a.model[0]), adaptive.AdaptiveShapesLayer)
        self.assertFalse([1 for c in a.modules() if isinstance(c, dn.DetailNormLayer)])
        c = build(ARMS["FNG_FullNoGain"], 6)
        x, low, high = picture(2, SIZE), adaptive.LOW, adaptive.HIGH
        try:
            adaptive.LOW = adaptive.HIGH = 0.0  # g = 1: FNG
            with torch.no_grad():
                self.assertLess((a.eval().model[0](x) - c.eval().model[0](x)).abs().max().item(), 1e-5)
        finally:
            adaptive.LOW, adaptive.HIGH = low, high

    def test_formula(self):
        """The layer against the sum over the nine patterns written out, one kernel per image."""
        m = self.sized(build(self.ARM)).double()
        first, x = m.model[0], picture(3, 96).double()
        with torch.no_grad():
            g, e, c = self.factors(x).clamp(-1, 1.5).exp(), shapes.patterns().view(3, 3, 3, 3), first.conv
            sizes = 1 + math.sqrt(512) * c.shape.view(-1, 3, 3)
            w = c.scale * torch.einsum("bi,bj,fij,fcyx,ijyx,ijpq->bfcpq", g[:, 0], g[:, 1], sizes, c.latent, e, e)
            self.assertLess((adaptive.kernels(c.weight, x) - w).abs().max().item(), 1e-12)
            want = torch.cat([torch.nn.functional.conv2d(x[i : i + 1], w[i], stride=2, padding=1) for i in range(3)])
            self.assertLess((first.respond(x) - want).abs().max().item(), 1e-12)
            self.assertGreater((g.log().abs() > 0.05).sum().item(), 3)  # the factors do something here
            self.assertEqual(first.respond(x).shape[2:], torch.Size((48, 48)))

    def test_target_is_learned(self):
        """Another middle is the same function with other sizes: there is no target to choose."""
        m = build(self.ARM).double()
        x, w, e = picture(3, 96).double(), m.model[0].conv.weight.detach(), shapes.patterns()
        low, high, middle = adaptive.LOW, adaptive.HIGH, adaptive.MIDDLE
        try:
            adaptive.LOW, adaptive.HIGH = -9.0, 9.0
            a = adaptive.kernels(w, x)
            adaptive.MIDDLE = (middle[0] + 0.3, middle[1] - 0.7)
            t = torch.tensor([0.0, 0.3, -0.7], dtype=torch.float64)
            other = ((w.flatten(2) @ e.T) * (-(t[:, None] + t[None])).exp().flatten() @ e).view_as(w)
            self.assertLess((adaptive.kernels(other, x) - a).abs().max().item(), 1e-12)
        finally:
            adaptive.LOW, adaptive.HIGH, adaptive.MIDDLE = low, high, middle

    def test_middle(self):
        """The two numbers belong to an ideal picture, spectrum 1 / f^2, halfway between no and one more bilinear interpolation."""
        n = 1500
        w = (torch.arange(n, dtype=torch.float64) + 0.5) / n * math.pi
        p = (1 / (w[:, None] ** 2 + w[None] ** 2)).sum(1)
        soft = 1 - (1 - w.cos()) / 3  # mean over the phase u of |1 - u + u e^iw|^2
        resp = [(4 * w.sin() + 2 * (2 * w).sin()) ** 2 / 10, 2 * w.sin() ** 2, (2 - 2 * w.cos()) ** 2 / 6]
        a, b = (torch.stack([(r * h * p).sum().log() / 2 for r in resp]) for h in (torch.ones_like(w), soft))
        for got, want in zip(((a + b) / 2 - ((a + b) / 2)[0])[1:].tolist(), adaptive.MIDDLE):
            self.assertAlmostEqual(got, want, places=2)

    def test_removes_blur(self):
        """What the filters answer to an image and to its blurred copy differs less than half as much as with fixed kernels; contrast changes nothing but the size."""
        m = self.sized(build(self.ARM)).double()
        first, x = m.model[0], picture(4, 256).double()
        soft = x
        for axis in (3, 2):
            soft = soft - 0.35 * (soft - binomial(soft, axis))
        with torch.no_grad():
            fixed = lambda v: torch.nn.functional.conv2d(v, first.conv.weight, stride=2, padding=1)
            gap = lambda f: (f(x)[..., 2:-2, 2:-2].square().mean((2, 3)) / f(soft)[..., 2:-2, 2:-2].square().mean((2, 3))).log().square().mean().sqrt().item()
            self.assertLess(gap(first.respond), 0.5 * gap(fixed))
            self.assertLess((first.respond(0.5 * x) / 0.5 - first.respond(x)).abs().max().item() / first.respond(x).abs().max().item(), 1e-2)

    def test_flat_image_and_limits(self):
        m = build(self.ARM).eval()
        for x in (torch.full((1, 3, 32, 32), 0.4), torch.zeros(1, 3, 32, 32), torch.rand(1, 3, 32, 32), (torch.arange(32) % 2).float().expand(1, 3, 32, 32)):
            f = adaptive.factors(x)
            self.assertTrue(torch.isfinite(f).all() and f.min() >= adaptive.LOW and f.max() <= adaptive.HIGH and f[:, :, 0].abs().max() == 0)
            with torch.no_grad():
                self.assertTrue(torch.isfinite(m.model[0](x)).all())
        self.assertGreater(adaptive.pattern_gains(torch.rand(2, 3, 32, 32).half()).dtype.itemsize, 2)  # energies never in FP16

    def test_same_in_training_and_inference(self):
        """No random numbers, no state, no gradient into the factors; each image on its own; the fused model is the same function."""
        m = self.sized(build(self.ARM))
        x, first = picture(3, SIZE), m.model[0]
        state = torch.get_rng_state()
        with torch.no_grad():
            a = m.train().model[0].respond(x)
            b = m.eval().model[0].respond(x)
            self.assertTrue(torch.equal(a, b) and torch.equal(torch.get_rng_state(), state))
            self.assertLess((first.respond(x[1:2]) - a[1:2]).abs().max().item(), 1e-5)
            before, layer = m(x)[0], first(x)
            r = copy.deepcopy(m).fuse(verbose=False)
            self.assertIs(type(r.model[0]), adaptive.AdaptiveShapesLayer)
            self.assertFalse(hasattr(r.model[0], "norm") or ShapesTest.shaped(r))
            self.assertLess((r.model[0](x) - layer).abs().max().item(), 1e-4)
            self.assertLess((r(x)[0][..., 4].amax(1) - before[..., 4].amax(1)).abs().max().item(), 1e-3)
        first.train().respond(x).square().sum().backward()
        self.assertTrue(first.conv.shape.grad.abs().sum(0).min() > 0)  # every pattern of the kernels learns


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
            full = dict(core.DEFAULTS, **cfg)
            # whitened layers keep their kernels in other coordinates: compare the plain kernels they stand for
            plain = core.sizewise.balance.merge(shapes.plain(whiten.plain(copy.deepcopy(m)))).state_dict()
            moved = ()
            if full.get("context"):
                moved += (f"model.{core.ENCODER}.",)
            if full.get("stem"):
                moved += ("model.1.", "model.2.", "model.4.blocks.0.")
            if full.get("start"):
                moved += ("model.4.", "model.5.blocks.0.branch2a.", "model.5.blocks.0.short.")
            if full.get("steps"):
                moved += tuple(f".{part}.{i}." for part in ("decoder.layers", "dec_bbox_head", "dec_score_head") for i in (1, 2))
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
        for cfg in ({}, dict(tail="recurrent", inside=True), dict(tail="recurrent", octave=(0.0, 0.0), inside=1.5), dict(tail="wide"), dict(tail="recurrent", context="all"), dict(tail="recurrent", fine="thrice"), dict(tail="recurrent", scene="answer"), dict(tail="recurrent", steps="shared"), dict(tail="recurrent", stem="crelu"), dict(start="loop"), dict(tail="narrow", start="loop"), dict(tail="recurrent", start="loop", fine="twice"), dict(neck="shared+detail"), dict(unknown=1), dict(tail="recurrent", octave=(0.0,)),
                    dict(tail="recurrent", octave=(0.0, float("nan"))), dict(tail="recurrent", octave=(0.0, 0.0, 0.0)), dict(tail="recurrent", sizes="learned"), dict(balance="backbone", sizes="fixed"), dict(balance="backbone", gain=(0.0, 1.0), sizes="learned"), dict(balance="backbone", adapt="first"), dict(balance="backbone", sizes="locked", adapt="first"), dict(balance="backbone", sizes="learned", adapt="all"), dict(balance="backbone", sizes="learned", adapt="first", octave=(0.0, 0.0)), dict(tail="recurrent", depth=(3, 3)), dict(tail="recurrent", depth=(1, 2, 2)),
                    dict(tail="recurrent", depth=(3.0, 3, 3)), dict(tail="narrow", depth=(3, 3, 3)), dict(balance="backbone", depth=(3, 3, 3)), dict(balance="backbone", gain=(0.0, 1.0), octave=(0.0, 0.0))):
            with self.assertRaises(ValueError):
                core.attach(native(), cfg)
        with self.assertRaises(TypeError):
            core.attach(build(ARMS["A1_Backbone"]), ARMS["A1_Backbone"])

    @unittest.skipUnless(os.environ.get("SCALELOOP_CUDA") == "1", "needs a free GPU")
    def test_cuda_precision(self):
        x = torch.rand(2, 3, SIZE, SIZE).cuda()
        for name in (*INSIDE, "FS_FullSharedNeck", "F_Full", "A1_Backbone", "FDN_FullDetailNorm", "FSN_ShapesDetailNorm", "FNN_FullNormOnly", "A1N_BackboneNormOnly", "FSA_ShapesAdaptive", "FSL_ShapesLocked", "FSQ_ShapesLockedEarly", "FNQ_FullNoEncoder", "FNQA_FineSceneOneLayer", "FNGD_FullDeeper", "A1NGD_BackboneDeeper"):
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
