"""CPU tests: patch geometry, dataset equivalence and transform records, init equivalence, gating, gradients.

python -m unittest ZoomQuery_Suite.tests.test_zoom -v
The dataset tests copy a few DUT train images to a temporary folder and are skipped if DUT is not found.
"""

import copy
import io
import random
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from UAV_Scratch_8_Suite.model import digest  # noqa: E402
from ultralytics.nn.tasks import RTDETRDetectionModel  # noqa: E402
from ZoomQuery_Suite import core, metrics  # noqa: E402
from ZoomQuery_Suite.specs import BASE, EXPERIMENTS, GENERATED  # noqa: E402
from ZoomQuery_Suite.tools.generate import materialize  # noqa: E402

IMG = 160


def native(seed=0):
    torch.manual_seed(seed)
    return RTDETRDetectionModel(str(BASE), nc=1, verbose=False)


def zoomed(seed=0, **cfg):
    m = native(seed)
    core.attach(m, dict(dict(imgsz=IMG, tau_px=None), **cfg), seed)
    return m


def batch(bs=2):
    torch.manual_seed(123)
    return dict(img=torch.rand(bs, 3, IMG, IMG), batch_idx=torch.tensor([0.0, 1.0, 1.0]), cls=torch.zeros(3, 1),
                bboxes=torch.tensor([[0.30, 0.40, 0.03, 0.02], [0.70, 0.20, 0.05, 0.04], [0.20, 0.80, 0.30, 0.25]]))


def set_native_ctx(bs=2, H=270, W=480):
    g = torch.Generator().manual_seed(5)
    images = [torch.randint(0, 256, (3, H, W), generator=g, dtype=torch.uint8) for _ in range(bs)]
    T = torch.tensor([[IMG / W, 0, 0], [0, IMG / H, 0], [0, 0, 1.0]]).expand(bs, 3, 3).contiguous()
    core.CTX.set(images, T, 255.0)


def loss_of(model, b, ctx=True, seed=7):
    model.train()
    if ctx:
        set_native_ctx(len(b["img"]))
    torch.manual_seed(seed)
    return model.loss(dict(b))


def dut_root():
    from UAV_Geometry_8Backbones_Suite.runtime import dataset_config

    try:
        return Path(dataset_config("DUT-Anti-UAV", ROOT / "dataset/DUT-Anti-UAV.yaml")["train"]).parent.parent
    except FileNotFoundError:
        return None


class TestZoomQuery(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        materialize(check=False)

    def test_generated_configs(self):
        cfgs = materialize(check=True)
        self.assertEqual(set(cfgs), set(EXPERIMENTS))
        for name, spec in EXPERIMENTS.items():
            self.assertEqual(spec["zoom"] is None, "zoomquery" not in cfgs[name], name)

    def test_same_native_initialization_as_e0(self):
        ref = digest(native(0))
        torch.manual_seed(0)
        m = RTDETRDetectionModel(str(GENERATED / "Z1_ZoomQuery.yaml"), nc=1, verbose=False)
        self.assertEqual(digest(m), ref)
        state = torch.random.get_rng_state()
        core.attach(m, m.yaml["zoomquery"], 0)
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()), "attach consumed global RNG")
        sd = m.state_dict()
        for k, v in native(0).state_dict().items():
            self.assertTrue(torch.equal(sd[k], v), k)
        self.assertTrue(any(k.endswith("zoom.proj.weight") for k in sd))

    def test_patches_follow_stretch_and_flip(self):
        H, W = 100, 200
        img = torch.zeros(3, H, W)
        img[:, 28:32, 148:152] = 1.0  # bright 4x4 square centred at (150, 30) native pixels
        D = torch.tensor([[640 / W, 0, 0], [0, 640 / H, 0], [0, 0, 1.0]])
        Fh = torch.tensor([[-1.0, 0, 640], [0, 1, 0], [0, 0, 1]])
        for T in (D, Fh @ D):
            c = T @ torch.tensor([150.0, 30.0, 1.0])
            win = torch.tensor([[c[0] - 12.8, c[1] - 12.8, c[0] + 12.8, c[1] + 12.8]])  # 4 native px each way
            p = core.sample_patches(img, torch.linalg.inv(T), win, 8)[0, 0]
            self.assertGreater(float(p[3:5, 3:5].mean()), 0.9)
            self.assertLess(float(p[0, 0]), 0.05)

    def test_init_equivalence_eval_and_loss(self):
        ref, zq = native(), zoomed()
        x = batch()["img"]
        ref.eval(), zq.eval()
        with torch.no_grad():
            y0 = ref(x)[0]
            set_native_ctx()
            y1 = zq(x)[0]
        self.assertTrue(torch.equal(y0, y1))
        st = core.take_stats(zq)
        self.assertGreater(st["match"], 0)
        self.assertEqual(st["skipped"], 0)
        l0, i0 = loss_of(ref, batch(), ctx=False)
        l1, i1 = loss_of(zq, batch())
        self.assertTrue(torch.equal(i0, i1), (i0, i1))
        st = core.take_stats(zq)
        self.assertGreater(st["dn"], 0)

    def test_gate_and_caps(self):
        zq = zoomed(tau_px=12.0, max_queries=3, max_dn=2)
        head = zq.model[-1]
        nq, n_dn = 10, 4
        sizes = torch.tensor([4, 6, 30, 5, 4, 5, 6, 30, 7, 8], dtype=torch.float32) / IMG  # px in the 160 input
        refer = torch.stack([torch.full((nq,), 0.5), torch.full((nq,), 0.5), sizes, sizes], -1)[None]
        output = torch.randn(1, nq, head.hidden_dim)
        gate, sel = head.select(output, refer, n_dn, head.zq_layer)
        self.assertEqual(sel[0, :n_dn].tolist(), [True, True, False, False])  # DN cap 2, the 30 px one excluded
        self.assertEqual(int(sel[0, n_dn:].sum()), 3)  # match cap 3
        self.assertFalse(bool(sel[0, 7]))  # 30 px query never zoomed
        self.assertLess(float(gate[0, 2]), 0.05)

    def test_zoom_learns(self):
        zq = zoomed()
        opt = torch.optim.AdamW([p for p in zq.parameters()], lr=1e-3)
        cnn0 = zq.model[-1].zoom.cnn[0][0].weight.detach().clone()
        for _ in range(2):
            total, _ = loss_of(zq, batch())
            opt.zero_grad()
            total.backward()
            opt.step()
        head = zq.model[-1]
        self.assertGreater(float(head.zoom.proj.weight.abs().sum()), 0)
        self.assertFalse(torch.equal(cnn0, head.zoom.cnn[0][0].weight))

    def test_no_context_is_native_and_counted(self):
        ref, zq = native(), zoomed()
        ref.eval(), zq.eval()
        core.CTX.clear()
        with torch.no_grad():
            self.assertTrue(torch.equal(ref(batch()["img"])[0], zq(batch()["img"])[0]))
        self.assertEqual(core.take_stats(zq)["skipped"], 1)

    def test_checkpoint_roundtrip(self):
        zq = zoomed()
        total, _ = loss_of(zq, batch())
        total.backward()
        with torch.no_grad():
            for p in zq.model[-1].zoom.parameters():
                p.add_(0.01 * torch.randn_like(p))
        buf = io.BytesIO()
        torch.save(dict(model=copy.deepcopy(zq)), buf)
        buf.seek(0)
        loaded = torch.load(buf, weights_only=False)["model"].float().eval()
        zq.eval()
        with torch.no_grad():
            set_native_ctx()
            a = zq(batch()["img"])[0]
            set_native_ctx()
            b = loaded(batch()["img"])[0]
        self.assertTrue(torch.equal(a, b))
        self.assertIsInstance(loaded.model[-1], core.ZoomDecoder)

    def test_metrics_perfect_and_bins(self):
        recs = [dict(gt=np.array([[0.5, 0.5, 0.01, 0.01]]), box=np.array([[0.5, 0.5, 0.01, 0.01], [0.2, 0.2, 0.1, 0.1]]),
                     score=np.array([0.9, 0.1])),
                dict(gt=np.array([[0.3, 0.3, 0.2, 0.2]]), box=np.array([[0.3, 0.3, 0.2, 0.2]]), score=np.array([0.8]))]
        self.assertGreater(float(metrics.evaluate(recs).mean()), 0.99)  # 101-point interpolation tops out at 0.995
        rows = metrics.scale_table(recs)
        self.assertEqual([r["n_gt"] for r in rows], [1, 0, 0, 0, 1, 2])

    def test_dataset_equivalence_and_transform(self):
        root = dut_root()
        if root is None:
            self.skipTest("DUT-Anti-UAV not found")
        from ultralytics.cfg import get_cfg
        from ultralytics.models.rtdetr.val import RTDETRDataset
        from UAV_Scratch_8_Suite.train_single_exp import recipe
        from ZoomQuery_Suite.data import ZoomDataset

        tmp = Path(tempfile.mkdtemp())
        try:
            (tmp / "images/train").mkdir(parents=True)
            (tmp / "labels/train").mkdir(parents=True)
            names = sorted((root / "images/train").iterdir())
            # far 1080p UAVs and near 720p ones
            picks = [p for p in names[::400]][:6]
            for p in picks:
                shutil.copy(p, tmp / "images/train" / p.name)
                shutil.copy(root / "labels/train" / (p.stem + ".txt"), tmp / "labels/train" / (p.stem + ".txt"))
            hyp = get_cfg(overrides=recipe())
            data = dict(names={0: "UAV"}, nc=1)
            kw = dict(img_path=str(tmp / "images/train"), imgsz=640, batch_size=8, augment=True, hyp=hyp, rect=False,
                      cache=None, prefix="", data=data)
            ref, zds = RTDETRDataset(**kw), ZoomDataset(**kw)
            from ZoomQuery_Suite.core import sample_patches

            flips = 0
            for s in range(12):
                i = s % len(picks)
                for d in (ref, zds):
                    random.seed(s), np.random.seed(s), torch.manual_seed(s)
                    out = d[i]
                    if d is ref:
                        r = out
                self.assertTrue(torch.equal(r["img"], out["img"]), "640 image differs from the native pipeline")
                self.assertTrue(torch.equal(r["bboxes"], out["bboxes"]))
                T = out["zq_T"].double()
                flips += int(T[0, 0] < 0)
                Hn, Wn = out["zq_native"].shape[1:]
                lab = np.loadtxt(tmp / "labels/train" / (picks[i].stem + ".txt"), ndmin=2)[:, 1:5]
                if len(out["bboxes"]) != len(lab):
                    continue  # an instance was dropped by the affine filter
                for g, b in zip(lab, out["bboxes"].numpy()):
                    x0, y0 = (g[0] - g[2] / 2) * Wn, (g[1] - g[3] / 2) * Hn
                    x1, y1 = (g[0] + g[2] / 2) * Wn, (g[1] + g[3] / 2) * Hn
                    pts = T @ torch.tensor([[x0, x1], [y0, y1], [1.0, 1.0]], dtype=torch.float64)
                    xa = sorted(pts[0].tolist())
                    ya = sorted(pts[1].tolist())
                    bx = [(b[0] - b[2] / 2) * 640, (b[0] + b[2] / 2) * 640]
                    by = [(b[1] - b[3] / 2) * 640, (b[1] + b[3] / 2) * 640]
                    inside = min(xa[0], ya[0]) > 1 and max(xa[1], ya[1]) < 639  # clipped boxes differ
                    if inside:
                        self.assertLess(max(abs(xa[0] - bx[0]), abs(xa[1] - bx[1]), abs(ya[0] - by[0]),
                                            abs(ya[1] - by[1])), 0.05)
                        # the same window looks the same in both sources (resolution aside)
                        win = torch.tensor([[bx[0] - 8, by[0] - 8, bx[1] + 8, by[1] + 8]], dtype=torch.float32)
                        pa = sample_patches(out["img"], torch.eye(3), win, 8, 255.0)
                        pn = sample_patches(out["zq_native"], torch.linalg.inv(T).float(), win, 8, 255.0)
                        self.assertLess(float((pa - pn).abs().mean()), 0.08)
            self.assertGreater(flips, 0, "no horizontal flip was exercised")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
