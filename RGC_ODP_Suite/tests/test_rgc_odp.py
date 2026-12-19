"""Unit tests for RGC_ODP_Suite (CPU + CUDA):
python -m unittest RGC_ODP_Suite.tests.test_rgc_odp -v
"""

import copy
import pickle
import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from RGC_ODP_Suite import core, specs, stats  # noqa: E402
from ultralytics.nn.tasks import RTDETRDetectionModel  # noqa: E402
from ultralytics.utils import DEFAULT_CFG  # noqa: E402

SIZE = 256  # Divisible by 32 and S3(32)/S4(16) divisible by grid=8


def native(seed=0):
    torch.random.default_generator.manual_seed(seed)
    m = RTDETRDetectionModel(str(specs.BASE), nc=1, verbose=False)
    m.args = DEFAULT_CFG
    return m


def build(cfg, seed=0):
    m = native(seed)
    if cfg is not None:
        core.attach(m, cfg, seed=seed)
    return m


def make_batch(groups=(1, 2), device="cpu", size=SIZE):
    g = torch.Generator().manual_seed(11)
    n = sum(groups)
    if n > 0:
        box = torch.cat([torch.rand(n, 2, generator=g) * 0.6 + 0.2, torch.rand(n, 2, generator=g) * 0.04 + 0.015], dim=1)
        idx = torch.cat([torch.full((k,), i) for i, k in enumerate(groups)])
    else:
        box = torch.zeros((0, 4))
        idx = torch.zeros((0,))
    return dict(
        img=torch.rand(len(groups), 3, size, size, generator=g).to(device),
        cls=torch.zeros((n, 1)).to(device),
        bboxes=box.to(device),
        batch_idx=idx.float().to(device),
    )


class SpecsAndStatsTest(unittest.TestCase):
    def test_registry_and_resolution(self):
        self.assertEqual(len(specs.members("2x2")), 8)
        self.assertEqual(len(specs.members("2x2_s23")), 8)
        self.assertEqual(len(specs.members("bb")), 4)
        self.assertEqual(specs.resolve("RO_s0"), "RO_RGC_ODP_s0")
        self.assertEqual(specs.resolve("R_s2"), "R_RGC_s2")
        self.assertEqual(specs.resolve("O_s1"), "O_ODP_s1")
        self.assertEqual(specs.run_name("RO_RGC_ODP_s0", "onewarp", smoke=False), "RO_RGC_ODP_s0_onewarp_e200")
        self.assertEqual(specs.run_name("RO_RGC_ODP_s0", "native", smoke=True), "RO_RGC_ODP_s0_native_e2")

    def test_2x2_verdict_rules(self):
        def item(ap50, ap75, ap, m3_rank, bg_seen=20, bg_new=5, ortho=1e-4):
            return dict(
                ultra=dict(ap50=ap50, ap75=ap75, ap=ap),
                coco=dict(ap50=ap50 - 0.3, ap75=ap75 - 0.2, ap=ap - 0.15),
                repr=dict(M3=dict(eff_rank=m3_rank, dims_99=32, channels=256), max_ortho_cos=ortho),
                background=dict(bg_seen=bg_seen, bg_new=bg_new),
            )

        arms = dict(
            B=[item(95.0, 76.0, 67.0, 2.0, 20, 6), item(94.4, 75.6, 66.6, 2.2, 28, 8)],
            R=[item(95.3, 76.9, 67.6, 2.1, 15, 5), item(94.8, 76.5, 67.2, 2.3, 21, 6)],
            O=[item(95.1, 77.0, 67.6, 5.4, 19, 6), item(94.5, 76.6, 67.3, 5.8, 27, 7)],
            RO=[item(95.5, 77.6, 68.1, 6.2, 13, 4), item(95.0, 77.2, 67.8, 6.5, 18, 5)],
        )
        v = stats.judge_factorial_2x2(arms)
        self.assertEqual(v["RGC_main (R - B)"]["verdict"], "PASS")
        self.assertEqual(v["ODP_main (O - B)"]["verdict"], "PASS")
        self.assertEqual(v["Full_co_design (RO - B)"]["verdict"], "PASS")
        self.assertEqual(v["keep"], "RO_RGC_ODP")

        # If M3 rank does not lift, ODP must downgrade to ACCURACY ONLY (never claim unverified mechanism)
        arms_no_mech = copy.deepcopy(arms)
        for r in arms_no_mech["O"] + arms_no_mech["RO"]:
            r["repr"]["M3"]["eff_rank"] = 2.1
        v2 = stats.judge_factorial_2x2(arms_no_mech)
        self.assertEqual(v2["ODP_main (O - B)"]["verdict"], "ACCURACY ONLY")


class ArchitectureAndAlgebraTest(unittest.TestCase):
    def test_exact_native_equivalence_at_init_and_rng_isolation(self):
        b = make_batch((1, 1))
        m_base = native(0).eval()
        base_sd = m_base.state_dict()
        with torch.no_grad():
            y_base = m_base(b["img"])[0]
        m_base_tr = native(0).train()
        torch.manual_seed(99)
        loss_base = m_base_tr.loss(b)[0]

        for arm in ("R_RGC", "O_ODP", "RO_RGC_ODP"):
            cfg = specs.ARMS[arm]
            m = build(cfg, seed=0).eval()
            sd = m.state_dict()
            # Every single native parameter key must remain present and bit-identical
            self.assertTrue(set(base_sd).issubset(set(sd)), arm)
            for k, v in base_sd.items():
                self.assertTrue(torch.equal(sd[k], v), f"{arm} altered {k}")
            with torch.no_grad():
                y = m(b["img"])[0]
            self.assertTrue(torch.equal(y_base, y), f"{arm} init forward differs from native")

            # When coarse drop is 0, t=0 training loss is also bit-identical
            cfg_nodrop = dict(cfg, drop_y4=0.0, drop_x3=0.0)
            m_tr = build(cfg_nodrop, seed=0).train()
            torch.manual_seed(99)
            loss_cand = m_tr.loss(b)[0]
            self.assertTrue(torch.allclose(loss_base, loss_cand, atol=1e-6), f"{arm} init loss differs")

    def test_zero_remap_checkpoint_load_and_pickle_roundtrip(self):
        src = native(3).eval()
        dst = build(specs.ARMS["RO_RGC_ODP"], seed=0)
        missing, unexpected = dst.load_state_dict(src.state_dict(), strict=False)
        self.assertEqual(len(unexpected), 0)
        self.assertTrue(all(("rgc" in k or "s4_" in k or "odp_" in k) for k in missing))
        x = torch.rand(1, 3, SIZE, SIZE)
        dst.eval()
        with torch.no_grad():
            self.assertTrue(torch.equal(src(x)[0], dst(x)[0]))
        clone = pickle.loads(pickle.dumps(dst))
        self.assertEqual(clone.rgc_odp_cfg, dst.rgc_odp_cfg)

    def test_gram_schmidt_orthogonality_and_deploy_fuse_equivalence(self):
        e0_path = ROOT / "runs/uav_ablation/e0_baseline/seed0/weights/best.pt"
        m = build(specs.ARMS["RO_RGC_ODP"], seed=0)
        if e0_path.is_file():
            ck = torch.load(e0_path, map_location="cpu", weights_only=False)
            e0_sd = (ck.get("ema") or ck["model"]).float().state_dict()
            _, unexpected = m.load_state_dict(e0_sd, strict=False)
            self.assertEqual(len(unexpected), 0)

        # Activate all new branches with non-trivial weights
        with torch.no_grad():
            m.model[5].rgc.gamma.fill_(0.25)
            m.model[6].rgc.gamma.fill_(-0.30)
            m.model[8].s4_gamma.fill_(0.20)
            m.model[14].odp_alpha.fill_(0.35)
            m.model[19].odp_alpha.fill_(-0.40)

        m.eval()
        for idx in (14, 19):
            m.model[idx].odp_keep_diag = True

        x = torch.rand(2, 3, SIZE, SIZE)
        with torch.no_grad():
            y_unfused = m(x)[0]
            for idx in (14, 19):
                st = m.model[idx].odp_last_state
                hf, gf = st["h_sem"].float(), st["g_perp"].float()
                valid = (gf.norm(dim=1) > 1e-3) & (hf.norm(dim=1) > 1e-3)
                cos = ((gf * hf).sum(1).abs() / (gf.norm(dim=1) * hf.norm(dim=1) + 1e-8))[valid].max().item()
                self.assertLess(cos, 1e-3, f"Layer {idx} broke orthogonality before fuse: {cos}")
                m.model[idx].odp_keep_diag = False
                m.model[idx].odp_last_state = None

        mf = copy.deepcopy(m)
        mf.fuse(verbose=False)
        for idx in (14, 19):
            mf.model[idx].odp_keep_diag = True
        with torch.no_grad():
            y_fused = mf(x)[0]
            for idx in (14, 19):
                st = mf.model[idx].odp_last_state
                hf, gf = st["h_sem"].float(), st["g_perp"].float()
                valid = (gf.norm(dim=1) > 1e-3) & (hf.norm(dim=1) > 1e-3)
                cos_f = ((gf * hf).sum(1).abs() / (gf.norm(dim=1) * hf.norm(dim=1) + 1e-8))[valid].max().item()
                self.assertLess(cos_f, 1e-3, f"Layer {idx} broke orthogonality after fuse: {cos_f}")

        if e0_path.is_file():
            self.assertLess((y_unfused - y_fused).abs().max().item(), 5e-6)

    def test_two_step_gradient_flow_and_empty_targets(self):
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        m = build(specs.ARMS["RO_RGC_ODP"], seed=0).to(dev).train()
        opt = torch.optim.AdamW(m.parameters(), lr=1e-4)
        b = make_batch((1, 2), device=dev)

        for step in (1, 2):
            opt.zero_grad()
            loss = m.loss(b)[0]
            self.assertTrue(torch.isfinite(loss).all())
            loss.backward()
            bad = [k for k, p in m.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
            self.assertEqual(len(bad), 0)
            if step == 2:
                dead = [k for k, p in m.named_parameters() if p.requires_grad and (p.grad is None or p.grad.abs().max().item() == 0)]
                self.assertEqual(len(dead), 0, f"Dead parameters at step 2: {dead[:5]}")
            opt.step()

        # Empty-GT batch must also backprop cleanly without NaNs
        opt.zero_grad()
        b_empty = make_batch((0, 0), device=dev)
        loss_e = m.loss(b_empty)[0]
        self.assertTrue(torch.isfinite(loss_e).all())
        loss_e.backward()

        if dev == "cuda":
            mf = copy.deepcopy(m).eval()
            mf.fuse(verbose=False)
            mf = mf.half()
            with torch.no_grad():
                yh = mf(b["img"].half())[0]
            self.assertTrue(torch.isfinite(yh).all())


if __name__ == "__main__":
    unittest.main()
