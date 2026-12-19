"""python -m unittest PhaseFDR_Suite.tests.test_stats -v   (CPU, synthetic predictions)"""

import copy
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from PhaseFDR_Suite import stats  # noqa: E402


def scene(n=80, seed=0, noise=0.06):
    r = np.random.default_rng(seed)
    gt = [np.c_[r.uniform(.2, .8, (k, 2)), r.uniform(.008, .05, (k, 2))] for k in r.integers(0, 3, n)]
    box = np.concatenate([r.uniform(.1, .9, (n, 300, 2)), r.uniform(.01, .05, (n, 300, 2))], -1)
    score = r.uniform(0, .3, (n, 300))
    for i, g in enumerate(gt):
        for k, t in enumerate(g):
            for d in range(2):  # a good box and a duplicate
                j = 10 * k + d
                box[i, j] = np.r_[t[:2] + r.normal(0, noise, 2) * t[2:], t[2:] * np.exp(r.normal(0, 2 * noise, 2))]
                score[i, j] = r.uniform(.3, 1) * (1 if d == 0 else .4)
    return box, score, gt


def slow_coco(box, score, gt):
    """Literal transcription of the pycocotools evaluateImg / accumulate loops for one class, no crowd, maxDets 300."""
    ap = []
    for th in np.linspace(.5, .95, 10):
        tp, sc = [], []
        for b, s, g in zip(box, score, gt):
            used = [False] * len(g)
            iou = stats.metrics.iou(g, b) if len(g) else None
            for d in sorted(range(len(b)), key=lambda q: -s[q]):
                best, m = min(th, 1 - 1e-10), -1
                for k in range(len(g)):
                    if used[k] or iou[k, d] < best:
                        continue
                    best, m = iou[k, d], k
                if m >= 0:
                    used[m] = True
                tp.append(m >= 0), sc.append(s[d])
        o = np.argsort(-np.array(sc), kind="mergesort")
        t = np.cumsum(np.array(tp)[o])
        rec, pr = t / sum(map(len, gt)), (t / np.arange(1, len(o) + 1)).tolist()
        for i in range(len(pr) - 1, 0, -1):
            pr[i - 1] = max(pr[i - 1], pr[i])
        q = np.zeros(101)
        for ri, pi in enumerate(np.searchsorted(rec, np.linspace(0, 1, 101), side="left")):
            if pi < len(pr):
                q[ri] = pr[pi]
        ap.append(q.mean())
    return 100 * np.array(ap)


class StatsTest(unittest.TestCase):
    def test_coco_rule(self):
        for seed in range(3):
            x = scene(40, seed)
            a, b = stats.coco(*x), slow_coco(*x)
            for k, v in (("ap50", b[0]), ("ap75", b[5]), ("ap", b.mean())):
                self.assertAlmostEqual(a[k], v, places=9)

    def test_exactly_300_boxes(self):
        box, score, gt = scene(4)
        stats.check_boxes(box, score)
        for bad in ((box[:, :299], score[:, :299]), (box, score[:, :299]), (np.where(box > .5, np.nan, box), score)):
            with self.assertRaises(ValueError):
                stats.check_boxes(*bad)

    def test_jitter_and_phase_average(self):
        r = np.random.default_rng(0)
        n = 400
        gt = [np.array([[.5, .5, .015, .015]]) for _ in range(n)]
        clean = np.zeros((n, 300, 4)) + np.array([.1, .1, .01, .01])
        clean[:, 0] = [.5, .5, .015, .015]
        score = np.full((n, 300), .001)
        score[:, 0] = .9
        noisy = lambda sd: clean * np.r_[1, 1, 1, 1] * np.exp(np.concatenate([np.zeros((n, 300, 2)), r.normal(0, sd, (n, 300, 2))], -1))
        sh = {0: (clean, score), 1: (noisy(.04), score), 2: (noisy(.04), score), 3: (noisy(.04), score), 8: (clean, score)}
        j = stats.jitter(sh, gt, (1, 2, 3, 8))
        self.assertAlmostEqual(j[1][0], .04, delta=.006)
        self.assertEqual(j[8], (0, 0, 0))
        base = {s: (noisy(.1), score) for s in range(4)}
        avg = stats.phase_average(base)
        e = lambda b: np.abs(np.log(b[:, 0, 2] / .015)).mean()
        self.assertEqual(avg.shape, (n, 300, 4))
        self.assertLess(e(avg), .65 * e(base[0][0]))

    def test_localization_and_background(self):
        box, score, gt = scene(200, 1, .12)
        err = np.abs(np.random.default_rng(0).normal(0, 1, score.shape))
        width = err.copy()
        for i, k, j, u, _ in stats.primary(box, score, gt):
            if j >= 0:
                width[i, j] = 1 - u  # a perfect uncertainty
        ap75 = stats.ultra(box, score, gt)["ap75"]
        l = stats.localization(box, score, gt, ap75, width)
        self.assertAlmostEqual(l["spearman_width_iou_error"], 1, places=6)
        self.assertGreater(l["gap75"], 0)
        self.assertNotIn("spearman_small", stats.localization(box, score, gt, ap75))
        seen = np.arange(200) < 100
        b = stats.background(box, score, gt, seen)
        box[150, 299], score[150, 299] = [.02, .02, .01, .01], .99
        self.assertEqual(stats.background(box, score, gt, seen)["bg_new"], b["bg_new"] + 1)

    def test_untrained_predictions(self):
        box, score, gt = scene(20)
        l = stats.localization(np.zeros_like(box) + [.01, .01, .01, .01], score, gt, 0.0, score)
        self.assertEqual(sorted(l), ["gap75", "inv75"])
        r = dict(ultra=dict(ap50=1, ap75=1, ap=1), coco=dict(ap50=1, ap75=1, ap=1), jitter={}, loc=l)
        for kw in (dict(psd=True), dict(fdr=True)):
            with self.assertRaises(ValueError):
                stats.judge([r, r], [r, r], "main", **kw)

    def test_registered_rules(self):
        ap = lambda v, d75=0., d50=0.: dict(ap=65 + v, ap75=74 + d75, ap50=94 + d50)
        mk = lambda v, d75=0., d50=0., jit=.04, size=.08, rho=.5, gap=6: dict(
            ultra=ap(v, d75, d50), coco=ap(v, d75, d50), jitter={s: (jit, jit, .1) for s in (1, 2, 3, 8)},
            loc=dict(size_err=size, gap75=gap, spearman_width_iou_error=rho))
        base = [mk(0), mk(.1)]
        good = [mk(.7, 1, 0, .02), mk(.7, 1, 0, .02)]
        self.assertEqual(stats.judge(base, good, "main", psd=True)["verdict"], "PASS")
        same_jitter = [mk(.7, 1), mk(.7, 1)]
        self.assertTrue(stats.judge(base, same_jitter, "main", psd=True)["verdict"].startswith("ACCURACY ONLY"))
        one_seed = [mk(1.6, 2, 0, .02), mk(.05, 1, 0, .02)]  # mean is high, seed 1 is negative
        self.assertEqual(stats.judge(base, one_seed, "main", psd=True)["verdict"], "FAIL")
        self.assertEqual(stats.judge(base, [mk(.7, 1, -.3, .02)] * 2, "main", psd=True)["verdict"], "FAIL")  # AP50
        stop = stats.judge(base, [mk(.15, 0, 0, .02), mk(.2, 0, 0, .02)], "main", psd=True)
        self.assertTrue(stop["stop_phase_direction"] and stop["verdict"] == "FAIL")
        trap = copy.deepcopy(good)  # gain only under the Ultralytics rule
        for r in trap:
            r["coco"] = ap(-.1)
        self.assertEqual(stats.judge(base, trap, "main", psd=True)["verdict"], "FAIL")
        fdr = [mk(.8, 1, 0, size=.07), mk(.8, 1, 0, size=.07)]
        self.assertEqual(stats.judge(base, fdr, "main", fdr=True)["verdict"], "PASS")
        self.assertEqual(stats.judge(fdr, [mk(1.1, 1, 0, size=.07, gap=5)] * 2, "lqe", fdr=True)["verdict"], "PASS")


class TopDownTest(unittest.TestCase):
    PAIRS = ["T-B s4", "T-B s5", "FLT-FL s4", "FLT-FL s5"]

    def judge(self, ap=(0, 0, 0, 0), ap75=0., ap50=0., big=0., coco=None):
        r = lambda v, a75, a50, b, c: dict(ultra=dict(ap=67 + v, ap75=76 + a75, ap50=94 + a50), coco=dict(ap=67 + c, ap75=76 + a75, ap50=94 + a50),
                                           by_size={"<16": 58., "16-64": 76., ">=64": 78. + b})
        return stats.judge_tdn([r(0, 0, 0, 0, 0)] * 4, [r(v, ap75, ap50, big, v if coco is None else coco) for v in ap], self.PAIRS)

    def test_rules(self):
        self.assertEqual(self.judge()["verdict"], "PASS")
        v = self.judge((.2, -.6, -.4, -.2))  # one bad pair is allowed, the mean counts
        self.assertAlmostEqual(v["mean"]["ap"], -.25)
        self.assertAlmostEqual(v["ap_standard_error"], np.std([.2, -.6, -.4, -.2], ddof=1) / 2)
        self.assertEqual(v["verdict"], "PASS")
        self.assertEqual(self.judge((-.4,) * 4)["verdict"], "FAIL")
        self.assertEqual(self.judge(coco=-.4)["verdict"], "FAIL")
        self.assertEqual(self.judge(ap75=-.9)["verdict"], "FAIL")
        self.assertEqual(self.judge(ap50=-.4)["verdict"], "FAIL")
        self.assertEqual(self.judge(big=-1.2)["verdict"], "PASS EXCEPT LARGE TARGETS")

    def test_by_size(self):
        gt = [np.array([[.5, .5, s / 640, s / 640]]) for s in (8, 8, 32, 100)]
        box = np.tile(np.array([.1, .1, .01, .01]), (4, 300, 1))
        score = np.full((4, 300), .01)
        for i in (0, 2, 3):  # image 1 is missed
            box[i, 0], score[i, 0] = gt[i][0], .9
        v = stats.by_size(box, score, gt)
        self.assertGreater(min(v["16-64"], v[">=64"]), 99)
        self.assertLess(v["<16"], 60)

    def test_evaluator_wiring(self):
        from PhaseFDR_Suite.specs import TDN_ROUNDS, members, run_name
        from PhaseFDR_Suite.tools import evaluate
        for rnd in TDN_ROUNDS:
            res = {}
            for n in members(rnd):
                tdn, seed = n.split("_")[0] in ("T", "PT", "FLT", "PFLT"), int(n[-1])
                m = dict(ap=60 + seed + .1 * tdn, ap75=70., ap50=90.)  # large seed effect: only same-seed pairs give +0.1
                res[run_name(n, "onewarp")] = dict(ultra=m, coco=m, by_size={">=64": 78.})
            v = evaluate.top_down(rnd, res, "onewarp", "best_e150")
            np.testing.assert_allclose(v["delta"]["ultra"]["ap"], [.1] * 4, atol=1e-9)
            self.assertEqual(v["verdict"], "PASS")
            self.assertEqual(evaluate.top_down(rnd, res, "onewarp", "best"), {})
            res.popitem()
            self.assertEqual(evaluate.top_down(rnd, res, "onewarp", "best_e150"), {})


class FactorialTest(unittest.TestCase):
    def setUp(self):
        import json
        raw = json.loads((Path(__file__).resolve().parents[1] / "round1_onewarp.json").read_text(encoding="utf-8"))
        self.prior = dict(B=[raw["B_Baseline_s0"], raw["B_Baseline_s1"]], P=[raw["P_PSD_s0"], raw["P_PSD_s1"]])

    @staticmethod
    def run_(v, d75=0., d50=0., jit=.033, size=.086, rho=None, coco=None):
        ap = lambda x: dict(ap=67 + x, ap75=76 + d75, ap50=94.5 + d50)
        loc = dict(size_err=size, gap75=5., **({} if rho is None else dict(spearman_width_iou_error=rho)))
        return dict(ultra=ap(v), coco=ap(v if coco is None else coco), jitter={s: (jit, jit, .1) for s in (1, 2, 3, 8)}, loc=loc)

    def new(self, psd=.6, fl=.7, inter=0., f=None, p=None):
        r, f, p = self.run_, dict(d75=1., size=.08, rho=.4, **(f or {})), dict(d75=1.2, jit=.012, **(p or {}))
        seed = (0, .3)  # a shared seed effect must cancel
        return dict(B=[r(s) for s in seed], P=[r(s + psd, **p) for s in seed], FL=[r(s + fl, **f) for s in seed],
                    PFL=[r(s + psd + fl + inter, **dict(f, d75=2.2, jit=.012)) for s in seed])

    def test_round1_is_the_recorded_verdict(self):
        d = stats.deltas(self.prior["B"], self.prior["P"])
        self.assertAlmostEqual(np.mean(d["ap"]), .502, places=3)
        self.assertAlmostEqual(np.mean(d["ap75"]), 1.138, places=3)
        np.testing.assert_allclose(stats.jitter_ratio(self.prior["B"], self.prior["P"]), [.7257032, .6965803], atol=1e-6)

    def test_effects_and_interaction(self):
        v = stats.judge_factorial(self.new(inter=-.2), self.prior)
        np.testing.assert_allclose(v["FDR+LQE"]["delta"]["ultra"]["ap"], [.7, .7, .5, .5], atol=1e-9)
        np.testing.assert_allclose(v["FDR+LQE"]["per_seed"], [.6, .6], atol=1e-9)
        np.testing.assert_allclose(v["PSD"]["delta"]["ultra"]["ap"], [.379, .625, .6, .6], atol=1e-3)
        np.testing.assert_allclose(v["PSD on top of FDR+LQE"]["mean"]["ap"], .4, atol=1e-9)
        self.assertAlmostEqual(v["interaction"]["ap"], -.2)
        self.assertEqual((v["FDR+LQE"]["verdict"], v["PSD"]["verdict"], v["keep"]), ("PASS", "PASS", "PFL"))

    def test_pairs_are_matched_by_seed(self):
        n = self.new()
        n["FL"], n["PFL"] = [self.run_(1.7, 1., size=.08, rho=.4), self.run_(0., 1., size=.08, rho=.4)], [self.run_(2.3, 2.2, size=.08, rho=.4), self.run_(.6, 2.2, size=.08, rho=.4)]
        v = stats.judge_factorial(n, self.prior)["FDR+LQE"]  # mean +0.70, but seed 3 is negative in both contexts
        np.testing.assert_allclose(v["per_seed"], [1.7, -.3], atol=1e-9)
        self.assertEqual(v["verdict"], "FAIL")

    def test_rules(self):
        j = lambda **k: stats.judge_factorial(self.new(**k), self.prior)
        self.assertEqual(j(fl=.4)["FDR+LQE"]["verdict"], "FAIL")
        self.assertEqual(j(fl=.4)["keep"], "P")
        self.assertEqual(j(psd=.1)["PSD"]["verdict"], "FAIL")
        self.assertEqual(j(psd=.1)["keep"], "FL")
        self.assertEqual(j(psd=.1, fl=.1)["keep"], "B")
        self.assertEqual(j(inter=-.7)["PSD"]["verdict"], "PASS")  # useful alone, but not on top of FDR+LQE
        n = self.new(inter=-.65)
        n["FL"] = [self.run_(s + 1.2, 1., size=.08, rho=.4) for s in (0, .3)]
        self.assertEqual(stats.judge_factorial(n, self.prior)["keep"], "FL")
        n = self.new()
        n["P"] = [self.run_(.6, 1.2, jit=.03), self.run_(.9, 1.2, jit=.03)]  # no jitter reduction
        self.assertTrue(stats.judge_factorial(n, self.prior)["PSD"]["verdict"].startswith("ACCURACY ONLY"))
        n["PFL"][0]["loc"]["spearman_width_iou_error"] = .1
        self.assertTrue(stats.judge_factorial(n, self.prior)["FDR+LQE"]["verdict"].startswith("ACCURACY ONLY"))
        n["B"][0]["jitter"] = {}
        with self.assertRaises(ValueError):
            stats.judge_factorial(n, self.prior)

    def test_evaluator_wiring(self):
        from PhaseFDR_Suite.specs import FACTORIAL_ARMS, run_name
        from PhaseFDR_Suite.tools import evaluate
        n, names = self.new(), dict(zip(("B", "P", "FL", "PFL"), FACTORIAL_ARMS))
        res = {run_name(f"{names[k]}_s{s}", "onewarp"): v[i] for k, v in n.items() for i, s in enumerate((2, 3))}
        self.assertEqual(evaluate.factorial(res, "onewarp", "best_e150")["keep"], "PFL")
        self.assertEqual(evaluate.factorial(res, "onewarp", "best"), {})  # never pooled with the e150 results of round 1
        res.popitem()
        self.assertEqual(evaluate.factorial(res, "onewarp", "best_e150"), {})


if __name__ == "__main__":
    unittest.main()
