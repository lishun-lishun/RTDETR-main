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


if __name__ == "__main__":
    unittest.main()
