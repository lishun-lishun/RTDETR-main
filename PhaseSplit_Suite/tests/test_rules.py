"""python -m unittest PhaseSplit_Suite.tests.test_rules -v"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from PhaseSplit_Suite import core  # noqa: E402
from PhaseSplit_Suite.judge import judge  # noqa: E402
from PhaseSplit_Suite.specs import ARMS, EXPERIMENTS, ROUNDS, SEEDS, members, resolve, run_name  # noqa: E402
from PhaseSplit_Suite.tools import evaluate  # noqa: E402


def result(ap=67., ap75=76., ap50=94., big=78., coco=None, jit=.04):
    return dict(ultra=dict(ap=ap, ap75=ap75, ap50=ap50), coco=dict(ap=ap if coco is None else coco, ap75=ap75, ap50=ap50),
                by_size={">=64": big}, jitter={s: [jit, jit, .2] for s in (1, 2, 3, 8)})


class Rules(unittest.TestCase):
    def test_gain(self):
        c = [result(), result(66.)]
        v = lambda r, rule="gain": judge(c, r, rule)["verdict"]
        self.assertEqual(v([result(67.6), result(66.6)]), "PASS")
        self.assertEqual(v([result(67.6, big=77.8), result(66.6, big=77.8)]), "PASS")
        self.assertEqual(v([result(67.6, big=77.6), result(66.6, big=77.6)]), "PASS EXCEPT LARGE TARGETS")
        self.assertEqual(v([result(67.4), result(66.4)]), "FAIL")  # below 0.5
        self.assertEqual(v([result(68.5), result(65.9)]), "FAIL")  # one seed negative
        self.assertEqual(v([result(67.6, coco=66.), result(66.6, coco=65.)]), "FAIL")  # COCO rule disagrees
        self.assertEqual(v([result(67.4), result(66.4)], "phase"), "PASS")
        self.assertEqual(v([result(67.2), result(66.2)], "phase"), "FAIL")

    def test_registry(self):
        for r, (arms, pairs) in ROUNDS.items():
            names = members(r)
            self.assertEqual(len(names), len(set(names)))
            self.assertLessEqual(len(names), 8)
            self.assertTrue(set(names) <= set(EXPERIMENTS))
            self.assertEqual([n[-1] for n in names[:len(arms)]], [str(SEEDS[0])] * len(arms))  # a same-seed batch per half
            self.assertTrue(all(a in arms and b in arms for a, b, _ in pairs))
        for a, c in ARMS.items():
            if c is not None:
                core.settings(c)
        short = [n.split("_")[0] + n[n.rindex("_s"):] for n in EXPERIMENTS]
        self.assertEqual(len(short), len(set(short)))
        self.assertEqual([resolve(t) for t in short], list(EXPERIMENTS))

    def test_evaluator_pairs_seeds(self):
        for r, (arms, pairs) in ROUNDS.items():
            res = {run_name(f"{a}_s{s}", "onewarp"): result(60 + s + i, 70 + s + i) for i, a in enumerate(arms) for s in SEEDS}
            v = evaluate.verdicts(r, res, "onewarp", "best_e150")
            self.assertEqual(len(v), len(pairs))
            for a, b, _ in pairs:
                x = v[f"{b} - {a}"]
                self.assertAlmostEqual(x["mean"]["ap"], arms.index(b) - arms.index(a))
                self.assertEqual(x["verdict"], "PASS" if x["mean"]["ap"] > 0 else "FAIL")
            self.assertIn("DESCRIPTIVE", next(iter(evaluate.verdicts(r, res, "onewarp", "best").values()))["verdict"])
            res.pop(run_name(f"{arms[0]}_s{SEEDS[0]}", "onewarp"))
            self.assertLess(len(evaluate.verdicts(r, res, "onewarp", "best_e150")), len(pairs))


if __name__ == "__main__":
    unittest.main()
