"""python -m unittest MirrorPhase_Suite.tests.test_rules -v"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from MirrorPhase_Suite import core  # noqa: E402
from MirrorPhase_Suite.judge import judge  # noqa: E402
from MirrorPhase_Suite.specs import ARMS, EXPERIMENTS, ROUNDS, SEEDS, members, resolve, run_name  # noqa: E402
from MirrorPhase_Suite.tools import evaluate  # noqa: E402


def result(ap=67., ap75=76., ap50=94., big=78., coco=None, jit=.04):
    return dict(ultra=dict(ap=ap, ap75=ap75, ap50=ap50), coco=dict(ap=ap if coco is None else coco, ap75=ap75, ap50=ap50),
                by_size={">=64": big}, jitter={s: [jit, jit, .2] for s in (1, 2, 3, 8)})


class Rules(unittest.TestCase):
    def test_gain(self):
        c = [result(), result(66.)]
        v = lambda r, rule="gain": judge(c, r, rule)["verdict"]
        self.assertEqual(v([result(67.6, 77.), result(66.6, 77.)]), "PASS")
        self.assertEqual(v([result(67.6, 77., big=76.), result(66.6, 77., big=76.)]), "PASS EXCEPT LARGE TARGETS")
        self.assertEqual(v([result(67.6, 76.5), result(66.6, 76.5)]), "FAIL")  # AP75
        self.assertEqual(v([result(68.5, 77.), result(65.9, 77.)]), "FAIL")  # one seed negative
        self.assertEqual(v([result(67.6, 77., 93.8), result(66.6, 77., 93.8)]), "FAIL")  # AP50
        self.assertEqual(v([result(67.6, 77., coco=66.), result(66.6, 77., coco=65.)]), "FAIL")  # COCO rule disagrees
        self.assertEqual(v([result(67.3), result(66.3)], "better"), "PASS")
        self.assertEqual(v([result(67.1), result(66.1)], "better"), "FAIL")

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
                self.assertEqual(x["verdict"], "PASS")
            self.assertIn("DESCRIPTIVE", next(iter(evaluate.verdicts(r, res, "onewarp", "best").values()))["verdict"])
            res.pop(run_name(f"{arms[0]}_s{SEEDS[0]}", "onewarp"))
            self.assertLess(len(evaluate.verdicts(r, res, "onewarp", "best_e150")), len(pairs))


if __name__ == "__main__":
    unittest.main()
