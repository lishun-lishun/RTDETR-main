"""python -m unittest ScaleLoop_Suite.tests.test_pool -v   (Linux, no GPU, a few seconds)"""

import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ScaleLoop_Suite.tools import evaluate, pool, relay, remaining  # noqa: E402


@unittest.skipUnless(os.name == "posix", "The queue needs Linux")
class FinalModelTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.runs = Path(tmp.name).resolve() / "runs"
        self.final = self.runs / "final_model"
        old = {"DUT": (self.runs, ("B", "A2", "A3")), "Det-Fly": (self.runs / "Det-Fly", ("B",))}
        for k, v in dict(FINAL=self.final, OLD=old, FOLDER=self.runs / "ScaleLoop/relay_pool").items():
            p = mock.patch.object(pool, k, v)
            p.start()
            self.addCleanup(p.stop)
        for name, (top, arms) in old.items():
            for arm in arms:
                for s in pool.SEEDS:
                    self.finished(top / "ScaleLoop/round_main" / relay.Run(f"{arm}_s{s}", self.final / name).name, f"{name} {arm} {s}")
        self.relay = relay.Relay(self.final, ["4"], 3)
        self.relay.folder = pool.FOLDER
        self.relay._sets = {n: dict(out=str(self.final / n), data=f"{n}.yaml", images=10) for n in pool.PLAN}

    def finished(self, folder, text, done=True):
        (folder / "weights").mkdir(parents=True)
        (folder / "weights/last.pt").write_text(text)
        (folder / "recipe_check.json").write_text(json.dumps(dict(completed=done)))
        (folder / "results.csv").write_text("epoch,metrics/mAP50-95(B),metrics/mAP50(B)\n200,0.5,0.9\n")

    def call(self, f, *a):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), mock.patch.object(relay, "cards", lambda: {"4": ("x", 24000, 24000)}), mock.patch.object(relay, "programs", lambda: {"4": [1]}):
            return f(*a), out.getvalue()

    def check(self):
        return self.call(pool.check, self.relay, list(pool.PLAN["DUT"]), list(pool.SEEDS))

    def test_move(self):
        """20 of the 60 runs are there; afterwards they are in final_model, found at both places, and 40 are left to train."""
        (todo, wait), text = self.check()
        self.assertEqual((todo, wait), (40, 20))
        self.assertIn("一共 60 个：已经跑完 20 个（其中 20 个等待迁移", text)
        self.call(pool.move)
        (todo, wait), text = self.check()
        self.assertEqual((todo, wait), (40, 0))
        self.assertIn("一共 60 个：已经跑完 20 个，要跑 40 个", text)
        self.assertEqual(sorted(d.name for d in self.final.iterdir()), ["DUT", "Det-Fly"])
        self.assertEqual((len(list((self.final / "DUT").iterdir())), len(list((self.final / "Det-Fly").iterdir()))), (15, 5))
        for name, (top, arms) in pool.OLD.items():
            for arm in arms:
                for s in pool.SEEDS:
                    run = self.final / name / relay.Run(f"{arm}_s{s}", top).name
                    self.assertFalse(run.is_symlink())
                    self.assertEqual((run / "weights/last.pt").read_text(), f"{name} {arm} {s}")
                    before = relay.Run(f"{arm}_s{s}", top)  # what an older script sees
                    self.assertEqual((before.dir.parent, before.state(), before.dir.resolve()), (top / "ScaleLoop/round_main", "finished", run))
                    self.assertEqual(evaluate.Trained(f"{arm}_s{s}", self.final / name).dir, run)
        self.assertIn("之前已经移动过", self.call(pool.move)[1])  # once more: nothing changes
        self.assertEqual(remaining.held(self.runs), ([], []))

    def test_all_or_none(self):
        """One run that is missing, unfinished, training or there twice: nothing is moved."""
        name = relay.Run("A3_s7", self.final / "DUT").name
        old, new = self.runs / "ScaleLoop/round_main" / name, self.final / "DUT" / name

        def refused(word):
            with self.assertRaises(SystemExit), contextlib.redirect_stdout(io.StringIO()) as out:
                pool.move()
            self.assertIn(word, out.getvalue())
            self.assertEqual(sum(d.is_dir() and not d.is_symlink() for d in (self.runs / "ScaleLoop/round_main").iterdir()), count)
            self.assertFalse((self.final / "Det-Fly").exists())

        count = 15
        (old / "recipe_check.json").write_text('{"completed": false}')
        refused("没有跑完")
        (old / "recipe_check.json").write_text('{"completed": true}')
        with relay.run_lock(old.parent, name):
            refused("还在训练")
        self.finished(new, "another")
        refused("旧位置也还有一份")
        self.assertEqual((new / "weights/last.pt").read_text(), "another")
        new.rename(self.runs / "x")
        old.rename(self.runs / "y")
        count = 14
        refused("没有找到")

    def test_queue(self):
        """The queue has the 60 runs, no ablation on TIB-Net; every run is trained by this suite in the folder of its dataset."""
        arms = pool.PLAN["DUT"]
        self.relay.write_queue([f"{n}/{a}_s{s}" for a in arms for n in self.relay.sets if a in pool.PLAN[n] for s in pool.SEEDS])
        runs = self.relay.queue()
        self.assertEqual(len(runs), 60)
        self.assertEqual({n: sum(r.token.startswith(n + "/") for r in runs) for n in pool.PLAN}, {"Det-Fly": 25, "DUT": 25, "TIB-Net": 10})
        self.assertEqual({r.token.split("/")[1].split("_")[0] for r in runs if r.token.startswith("TIB")}, {"B", "FSNC"})
        for r in runs:
            name = r.token.split("/")[0]
            self.assertEqual((r.suite, r.project, r.dir, r.data), ("ScaleLoop", self.final / name, self.final / name / r.name, f"{name}.yaml"))
        run = next(r for r in runs if r.token == "TIB-Net/B_s6")
        cmd = self.relay.command(run, "4", False)[0]
        self.assertEqual(cmd[cmd.index("--project") + 1], str(self.final / "TIB-Net"))
        with relay.run_lock(run.project, run.name):  # started by hand: takes a place
            self.assertEqual(list(self.relay.others()), [run.key])


if __name__ == "__main__":
    unittest.main()
