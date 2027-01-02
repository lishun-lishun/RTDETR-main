"""python -m unittest ScaleLoop_Suite.tests.test_base_fng -v   (no GPU, a few seconds)"""

import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ScaleLoop_Suite.tools import base_fng, relay, remaining  # noqa: E402

HEAD = "epoch, metrics/mAP50(B), metrics/mAP50-95(B)\n"


class RemainingTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.out, self.now = Path(self.tmp.name).resolve(), time.time()

    def run_folder(self, token, done, begin, last, resumed=()):
        """A run that began `begin` seconds ago (or went on then) and has ended its last epoch `last` seconds ago."""
        run = relay.Run(token, self.out).dir
        (run / "_data").mkdir(parents=True)
        (run / "_data/data.yaml").write_text("path: /data/Det-Fly/Det-Fly\n")
        (run / "args.yaml").write_text(yaml.safe_dump(dict(epochs=200, data=str(run / "_data/data.yaml"))))
        (run / "recipe_check.json").write_text(json.dumps(dict(completed=False, gpu="6", **({"resumed_after_epoch": list(resumed)} if resumed else {}))))
        os.utime(run / "recipe_check.json", (self.now - begin,) * 2)
        if done:
            (run / "results.csv").write_text(HEAD + "".join(f"{e + 1}, 0.9, 0.6\n" for e in range(done)))
            os.utime(run / "results.csv", (self.now - last,) * 2)
        return run

    def test_time_left(self):
        p = remaining.progress(self.run_folder("B_s6", 50, 10100, 100), self.now)
        self.assertEqual((p["name"], p["data"], p["gpu"], p["done"], p["epochs"]), ("B_s6", "Det-Fly", "6", 50, 200))
        self.assertAlmostEqual(p["each"], 200, delta=0.1)  # 10000 s for 50 epochs
        self.assertAlmostEqual(p["left"], 150 * 200 - 100, delta=1)

    def test_after_a_break_only_the_new_epochs_count(self):
        p = remaining.progress(self.run_folder("FNG_s6", 120, 6000, 0, resumed=(40, 100)), self.now)
        self.assertAlmostEqual(p["each"], 300, delta=0.1)  # 6000 s for the 20 epochs since the second break
        self.assertAlmostEqual(p["left"], 80 * 300, delta=1)
        self.assertIsNone(remaining.progress(self.run_folder("B_s7", 100, 60, 500, resumed=(100,)), self.now)["left"])

    def test_first_epoch(self):
        self.assertIsNone(remaining.progress(self.run_folder("B_s6", 0, 60, 0), self.now)["left"])

    def test_line_that_is_being_written(self):
        run = self.run_folder("B_s6", 3, 700, 100)
        with (run / "results.csv").open("a") as f:
            f.write("4, 0.9")
        self.assertEqual(remaining.progress(run, self.now)["done"], 3)

    def test_running_runs_and_the_queue(self):
        """Two places: 100 and 40 epochs left, two more runs wait."""
        runs = {t: self.run_folder(t, done, begin, 0) for t, done, begin in (("B_s6", 100, 10000), ("FNG_s6", 160, 16000))}
        idle = self.run_folder("A2_s6", 10, 1000, 0)
        folder = self.out / "ScaleLoop/relay_gpu6"
        r = relay.Relay(self.out)
        r.folder = folder
        r.write_queue(["B_s6", "FNG_s6", "B_s7", "FNG_s7"])
        jobs = {d.name: dict(token=t, exp=relay.Run(t, self.out).exp, gpu="6", pid=0) for t, d in runs.items()}
        (folder / "state.json").write_text(json.dumps(dict(slots={"6": 2}, jobs=jobs, failed=[])))
        names = {d.name for d in runs.values()} | {"relay"}
        for d in (*runs.values(), idle):
            (d.parent / f".{d.name}.lock").touch()
        (folder / ".relay.lock").touch()
        with mock.patch.object(relay, "locked", lambda parent, name: name in names), mock.patch.object(relay, "alive", lambda pid, word: True):
            found, relays = remaining.held(self.out)
            self.assertEqual((set(found), relays), (set(runs.values()), [folder]))
            waiting, end = remaining.queue(folder, {f: remaining.progress(f, self.now) for f in found})
        self.assertEqual([w.token for w in waiting], ["B_s7", "FNG_s7"])
        self.assertAlmostEqual(end, (100 + 200) * 100, delta=5)  # B_s7 follows FNG_s6 (40 + 200), FNG_s7 follows B_s6 (100 + 200)


    def test_queue_of_several_datasets(self):
        """The places are shared with the runs of others; an epoch takes as long as on the same dataset, or as its images."""
        mine, other = self.run_folder("A1NG_s6", 100, 10000, 0), self.run_folder("B_s6", 150, 15000, 0)  # 100 s per epoch
        for d in (mine, other):
            (d / "recipe_check.json").write_text(json.dumps(dict(gpu="6", train_images=5200)))
            os.utime(d / "recipe_check.json", (self.now - (10000 if d is mine else 15000),) * 2)
        folder = self.out / "ScaleLoop/relay_pool"
        r = relay.Relay(self.out)
        r.folder = folder
        r.write_queue(["DUT/A1NG_s6", "DUT/A1NG_s7", "Small/A1NG_s6"])
        (folder / "sets.json").write_text(json.dumps({"DUT": dict(out=str(self.out), data="a", images=5200), "Small": dict(out=str(self.out / "Small"), data="b", images=520)}))
        (folder / "state.json").write_text(json.dumps(dict(slots={"6": 2}, jobs={"DUT/" + mine.name: dict(token="DUT/A1NG_s6", exp="x", gpu="6", pid=0)}, failed=[])))
        names = {mine.name, other.name}
        with mock.patch.object(relay, "locked", lambda parent, name: name in names and "Small" not in str(parent)), mock.patch.object(relay, "alive", lambda pid, word: True):
            waiting, end = remaining.queue(folder, {d: remaining.progress(d, self.now) for d in (mine, other)})
        self.assertEqual([w.token for w in waiting], ["DUT/A1NG_s7", "Small/A1NG_s6"])
        self.assertAlmostEqual(end, (50 + 200) * 100, delta=5)  # DUT follows B_s6; the small one follows A1NG_s6 and ends earlier: (100 + 20) * 100


class DatasetTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve() / "RTDETR-main"
        self.root.mkdir()
        p = mock.patch.object(base_fng, "ROOT", self.root)
        p.start()
        self.addCleanup(p.stop)

    def make(self, folder, parts, layout="{kind}/{part}"):
        for part in parts:
            for kind, end in (("images", "jpg"), ("labels", "txt")):
                d = folder / layout.format(kind=kind, part=part)
                d.mkdir(parents=True, exist_ok=True)
                (d / f"1.{end}").write_text("0 0.5 0.5 0.1 0.1\n")

    def test_names_and_folders(self):
        folder = self.root.parent / "DET-Fly/Det-Fly"
        self.make(folder, ("train", "val", "test"))
        for given in ("Det-Fly", "det_fly", str(folder)):
            name, out, data = base_fng.dataset(given)
            self.assertEqual((name, out), ("Det-Fly", self.root / "runs/Det-Fly"))
            cfg = yaml.safe_load(data.read_text())
            self.assertEqual((Path(cfg["path"]), cfg["val"], cfg["test"]), (folder, "images/val", "images/test"))
        self.assertEqual(base_fng.dataset(str(data))[:2], ("Det-Fly", self.root / "runs/Det-Fly"))  # what the background process gets
        self.assertEqual(base_fng.dataset("DUT")[:2], ("DUT", self.root / "runs"))
        with self.assertRaises(SystemExit):
            base_fng.dataset("Nothing")

    def test_layouts(self):
        """The images of a part may be in images/train, train/images or train; the labels are where the trainer looks for them."""
        from ultralytics.data.utils import img2label_paths

        for i, (layout, train) in enumerate((("{kind}/{part}", "images/train"), ("{part}/{kind}", "train/images"), ("{part}", "train"))):
            folder = self.root.parent / f"set{i}" / "Det-Fly"
            self.make(folder, ("train", "val", "test"), layout)
            cfg = yaml.safe_load(base_fng.dataset(str(folder))[2].read_text())
            self.assertEqual((Path(cfg["path"]), cfg["train"], cfg["val"]), (folder, train, train.replace("train", "val")))
            image = folder / train / "1.jpg"
            self.assertTrue(base_fng.label(image).is_file())
            self.assertEqual(str(base_fng.label(image)), img2label_paths([str(image)])[0])

    def test_labels(self):
        file = self.root / "1.txt"
        for text, good in (("0 0.5 0.5 0.1 0.1\n", True), ("", True), ("1 0.5 0.5 0.1 0.1\n", False), ("0 320 200 14 9\n", False),
                           ("0 0.5 0.5 0.1\n", False), ("drone 0.5 0.5 0.1 0.1\n", False)):
            file.write_text(text)
            self.assertEqual(base_fng.wrong(file) is None, good, text)

    def test_without_val(self):
        folder = self.root.parent / "TIB-Net"
        self.make(folder, ("train", "test"))
        (folder / "images/val").mkdir()
        cfg = yaml.safe_load(base_fng.dataset("TIB-Net")[2].read_text())
        self.assertEqual((cfg["val"], cfg["test"]), ("images/test", "images/test"))


@unittest.skipUnless(os.name == "posix", "bash")
class ShapesScriptTest(unittest.TestCase):
    def call(self, *words, code="exit 0", script="run_shapes.sh", **env):
        """The commands that the script would run, taken down by a python that does nothing else."""
        import subprocess

        with tempfile.TemporaryDirectory() as d:
            fake = Path(d) / "python"
            fake.write_text(f'#!/usr/bin/env bash\necho "$@" >> {d}/calls\necho "output $5"\n{code}\n')
            fake.chmod(0o755)
            p = subprocess.run(["bash", str(ROOT / "ScaleLoop_Suite" / script), *words], capture_output=True, text=True, encoding="utf-8",
                               env=dict(os.environ, PATH=f"{d}:{os.environ['PATH']}", **env))
            calls = Path(d) / "calls"
            return p.returncode, p.stdout, [c.split()[1:] for c in calls.read_text().splitlines()] if calls.exists() else []

    def test_six_experiments_one_per_card(self):
        seen = {}
        for batch, many in (("1", 4), ("2", 2)):
            code, text, calls = self.call(batch)
            self.assertEqual((code, len(calls)), (0, many))
            for do, _, data, _, gpu, _, seed, _, arm in calls:
                self.assertEqual((do, seed), ("start", "6"))
                self.assertIn(arm, base_fng.ARMS)
                relay.Run(f"{arm}_s{seed}", ROOT / "runs")  # the experiment exists
                self.assertNotIn(gpu, seen)
                seen[gpu] = arm, data
        self.assertEqual(seen, {"0:1": ("FSL", "DUT"), "1:1": ("FSL", "TIB-Net"), "2:1": ("FSL", "Det-Fly"),
                                "3:1": ("FSN", "DUT"), "4:1": ("FSN", "TIB-Net"), "5:1": ("FSN", "Det-Fly")})

    def test_other_words(self):
        self.assertEqual({c[0] for c in self.call("2", "stop")[2]}, {"stop"})
        self.assertEqual(self.call()[::2], (2, []))
        code, text, calls = self.call("1", "check", code='[ "$4" = TIB-Net ] && exit 1 || exit 0')
        self.assertEqual((code, len(calls)), (1, 4))  # one dataset is missing: the other runs are not held up
        self.assertEqual(text.count("没有成功"), 1)

    def test_five_seeds_on_three_datasets(self):
        """Every dataset gets the seeds 6-10 once, all runs fit at the same time, no card has more than two, no two relays share a folder."""
        runs, load, folders = [], {}, set()
        for batch, allowed in (("1", "0123"), ("2", "4567")):
            code, text, calls = self.call(batch, script="run_seeds.sh")
            self.assertEqual((code, len(calls)), (0, 3))
            for do, _, data, _, gpu, _, seeds, _, arm in calls:
                self.assertEqual((do, arm), ("start", "FSA"))
                slots = relay.places(gpu)
                self.assertTrue(set(slots) <= set(allowed))
                self.assertEqual(sum(slots.values()), len(seeds.split(",")))
                folders.add((data, tuple(slots)))
                for g, n in slots.items():
                    load[g] = load.get(g, 0) + n
                for s in seeds.split(","):
                    relay.Run(f"{arm}_s{s}", ROOT / "runs")
                    runs.append((data, int(s)))
        self.assertEqual(sorted(runs), sorted((d, s) for d in ("DUT", "TIB-Net", "Det-Fly") for s in range(6, 11)))
        self.assertEqual((set(load), max(load.values()), len(folders)), (set("01234567"), 2, 6))
        self.assertEqual({c[-1] for c in self.call("1", script="run_seeds.sh", ARM="FNN")[2]}, {"FNN"})
        self.assertEqual({c[0] for c in self.call("2", "stop", script="run_seeds.sh")[2]}, {"stop"})
        self.assertEqual(self.call(script="run_seeds.sh")[::2], (2, []))


if __name__ == "__main__":
    unittest.main()
