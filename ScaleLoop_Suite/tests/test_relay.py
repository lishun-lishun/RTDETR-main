"""python -m unittest ScaleLoop_Suite.tests.test_relay -v   (Linux, no GPU, about 20 s)

A stand-in for the trainer takes the same lock and writes the same files; the relay itself is the real one."""

import contextlib
import io
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ScaleLoop_Suite.tools import relay  # noqa: E402

EPOCHS = 6
TRAINER = f"""
import json, os, sys, time
from pathlib import Path
sys.path.insert(0, {str(ROOT)!r})
from UAV_Geometry_8Backbones_Suite.train_single_exp import run_lock
out, run, resume = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3] == "True"
gpu, crash = os.environ["CUDA_VISIBLE_DEVICES"], out / ("crash_" + run.name)
plan = json.loads(crash.read_text()) if crash.exists() else []
with run_lock(run.parent, run.name):
    table, audit, last = run / "results.csv", run / "recipe_check.json", run / "weights/last.pt"
    if resume:
        done = int(last.read_text())
    else:
        run.mkdir()
        done = 0
        table.write_text("epoch\\n")
        last.parent.mkdir()
    def note(what):
        with (out / "events").open("a") as f:
            f.write(json.dumps([time.time(), what, run.name, gpu, done]) + "\\n")
    note("+")
    audit.write_text(json.dumps(dict(completed=False, gpu=gpu)))
    at = plan.pop(0) if plan else None
    crash.write_text(json.dumps(plan))
    while done < {EPOCHS}:
        time.sleep(float(os.environ.get("EPOCH_TIME", 0.15)))
        if at is not None and at < 0 and done == -at:
            note("x")
            time.sleep(1000)
        if done == at:
            note("x")
            print("RuntimeError: made up")
            os._exit(1)
        done += 1
        with table.open("a") as f:
            f.write(str(done) + "\\n")
        last.write_text(str(done))
    audit.write_text(json.dumps(dict(completed=True, gpu=gpu)))
    note("-")
"""


class Fake(relay.Relay):
    def command(self, run, gpu, resume):
        run.project.mkdir(parents=True, exist_ok=True)
        return [sys.executable, "-c", TRAINER, str(self.out), str(run.dir), str(resume)], {}


def serve(out, per_gpu=2):
    relay.REST = 0
    Fake(Path(out), ["4", "5", "6"], per_gpu, poll=0.05, stagger=0.02).serve()


@unittest.skipUnless(os.name == "posix", "The relay needs Linux")
class RelayTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.out = Path(self.tmp.name)
        self.relay = Fake(self.out, ["4", "5", "6"], 2)
        self.log = io.StringIO()

    def events(self):
        f = self.out / "events"
        return [json.loads(x) for x in f.read_text().splitlines()] if f.exists() else []

    def tearDown(self):
        self.assertNotIn("[ERROR]", self.log.getvalue())

    def token(self, name):
        arm, seed = name.split("_native")[0].rsplit("_s", 1)
        return f"{arm.split('_')[0]}_s{seed}"

    def check_places(self, per_gpu=2):
        """Never more than `per_gpu` at a time on a card, never one run twice at a time."""
        on = {}
        for _, what, name, gpu, _ in sorted(self.events()):
            if what == "+":
                self.assertNotIn(name, on)
                on[name] = gpu
                self.assertLessEqual(sum(g == gpu for g in on.values()), per_gpu)
            else:
                del on[name]
        self.assertFalse(on)

    def background(self):
        code = f"import sys; sys.path.insert(0, {str(ROOT)!r}); from ScaleLoop_Suite.tests import test_relay; test_relay.serve({str(self.out)!r})  # relay.py"
        p = subprocess.Popen([sys.executable, "-c", code], cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                             env=dict(os.environ, EPOCH_TIME="0.4"))
        self.addCleanup(p.stdout.close)
        self.addCleanup(p.kill)
        return p

    def wait_for(self, condition, seconds=20):
        end = time.time() + seconds
        while not condition():
            self.assertLess(time.time(), end)
            time.sleep(0.05)

    def test_own_number_per_card(self):
        slots = {"4": 1, "5": 2, "6": 2}
        self.relay.write_queue([f"{a}_s{s}" for s in (8, 9) for a in ("B", "A1", "A2", "A3", "FS")])
        with contextlib.redirect_stdout(self.log):
            serve(self.out, slots)
        on, most = {}, {}
        for _, what, name, gpu, _ in sorted(self.events()):
            on.setdefault(gpu, set())
            on[gpu].add(name) if what == "+" else on[gpu].remove(name)
            most[gpu] = max(most.get(gpu, 0), len(on[gpu]))
        self.assertEqual(most, slots)
        self.assertEqual(sum(e[1] == "-" for e in self.events()), 10)
        state = relay.read(self.relay.folder / "state.json")
        self.assertEqual(relay.show(relay.slots_of(state)), "4:1,5:2,6:2")
        self.assertEqual(relay.show(relay.slots_of(dict(gpus=["4", "5"], per_gpu=2))), "4:2,5:2")

    def test_default_queue(self):
        tokens = relay.DEFAULT.split()
        want = {"B_s12", "QG_s12"} | {f"{a}_s{s}" for a in ("A1", "A2", "A3", "FS") for s in (8, 9, 10, 11, 12)}
        self.assertEqual((len(tokens), set(tokens)), (22, want))
        runs = {t: relay.Run(t, self.out) for t in tokens}
        self.assertEqual(runs["QG_s12"].dir, self.out / "BalanceConv/round_main/QG_Balance_DetailGain_s12_native_e200")
        self.assertEqual(runs["FS_s8"].dir, self.out / "ScaleLoop/round_main/FS_FullSharedNeck_s8_native_e200")

    def test_folder_of_the_baseline(self):
        """A new B goes to ScaleLoop, one that is there already stays where it is."""
        name = "B_Baseline_s12_native_e200"
        self.assertEqual(relay.Run("B_s12", self.out).dir, self.out / "ScaleLoop/round_main" / name)
        (self.out / "BalanceConv/round_main" / name).mkdir(parents=True)
        r = relay.Run("B_s12", self.out)
        self.assertEqual((r.suite, r.dir, r.project), ("BalanceConv", self.out / "BalanceConv/round_main" / name, self.out / "BalanceConv/round_main"))
        self.assertEqual(relay.Run("B_s6", self.out).suite, "ScaleLoop")

    def test_places(self):
        self.assertEqual(relay.places("4,5:1", 2), {"4": 2, "5": 1})
        for bad in ("", "4,4", "4:0", "a", "4:x"):
            self.assertEqual(relay.places(bad), {})

    def test_ablation_queue(self):
        """30 runs; the finished ones are not trained again, an older queue is kept, runs that were added stay."""
        from ScaleLoop_Suite.tools import ablation

        self.assertEqual((len(ablation.TOKENS), len(set(ablation.TOKENS))), (30, 30))
        there = ["B_s8", "B_s9", "B_s10", "A2_s8", "A3_s8", "A3_s9", "A3_s10", "FNG_s9"]
        for t in there:
            d = relay.Run(t, self.out).dir
            d = self.out / "BalanceConv/round_main" / d.name if t[0] == "B" else d
            d.mkdir(parents=True)
            (d / "recipe_check.json").write_text('{"completed": true}')
        self.relay.write_queue(["FS_s12", "QG_s12"])
        with contextlib.redirect_stdout(self.log):
            ablation.prepare(self.relay)
            self.assertEqual([r.token for r in self.relay.queue()], ablation.TOKENS)
            relay.edit(self.relay, add=["FS_s8"])
            ablation.prepare(self.relay)
            self.assertEqual([r.token for r in self.relay.queue()], ablation.TOKENS + ["FS_s8"])
            relay.edit(self.relay, drop=["FS_s8"])
            serve(self.out)
            ablation.table(self.out)
        self.assertEqual(len(list(self.relay.folder.glob("queue_before_*.txt"))), 1)
        self.check_places()
        done = sorted(self.token(e[2]) for e in self.events() if e[1] == "-")
        self.assertEqual(done, sorted(set(ablation.TOKENS) - set(there)))
        self.assertTrue(all((self.out / "ScaleLoop/round_main" / e[2]).is_dir() for e in self.events()))
        self.assertIn("30 of 30 finished", self.log.getvalue())

    def test_commands(self):
        r = relay.Relay(self.out, ["4"], 2, Path("d.yaml"))
        for token, resume, words in (("B_s12", False, ("ScaleLoop_Suite", "train_one.py", "B_Baseline_s12", "--execute")),
                                     ("QG_s12", True, ("resume.py", "--one", "QG_Balance_DetailGain_s12")),
                                     ("FS_s8", False, ("ScaleLoop_Suite", "train_one.py", "--execute")),
                                     ("FS_s8", True, ("ScaleLoop_Suite", "train_one.py", "--resume", "--execute"))):
            line = " ".join(r.command(relay.Run(token, self.out), "4", resume)[0])
            self.assertTrue(all(w in line for w in words) and ("--resume" in line) == (resume and token == "FS_s8"), line)

    def test_the_next_one_starts_when_one_ends(self):
        tokens = relay.DEFAULT.split()
        self.relay.write_queue(tokens)
        with contextlib.redirect_stdout(self.log):
            serve(self.out)
        ev = sorted(self.events())
        self.check_places()
        self.assertEqual(sorted(self.token(e[2]) for e in ev if e[1] == "-"), sorted(tokens))
        starts = [line.split()[3] for line in self.log.getvalue().splitlines() if "[START]" in line]
        self.assertEqual(starts, tokens)  # in the order of the queue
        ends = [e[0] for e in ev if e[1] == "-"]
        for k, e in enumerate([e for e in ev if e[1] == "+"][6:]):
            self.assertLess(e[0] - ends[k], 3)  # the seventh starts right after the first end, and so on
        self.assertIn("all runs of the queue are finished", self.log.getvalue())

    def test_failures(self):
        self.relay.write_queue(["FS_s8", "A2_s8", "A3_s8", "B_s12", "QG_s12", "FS_s9", "FS_s10", "A3_s9"])
        name = lambda t: relay.Run(t, self.out).name
        (self.out / f"crash_{name('FS_s8')}").write_text("[3]")  # once, after its third epoch
        (self.out / f"crash_{name('A2_s8')}").write_text("[0, 0, 0, 0]")  # always, before there is a checkpoint
        (self.out / f"crash_{name('A3_s8')}").write_text("[2, 3, 4, 5]")  # four times, but it gets one epoch further every time
        with contextlib.redirect_stdout(self.log):
            serve(self.out)
        text = self.log.getvalue()
        self.check_places()
        starts = {t: [e[4] for e in sorted(self.events()) if e[1] == "+" and e[2] == name(t)] for t in ("FS_s8", "A2_s8", "A3_s8")}
        self.assertEqual(starts, {"FS_s8": [0, 3], "A2_s8": [0, 0, 0], "A3_s8": [0, 2, 3, 4, 5]})
        self.assertEqual({self.token(e[2]) for e in self.events() if e[1] == "-"}, {"FS_s8", "A3_s8", "B_s12", "QG_s12", "FS_s9", "FS_s10", "A3_s9"})
        self.assertIn("[GIVEN UP] A2_s8", text)
        self.assertIn("RuntimeError: made up", text)
        self.assertEqual(len(list((self.out / "ScaleLoop/round_main/_broken").iterdir())), 2)  # nothing is deleted

    def test_a_stuck_run(self):
        self.addCleanup(setattr, relay, "STUCK", relay.STUCK)
        relay.STUCK = 2
        self.relay.write_queue(["FS_s8", "B_s12"])
        name = relay.Run("FS_s8", self.out).name
        (self.out / f"crash_{name}").write_text("[-3]")  # hangs after its third epoch
        with contextlib.redirect_stdout(self.log):
            serve(self.out)
        self.assertEqual(self.log.getvalue().count("[STUCK]"), 1)
        self.assertEqual([e[4] for e in sorted(self.events()) if e[1] == "+" and e[2] == name], [0, 3])  # went on after epoch 3
        self.assertEqual(sum(e[1] == "-" for e in self.events()), 2)

    def test_rest_after_a_quick_failure(self):
        r = self.relay
        old, relay.REST = relay.REST, 600
        self.addCleanup(setattr, relay, "REST", old)
        r.write_queue(["FS_s8"])
        with contextlib.redirect_stdout(self.log):
            for k, want in enumerate((600, 1200, 2400)):
                (self.out / "log").write_text("CUDA out of memory\n")
                r.jobs["FS_FullSharedNeck_s8_native_e200"] = dict(token="FS_s8", exp="FS_FullSharedNeck_s8", gpu="4", pid=0, log=str(self.out / "log"),
                                                                  began=time.time(), epoch=0)
                r.ended("FS_FullSharedNeck_s8_native_e200", 1)
                self.assertAlmostEqual(r.rest["4"] - time.time(), want, delta=5)
                self.assertEqual(r.place({}), "5")  # the others go on
        self.assertIn("FS_FullSharedNeck_s8_native_e200", r.failed)

    def test_restart_of_the_relay(self):
        self.relay.write_queue(["FS_s8", "A2_s8", "A3_s8", "B_s12", "QG_s12", "FS_s9", "FS_s10"])
        p = self.background()
        self.wait_for(lambda: sum(e[1] == "+" for e in self.events()) == 6)
        p.send_signal(signal.SIGKILL)
        p.wait()
        text = self.background().communicate(timeout=30)[0]
        self.assertNotIn("[ERROR]", text)
        self.assertIn("still running", text)
        self.assertIn("all runs of the queue are finished", text)
        self.check_places()
        self.assertEqual(sum(e[1] == "+" for e in self.events()), 7)  # nothing was started twice

    def test_stop_and_start(self):
        self.relay.write_queue(["FS_s8", "B_s12"])
        p = self.background()
        self.wait_for(lambda: len(self.relay.queue()) == 2 and all(r.epoch() >= 2 for r in self.relay.queue()))
        with contextlib.redirect_stdout(self.log):
            relay.stop(self.relay, True)
        p.wait()
        time.sleep(0.5)
        epochs = [r.epoch() for r in self.relay.queue()]
        self.assertTrue(all(2 <= e < EPOCHS for e in epochs), epochs)
        self.assertEqual(self.log.getvalue().count("[STOPPED]"), 3)
        self.assertIn("all runs of the queue are finished", self.background().communicate(timeout=30)[0])
        starts = [e[4] for e in sorted(self.events()) if e[1] == "+"]
        self.assertEqual(starts[:2], [0, 0])
        self.assertTrue(all(s >= 2 for s in starts[2:]) and len(starts) == 4)  # both went on where they had stopped

    def test_add_and_drop(self):
        self.relay.write_queue(["FS_s8", "B_s12", "A2_s8"])
        p = self.background()
        self.wait_for(lambda: sum(e[1] == "+" for e in self.events()) == 3)
        with contextlib.redirect_stdout(self.log):
            relay.edit(self.relay, add=["A1_s8", "FS_s8"])
            relay.edit(self.relay, drop=["A2_s8"])
        text = p.communicate(timeout=30)[0]
        self.assertIn("[DROPPED] A2_s8", text)
        self.assertEqual({self.token(e[2]) for e in self.events() if e[1] == "-"}, {"FS_s8", "B_s12", "A1_s8"})
        self.assertEqual(sum(e[1] == "+" for e in self.events()), 4)

    def test_runs_that_somebody_else_has_started(self):
        run = relay.Run("FS_s8", self.out)
        other = relay.Run("A1_s8", self.out)  # not in the queue at all
        self.relay.write_queue(["FS_s8", "B_s12", "QG_s12", "A3_s8", "A3_s9", "FS_s9", "FS_s10"])
        run.project.mkdir(parents=True)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="4", EPOCH_TIME="0.5")
        ps = [subprocess.Popen([sys.executable, "-c", TRAINER, str(self.out), str(r.dir), "False"], env=env) for r in (run, other)]
        self.wait_for(lambda: len(self.events()) == 2)
        time.sleep(0.2)
        with contextlib.redirect_stdout(self.log):
            relay.overview(self.relay)
            serve(self.out)
        for p in ps:
            p.wait()
        self.assertEqual(self.log.getvalue().count("not started by the relay"), 2)
        self.check_places()
        self.assertEqual(sum(e[1] == "+" and e[2] == run.name for e in self.events()), 1)
        self.assertEqual(sum(e[1] == "-" for e in self.events()), 8)

    def test_several_datasets(self):
        """One queue for two datasets with the same runs; a program of somebody else takes one of the three places on card 4."""
        r, tokens = self.relay, [f"{d}/{t}" for t in ("FSNC_s6", "FSNC_s7", "A1C_s6", "A1C_s7", "A1C_s8", "A1C_s9") for d in ("DUT", "TIB-Net")]
        tops = {"DUT": self.out, "TIB-Net": self.out / "TIB-Net"}
        r.write_queue(tokens)
        (r.folder / "sets.json").write_text(json.dumps({d: dict(out=str(t), data=f"{d}.yaml", images=10) for d, t in tops.items()}))
        self.assertEqual([(x.token, x.data) for x in r.queue()], [(t, t.split("/")[0] + ".yaml") for t in tokens])
        self.assertIn(" --data TIB-Net.yaml ", " ".join(relay.Relay.command(r, r.queue()[1], "4", False)[0]))
        found, most = {"4": [os.getpid()], "5": [], "6": []}, {}

        def programs():  # the real one lists the runs of the relay as well
            return {g: [*p, *(j["pid"] for j in running.jobs.values() if j["gpu"] == g)] for g, p in found.items()}

        running = Fake(self.out, ["4", "5", "6"], 3, poll=0.05, stagger=0.02)
        self.addCleanup(setattr, relay, "programs", relay.programs)
        relay.programs = programs
        launch = running.launch

        def count(run, gpu):
            launch(run, gpu)
            most[gpu] = max(most.get(gpu, 0), sum(j["gpu"] == gpu for j in running.jobs.values()))

        running.launch = count
        with contextlib.redirect_stdout(self.log):
            running.serve()
        self.assertEqual(most, {"4": 2, "5": 3, "6": 3})
        self.assertEqual(len([e for e in self.events() if e[1] == "-"]), len(tokens))
        self.assertTrue(all(x.state() == "finished" and x.dir.is_relative_to(tops[x.token.split("/")[0]]) for x in r.queue()))
        starts = [line.split()[3] for line in self.log.getvalue().splitlines() if "[START]" in line]
        self.assertEqual(starts, tokens)

    def test_overview(self):
        self.relay.write_queue(relay.DEFAULT.split() + ["nonsense"])
        with contextlib.redirect_stdout(self.log):
            waiting = relay.overview(self.relay)
        text = self.log.getvalue()
        self.assertEqual(len(waiting), 22)
        self.assertIn("unknown experiment nonsense", text)
        self.assertIn("everything finished at about " + relay.clock(time.time() + 4 * 200 * 2.7 * 60)[:8], text)  # four rounds of six


if __name__ == "__main__":
    unittest.main()
