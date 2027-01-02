"""Relay for the 200-epoch runs: a fixed number of runs per GPU; as soon as one ends, the next one of the queue takes its place.

  relay.py check --gpus 4,5,6     what is finished, what would start, how full the cards are; starts nothing
  relay.py smoke --gpus 4,5,6     every structure of the queue, two epochs on a few images, through the same relay (a few minutes)
  relay.py start --gpus 4,5,6     go on in the background; logging out does not matter
  relay.py status                 epochs, speed, expected end
  relay.py add A13_s8 A13_s9      more runs at the end of the queue, also while it is running
  relay.py drop A2_s11 A2_s12     take runs out of the queue; a running one is stopped
  relay.py stop [--runs]          start nothing new; --runs stops the running ones as well

Finished runs are left alone and interrupted ones go on after their last checkpoint, so the same `start` goes on after a reboot or a stop.
A run that fails is tried again; it is given up after three failures in a row without a new epoch, and the others go on. A card on which a
run has failed within ten minutes rests for 10 minutes, then 20, 40, ... A run without a new epoch for an hour is taken for stuck: it is
ended and goes on from its checkpoint. Do not kill a run by hand, the relay would go on with it: use drop.
--gpus 0:1,1:2,2:2 gives every card its own number of runs. --out runs/TIB-Net keeps another dataset (--data) apart, with a queue of its own;
give the same --out to status, add, drop and stop.
The queue is runs/ScaleLoop/relay/queue.txt, one run per line. It is read before every start, so lines can also be moved with an editor.
G and QG are trained by BalanceConv_Suite, everything else by ScaleLoop_Suite. B is the same experiment in both: one that is there already stays
where it is, a new one goes to ScaleLoop/round_main.
"""

import argparse
import heapq
import json
import os
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from BalanceConv_Suite import specs as balance  # noqa: E402
from ScaleLoop_Suite import specs as loop  # noqa: E402
from UAV_Geometry_8Backbones_Suite.runtime import dataset_config  # noqa: E402
from UAV_Geometry_8Backbones_Suite.train_single_exp import run_lock  # noqa: E402

SUITES = {"BalanceConv": balance, "ScaleLoop": loop}
EPOCHS = loop.EPOCHS
# Five seeds of the ablation: 1 = backbone (A1), 2 = neck (A2), 3 = decoder (A3), all three (FS). B and QG have seeds 8-11 already.
# Seed 8 of every part comes first, then one seed of FS, A1 and A3 after the other, the neck alone last.
DEFAULT = """B_s12 QG_s12 FS_s8 A1_s8 A3_s8 A2_s8
             FS_s9 A1_s9 A3_s9 FS_s10 A1_s10 A3_s10
             FS_s11 A1_s11 A3_s11 FS_s12 A1_s12 A3_s12
             A2_s9 A2_s10 A2_s11 A2_s12"""
NEED = 7500  # MiB that must be free on a card before a start; a run takes 7100
TRIES = 3
QUICK, REST, STUCK = 600, 600, 3600  # seconds
MINUTES = 2.7  # per epoch, two runs on one RTX 4090; only used until the running ones give a number


def locked(parent, name):
    """The trainer holds this lock from start to end, whoever has started it."""
    if not (parent / f".{name}.lock").is_file():
        return False
    try:
        with run_lock(parent, name):
            return False
    except RuntimeError:
        return True


def alive(pid, word):
    try:
        return word.encode() in Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return False


def cards():
    """{index: (name, free MiB, total MiB)}; {} if nvidia-smi does not answer."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.free,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=30, check=True).stdout
        return {i: (n, int(f), int(t)) for i, n, f, t in ([x.strip() for x in line.split(",")] for line in out.splitlines() if line.strip())}
    except (OSError, ValueError, subprocess.SubprocessError):
        return {}


def programs():
    """{index: PIDs of the programs that compute on the card}; {} if nvidia-smi does not answer."""

    def ask(what):
        out = subprocess.run(["nvidia-smi", what, "--format=csv,noheader"], capture_output=True, text=True, timeout=30, check=True).stdout
        return [[x.strip() for x in line.split(",")] for line in out.splitlines() if line.strip()]

    try:
        index = {uuid: i for i, uuid in ask("--query-gpu=index,uuid")}
        out = {i: [] for i in index.values()}
        for uuid, pid in ask("--query-compute-apps=gpu_uuid,pid"):
            out[index[uuid]].append(int(pid))
        return out
    except (OSError, KeyError, ValueError, subprocess.SubprocessError):
        return {}


def session(pid):
    """A run started here is the leader of a session of its own."""
    try:
        return os.getsid(pid)
    except OSError:
        return pid


def read(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def last_line(path):
    try:
        lines = [x.strip() for x in path.read_text(encoding="utf-8", errors="replace").replace("\r", "\n").splitlines() if x.strip()]
    except OSError:
        lines = []
    return lines[-1][:200] if lines else "empty log"


def clock(t):
    return time.strftime("%m-%d %H:%M", time.localtime(t))


def show(slots):
    return ",".join(f"{g}:{n}" for g, n in slots.items())


def slots_of(state):
    """From state.json; one of an older relay has a single number for all cards."""
    return state.get("slots") or dict.fromkeys(state.get("gpus", ()), state.get("per_gpu", 2))


def places(text, per_gpu=2):
    """{GPU: number of runs} from 4,5,6 or 0:1,1:2; {} if the list is wrong."""
    pairs = [(g, n if colon else str(per_gpu)) for g, colon, n in (x.partition(":") for x in text.split(",") if x)]
    if any(not g.isdecimal() or not n.isdecimal() or int(n) < 1 for g, n in pairs) or len({g for g, _ in pairs}) < len(pairs):
        return {}
    return {g: int(n) for g, n in pairs}


def projects(out):
    """{suite: folder of its runs}. runs/final_model/<dataset> holds the runs themselves, without folders in between; there is only this suite."""
    return {"ScaleLoop": out} if out.parent.name == "final_model" else {name: out / name / "round_main" for name in SUITES}


class Run:
    """One experiment and its folder."""

    def __init__(self, token, out, smoke=False):
        found = []
        for name, project in projects(out).items():
            suite = SUITES[name]
            try:
                exp = suite.resolve(token)
            except KeyError:
                continue
            run = suite.run_name(exp, smoke)
            found.append((name, exp, project, run, project / ("_smoke" if smoke else "") / run))
        if not found:
            raise KeyError(f"Unknown experiment {token}")
        new = found[-1 if found[0][1].startswith("B_") else 0]
        self.suite, self.exp, self.project, self.name, self.dir = next((f for f in found if f[-1].is_dir()), new)
        self.arm, seed = self.exp.rsplit("_s", 1)
        self.token = f"{self.arm.split('_', 1)[0]}_s{seed}"
        self.key, self.data = self.name, None  # a queue with several datasets sets both, see Relay.run

    def epoch(self):
        try:
            return max(0, sum(bool(x.strip()) for x in (self.dir / "results.csv").read_text(encoding="utf-8", errors="replace").splitlines()) - 1)
        except OSError:
            return 0

    def written(self):
        """Time of the last finished epoch, 0 without one."""
        try:
            return (self.dir / "results.csv").stat().st_mtime
        except OSError:
            return 0

    def state(self):
        if read(self.dir / "recipe_check.json").get("completed"):
            return "finished"
        if any((self.dir / "weights" / f).is_file() for f in ("last.pt", "best.pt")):
            return "stopped"
        return "empty" if self.dir.is_dir() else "new"


class Relay:
    def __init__(self, out, gpus=(), per_gpu=2, data=None, smoke=False, poll=15, stagger=20):
        self.out, self.folder = out, out / "ScaleLoop/relay"
        self.gpus, self.data, self.smoke, self.poll, self.stagger = list(gpus), data, smoke, poll, stagger
        self.slots = {g: per_gpu.get(g, 2) if isinstance(per_gpu, dict) else per_gpu for g in self.gpus}  # GPU -> number of runs
        self.jobs, self.procs = {}, {}  # runs started here: name -> dict(token, exp, gpu, pid, log, began, epoch), name -> process
        self.over, self.failed, self.tries = set(), set(), {}
        self.rest, self.wait = {}, {}  # GPU -> no start before this time, GPU -> length of its last rest
        self.said, self.runs, self._sets = set(), [], {}
        self.since = time.time()

    # ---------------------------------------------------------------- several datasets in one queue (pool.py)

    @property
    def sets(self):
        """{dataset: dict(out, data, images)} from sets.json; {} for a queue with one dataset"""
        self._sets = self._sets or read(self.folder / "sets.json")
        return self._sets

    def run(self, token):
        """The run of a token: FS_s8, or DUT/FS_s8 in a queue with several datasets."""
        name, _, rest = token.rpartition("/")
        if not name:
            return Run(token, self.out, self.smoke)
        run = Run(rest, Path(self.sets[name]["out"]), self.smoke)
        run.key, run.token, run.data = f"{name}/{run.name}", f"{name}/{run.token}", self.sets[name]["data"]
        return run

    # ---------------------------------------------------------------- files

    def say(self, text, once=False):
        if once and text in self.said:
            return
        self.said.add(text)
        try:
            print(time.strftime("%m-%d %H:%M:%S"), text, flush=True)
        except OSError:  # a full disk must not end the relay
            pass

    def write_queue(self, tokens):
        self.folder.mkdir(parents=True, exist_ok=True)
        new = self.folder / "queue.new"
        new.write_text("# one run per line, the first waiting one starts next\n" + "".join(f"{t}\n" for t in tokens), encoding="utf-8")
        new.replace(self.folder / "queue.txt")

    def queue(self):
        try:
            lines = (self.folder / "queue.txt").read_text(encoding="utf-8").splitlines()
        except FileNotFoundError:  # not written yet, or an editor is just replacing it
            if self.runs:
                return self.runs
            lines = DEFAULT.split()
        runs = {}
        for token in filter(None, (x.split("#")[0].strip() for x in lines)):
            try:
                run = self.run(token)
                runs.setdefault(run.key, run)
            except KeyError:
                self.say(f"[SKIP] queue.txt: unknown experiment {token}", once=True)
        self.runs = list(runs.values())
        return self.runs

    def save(self):
        new = self.folder / "state.new"
        new.write_text(json.dumps(dict(pid=os.getpid(), since=self.since, gpus=self.gpus, slots=self.slots, jobs=self.jobs, failed=sorted(self.failed),
                                       rest=self.rest), indent=1), encoding="utf-8")
        new.replace(self.folder / "state.json")

    def adopt(self, state):
        """Runs that an earlier relay has started and that are still going."""
        self.jobs = {n: j for n, j in state.get("jobs", {}).items() if alive(j["pid"], j["exp"])}

    # ---------------------------------------------------------------- places

    def others(self):
        """Runs of the two suites that were not started here, for example by launch.sh: {name: GPU}. They use a place, too."""
        out = {}
        for prefix, top in {f"{k}/": Path(v["out"]) for k, v in self.sets.items()}.items() or [("", self.out)]:
            for name, project in projects(top).items():
                suite, project = SUITES[name], project / ("_smoke" if self.smoke else "")
                for exp in suite.EXPERIMENTS:
                    n = suite.run_name(exp, self.smoke)
                    if prefix + n not in self.jobs and locked(project, n):
                        out[prefix + n] = read(project / n / "recipe_check.json").get("gpu")
        return out

    def place(self, others):
        """The emptiest card that can take one more run, or None."""
        use = {g: sum(x == g for x in [*(j["gpu"] for j in self.jobs.values()), *others.values()]) for g in self.gpus}
        if self.sets:  # here the number of a card is for everything that computes on it, whoever has started it
            mine, found = {j["pid"] for j in self.jobs.values()}, programs()
            for g in use:
                use[g] = max(use[g], sum(j["gpu"] == g for j in self.jobs.values()) + sum(session(p) not in mine for p in found.get(g, ())))
        places = [g for g in self.gpus if use[g] < self.slots[g] and time.time() >= self.rest.get(g, 0)]
        found, good = cards() if places else {}, []
        for g in places:
            free = found[g][1] if g in found else NEED
            if free < NEED:
                self.say(f"[WAIT] GPU {g} has only {free // 1024} GB free, no start there for now", once=True)
            else:
                good.append(g)
        return min(good, key=use.get) if good else None

    # ---------------------------------------------------------------- runs

    def command(self, run, gpu, resume):
        """The command line and additional environment variables."""
        tools = ROOT / f"{run.suite}_Suite/tools"
        if resume and run.suite == "BalanceConv":
            return [sys.executable, "-u", str(tools / "resume.py"), "--one", run.exp], dict(PROJECT=str(run.project))
        return ([sys.executable, "-u", str(tools / "train_one.py"), "--exp", run.exp, "--project", str(run.project), "--data", str(run.data or self.data), "--device", gpu,
                 "--execute", *(["--smoke"] if self.smoke else []), *(["--resume"] if resume else [])], {})

    def launch(self, run, gpu):
        state, epoch = run.state(), run.epoch()
        if state == "empty":  # it had stopped before its first checkpoint: keep the folder, but out of the way
            broken = run.project / "_broken"
            broken.mkdir(exist_ok=True)
            old = broken / f"{run.name}_{1 + sum(d.name.startswith(run.name) for d in broken.iterdir())}"
            run.dir.rename(old)
            self.say(f"[MOVED] {run.token} had no checkpoint, its folder is now {old}")
        cmd, extra = self.command(run, gpu, state == "stopped")
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, PYTHONHASHSEED="0", PYTHONUNBUFFERED="1", CUBLAS_WORKSPACE_CONFIG=":4096:8",
                   NVIDIA_TF32_OVERRIDE="0", **extra)
        for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
            env.setdefault(k, "4")
        log = self.folder / "logs" / f"{run.key.replace('/', '_')}_{time.strftime('%m%d_%H%M%S')}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("ab") as f:  # a session of its own: neither a logout nor the end of the relay stops it
            p = subprocess.Popen(cmd, cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
        self.procs[run.key] = p
        self.jobs[run.key] = dict(token=run.token, exp=run.exp, gpu=gpu, pid=p.pid, log=str(log), began=time.time(), epoch=epoch if state == "stopped" else 0)
        self.save()
        self.say(f"[START] {run.token} on GPU {gpu}" + (f", goes on after epoch {epoch}" if state == "stopped" else "") + f", PID {p.pid}, log {log}")

    def ended(self, name, code):
        job, p = self.jobs.pop(name), self.procs.pop(name, None)
        run, gpu, now = self.run(job["token"]), job["gpu"], time.time()
        epoch, hours = run.epoch(), (now - job["began"]) / 3600
        if code == 0 or run.state() == "finished":
            self.over.add(name)
            self.tries.pop(name, None)
            self.wait.pop(gpu, None)
            self.say(f"[DONE] {run.token} on GPU {gpu}, epoch {epoch}, {hours:.1f} h")
        elif name not in {r.key for r in self.queue()}:
            self.say(f"[DROPPED] {run.token} at epoch {epoch}")
        else:
            self.tries[name] = 1 + (self.tries.get(name, 0) if epoch <= job["epoch"] else 0)
            self.say(f"[FAILED] {run.token} on GPU {gpu}, exit code {code}, epoch {epoch}: {last_line(Path(job['log']))} | log {job['log']}")
            if self.tries[name] >= (1 if self.smoke else TRIES):
                self.failed.add(name)
                self.say(f"[GIVEN UP] {run.token}" + ("" if self.smoke else "; `stop` and `start` give it another chance"))
            if now - job["began"] >= QUICK:
                self.wait.pop(gpu, None)
            elif not self.smoke:
                self.wait[gpu] = min(2 * self.wait[gpu], 16 * REST) if gpu in self.wait else REST
                self.rest[gpu] = now + self.wait[gpu]
                self.say(f"[REST] GPU {gpu}: next start at {clock(self.rest[gpu])}")
        self.save()

    def step(self):
        """One round. Returns the seconds to the next one, None when everything is done."""
        for name, job in list(self.jobs.items()):
            p = self.procs.get(name)
            if not (p.poll() is None if p else alive(job["pid"], job["exp"])):
                self.ended(name, p.returncode if p else None)
            elif time.time() - max(job["began"], self.run(job["token"]).written()) > STUCK:
                self.say(f"[STUCK] {job['token']} on GPU {job['gpu']}: no new epoch for {STUCK // 60} minutes, ending it")
                os.killpg(job["pid"], signal.SIGKILL)
        others = self.others()
        waiting = [r for r in self.queue()
                   if r.key not in self.jobs and r.key not in self.over | self.failed and (r.key in others or r.state() != "finished")]
        ready = [r for r in waiting if r.key not in others]
        gpu = self.place(others) if ready else None
        if gpu is not None:
            self.launch(ready[0], gpu)
            return self.stagger  # the label caches are built under a lock; staggering keeps the first epochs apart
        return self.poll if self.jobs or waiting else None

    def serve(self):
        self.folder.mkdir(parents=True, exist_ok=True)
        with run_lock(self.folder, "relay"):
            if not (self.folder / "queue.txt").is_file():
                self.write_queue(DEFAULT.split())
            self.adopt(read(self.folder / "state.json"))
            self.save()
            self.say(f"[RELAY] {len(self.queue())} runs in the queue, GPUs {show(self.slots)}"
                     + (f"; still running: {' '.join(j['token'] for j in self.jobs.values())}" if self.jobs else ""))
            while True:
                try:
                    pause = self.step()
                except Exception:  # a full disk, for example: the running ones go on, try again
                    self.say("[ERROR] " + traceback.format_exc())
                    pause = 60
                if pause is None:
                    break
                time.sleep(pause)
            self.say("[END] " + (f"given up: {' '.join(sorted(self.failed))}" if self.failed else "all runs of the queue are finished"))


# ---------------------------------------------------------------- commands


def overview(relay, minutes=MINUTES):
    """Print one line per run and the expected end of the queue."""
    state = read(relay.folder / "state.json")
    relay.adopt(state)
    others, runs = relay.others(), relay.queue()
    names = {r.name: r for r in runs}
    places = sum((relay.slots or slots_of(state)).values())
    busy, speeds, lines = {}, [], []
    for name, job in sorted(relay.jobs.items(), key=lambda x: x[1]["gpu"]):
        run = Run(job["token"], relay.out)
        e = run.epoch()
        speed = (run.written() - job["began"]) / 60 / (e - job["epoch"]) if e > job["epoch"] else None
        speeds += [speed] * bool(speed)
        busy[name] = (job["gpu"], run.token, e, speed)
    for name, gpu in others.items():
        run = names.get(name)
        busy[name] = (gpu, run.token if run else name, run.epoch() if run else 0, None)
    mean = statistics.mean(speeds) if speeds else minutes
    left = {n: (EPOCHS - e) * (s or mean) for n, (_, _, e, s) in busy.items()}
    for name, (gpu, token, e, speed) in busy.items():
        lines.append(f"  GPU {gpu}  {token:<8s} epoch {e:3d}/{EPOCHS}" + (f"  {speed:.2f} min per epoch" if speed else "")
                     + f"  ends {clock(time.time() + 60 * left[name])}" + ("  (not started by the relay)" if name in others else ""))
    rest = [r for r in runs if r.name not in busy]
    done = [r for r in rest if r.state() == "finished"]
    failed = [r for r in rest if r.name in state.get("failed", ())]
    waiting = [r for r in rest if r not in done and r not in failed]
    print("\n".join(lines) or "  nothing is running")
    print(f"waiting {len(waiting)}: " + " ".join(r.token + (f"(goes on after {r.epoch()})" if r.state() == "stopped" else "") for r in waiting))
    print(f"finished {len(done)}: " + " ".join(r.token for r in done))
    if failed:
        print(f"given up {len(failed)}: " + " ".join(r.token for r in failed) + "  (see relay.log)")
    if places and (busy or waiting):
        ends = sorted(left.values()) + [0.0] * max(0, places - len(left))
        heapq.heapify(ends)
        for r in waiting:
            heapq.heappush(ends, heapq.heappop(ends) + (EPOCHS - (r.epoch() if r.state() == "stopped" else 0)) * mean)
        print(f"everything finished at about {clock(time.time() + 60 * max(ends))}, with {mean:.2f} min per epoch")
    return waiting


def check(relay):
    if os.name != "posix":
        raise SystemExit("The relay needs Linux")
    data = dataset_config(relay.data.stem, relay.data)
    if data["nc"] != 1:
        raise SystemExit("This suite requires a single class")
    found = cards()
    for g in relay.gpus:
        if g not in found:
            raise SystemExit(f"GPU {g} not found by nvidia-smi; there are {', '.join(found) or 'none'}")
        name, free, total = found[g]
        print(f"GPU {g}: {name}, {free / 1024:.1f} of {total / 1024:.1f} GB free")
    print(f"data {data['train']}\ndisk {shutil.disk_usage(ROOT).free / 1e9:.0f} GB free")
    overview(relay)
    if relay.said:
        raise SystemExit("Correct queue.txt first")


def background(relay):
    relay.folder.mkdir(parents=True, exist_ok=True)
    log = relay.folder / "relay.log"
    with log.open("ab") as f:
        size = f.tell()
        cmd = [sys.executable, "-u", __file__, "serve", "--gpus", show(relay.slots), "--data", str(relay.data), "--out", str(relay.out)]
        p = subprocess.Popen(cmd, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
    time.sleep(6)
    print(log.read_bytes()[size:].decode("utf-8", "replace").rstrip())
    if p.poll() is not None and p.returncode:
        raise SystemExit("The relay has not started")
    print(f"The relay goes on in the background, log {log}")


def smoke(relay):
    first = {}
    for r in relay.queue():
        first.setdefault((r.suite, r.arm), r.token)
    relay.folder.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="smoke_", dir=relay.folder))
    small = Relay(out, relay.gpus, 1, relay.data, smoke=True, poll=2, stagger=5)
    small.write_queue(first.values())
    try:
        small.serve()
    except KeyboardInterrupt:
        kill(small.jobs.values())
        raise SystemExit("Interrupted")
    if small.failed or len(small.over) != len(first):
        raise SystemExit(f"[SMOKE FAILED] {len(small.over)} of {len(first)} structures passed, logs in {small.folder / 'logs'}")
    shutil.rmtree(out)
    print(f"[SMOKE OK] {len(first)} structures trained for two epochs: {' '.join(first.values())}")


def kill(jobs):
    jobs = [j for j in jobs if alive(j["pid"], j["exp"])]
    for j in jobs:
        os.killpg(j["pid"], signal.SIGTERM)
    end = time.time() + 60
    while any(alive(j["pid"], j["exp"]) for j in jobs) and time.time() < end:
        time.sleep(0.5)
    for j in jobs:
        print(("[STILL THERE] " if alive(j["pid"], j["exp"]) else "[STOPPED] ") + f"{j['token']} on GPU {j['gpu']}, PID {j['pid']}")


def stop(relay, runs):
    state = read(relay.folder / "state.json")
    if locked(relay.folder, "relay") and alive(state["pid"], "relay.py"):
        os.kill(state["pid"], signal.SIGTERM)
        while locked(relay.folder, "relay"):
            time.sleep(0.2)
        print("[STOPPED] the relay, nothing new starts")
    else:
        print("The relay is not running")
    relay.adopt(state)
    if runs:
        kill(relay.jobs.values())
    elif relay.jobs:
        print("Still training: " + " ".join(j["token"] for j in relay.jobs.values()))


def edit(relay, add=(), drop=()):
    tokens = [r.token for r in relay.queue()]
    add, drop = ([Run(t, relay.out).token for t in x] for x in (add, drop))
    relay.write_queue([t for t in tokens if t not in drop] + [t for t in dict.fromkeys(add) if t not in tokens])
    if drop:
        relay.adopt(read(relay.folder / "state.json"))
        kill([j for j in relay.jobs.values() if j["token"] in drop])
    overview(relay)
    if not locked(relay.folder, "relay"):
        print("The relay is not running: use `start`")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("do", choices=("check", "smoke", "start", "status", "add", "drop", "stop", "serve"), help="serve = start in the foreground")
    p.add_argument("runs_", nargs="*", metavar="run", help="for add and drop, for example A13_s8")
    p.add_argument("--gpus", default="", help="for example 4,5,6, or 0:1,1:2 = one run on card 0 and two on card 1")
    p.add_argument("--per-gpu", type=int, default=2, help="for the cards without a number of their own")
    p.add_argument("--out", type=Path, default=ROOT / "runs", help="folder of the results, for a second dataset")
    p.add_argument("--data", type=Path, default=ROOT / "dataset/DUT-Anti-UAV.yaml")
    p.add_argument("--runs", action="store_true", help="for stop: the running ones as well")
    a = p.parse_args()
    slots = places(a.gpus, a.per_gpu)
    if a.gpus and not slots:
        p.error("--gpus is a list such as 4,5,6 or 0:1,1:2")
    if a.do in ("check", "smoke", "start", "serve") and not slots:
        p.error("--gpus is missing, for example --gpus 4,5,6")
    if bool(a.runs_) != (a.do in ("add", "drop")):
        p.error("add and drop need runs, the other commands take none")
    relay = Relay(a.out.resolve(), list(slots), slots, a.data.resolve())
    if a.do == "start" and locked(relay.folder, "relay"):
        raise SystemExit("The relay is already running, see `status`")
    if a.do in ("check", "smoke", "start"):
        check(relay)
    if a.do == "smoke":
        smoke(relay)
    elif a.do == "start":
        background(relay)
    elif a.do == "serve":
        relay.serve()
    elif a.do == "status":
        state = read(relay.folder / "state.json")
        print(f"relay running since {clock(state['since'])}, PID {state['pid']}, GPUs {show(slots_of(state))}"
              if locked(relay.folder, "relay") else "relay NOT running")
        overview(relay)
    elif a.do == "stop":
        stop(relay, a.runs)
    elif a.do in ("add", "drop"):
        try:
            edit(relay, **{a.do: a.runs_})
        except KeyError as e:
            p.error(e.args[0])


if __name__ == "__main__":
    main()
