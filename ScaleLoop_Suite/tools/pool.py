"""One queue for several structures, datasets and seeds on all cards. Every card runs at most three programs at a time, whoever has started them; as soon as
one ends, the next run of the queue takes its place. Started without options it trains the 30 runs for the paper:

  FSNC  the final model: FSN with the normalisation inside the first convolution   x DUT, TIB-Net, Det-Fly   x seeds 6-10
  A1C   innovation 1 alone: the same convolutions and the recurrent backbone, neck and decoder of R18       x the same datasets and seeds

  python ScaleLoop_Suite/tools/pool.py check      datasets, cards and what would start; starts nothing
  python ScaleLoop_Suite/tools/pool.py smoke      every structure for two epochs on a few images (a few minutes)
  python ScaleLoop_Suite/tools/pool.py start      train in the background; after a break or a reboot the same command goes on
  python ScaleLoop_Suite/tools/pool.py status     progress of everything that is training, the queue and the expected end
  python ScaleLoop_Suite/tools/pool.py stop       stop the queue and its own runs, nothing else; `start` goes on after the last checkpoints

  --arms      FSNC,A1C by default. FSNC,A1C,A2,A3 also fills in what is missing of innovation 2 and 3 alone. Arms come one after the other
  --sets      Det-Fly,DUT,TIB-Net by default (the longest first), names or folders as in base_fng.py
  --seeds     6,7,8,9,10 by default
  --cards     0,1,2,3,4,5,6,7 by default
  --per-card  3 by default

Runs that are finished are left alone, and so is everything that was started by somebody else. The recipe is the locked one of train_one.py.
`start` with other options while the queue is stopped replaces the queue. Results: runs/ScaleLoop for DUT, runs/<dataset>/ScaleLoop for the others.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ScaleLoop_Suite.tools import base_fng, relay as rl, remaining  # noqa: E402

FOLDER = ROOT / "runs/ScaleLoop/relay_pool"
STATES = {"new": "还没跑", "stopped": "中断，会接着跑", "empty": "没跑完一轮，会从头开始", "running": "正在训练", "finished": "已经跑完"}


def check(relay, arms, seeds):
    """Cards and the state of every run. Returns the number of runs that will be started."""
    found, busy = rl.cards(), rl.programs()
    for g, most in relay.slots.items():
        if g not in found:
            raise SystemExit(f"nvidia-smi 里没有卡 {g}，现有：{', '.join(found) or '无'}")
        n = len(busy.get(g, ()))
        print(f"卡 {g}：{found[g][0]}，空闲 {found[g][1] / 1024:.1f} GB，现在有 {n} 个程序，还能加 {max(0, most - n)} 个")
    todo = 0
    for arm in arms:
        print(f"\n{arm} {base_fng.ARMS[arm]}")
        for name in relay.sets:
            by = {}
            for s in seeds:
                r = relay.run(f"{name}/{arm}_s{s}")
                by.setdefault("running" if rl.locked(r.project, r.name) else r.state(), []).append(s)
            todo += sum(len(v) for k, v in by.items() if k not in ("running", "finished"))
            print(f"  {name}：" + "；".join(f"种子 {' '.join(v)} {STATES[k]}" for k, v in by.items()))
    print(f"\n要跑 {todo} 个")
    return todo


def start(relay, options):
    """Start the queue in the background and wait for the first run."""
    relay.folder.mkdir(parents=True, exist_ok=True)
    log = relay.folder / "relay.log"
    with log.open("ab") as f:
        size = f.tell()
        p = subprocess.Popen([sys.executable, "-u", str(Path(__file__).resolve()), "serve", *options], cwd=ROOT, stdin=subprocess.DEVNULL, stdout=f,
                             stderr=subprocess.STDOUT, start_new_session=True)
    print("\n启动中，要等一两分钟……", flush=True)
    end, text = time.time() + 240, ""
    while time.time() < end and p.poll() is None and "[FAILED]" not in text:
        time.sleep(1)
        text = log.read_bytes()[size:].decode("utf-8", "replace")
        first = next((j for j in rl.read(relay.folder / "state.json").get("jobs", {}).values() if j["began"] >= end - 241), None)
        if first is None:
            if time.time() > end - 200:
                print("现在没有空位，有程序跑完会自动开始")
                break
            continue
        r = relay.run(first["token"])
        audit = r.dir / "recipe_check.json"  # written after all checks, right before the first step
        if audit.is_file() and audit.stat().st_mtime >= first["began"] - 1 and rl.locked(r.project, r.name):
            print(f"{first['token']}：已开始训练，其他的每 20 秒启动一个")
            break
    if p.poll() is not None or "[FAILED]" in text:
        print(text.rstrip() + f"\n没有正常启动，日志：{log}")
        raise SystemExit(1)
    print("排队在后台进行，可以退出登录。中断后再运行一次同样的命令就会接着跑。\n看进度：python ScaleLoop_Suite/tools/pool.py status")


def smoke(relay, arms):
    """Two epochs of every structure, on a few images of the first dataset."""
    name = next(iter(relay.sets))
    one = rl.Relay(Path(relay.sets[name]["out"]), relay.gpus, 1, Path(relay.sets[name]["data"]))
    one.folder = relay.folder / "smoke"
    one.folder.mkdir(parents=True, exist_ok=True)
    one.write_queue([f"{a}_s6" for a in arms])
    one.data = base_fng.small(one)
    rl.smoke(one)
    shutil.rmtree(one.folder)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("do", choices=("check", "smoke", "start", "status", "stop", "serve"), help="serve = start in the foreground")
    p.add_argument("--arms", default="FSNC,A1C", help="any of " + ", ".join(base_fng.ARMS))
    p.add_argument("--sets", default="Det-Fly,DUT,TIB-Net")
    p.add_argument("--seeds", default="6,7,8,9,10")
    p.add_argument("--cards", default="0,1,2,3,4,5,6,7")
    p.add_argument("--per-card", type=int, default=3)
    a = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if os.name != "posix":
        raise SystemExit("只能在 Linux 服务器上运行")
    arms, seeds, slots = a.arms.split(","), a.seeds.split(","), rl.places(a.cards, a.per_card)
    if not set(arms) <= set(base_fng.ARMS):
        p.error("--arms: any of " + ", ".join(base_fng.ARMS))
    if not set(seeds) <= set(map(str, rl.loop.SEEDS)):
        p.error("--seeds: choose from " + ", ".join(map(str, rl.loop.SEEDS)))
    if not slots:
        p.error("--cards is a list such as 0,1,2")
    relay = rl.Relay(ROOT / "runs", list(slots), slots)
    relay.folder = FOLDER
    if a.do == "status":
        remaining.report()
        print("\n排队程序" + ("正在运行" if rl.locked(FOLDER, "relay") else "没有在运行，要接着跑请再执行一次 start"))
        return
    if a.do == "stop":
        return base_fng.stop(relay, Path(__file__).name)
    if a.do == "serve":
        return relay.serve()
    if rl.locked(FOLDER, "relay"):
        print("排队程序已经在运行，没有改动。\n")
        remaining.report()
        return
    sets = {}
    for x in a.sets.split(","):
        name, out, data = base_fng.dataset(x)
        sets[name] = dict(out=str(out.resolve()), data=str(data.resolve()), images=base_fng.check_data(name, data)[0])
    print()
    relay._sets = sets
    todo = check(relay, arms, seeds)
    if a.do == "smoke":
        smoke(relay, arms)
    elif a.do == "start":
        if not todo:
            raise SystemExit("没有需要启动的实验")
        FOLDER.mkdir(parents=True, exist_ok=True)
        new = FOLDER / "sets.new"
        new.write_text(json.dumps(sets, indent=1), encoding="utf-8")
        new.replace(FOLDER / "sets.json")
        relay.write_queue([f"{n}/{arm}_s{s}" for arm in arms for n in sets for s in seeds])
        start(relay, ["--cards", a.cards, "--per-card", str(a.per_card)])


if __name__ == "__main__":
    main()
