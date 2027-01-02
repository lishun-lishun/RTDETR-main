"""The 60 runs of the paper in one place, runs/final_model/<dataset>/<run>, and one queue on all cards for those that are missing. Every card runs at
most three programs at a time, whoever has started them; as soon as one ends, the next run of the queue takes its place.

  DUT, Det-Fly   B (native R18)   A1C, A2, A3 (innovation 1, 2, 3 alone)   FSNC (the final model)   x seeds 6-10
  TIB-Net        B                                                         FSNC                     x seeds 6-10, no ablation

20 of them were trained before: B, A2, A3 on DUT and B on Det-Fly. `move` takes them over, the other 40 are trained here.

  python ScaleLoop_Suite/tools/pool.py check      the 60 runs, datasets and cards; changes and starts nothing
  python ScaleLoop_Suite/tools/pool.py move       move the 20 finished runs to runs/final_model (all of them or none)
  python ScaleLoop_Suite/tools/pool.py smoke      every structure for two epochs on a few images (a few minutes)
  python ScaleLoop_Suite/tools/pool.py start      train in the background; after a break or a reboot the same command goes on
  python ScaleLoop_Suite/tools/pool.py status     progress of everything that is training, the queue and the expected end
  python ScaleLoop_Suite/tools/pool.py stop       stop the queue and its own runs, nothing else; `start` goes on after the last checkpoints

  --arms      FSNC,A1C,A2,A3,B by default, trained in this order
  --sets      Det-Fly,DUT,TIB-Net by default (the longest first), names or folders as in base_fng.py
  --seeds     6,7,8,9,10 by default
  --cards     0,1,2,3,4,5,6,7 by default
  --per-card  3 by default

Runs that are finished are left alone, and so is everything that was started by somebody else. The recipe is the locked one of train_one.py.
`start` with other options while the queue is stopped replaces the queue. A moved run leaves a link at its old place, so older scripts still find it.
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

FOLDER = ROOT / "runs/ScaleLoop/relay_pool"  # the queue and the logs
FINAL = ROOT / "runs/final_model"
PLAN = {"Det-Fly": ("FSNC", "A1C", "A2", "A3", "B"), "DUT": ("FSNC", "A1C", "A2", "A3", "B"), "TIB-Net": ("FSNC", "B")}
SEEDS = ("6", "7", "8", "9", "10")
OLD = {"DUT": (ROOT / "runs", ("B", "A2", "A3")), "Det-Fly": (ROOT / "runs/Det-Fly", ("B",))}  # finished runs to be moved: dataset -> (folder, arms)
STATES = {"new": "还没跑", "stopped": "中断，会接着跑", "empty": "没跑完一轮，会从头开始", "running": "正在训练", "finished": "已经跑完"}


def state(run):
    return "running" if rl.locked(run.project, run.name) else run.state()


def old_runs():
    """(dataset, token, folder now, folder in final_model, what is there) for the runs to be moved; what: ready, moved, or the reason why it cannot be moved"""
    for name, (top, arms) in OLD.items():
        for arm in arms:
            for s in SEEDS:
                token = f"{arm}_s{s}"
                new, old = rl.Run(token, FINAL / name), top / "ScaleLoop/round_main" / rl.Run(token, FINAL / name).name
                there, here = old.is_dir() and not old.is_symlink(), new.dir.is_dir()
                if here:
                    what = "final_model 里已有同名的结果，旧位置也还有一份" if there else "moved" if new.state() == "finished" else "final_model 里的这一个没有跑完"
                elif not there:
                    what = f"没有找到 {old}"
                elif rl.locked(old.parent, old.name):
                    what = "还在训练"
                elif not rl.read(old / "recipe_check.json").get("completed"):
                    what = "没有跑完"
                else:
                    what = "ready"
                yield name, token, old, new.dir, what


def move():
    """Rename the folders, all of them or none, and leave links at the old places."""
    runs = list(old_runs())
    bad = [(n, t, what) for n, t, _, _, what in runs if what not in ("ready", "moved")]
    if bad:
        print("\n".join(f"{n} {t}：{what}" for n, t, what in bad))
        raise SystemExit(f"这 {len(bad)} 个不能迁移，所以一个都没有移动。把上面的内容发给我")
    for name, token, old, new, what in runs:
        if what == "ready":
            new.parent.mkdir(parents=True, exist_ok=True)
            old.rename(new)  # on the same disk: nothing is copied or deleted
            try:
                old.symlink_to(new, target_is_directory=True)
            except OSError:
                new.rename(old)
                raise
        print(f"{name} {token}：" + (f"已移动到 {new}" if what == "ready" else "之前已经移动过"))
    left = [t for _, t, _, _, what in old_runs() if what != "moved"]
    if left:
        raise SystemExit(f"还有没移动成功的：{' '.join(left)}")
    print(f"\n{len(runs)} 个都在 {FINAL}。旧位置留了链接，以前的脚本照常能用")


def check(relay, arms, seeds):
    """Cards and the state of every run. Returns the number of runs that will be started."""
    found, busy = rl.cards(), rl.programs()
    for g, most in relay.slots.items():
        if g not in found:
            raise SystemExit(f"nvidia-smi 里没有卡 {g}，现有：{', '.join(found) or '无'}")
        n = len(busy.get(g, ()))
        print(f"卡 {g}：{found[g][0]}，空闲 {found[g][1] / 1024:.1f} GB，现在有 {n} 个程序，还能加 {max(0, most - n)} 个")
    total, count, wait = 0, dict.fromkeys(STATES, 0), {(n, t) for n, t, _, _, what in old_runs() if what == "ready"}
    for name, v in relay.sets.items():
        print(f"\n{name}  {v['out']}")
        for arm in (a for a in arms if a in PLAN[name]):
            by = {}
            for s in seeds:
                what = state(relay.run(f"{name}/{arm}_s{s}"))
                total, count[what] = total + 1, count[what] + 1
                by.setdefault("已经跑完，等待迁移" if (name, f"{arm}_s{s}") in wait else STATES[what], []).append(s)
            print(f"  {arm} {base_fng.ARMS[arm]}：" + "；".join(f"种子 {' '.join(s)} {k}" for k, s in by.items()))
    wait = sum(n in relay.sets and t.split("_")[0] in arms and t.split("_s")[1] in seeds for n, t in wait)
    todo = total - count["finished"] - count["running"] - wait
    print(f"\n一共 {total} 个：已经跑完 {count['finished'] + wait} 个" + (f"（其中 {wait} 个等待迁移，先运行 pool.py move）" if wait else "")
          + (f"，正在训练 {count['running']} 个" if count["running"] else "") + f"，要跑 {todo} 个")
    return todo, wait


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
    one = rl.Relay(FOLDER, relay.gpus, 1, Path(next(iter(relay.sets.values()))["data"]))
    one.folder = relay.folder / "smoke"
    one.folder.mkdir(parents=True, exist_ok=True)
    one.write_queue([f"{a}_s6" for a in arms])
    one.data = base_fng.small(one)
    rl.smoke(one)
    shutil.rmtree(one.folder)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("do", choices=("check", "move", "smoke", "start", "status", "stop", "serve"), help="serve = start in the foreground")
    p.add_argument("--arms", default="FSNC,A1C,A2,A3,B")
    p.add_argument("--sets", default="Det-Fly,DUT,TIB-Net")
    p.add_argument("--seeds", default=",".join(SEEDS))
    p.add_argument("--cards", default="0,1,2,3,4,5,6,7")
    p.add_argument("--per-card", type=int, default=3)
    a = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if os.name != "posix":
        raise SystemExit("只能在 Linux 服务器上运行")
    arms, seeds, slots = a.arms.split(","), a.seeds.split(","), rl.places(a.cards, a.per_card)
    if not set(arms) <= set(PLAN["DUT"]):
        p.error("--arms: any of " + ", ".join(PLAN["DUT"]))
    if not set(seeds) <= set(map(str, rl.loop.SEEDS)):
        p.error("--seeds: choose from " + ", ".join(map(str, rl.loop.SEEDS)))
    if not slots:
        p.error("--cards is a list such as 0,1,2")
    relay = rl.Relay(FINAL, list(slots), slots)
    relay.folder = FOLDER
    if a.do == "move":
        return move()
    if a.do == "status":
        remaining.report()
        print("\n排队程序" + ("正在运行" if rl.locked(FOLDER, "relay") else "没有在运行，要接着跑请再执行一次 start"))
        return
    if a.do == "stop":
        return base_fng.stop(relay, Path(__file__).name)
    if a.do == "serve":
        return relay.serve()
    if rl.locked(FOLDER, "relay"):
        if a.do != "check" and any(Path(v["out"]).parent != FINAL for v in relay.sets.values()):
            raise SystemExit("上一版的排队程序还在运行，它存到旧的文件夹。先运行 python ScaleLoop_Suite/tools/pool.py stop，再运行 start")
        if a.do != "check":
            print("排队程序已经在运行，没有改动。\n")
            remaining.report()
            return
    sets = {}
    for x in a.sets.split(","):
        name, _, data = base_fng.dataset(x)
        if name not in PLAN:
            p.error("--sets: any of " + ", ".join(PLAN))
        sets[name] = dict(out=str(FINAL / name), data=str(data.resolve()), images=base_fng.check_data(name, data)[0])
    print()
    relay._sets = sets
    todo, wait = check(relay, arms, seeds)
    if a.do == "smoke":
        smoke(relay, arms)
    elif a.do == "start":
        if wait:
            raise SystemExit("先迁移，不然会重跑：python ScaleLoop_Suite/tools/pool.py move")
        if not todo:
            raise SystemExit("没有需要启动的实验")
        FOLDER.mkdir(parents=True, exist_ok=True)
        new = FOLDER / "sets.new"
        new.write_text(json.dumps(sets, indent=1), encoding="utf-8")
        new.replace(FOLDER / "sets.json")
        relay.write_queue([f"{n}/{arm}_s{s}" for arm in arms for n in sets if arm in PLAN[n] for s in seeds])
        start(relay, ["--cards", a.cards, "--per-card", str(a.per_card)])


if __name__ == "__main__":
    main()
