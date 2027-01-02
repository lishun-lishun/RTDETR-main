"""How long do the running trainings still take? Finds every run below runs/ that is training now, whoever has started it. Reads only.

  python ScaleLoop_Suite/tools/remaining.py                  everything in runs/
  python ScaleLoop_Suite/tools/remaining.py runs/Det-Fly     only this folder

The minutes per epoch are the mean since the start of the run, or since its last break. Runs that wait in the queue of a relay are counted as well.
"""

import argparse
import csv
import heapq
import os
import re
import statistics
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ScaleLoop_Suite.tools import relay as rl  # noqa: E402

WHAT = {"B": "原生 R18", "FNG": "完整版（无增益）", "A1NG": "创新点 1", "A2": "创新点 2", "A3": "创新点 3", "A12NG": "创新点 1 + 2", "A1N": "创新点 1 + 细节归一化", "FNN": "完整版 + 细节归一化",
        "FSN": "可学习形状 + 细节归一化", "FSNC": "新版 FSN，归一化在第一层卷积里", "A1C": "创新点 1，归一化在第一层卷积里", "FSA": "可学习形状，第一层卷积核随图片调整"}


def held(top):
    """(runs, relay folders) below top whose lock is held."""
    runs, relays = [], []
    for folder, dirs, files in os.walk(top):
        here = Path(folder)
        for name in (f[1:-5] for f in files if f.startswith(".") and f.endswith(".lock")):
            if (name in dirs or name == "relay") and rl.locked(here, name):
                (relays if name == "relay" else runs).append(here if name == "relay" else here / name)
        dirs[:] = [d for d in dirs if d != "_broken" and not d.startswith("smoke_") and not (here / d / "args.yaml").is_file()]  # not inside a run
    return sorted(runs), sorted(relays)


def load(path):
    try:
        return yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError):
        return {}


def table(path):
    """Finished epochs; a line that is just being written is left out."""
    try:
        with path.open(encoding="utf-8", errors="replace") as f:
            rows = [r for r in csv.DictReader(f, skipinitialspace=True) if None not in r and None not in r.values()]
        return [{k.strip(): float(v) for k, v in r.items()} for r in rows]
    except (OSError, ValueError):
        return []


def progress(run, now=None):
    """Epochs, seconds per epoch and seconds left; the last two are None until the first epoch has ended."""
    now, audit, args = now or time.time(), run / "recipe_check.json", load(run / "args.yaml")
    info, rows, short = rl.read(audit), table(run / "results.csv"), re.match(r"([^_]+)_.*_s(\d+)_", run.name)
    done, first = len(rows), (info.get("resumed_after_epoch") or [0])[-1]
    out = dict(name=f"{short[1]}_s{short[2]}" if short else run.name, what=WHAT.get(short[1], "") if short else "", gpu=info.get("gpu"), done=done,
               epochs=int(args.get("epochs") or 0), data=Path(load(Path(args.get("data") or "")).get("path") or "?").name, last=rows[-1] if rows else {},
               images=info.get("train_images"), each=None, left=None, idle=None)
    begin = audit if audit.is_file() else run / "args.yaml"  # written right before the first epoch, also after a break
    if done > first and begin.is_file():
        written = (run / "results.csv").stat().st_mtime
        out["idle"] = now - written
        out["each"] = max(1.0, (written - begin.stat().st_mtime) / (done - first))
        out["left"] = max(0.0, (out["epochs"] - done) * out["each"] - out["idle"])
    return out


def long(seconds):
    minutes = round(seconds / 60)
    return f"{minutes // 60} 小时 {minutes % 60} 分" if minutes >= 60 else f"{minutes} 分钟"


def queue(folder, runs):
    """(waiting runs, seconds until all of them have ended or None) of one relay."""
    relay, state = rl.Relay(folder.parents[1]), rl.read(folder / "state.json")
    relay.folder = folder
    relay.adopt(state)
    waiting = [r for r in relay.queue() if r.key not in state.get("failed", ()) and not rl.locked(r.project, r.name) and r.state() != "finished"]
    mine = [runs[d] for d in (relay.run(j["token"]).dir for j in relay.jobs.values()) if d in runs]
    if relay.sets:  # its places are shared with everything else that trains on these cards
        mine = [p for p in runs.values() if p["gpu"] in rl.slots_of(state)]
        known = [p for p in mine if p["each"]]
        if not waiting or not known:
            return waiting, None

        def pace(images):
            """Seconds per epoch: of the runs on the same dataset, else scaled by the number of images."""
            same = [p["each"] for p in known if p["images"] == images]
            return statistics.mean(same or [p["each"] * images / p["images"] for p in known])

        ends = [p["left"] if p["each"] else (rl.EPOCHS - p["done"]) * pace(p["images"]) for p in mine]
        each = {r.key: pace(relay.sets[r.key.split("/")[0]]["images"]) for r in waiting}
    else:
        if not waiting or not mine or any(p["left"] is None for p in mine):
            return waiting, None
        each, ends = dict.fromkeys((r.key for r in waiting), statistics.mean(p["each"] for p in mine)), [p["left"] for p in mine]
    ends += [0.0] * max(0, sum(rl.slots_of(state).values()) - len(ends))
    heapq.heapify(ends)
    for r in waiting:
        heapq.heappush(ends, heapq.heappop(ends) + (rl.EPOCHS - (r.epoch() if r.state() == "stopped" else 0)) * each[r.key])
    return waiting, max(ends)


def report(top=ROOT / "runs"):
    folders, relays = held(top)
    runs = {f: progress(f) for f in folders}
    now = time.time()
    print(f"正在训练的实验：{len(runs)} 个（{rl.clock(now)}）")
    for p in sorted(runs.values(), key=lambda p: (str(p["gpu"]), p["name"])):
        print(f"\n卡 {p['gpu'] or '?'}  {p['name']}  {p['what']}  {p['data']}")
        if p["left"] is None:
            print(f"  已完成 {p['done']}/{p['epochs'] or '?'} 轮，刚启动，跑完一轮后才能算剩余时间")
        else:
            print(f"  已完成 {p['done']}/{p['epochs']} 轮，每轮 {p['each'] / 60:.1f} 分钟，还要 {long(p['left'])}，约 {rl.clock(now + p['left'])} 跑完")
            if p["idle"] > max(600, 3 * p["each"]):
                print(f"  注意：已经 {long(p['idle'])}没有完成新的一轮，可能卡住了")
        if p["last"]:
            print(f"  最近一轮的验证集成绩：mAP50:95 {100 * p['last'].get('metrics/mAP50-95(B)', 0):.2f}，mAP50 {100 * p['last'].get('metrics/mAP50(B)', 0):.2f}")
    known = [p["left"] for p in runs.values() if p["left"] is not None]
    if len(known) > 1:
        print(f"\n这 {len(known)} 个全部跑完：还要 {long(max(known))}，约 {rl.clock(now + max(known))}")
    for folder in relays:
        waiting, end = queue(folder, runs)
        if waiting:
            cards = "、".join(rl.slots_of(rl.read(folder / "state.json")))
            print(f"\n卡 {cards} 还有 {len(waiting)} 个在排队：{' '.join(r.token for r in waiting)}"
                  + (f"\n  连排队的一起跑完：还要 {long(end)}，约 {rl.clock(now + end)}" if end is not None else ""))
    return runs


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder", nargs="?", type=Path, default=ROOT / "runs")
    a = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if not a.folder.is_dir():
        raise SystemExit(f"没有这个文件夹：{a.folder}")
    report(a.folder.resolve())


if __name__ == "__main__":
    main()
