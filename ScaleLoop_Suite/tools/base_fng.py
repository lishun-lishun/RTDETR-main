"""Native R18 (B) and the full model without the detail gain (FNG), 200 epochs, both at the same time on one card, on any dataset.

  python ScaleLoop_Suite/tools/base_fng.py check --data Det-Fly --gpu 6     what is there and what would start; starts nothing
  python ScaleLoop_Suite/tools/base_fng.py smoke --data Det-Fly --gpu 6     both structures for two epochs on a few images (a few minutes)
  python ScaleLoop_Suite/tools/base_fng.py start --data Det-Fly --gpu 6     train in the background; after a break the same command goes on
  python ScaleLoop_Suite/tools/base_fng.py stop  --data Det-Fly --gpu 6     stop both; `start` goes on after the last checkpoints
  python ScaleLoop_Suite/tools/remaining.py                                 remaining time of everything that is training

  --data    DUT, Det-Fly, TIB-Net (looked for next to this folder), a dataset folder with images/ and labels/, or a data.yaml
  --seeds   6 by default; 6,7,8 trains one pair after the other
  --gpu     6 = both on card 6; 1:1,2:1 = one run on each of two cards

Both runs get the same images, order, augmentation, loss, optimiser and steps: the locked recipe of train_one.py. Only the network differs.
DUT is saved in runs/ScaleLoop/round_main like before, another dataset in runs/<dataset>/ScaleLoop/round_main. Finished runs are left alone.
The runs are started by relay.py with a queue of its own for these cards, so a relay on other cards is not touched.
"""

import argparse
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ScaleLoop_Suite.tools import relay as rl  # noqa: E402
from ScaleLoop_Suite.tools.remaining import report  # noqa: E402

ARMS = {"B": "原生 R18", "FNG": "完整版（无增益）"}
SPLIT = {"DUT": (5200, 2600, 2200), "Det-Fly": (8360, 929, 3981), "TIB-Net": (2138, 712, 712)}  # images in train, val, test of the runs so far
IMAGES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def key(name):
    """Det-Fly, DET-Fly and Det_Fly are the same dataset."""
    return name.lower().replace("-", "").replace("_", "")


def places(name):
    """Folders that could hold a dataset of this name."""
    yield Path(name).expanduser()
    for parent in (ROOT.parent, ROOT.parent / "datasets", ROOT / "dataset"):
        for d in sorted(parent.iterdir()) if parent.is_dir() else ():
            if d.is_dir() and key(d.name) == key(Path(name).name):
                yield from (d, *sorted(x for x in d.iterdir() if x.is_dir()))


def dataset(name):
    """(name, folder of the results, data.yaml)"""
    if name in ("DUT", "DUT-Anti-UAV"):
        return "DUT", ROOT / "runs", ROOT / "dataset/DUT-Anti-UAV.yaml"
    file = Path(name).expanduser()
    if file.suffix in (".yaml", ".yml"):
        if not file.is_file():
            raise SystemExit(f"没有这个文件：{file}")
        return file.stem, ROOT / "runs" / file.stem, file.resolve()
    folder = next((d.resolve() for d in places(name) if (d / "images/train").is_dir() and (d / "labels/train").is_dir()), None)
    if folder is None:
        raise SystemExit(f"找不到数据集 {name}。请放到 {ROOT.parent / name}（里面是 images 和 labels 两个文件夹），或者用 --data 写出它的完整路径")
    short = next((k for k in SPLIT if key(k) == key(Path(name).name)), Path(name).name)
    out = ROOT / "runs" / short
    filled = [k for k in ("val", "test") if (folder / "images" / k).is_dir() and any((folder / "images" / k).iterdir())]
    if not filled:
        raise SystemExit(f"{folder} 里没有验证集 images/val")
    cfg = dict(path=folder.as_posix(), train="images/train", val=f"images/{filled[0]}", test=f"images/{filled[-1]}", nc=1, names={0: "UAV"})  # TIB-Net has no val
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{short}.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return short, out, out / f"{short}.yaml"


def check(relay, name, tokens):
    """Dataset, cards and the state of every run. Returns the runs that are not finished."""
    if os.name != "posix":
        raise SystemExit("只能在 Linux 服务器上运行")
    data = rl.dataset_config(relay.data.stem, relay.data)
    if data["nc"] != 1:
        raise SystemExit("这个套件只支持一个类别")
    count = []
    for part in ("train", "val", "test"):
        folder = Path(data.get(part, ""))
        files = {f.stem for f in folder.iterdir() if f.suffix.lower() in IMAGES} if part in data and folder.is_dir() else set()
        labels = folder.parent.parent / "labels" / folder.name
        missing = len(files - {f.stem for f in labels.glob("*.txt")}) if files else 0
        count.append(len(files))
        print(f"{name} {part}: {len(files)} 张图" + (f"，其中 {missing} 张没有标注文件" if missing else "") + (f"  {folder}" if files else ""))
    if not count[0] or not count[1]:
        raise SystemExit("训练集或验证集是空的")
    if name in SPLIT and tuple(count) != SPLIT[name]:
        print(f"注意：之前用的划分是 {SPLIT[name][0]} / {SPLIT[name][1]} / {SPLIT[name][2]} 张，这里不一样，成绩不能和之前的放在一起比")
    found = rl.cards()
    for g, n in relay.slots.items():
        if g not in found:
            raise SystemExit(f"nvidia-smi 里没有卡 {g}，现有：{', '.join(found) or '无'}")
        print(f"卡 {g}：{found[g][0]}，空闲 {found[g][1] / 1024:.1f} GB，同时跑 {n} 个约需 {n * rl.NEED / 1024:.1f} GB")
    todo = []
    for t in tokens:
        r = rl.Run(t, relay.out, relay.smoke)
        state = "running" if rl.locked(r.project, r.name) else r.state()
        todo += [r] * (state != "finished")
        print(f"{t} {ARMS[t.split('_')[0]]}：" + {"finished": "已经跑完，不会重跑", "running": f"正在训练，已完成 {r.epoch()} 轮", "new": "还没跑",
                                                 "stopped": f"中断在第 {r.epoch()} 轮，会接着跑", "empty": "启动后没有跑完一轮，会从头开始"}[state])
    return todo


def start(relay, tokens, todo, again):
    """Start the relay in the background and wait until the first runs are really training."""
    running = [r.name for r in todo if rl.locked(r.project, r.name)]
    idle = [r for r in todo if r.name not in running]
    if not idle:
        raise SystemExit("没有需要启动的实验")
    first = {r.name: r for r in idle[:max(0, sum(relay.slots.values()) - len(running))]}
    relay.write_queue(tokens)
    log, begin, text = relay.folder / "relay.log", time.time(), ""
    with log.open("ab") as f:
        size = f.tell()
        p = subprocess.Popen([sys.executable, "-u", str(Path(__file__).resolve()), "serve", *again], cwd=ROOT, stdin=subprocess.DEVNULL, stdout=f,
                             stderr=subprocess.STDOUT, start_new_session=True)
    print("\n启动中，要等一两分钟……", flush=True)

    def phase(r):
        if f"[FAILED] {r.token} " in text or p.poll() is not None:
            return "启动失败"
        return "正在启动" if f"[START] {r.token} " in text else "在等显存，够了会自动开始" if "[WAIT]" in text else "在排队"

    while first and time.time() < begin + 240:
        now = {phase(r) for r in first.values()}
        if "正在启动" not in now and ("启动失败" in now or "在排队" not in now):
            break
        time.sleep(1)
        text = log.read_bytes()[size:].decode("utf-8", "replace")
        for n, r in list(first.items()):
            audit = r.dir / "recipe_check.json"  # written after all checks, right before the first step
            if audit.is_file() and audit.stat().st_mtime >= begin - 1 and rl.locked(r.project, n):
                print(f"{r.token}：已开始训练，结果在 {r.dir}", flush=True)
                del first[n]
    bad = [r for r in first.values() if phase(r) == "启动失败"]
    for r in first.values():
        print(f"{r.token}：{phase(r)}")
    if bad:
        print(text.rstrip() + f"\n日志：{log}")
    if p.poll() is None:
        print("训练在后台进行，可以退出登录。中断后再运行一次同样的命令就会接着跑。\n看剩余时间：python ScaleLoop_Suite/tools/remaining.py")
    if bad:
        raise SystemExit(1)


def stop(relay):
    state = rl.read(relay.folder / "state.json")
    if rl.locked(relay.folder, "relay") and rl.alive(state["pid"], Path(__file__).name):
        os.kill(state["pid"], signal.SIGTERM)
        while rl.locked(relay.folder, "relay"):
            time.sleep(0.2)
    relay.adopt(state)
    print(f"要停止的实验：{' '.join(j['token'] for j in relay.jobs.values()) or '没有'}")
    runs, end = [rl.Run(j["token"], relay.out) for j in relay.jobs.values()], time.time() + 90
    rl.kill(relay.jobs.values())
    while any(rl.locked(r.project, r.name) for r in runs) and time.time() < end:  # the data loaders end a little later
        time.sleep(0.5)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("do", choices=("check", "smoke", "start", "stop", "serve"), help="serve = start in the foreground")
    p.add_argument("--data", required=True)
    p.add_argument("--gpu", default="6")
    p.add_argument("--seeds", default="6")
    a = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    slots, seeds = rl.places(a.gpu), a.seeds.split(",")
    if not slots:
        p.error("--gpu is a card such as 6, or 1:1,2:1")
    name, out, data = dataset(a.data)
    tokens = [f"{arm}_s{s}" for s in seeds for arm in ARMS]
    try:
        for t in tokens:
            rl.Run(t, out)
    except KeyError:
        p.error("--seeds: choose from " + ", ".join(map(str, rl.loop.SEEDS)))
    relay = rl.Relay(out.resolve(), list(slots), slots, data.resolve())
    relay.folder = relay.out / f"ScaleLoop/relay_gpu{'_'.join(slots)}"
    if a.do == "serve":
        return relay.serve()
    if a.do == "stop":
        return stop(relay)
    if a.do in ("smoke", "start") and rl.locked(relay.folder, "relay"):
        print("这张卡上的训练已经在跑，没有改动。\n")
        report(relay.out)
        return
    todo = check(relay, name, tokens)
    if a.do == "smoke":
        relay.write_queue(tokens)
        rl.smoke(relay)
    elif a.do == "start":
        start(relay, tokens, todo, ["--data", a.data if name == "DUT" else str(relay.data), "--gpu", a.gpu, "--seeds", a.seeds])


if __name__ == "__main__":
    main()
