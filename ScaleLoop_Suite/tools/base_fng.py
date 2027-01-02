"""Native R18 (B) and the full model without the detail gain (FNG), 200 epochs, both at the same time on one card, on any dataset. Other arms: --arms.

  python ScaleLoop_Suite/tools/base_fng.py check --data Det-Fly --gpu 6     what is there and what would start; starts nothing
  python ScaleLoop_Suite/tools/base_fng.py smoke --data Det-Fly --gpu 6     both structures for two epochs on a few images (a few minutes)
  python ScaleLoop_Suite/tools/base_fng.py start --data Det-Fly --gpu 6     train in the background; after a break the same command goes on
  python ScaleLoop_Suite/tools/base_fng.py stop  --data Det-Fly --gpu 6     stop both; `start` goes on after the last checkpoints
  python ScaleLoop_Suite/tools/remaining.py                                 remaining time of everything that is training

  --data    DUT, Det-Fly, TIB-Net (looked for next to this folder), a dataset folder, or a data.yaml. The images may be in images/train,
            train/images or train, the labels are YOLO txt files in labels/train, train/labels or train
  --seeds   6 by default; 6,7,8 trains one pair after the other
  --gpu     6 = both on card 6; 1:1,2:1 = one run on each of two cards
  --arms    B,FNG by default. FNG with learned shapes: FSN with detail normalisation, FSA with the normalisation inside the first convolution, FSL and FSQ with locked sharpness.
            Ablation of FSN: FNN = FNG with the detail normalisation only, A1N = innovation 1 with it, A1NG = innovation 1

Both runs get the same images, order, augmentation, loss, optimiser and steps: the locked recipe of train_one.py. Only the network differs.
DUT is saved in runs/ScaleLoop/round_main like before, another dataset in runs/<dataset>/ScaleLoop/round_main. Finished runs are left alone.
The runs are started by relay.py with a queue of its own for these cards, so a relay on other cards is not touched.
"""

import argparse
import os
import shutil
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
from UAV_Geometry_8Backbones_Suite.runtime import SMOKE_SAMPLES  # noqa: E402

ARMS = {"B": "原生 R18", "FNG": "完整版（无增益）", "FSL": "可学习形状，锁锐度（所有层）", "FSQ": "可学习形状，锁锐度（前几层）", "FSN": "可学习形状 + 细节归一化", "FSA": "可学习形状，第一层卷积核随图片调整",
        "A1NG": "创新点 1", "A1N": "创新点 1 + 细节归一化", "FNN": "完整版 + 细节归一化（不带可学习形状）",
        "FSNC": "新版 FSN（归一化在第一层卷积里）", "A1C": "创新点 1（归一化在第一层卷积里）", "A2": "创新点 2", "A3": "创新点 3"}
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


def split(folder, part):
    """Where the images of a part are below a dataset folder, None if there are none."""
    for sub in (f"images/{part}", f"{part}/images", part):
        if (folder / sub).is_dir() and any(f.suffix.lower() in IMAGES for f in (folder / sub).iterdir()):
            return sub
    return None


def label(image):
    """The label file the trainer reads for an image: the last folder called images becomes labels."""
    parts = list(image.with_suffix(".txt").parts)
    if "images" in parts[:-1]:
        parts[len(parts) - 2 - parts[-2::-1].index("images")] = "labels"
    return Path(*parts)


def wrong(file):
    """What is wrong with a label file, None if nothing is."""
    try:
        for line in file.read_text(encoding="utf-8", errors="replace").splitlines():
            v = [float(x) for x in line.split()]
            if v and (len(v) != 5 or v[0] != 0 or min(v) < 0 or max(v) > 1):
                return f"{file}: {line}"
    except ValueError:
        return f"{file}: {line}"
    return None


def dataset(name):
    """(name, folder of the results, data.yaml)"""
    if name in ("DUT", "DUT-Anti-UAV"):
        return "DUT", ROOT / "runs", ROOT / "dataset/DUT-Anti-UAV.yaml"
    file = Path(name).expanduser()
    if file.suffix in (".yaml", ".yml"):
        if not file.is_file():
            raise SystemExit(f"没有这个文件：{file}")
        return file.stem, ROOT / "runs" / file.stem, file.resolve()
    folder = next((d.resolve() for d in places(name) if d.is_dir() and split(d, "train")), None)
    if folder is None:
        raise SystemExit(f"在 {name} 里找不到训练图片（找过 images/train、train/images 和 train）。请用 --data 写出数据集的完整路径，"
                         f"或者把它放到 {ROOT.parent / Path(name).name}")
    short = next((k for k in SPLIT if key(k) == key(Path(name).name)), Path(name).name)
    out = ROOT / "runs" / short
    filled = [x for x in (split(folder, "val"), split(folder, "test")) if x]
    if not filled:
        raise SystemExit(f"{folder} 里没有验证集 val")
    cfg = dict(path=folder.as_posix(), train=split(folder, "train"), val=filled[0], test=filled[-1], nc=1, names={0: "UAV"})  # TIB-Net has no val
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{short}.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return short, out, out / f"{short}.yaml"


def check_data(name, file):
    """Images and labels of a dataset. Returns the number of images in train, val and test."""
    data = rl.dataset_config(file.stem, file)
    if data["nc"] != 1:
        raise SystemExit("这个套件只支持一个类别")
    count = []
    for part in ("train", "val", "test"):
        folder = Path(data.get(part, ""))
        files = sorted(f for f in folder.iterdir() if f.suffix.lower() in IMAGES) if part in data and folder.is_dir() else []
        there = {f.name for f in label(files[0]).parent.glob("*.txt")} if files else set()
        found = [label(f) for f in files if label(f).name in there]
        count.append(len(files))
        print(f"{name} {part}: {len(files)} 张图，{len(found)} 个标注" + (f"  {folder}" if files else ""))
        if files and not found:
            raise SystemExit(f"{label(files[0]).parent} 里没有 YOLO 格式的 txt 标注，不能训练")
        bad = [w for w in map(wrong, found) if w]
        if bad:
            raise SystemExit(f"{len(bad)} 个标注文件不对（每行应为：0 中心x 中心y 宽 高，都在 0 到 1 之间），例如 {bad[0]}")
    if not count[0] or not count[1]:
        raise SystemExit("训练集或验证集是空的")
    if name in SPLIT and tuple(count) != SPLIT[name]:
        print(f"注意：之前用的划分是 {SPLIT[name][0]} / {SPLIT[name][1]} / {SPLIT[name][2]} 张，这里不一样，成绩不能和之前的放在一起比")
    return count


def check(relay, name, tokens):
    """Dataset, cards and the state of every run. Returns the runs that are not finished."""
    if os.name != "posix":
        raise SystemExit("只能在 Linux 服务器上运行")
    check_data(name, relay.data)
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


def small(relay):
    """A few images in the layout images/train, labels/train: the smoke test of the trainer reads no other one."""
    data, top = rl.dataset_config(relay.data.stem, relay.data), relay.folder / "smoke_data"
    shutil.rmtree(top, ignore_errors=True)
    for part, count in SMOKE_SAMPLES.items():
        for kind in ("images", "labels"):
            (top / kind / part).mkdir(parents=True)
        files = (f for f in sorted(Path(data[part]).iterdir()) if f.suffix.lower() in IMAGES and label(f).is_file() and label(f).stat().st_size)
        for f, _ in zip(files, range(count)):
            shutil.copyfile(f, top / "images" / part / f.name)
            shutil.copyfile(label(f), top / "labels" / part / label(f).name)
    file = top / "data.yaml"
    file.write_text(yaml.safe_dump(dict(path=top.as_posix(), train="images/train", val="images/val", nc=1, names={0: "UAV"})), encoding="utf-8")
    return file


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


def stop(relay, program=Path(__file__).name):
    state = rl.read(relay.folder / "state.json")
    if rl.locked(relay.folder, "relay") and rl.alive(state["pid"], program):
        os.kill(state["pid"], signal.SIGTERM)
        while rl.locked(relay.folder, "relay"):
            time.sleep(0.2)
    relay.adopt(state)
    print(f"要停止的实验：{' '.join(j['token'] for j in relay.jobs.values()) or '没有'}")
    runs, end = [relay.run(j["token"]) for j in relay.jobs.values()], time.time() + 90
    rl.kill(relay.jobs.values())
    while any(rl.locked(r.project, r.name) for r in runs) and time.time() < end:  # the data loaders end a little later
        time.sleep(0.5)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("do", choices=("check", "smoke", "start", "stop", "serve"), help="serve = start in the foreground")
    p.add_argument("--data", required=True)
    p.add_argument("--gpu", default="6")
    p.add_argument("--seeds", default="6")
    p.add_argument("--arms", default="B,FNG", help="any of " + ", ".join(ARMS))
    a = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    slots, seeds, arms = rl.places(a.gpu), a.seeds.split(","), a.arms.split(",")
    if not set(arms) <= set(ARMS):
        p.error("--arms: any of " + ", ".join(ARMS))
    if not slots:
        p.error("--gpu is a card such as 6, or 1:1,2:1")
    name, out, data = dataset(a.data)
    tokens = [f"{arm}_s{s}" for s in seeds for arm in arms]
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
        relay.data = small(relay)
        rl.smoke(relay)
        shutil.rmtree(relay.folder / "smoke_data")
    elif a.do == "start":
        start(relay, tokens, todo, ["--data", a.data if name == "DUT" else str(relay.data), "--gpu", a.gpu, "--seeds", a.seeds, "--arms", a.arms])


if __name__ == "__main__":
    main()
