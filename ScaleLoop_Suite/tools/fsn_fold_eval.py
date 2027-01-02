"""FSN 的两种写法在测试集上的对比，只测试，不训练，不改动任何权重文件。在 RTDETR-main 目录里运行：python ScaleLoop_Suite/tools/fsn_fold_eval.py

原写法：先对图片做细节归一化，再进第一层 3x3 卷积。
合并写法：归一化写进第一层卷积，每张图生成一个 5x5 卷积核，W(x) = W 卷积 K(x)，图片本身不再处理。
两种写法在图片内部算出的结果相同，只有最外一圈因为边缘填充不同而略有差别。

三个数据集，种子 6 到 10，共 15 个权重（DUT、Det-Fly 用 best.pt，TIB-Net 用 last.pt，和以前一样）。
可以在训练的同时运行，只用空闲显存够的卡。中断后重跑同一条命令，测过的不会再测。只看表格：加 --table
只用部分显卡：加 --cards 4,5"""
import json
import os
import statistics as st
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
SEEDS, M, NEED, CARDS = (6, 7, 8, 9, 10), ("mAP50:95", "mAP50"), 4000, "0,1,2,3,4,5,6,7"  # 一张卡至少空出 4000 MiB 才用，一个测试进程约占 1300 MiB
# 名称, 结果目录, 数据配置, 权重
SETS = (("DUT", "runs", "dataset/DUT-Anti-UAV.yaml", "best.pt"),
        ("Det-Fly", "runs/Det-Fly", "runs/Det-Fly/Det-Fly.yaml", "best.pt"),
        ("TIB-Net", "runs/TIB-Net", "runs/TIB-Net/TIB-Net.yaml", "last.pt"))
# 以前测好的测试集成绩，种子 6 到 10，每个种子依次是 mAP50:95 和 mAP50：原生 R18、FNG、FSN（原写法）
KNOWN = {
    "DUT": ("71.34 96.97 71.16 96.52 71.23 96.71 70.72 96.41 71.00 96.53", "73.06 96.99 72.71 96.45 72.50 96.68 72.50 97.16 72.96 96.96", "72.60 96.76 72.85 96.69 72.76 96.79 72.97 96.69 72.48 96.13"),
    "Det-Fly": ("65.91 96.76 66.01 96.84 66.41 97.10 65.62 96.92 65.61 97.13", "66.75 97.33 66.50 97.23 66.59 97.24 66.21 97.09 66.92 97.25", "67.45 97.48 67.21 97.58 67.38 97.49 67.18 97.45 67.60 97.54"),
    "TIB-Net": ("36.00 87.89 37.69 88.36 36.36 87.97 36.83 87.65 36.60 89.06", "37.16 89.29 37.87 89.81 37.45 89.16 38.23 89.75 37.17 89.30", "41.55 92.37 41.53 93.95 40.59 91.78 40.76 93.08 40.45 92.11")}
OUT = ROOT / "runs/fsn_fold_eval"


def merged_class():
    import torch
    import torch.nn.functional as F

    from ScaleLoop_Suite.detail_norm import DetailNormLayer, gains

    def basis():
        """(4, 9, 25)：3x3 卷积核的 9 个位置各自和四个固定图案卷积后在 5x5 里的样子"""
        d, high = torch.tensor([0.0, 1.0, 0.0]).double(), torch.tensor([-0.25, 0.5, -0.25]).double()
        t = torch.zeros(4, 9, 25).double()
        for i, (y, x) in enumerate(((d, d), (d, high), (high, d), (high, high))):
            for p in range(9):
                z, (a, b) = torch.zeros(5, 5).double(), divmod(p, 3)
                z[a:a + 3, b:b + 3] = y[:, None] * x[None]
                t[i, p] = z.flatten()
        return t.view(4, 225)

    class MergedNormLayer(DetailNormLayer):
        """第一层卷积：W(x) = W 卷积 K(x)，K(x) = T0 + kx T1 + ky T2 + kx ky T3；kx、ky 和 FSN 的一样，由这张图自己算出"""

        def response(self, x):
            w = self.conv.weight
            n, (b, c, height, width) = w.shape[0], x.shape
            with torch.autocast(x.device.type, enabled=False):
                kx, ky = gains(x, self.target, self.high).unbind(1)
                k = (torch.stack([torch.ones_like(kx), kx, ky, kx * ky], 1).to(w.dtype) @ basis().to(w.device, w.dtype)).view(b, 9, 25)
                k = torch.einsum("ocp,bpq->bocq", w.flatten(2), k).reshape(b * n, c, 5, 5)
            return F.conv2d(x.reshape(1, b * c, height, width), k.to(x.dtype), None, 2, 2, groups=b).reshape(b, n, height // 2, width // 2)

        def forward(self, x):
            return self.act(self.norm(self.response(x)))

        def forward_fuse(self, x):
            return self.act(self.response(x) + self.conv.bias.to(x.dtype).view(1, -1, 1, 1))

    return DetailNormLayer, MergedNormLayer


def inside(model):
    """FSN 网络 -> 同一个网络的合并写法；参数一个不变"""
    old, new = merged_class()
    first = model.model[0]
    if type(first) is not old or tuple(first.conv.kernel_size) != (3, 3) or tuple(first.conv.stride) != (2, 2) or tuple(first.conv.padding) != (1, 1):
        raise SystemExit("这个权重的第一层不是 FSN 的细节归一化层")
    first.__class__ = new
    return model


def same(model):
    """两种写法第一层卷积的输出差（去掉最外一圈）和输出的平均大小"""
    import copy

    import torch
    import torch.nn.functional as F

    from ScaleLoop_Suite.detail_norm import normalise

    with torch.no_grad():
        x = F.avg_pool2d(torch.rand(2, 3, 642, 642, generator=torch.Generator().manual_seed(0)), 3, 1)
        m = copy.deepcopy(model).float().cpu().eval()
        first = m.model[0]
        a = F.conv2d(normalise(x, first.target, first.high), first.conv.weight, None, 2, 1)
        b = inside(m).model[0].response(x)
    return (a - b)[..., 1:-1, 1:-1].abs().max().item(), a.abs().mean().item()


def work(tasks):
    """一张卡上的进程：每个权重先测原写法，再测合并写法"""
    import ultralytics

    from ScaleLoop_Suite.tools.evaluate import measure

    load = ultralytics.RTDETR

    def load_inside(weights):
        net = load(weights)
        inside(net.model)
        return net

    for weights, data, name, key in tasks:
        gap = same(load(weights).model)
        r = {"key": key, "same": gap}
        for form, how in (("old", load), ("new", load_inside)):
            ultralytics.RTDETR = how
            try:
                r[form] = measure(Path(weights), data, "test", 8, 4)
            finally:
                ultralytics.RTDETR = load
        new = Path(name + ".new")
        new.write_text(json.dumps(r), encoding="utf-8")
        new.replace(name)
        print(f"[DONE] {weights}", flush=True)


def runs():
    from ScaleLoop_Suite.tools.evaluate import Trained

    for name, out, data, weights in SETS:
        for s in SEEDS:
            r = Trained(f"FSN_s{s}", (ROOT / out).resolve())
            w = r.dir / "weights" / weights
            yield name, s, r, w, data, OUT / f"{name}_s{s}.json", f"{w}|{w.stat().st_mtime_ns}|{w.stat().st_size}" if w.is_file() else None


def result(file, key):
    if key and file.is_file():
        r = json.loads(file.read_text(encoding="utf-8"))
        return r if r["key"] == key else None


def start():
    from UAV_Geometry_8Backbones_Suite.runtime import dataset_config

    OUT.mkdir(parents=True, exist_ok=True)
    tasks, yamls = [], {}
    for name, s, r, w, data, file, key in runs():
        if key is None:
            print(f"{name} 种子 {s}：没有找到 {w}", flush=True)
        elif result(file, key) is None:
            if name not in yamls:
                p = Path(data).resolve()
                yamls[name] = OUT / f"{name}.yaml"
                yamls[name].write_text(json.dumps(dataset_config(p.stem, p, ["test"])), encoding="utf-8")
            tasks.append((str(w), str(yamls[name]), str(file), key))
    if not tasks:
        print("没有需要新测的权重", flush=True)
        return
    text = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True).stdout
    free = {g.strip(): int(m) for g, m in (x.split(",") for x in text.strip().splitlines())}
    wanted = sys.argv[sys.argv.index("--cards") + 1] if "--cards" in sys.argv else CARDS
    cards = [g for g in wanted.split(",") if free.get(g, 0) >= NEED]
    if not cards:
        raise SystemExit("没有空闲显存够用的卡，先不测，以免影响训练")
    jobs = []
    for i, g in enumerate(cards[:len(tasks)]):
        log = OUT / f"gpu{g}.log"
        with log.open("wb") as f:
            jobs.append((g, log, subprocess.Popen([sys.executable, "-u", __file__, "--work", json.dumps(tasks[i::len(cards)])], cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, env={**os.environ, "CUDA_VISIBLE_DEVICES": g})))
    print(f"{len(tasks)} 个权重，每个测两种写法，用卡 {','.join(g for g, *_ in jobs)}", flush=True)
    shown = -1
    try:
        while True:
            over = all(p.poll() is not None for *_, p in jobs)
            ready = sum(result(Path(f), k) is not None for _, _, f, k in tasks)
            if ready != shown:
                print(time.strftime("%H:%M:%S"), f"{ready}/{len(tasks)}", flush=True)
                shown = ready
            if over:
                break
            time.sleep(3)
    except KeyboardInterrupt:
        for *_, p in jobs:
            p.terminate()
        raise SystemExit("已停止，训练不受影响，重跑同一条命令会接着测")
    for g, log, p in jobs:
        if p.returncode:
            print(f"\n[卡 {g} 出错]\n" + "\n".join(log.read_text(encoding="utf-8", errors="replace").splitlines()[-12:]))


def show(v, sign=False):
    return " / ".join(f"{x:+.2f}" if sign else f"{x:.2f}" for x in v)


def spread(rows, sign=False):
    return " / ".join(f"{st.mean(c):{'+' if sign else ''}.2f} ± {st.stdev(c) if len(c) > 1 else 0:.2f}" for c in zip(*rows))


def table():
    lines = ["测试集，每格是 mAP50:95 / mAP50（%），± 是种子之间的标准差。同一个权重，没有重新训练"]
    data = {}
    for name, s, r, w, _, file, key in runs():
        data.setdefault(name, {})[s] = (r, result(file, key))
    worst, odd = [], []
    for name, *_, weights in SETS:
        ref = [{s: tuple(map(float, v.split()[2 * i:2 * i + 2])) for i, s in enumerate(SEEDS)} for v in KNOWN[name]]
        lines += ["", f"## {name}，TEST，{weights}", "", "| 种子 | 轮数 | 原写法 | 合并写法 | 变化 | 合并写法比原生 R18 | 合并写法比 FNG |", "|---|" + "---|" * 6]
        rows = []
        for s, (r, x) in data[name].items():
            if x is None:
                lines.append(f"| {s} | {r.done} | - | - | - | - | - |")
                continue
            a, b = ([x[f][m] for m in M] for f in ("old", "new"))
            worst.append(x["same"][0] / x["same"][1])
            if max(abs(p - q) for p, q in zip(a, ref[2][s])) > 0.02:
                odd.append(f"{name} 种子 {s}：这次 {show(a)}，以前 {show(ref[2][s])}")
            rows.append((a, b, *([p - q for p, q in zip(b, c)] for c in (a, ref[0][s], ref[1][s]))))
            lines.append(f"| {s} | {r.done}{'' if r.done >= r.epochs else '*'} | " + " | ".join(show(v, i > 1) for i, v in enumerate(rows[-1])) + " |")
        if rows:
            lines.append(f"| **平均** | {len(rows)} 个 | " + " | ".join(spread(c, i > 1) for i, c in enumerate(zip(*rows))) + " |")
    if worst:
        lines += ["", f"第一层卷积在图片内部（去掉最外一圈）的输出差，最大是平均输出的 {max(worst):.1e} 倍"]
    lines += ["", "原写法和以前的测试集成绩不一致（差 0.02 以上）：" + "；".join(odd) if odd else "原写法和以前的测试集成绩一致（差 0.02 以内）"] if worst else []
    text = "\n".join(lines) + "\n"
    (ROOT / "runs/FSN_fold_test.md").write_text(text, encoding="utf-8")
    print("\n" + text + f"\n已保存：{ROOT / 'runs/FSN_fold_test.md'}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if not (ROOT / "ScaleLoop_Suite/tools/evaluate.py").is_file():
        raise SystemExit("请先 cd 到 RTDETR-main")
    if "--work" in sys.argv:
        work(json.loads(sys.argv[sys.argv.index("--work") + 1]))
    else:
        if "--table" not in sys.argv:
            start()
        table()
