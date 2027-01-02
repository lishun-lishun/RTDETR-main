"""Trained runs on the val and test split: AP, precision, recall, AP by target size, and the lead over a control of the same seed.

  python ScaleLoop_Suite/tools/evaluate.py B_s9 A1_s9 A1NGD_s9 FNG_s9 FNGD_s9 FS_s9 --gpus 4,5
  python ScaleLoop_Suite/tools/evaluate.py runs/ScaleLoop/round_main/FNG_FullNoGain_s9_native_e200 ... --gpus 4

A run is named like in training (FNG_s9) or by its folder. The files are shared out among the cards, one process per card (--per-gpu for more).
Every weight file is measured once; the numbers are kept in <out>/ScaleLoop/eval and used again. A run that is still training is measured as it is and
marked with *; for it the first table counts, which compares the val results of the training at the same epochs.
Choose a structure by val; test results are for the report.
AP by size: COCO rules, size = sqrt(width x height) of the target in the 640 x 640 input.
"""

import argparse
import csv
import json
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
SIZES = (("<8", 0, 8), ("8-16", 8, 16), ("16-32", 16, 32), ("32-64", 32, 64), (">=64", 64, 1e5))
COLUMNS = ("mAP50:95", "mAP50", "mAP75", "mAP85", "P", "R", *(n for n, _, _ in SIZES))
PAIRS = (("FNGD", "FNG"), ("A1NGD", "A1NG"), ("FNG", "FS"), ("FNG", "A12NG"), ("FNG", "A1NG"), ("A12NG", "A1NG"), ("FSL", "FNG"), ("FSN", "FNG"), ("FSA", "FNG"), ("FSA", "FSN"), ("A1N", "A1NG"), ("FNN", "FNG"), ("FSN", "FNN"), ("FNN", "A1N"), ("FSQ", "FNG"), ("FSNC", "FSN"), ("FSNC", "FNG"), ("FSNC", "A1C"), ("A1C", "A1NG"))  # compared as well when both are there
LAST = 20  # epochs in the comparison of the training records


def by_size(truth, found):
    """truth and found: one (n, 4) xyxy and one (m, 5) xyxy + score array per image, in pixels of the input."""
    import contextlib
    import io

    import numpy as np
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    boxes = [(i, b) for i, t in enumerate(truth) for b in t]
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO()
        gt.dataset = dict(images=[dict(id=i) for i in range(len(truth))], categories=[dict(id=0, name="UAV")],
                          annotations=[dict(id=k + 1, image_id=i, category_id=0, iscrowd=0, bbox=[x, y, u - x, v - y], area=(u - x) * (v - y))
                                       for k, (i, (x, y, u, v)) in enumerate(boxes)])
        gt.createIndex()
        rows = [(i, x, y, u - x, v - y, s, 0) for i, f in enumerate(found) for x, y, u, v, s in f]
        e = COCOeval(gt, gt.loadRes(np.array(rows, dtype=float)), "bbox")
        e.params.areaRng = [[lo**2, hi**2] for _, lo, hi in SIZES]
        e.params.areaRngLbl = [n for n, _, _ in SIZES]
        e.evaluate()
        e.accumulate()
    out = {}
    for k, (n, _, _) in enumerate(SIZES):
        p = e.eval["precision"][:, :, 0, k, -1]
        out[n] = 100 * float(p[p > -1].mean()) if (p > -1).any() else None
    return out


def measure(weights, data, split, batch, workers):
    import copy

    from ultralytics import RTDETR
    from ultralytics.models.rtdetr.val import RTDETRValidator
    from ultralytics.utils import ops

    truth, found = [], []

    class Validator(RTDETRValidator):
        def update_metrics(self, preds, batch):
            size = self.args.imgsz
            for i, p in enumerate(preds):
                truth.append((ops.xywh2xyxy(batch["bboxes"][batch["batch_idx"] == i]) * size).double().cpu().numpy())
                found.append(p[:, :5].double().cpu().numpy())
            super().update_metrics(preds, batch)

    model = RTDETR(str(weights))
    count = lambda m: sum(x.numel() for x in m.parameters()) / 1e6  # noqa: E731
    params = [count(model.model), count(copy.deepcopy(model.model).fuse(verbose=False))]
    m = model.val(validator=Validator, data=str(data), split=split, imgsz=640, batch=batch, workers=workers, half=False, rect=False, plots=False,
                  save_json=False, verbose=False, project=str(ROOT / "runs/ScaleLoop/eval/_val"), name=f"p{os.getpid()}", exist_ok=True)
    ap = m.box.all_ap.mean(0)  # IoU 0.50, 0.55, ..., 0.95
    out = {"mAP50:95": ap.mean(), "mAP50": ap[0], "mAP75": ap[5], "mAP85": ap[7], "P": m.box.mp, "R": m.box.mr}
    return {**{k: 100 * float(v) for k, v in out.items()}, **by_size(truth, found), "images": len(truth), "params": params}


class Trained:
    """One run: arm, seed, folder and the val results of its training."""

    def __init__(self, name, out):
        if "/" in name or "\\" in name or Path(name).is_dir():
            self.dir = Path(name).resolve()
            found = re.fullmatch(r"(.+)_s(\d+)_native_e(\d+)", self.dir.name)
            if not found:
                raise SystemExit(f"{name} is not the folder of a run")
            exp, self.seed, self.epochs = found[1], found[2], int(found[3])
            self.arm = exp.split("_")[0]
        else:
            from ScaleLoop_Suite.tools.relay import EPOCHS, Run

            try:
                self.dir = Run(name, out).dir
            except KeyError as e:
                raise SystemExit(f"{e.args[0]}. Is the code up to date (git pull)?") from None
            (self.arm, self.seed), self.epochs = name.rsplit("_s", 1), EPOCHS
        self.val = {}
        if (self.dir / "results.csv").is_file():
            with (self.dir / "results.csv").open(encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    r = {k.strip(): v for k, v in r.items() if k}
                    try:
                        self.val[int(float(r["epoch"]))] = [100 * float(r["metrics/mAP50-95(B)"]), 100 * float(r["metrics/mAP50(B)"])]
                    except (KeyError, TypeError, ValueError):
                        pass  # the line that is being written
        self.done = max(self.val, default=0)
        self.token = f"{self.arm}_s{self.seed}"
        self.label = self.token + ("" if self.done >= self.epochs else "*")


def text(v, sign=False):
    return "-" if v is None else f"{v:+.2f}" if sign else f"{v:.2f}"


def row(*c):
    return "| " + " | ".join(c) + " |"


def pairs(keys, control):
    """(arm, reference) for every arm against the control, then PAIRS"""
    arms = list(dict.fromkeys(a for a, _ in keys))
    return [(a, control) for a in arms if a != control and control in arms] + [p for p in PAIRS if set(p) <= set(arms) and p[1] != control]


def same_epochs(runs, control):
    lines = []
    for a, b in pairs(runs, control):
        for s in dict.fromkeys(s for _, s in runs):
            if (a, s) in runs and (b, s) in runs:
                x, y = runs[a, s], runs[b, s]
                e = sorted(set(x.val) & set(y.val))[-LAST:]
                if e:
                    d = [statistics.mean(x.val[i][j] for i in e) - statistics.mean(y.val[i][j] for i in e) for j in (0, 1)]
                    lines.append(row(f"{x.label} - {y.label}", f"{e[0]}-{e[-1]}", text(d[0], True), text(d[1], True)))
    return [f"## val during training, mean of the last {LAST} common epochs", "", row("pair", "epochs", "mAP50:95", "mAP50"), "|---|---:|---:|---:|", *lines] if lines else []


def report(results, runs, control):
    """Markdown lines. results: {(arm, seed): numbers}"""
    lines = [row("model", "epochs", "params M (trained/fused)", *COLUMNS), "|---|---:|---:|" + "---:|" * len(COLUMNS)]
    lines += [row(runs[k].label, str(runs[k].done), "/".join(text(v) for v in r["params"]), *(text(r[c]) for c in COLUMNS)) for k, r in results.items()]
    more = []
    for a, b in pairs(results, control):
        seeds = [s for x, s in results if x == a and (b, s) in results]
        lead = {c: [None if None in (x := results[a, s][c], y := results[b, s][c]) else x - y for s in seeds] for c in COLUMNS}
        more += [row(f"{runs[a, s].label} - {runs[b, s].label}", *(text(lead[c][i], True) for c in COLUMNS)) for i, s in enumerate(seeds)]
        if len(seeds) > 1:
            full = {c: v for c, v in lead.items() if None not in v}
            more.append(row(f"**{a} - {b}, mean ± std**", *(f"{statistics.mean(full[c]):+.2f} ± {statistics.stdev(full[c]):.2f}" if c in full else "-" for c in COLUMNS)))
    return lines + (["", row("lead, same seed", *COLUMNS), "|---|" + "---:|" * len(COLUMNS), *more] if more else [])


def key(weights, images, split):
    return f"{weights}|{weights.stat().st_mtime_ns}|{images}|{split}"


def work(tasks, a):
    """In a process of its own: measure one file after the other."""
    for weights, split, images, name in tasks:
        weights = Path(weights)
        for again in (True, False):
            i = key(weights, images, split)
            try:
                r = measure(weights, a.data, split, a.batch, a.workers)
                break
            except Exception as e:
                if not again:
                    raise
                print(f"[AGAIN] {weights}: {type(e).__name__}: {e}", flush=True)  # a run that is training may just be writing it
                time.sleep(20)
        new = Path(name + ".new")
        new.write_text(json.dumps({"key": i, "numbers": r}), encoding="utf-8")
        new.replace(name)
        print(f"[DONE] {weights} {split}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="*", help="FNG_s9 or the folder of a run")
    p.add_argument("--control", default="B")
    p.add_argument("--gpus", default="0", help="for example 4,5")
    p.add_argument("--per-gpu", type=int, default=1)
    p.add_argument("--split", default="val,test")
    p.add_argument("--weights", default="best.pt,best_e150.pt", help="also last.pt")
    p.add_argument("--data", type=Path, default=ROOT / "dataset/DUT-Anti-UAV.yaml")
    p.add_argument("--out", type=Path, default=ROOT / "runs", help="the folder with ScaleLoop/ and BalanceConv/")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--tasks", help=argparse.SUPPRESS)
    a = p.parse_args()
    a.data, out = a.data.resolve(), a.out.resolve()
    if a.tasks:
        return work(json.loads(a.tasks), a)
    splits, files, gpus = a.split.split(","), a.weights.split(","), [g for g in a.gpus.split(",") if g]
    if not a.runs or not set(splits) <= {"val", "test"} or not all(g.isdecimal() for g in gpus) or not gpus or not a.data.is_file():
        p.error("runs, --gpus, --split or --data is missing or wrong")
    from UAV_Geometry_8Backbones_Suite.runtime import dataset_config

    try:
        found = dataset_config(a.data.stem, a.data, splits)  # finds the images like the training does
    except FileNotFoundError as e:
        raise SystemExit(str(e)) from None
    runs = {}
    for r in (Trained(x, out) for x in a.runs):
        if r.done:
            runs[r.arm, r.seed] = r
        else:
            print(f"[SKIP] {r.token}: nothing trained in {r.dir}")
    folder = out / ("_eval" if out.parent.name == "final_model" else "ScaleLoop/eval")
    (folder / "parts").mkdir(parents=True, exist_ok=True)
    data = folder / f"parts/{os.getpid()}_{a.data.stem}.yaml"
    data.write_text(json.dumps(found), encoding="utf-8")
    known = folder / "numbers.json"
    numbers = json.loads(known.read_text(encoding="utf-8")) if known.is_file() else {}
    tasks = []
    for f in files:
        for split in splits:
            for r in runs.values():
                w = r.dir / "weights" / f
                if not w.is_file():
                    print(f"[SKIP] {r.token}: no {f}" + (f", epoch {r.done}" if r.done < r.epochs else ""))
                elif "params" not in numbers.get(key(w, found[split], split), {}):
                    tasks.append((str(w), split, found[split], str(folder / f"parts/{os.getpid()}_{len(tasks)}.json")))
    slots = [g for _ in range(a.per_gpu) for g in gpus][:len(tasks)]
    if tasks:
        print(f"{len(tasks)} measurements on GPU {', '.join(slots)}", flush=True)
    procs = []
    for n, g in enumerate(slots):
        log = folder / f"parts/{os.getpid()}_gpu{g}_{n}.log"
        cmd = [sys.executable, "-u", __file__, "--data", str(data), "--batch", str(a.batch), "--workers", str(a.workers), "--tasks", json.dumps(tasks[n::len(slots)])]
        with log.open("wb") as f:
            procs.append((subprocess.Popen(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, env={**os.environ, "CUDA_VISIBLE_DEVICES": g}), log))
    try:
        shown = 0
        while any(q.poll() is None for q, _ in procs):
            time.sleep(3)
            ready = sum(Path(t[-1]).is_file() for t in tasks)
            if ready > shown:
                shown = ready
                print(f"{ready}/{len(tasks)}", flush=True)
    except KeyboardInterrupt:
        for q, _ in procs:
            q.terminate()
        raise SystemExit("Stopped") from None
    for *_, name in tasks:
        if Path(name).is_file():
            r = json.loads(Path(name).read_text(encoding="utf-8"))
            numbers[r["key"]] = r["numbers"]
            Path(name).unlink()
    if tasks:
        known.write_text(json.dumps(numbers, indent=1), encoding="utf-8")
    failed = [log for q, log in procs if q.returncode]
    for log in failed:
        print(f"[FAILED] {log}\n" + "\n".join(log.read_text(encoding="utf-8", errors="replace").splitlines()[-5:]))
    blocks = [same_epochs(runs, a.control)]
    for f in files:
        for split in splits:
            results = {k: numbers[i] for k, r in runs.items() if (w := r.dir / "weights" / f).is_file() and (i := key(w, found[split], split)) in numbers}
            if results:
                images = next(iter(results.values()))["images"]
                blocks.append([f"## {a.data.stem}, {split.upper()}, {f} ({images} images)", "", *report(results, runs, a.control)])
    if any(r.done < r.epochs for r in runs.values()):
        blocks.append(["\\* still training or stopped early: not a final result"])
    body = "\n\n".join("\n".join(b) for b in blocks if b)
    file = folder / f"{a.data.stem}_{time.strftime('%m%d_%H%M%S')}.md"
    file.write_text(body + "\n", encoding="utf-8")
    print(f"\n{body}\n\nsaved: {file}")
    sys.exit(bool(failed))


if __name__ == "__main__":
    main()
