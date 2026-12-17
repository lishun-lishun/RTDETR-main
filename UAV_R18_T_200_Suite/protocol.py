"""Shared training contract. No torch import until the worker has bound one GPU."""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path

import yaml

from UAV_Geometry_8Backbones_Suite.runtime import dataset_config
from UAV_R18_T_Suite import specs
from UAV_Scratch_8_Suite.train_single_exp import recipe

ROOT = Path(__file__).resolve().parents[1]
NAMES = dict(zip(("R18", "T1", "T8"), specs.select("R18,T1,T8")))
WEIGHTS = ("best_e150.pt", "best.pt", "last.pt")
SPLITS = {"train": 5200, "val": 2600, "test": 2200}
AUG = dict(hsv_h=0.015, hsv_s=0.7, hsv_v=0.4, degrees=0.0, translate=0.1, scale=0.5,
           shear=0.0, perspective=0.0, flipud=0.0, fliplr=0.5, rect=False, fraction=1.0)
# SHA-256 of the original T suite in 9f436a0, with LF line endings.
SOURCES = {
    "UAV_R18_T_Suite/backbones.py": "582ef42ccb066bea70625bab1e37651a8d22ee11db6df2f8deffa6c2e0754b9b",
    "UAV_R18_T_Suite/configs/00_Baseline_R18.yaml": "e19cff5f39a14294a6a0083c3159cc049ccb7e626ab47ae58e85508b69c43e3c",
    "UAV_R18_T_Suite/configs/T1_ContextReturn.yaml": "131914336dd8ed2b56266dfce4cad5e3224a5948295fffc9f7cf799bdf91d1d3",
    "UAV_R18_T_Suite/configs/T8_MeanDetail.yaml": "0b03535e0e2a5d17205f5c565c2f3d30d4e6af1768f19d3cfc8dd9c51d65430f",
    "UAV_Scratch_8_Suite/model.py": "70aa994c2c6e8d2d60f8402ac9c978717eac54cde37d0fabf687553e377a5c87",
}


def check_sources():
    for rel, expected in SOURCES.items():
        if hashlib.sha256((ROOT / rel).read_bytes().replace(b"\r\n", b"\n")).hexdigest() != expected:
            raise ValueError(f"{rel} differs from the original 9f436a0 T series")
    for name in NAMES.values():
        specs.model_file(name)  # checks head graph including absolute skip indices
    native = yaml.safe_load((ROOT / "ultralytics/cfg/models/rt-detr/rtdetr-r18.yaml").read_text("utf-8"))
    if dict(native, nc=1) != specs.spec(NAMES["R18"]):
        raise ValueError("The host native RT-DETR-R18 graph has changed")


def settings(smoke=False):
    return dict(recipe(smoke), **AUG, epochs=2 if smoke else 200, val=True, split="val",
                save=True, save_period=-1)


def check_args(run, smoke):
    actual = yaml.safe_load((run / "args.yaml").read_text(encoding="utf-8"))
    diff = {k: (actual.get(k), v) for k, v in settings(smoke).items()
            if actual.get(k) != v or isinstance(actual.get(k), bool) != isinstance(v, bool)}
    if diff or Path(actual["model"]).stem != run.name:
        raise ValueError(f"Wrong training contract in {run}: {diff}, {actual['model']}")


def dataset(path, smoke=False):
    data = dataset_config("DUT-Anti-UAV", path, ("train", "val") if smoke else tuple(SPLITS))
    if data["nc"] != 1:
        raise ValueError("DUT-Anti-UAV must have one class")
    folders = [Path(data[k]).resolve() for k in (("train", "val") if smoke else SPLITS)]
    if len(set(folders)) != len(folders):
        raise ValueError("Train, val and test must be separate splits")
    return data


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for part in iter(lambda: stream.read(2**20), b""):
            digest.update(part)
    return digest.hexdigest()


def json_file(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def table(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_rows(path, expected):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = [{k.strip(): float(v) for k, v in row.items()} for row in csv.DictReader(f)]
    if [r["epoch"] for r in rows] != list(range(1, expected + 1)):
        raise ValueError(f"Expected epochs 1..{expected} exactly once in {path}")
    if not all(math.isfinite(v) for row in rows for v in row.values()):
        raise ValueError(f"Non-finite value in {path}")
    return rows


def history(run, smoke=False):
    n = settings(smoke)["epochs"]
    native = read_rows(run / "results.csv", n)
    extra = read_rows(run / "validation.csv", n)
    for i, (row, val) in enumerate(zip(native, extra), 1):
        if abs(row["metrics/mAP50-95(B)"] - val["AP50_95"]) > 1.1e-5:
            raise ValueError(f"{run} epoch {i} disagrees with native validation")
        row.update(val, epoch=i)
    return native


def best(rows, key="fitness"):
    # BaseTrainer saves on equality as well. Resolve tied scores to the latest epoch.
    return max(rows, key=lambda r: (r[key], r["epoch"]))


def selected(rows, smoke=False):
    cut = 1 if smoke else 150
    return dict(zip(WEIGHTS, (best(rows[:cut])["epoch"], best(rows)["epoch"], rows[-1]["epoch"])))


def validated_runs(root, smoke=False):
    """Freeze the validation-only choice and verify all three runs before any test access."""
    check_sources()
    audits, curves = {}, {}
    for key, name in NAMES.items():
        run = root / name
        check_args(run, smoke)
        info = json.loads((run / "recipe_check.json").read_text(encoding="utf-8"))
        if (info["model"] != key or info["recipe"] != settings(smoke) or info["smoke"] != smoke
                or info["source"] != "random" or not info["completed"] or info["sources"] != SOURCES):
            raise ValueError(f"Invalid or unfinished job: {name}")
        if audits:
            for field in ("dataset", "initial_head_sha256", "splits", "criterion", "torch"):
                if info[field] != audits["R18"][field]:
                    raise ValueError(f"Unmatched {field} in {name}")
        rows = history(run, smoke)
        for filename, epoch in selected(rows, smoke).items():
            stored = info["weights"][filename]
            if stored["epoch"] != epoch or stored["sha256"] != sha(run / "weights" / filename):
                raise ValueError(f"Checkpoint changed or mismatched: {name}/{filename}")
        audits[key], curves[key] = info, rows
    return audits, curves
