"""Pin the actual upstream package; never mix its class registry with the local fork."""
from __future__ import annotations

import ast
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import yaml

SUITE = Path(__file__).resolve().parent
ROOT = SUITE.parent
URL = "https://github.com/wd-sir/UAVDETR.git"
REV = "e51d1d81bdf8e2c339344c5b5f3e5d22c8aa80ee"
RUNTIME = SUITE / ".runtime"
SOURCE = RUNTIME / REV
MODEL = SUITE / "configs" / "UAV-DETR.yaml"
OUTPUT = ROOT / "Final_UAVDETR_Official"


def git(folder, *args):
    return subprocess.check_output(["git", "-C", str(folder), *args], text=True).strip()


def prepare():
    if not SOURCE.exists():
        RUNTIME.mkdir(exist_ok=True)
        # Fetch into a private temporary repository. A failed fetch can be retried.
        with tempfile.TemporaryDirectory(dir=RUNTIME) as tmp:
            clone = Path(tmp) / "source"
            clone.mkdir()
            git(clone, "init", "-q")
            git(clone, "fetch", "--depth=1", "--no-tags", URL, REV)
            git(clone, "checkout", "--detach", "-q", REV)
            if not SOURCE.exists():
                clone.rename(SOURCE)
    if git(SOURCE, "rev-parse", "HEAD") != REV or git(SOURCE, "status", "--porcelain", "-uno"):
        raise RuntimeError(f"Unexpected upstream revision or edits in {SOURCE}")
    upstream = SOURCE / "ultralytics/cfg/models/UAV-DETR.yaml"
    if yaml.safe_load(MODEL.read_bytes()) != yaml.safe_load(upstream.read_bytes()):
        raise ValueError("Packaged model differs from pinned UAVDETR")
    return train_kwargs()


def train_kwargs():
    # Read the active train() call, not commented examples or local anti_detr defaults.
    tree = ast.parse((SOURCE / "train.py").read_text(encoding="utf-8"))
    call, = (n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Attribute) and n.func.attr == "train")
    values = {kw.arg: ast.literal_eval(kw.value) for kw in call.keywords}
    if (values["epochs"], values["batch"], values["imgsz"]) != (300, 16, 640):
        raise ValueError(values)
    return values


def activate(work, rank):
    """Must run in a fresh interpreter, before any torch/ultralytics imports."""
    if "ultralytics" in sys.modules:
        raise RuntimeError("Run the suite in a new Python process")
    sys.path.insert(0, str(SOURCE))
    os.environ["YOLO_AUTOINSTALL"] = "false"
    for key, subdir in (("YOLO_CONFIG_DIR", "yolo"), ("MPLCONFIGDIR", "mpl")):
        folder = work / "_state" / str(rank) / subdir
        folder.mkdir(exist_ok=True, parents=True)
        os.environ[key] = str(folder)
    os.chdir(work)
    import ultralytics
    import ultralytics.data.dataset as dataset

    if Path(ultralytics.__file__).resolve().parent != SOURCE / "ultralytics":
        raise RuntimeError(f"Wrong package: {ultralytics.__file__}")
    # Ultralytics builds labels.cache even with cache=False. Redirect only cache I/O.
    cache = work / "_label_cache"
    cache.mkdir(exist_ok=True)
    load, save = dataset.load_dataset_cache_file, dataset.save_dataset_cache_file

    def local_path(path):
        return cache / (hashlib.sha256(str(path).encode()).hexdigest() + ".cache")

    dataset.load_dataset_cache_file = lambda path: load(local_path(path))
    dataset.save_dataset_cache_file = lambda prefix, path, x: save(prefix, local_path(path), x)
    return ultralytics.RTDETR
