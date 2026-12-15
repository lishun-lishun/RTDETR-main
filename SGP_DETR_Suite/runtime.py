"""Dataset, GPU binding, and locked training recipe utilities for SGP_DETR_Suite."""
from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Dict, Iterable, Tuple

import yaml

from .specs import ROOT_DIR

DATASETS = ("DUT-Anti-UAV", "Det-Fly", "NPS-Drones", "TIB-Net")
RECIPE_FILE = ROOT_DIR / "ultralytics" / "cfg" / "anti_detr_default.yaml"
SMOKE_SAMPLES = {"train": 8, "val": 4}


def bind_gpu(device: str) -> str:
    """Bind a single physical GPU via CUDA_VISIBLE_DEVICES before importing torch."""
    requested = str(device).strip()
    if not requested.isdecimal():
        raise ValueError(f"Expected single integer GPU index, got {device!r}")
    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    if mask is not None:
        visible = [x.strip() for x in mask.split(",") if x.strip()]
        if not visible or mask == "-1":
            raise RuntimeError("CUDA_VISIBLE_DEVICES disables all GPUs")
        if requested in visible:
            pass
        elif len(visible) == 1 and requested == "0":
            requested = visible[0]
        else:
            raise ValueError(f"GPU {device} is outside CUDA_VISIBLE_DEVICES={mask}")
    os.environ["CUDA_VISIBLE_DEVICES"] = requested
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT_DIR / ".yolo"))
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT_DIR / ".yolo"))
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    os.environ.setdefault("MKL_NUM_THREADS", "4")
    return requested


def configure_cuda_determinism(allow_tf32: bool = False) -> None:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    torch.backends.cudnn.allow_tf32 = bool(allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = bool(allow_tf32)
    torch.backends.cudnn.benchmark = False


def locked_recipe(
    *,
    epochs: int = 200,
    batch: int = 8,
    seed: int = 0,
    smoke: bool = False,
) -> Dict:
    """Load and lock base anti_detr_default.yaml hyperparameters."""
    raw = yaml.safe_load(RECIPE_FILE.read_text(encoding="utf-8"))
    cfg = {k: v for k, v in raw.items() if k not in ("micro_batch", "test_batch")}
    cfg.update(
        epochs=2 if smoke else int(epochs),
        batch=int(batch),
        seed=int(seed),
        pretrained=False,
        half=False,
        resume=False,
        plots=False if smoke else True,
    )
    if smoke:
        cfg["workers"] = 0
    return cfg


def dataset_config(dataset: str, data: Path | None = None, required: Iterable[str] = ("train", "val")) -> Dict:
    src = (Path(data) if data else ROOT_DIR / "dataset" / f"{dataset}.yaml").resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Missing dataset YAML: {src}")
    cfg = yaml.safe_load(src.read_text(encoding="utf-8"))
    root = Path(cfg.get("path") or ".")
    if not root.is_absolute():
        root = (src.parent / root).resolve()
    if src == (ROOT_DIR / "dataset" / f"{dataset}.yaml").resolve() and not (root / "images").exists():
        for parent in (ROOT_DIR.parent / dataset, ROOT_DIR.parent / dataset / dataset):
            if (parent / "images" / "train").is_dir():
                root = parent
                break
    result = {"path": root.as_posix(), "names": cfg["names"], "nc": len(cfg["names"])}
    for key in ("train", "val", "test"):
        if cfg.get(key):
            p = (root / cfg[key]).resolve()
            result[key] = p.as_posix()
        if key in required and (key not in result or not Path(result[key]).exists()):
            raise FileNotFoundError(f"Missing {key} split for {src} under {root}. Provide --data.")
    return result


def write_smoke_dataset(out: Path, train_count: int = 8, val_count: int = 4) -> Path:
    """Create a deterministic synthetic tiny-UAV YOLO dataset for offline E2E smoke tests."""
    import cv2
    import numpy as np

    out = Path(out).resolve()
    if out.exists():
        shutil.rmtree(out)
    rng = np.random.default_rng(1234)
    for split, n in (("train", train_count), ("val", val_count)):
        img_dir = out / "images" / split
        lbl_dir = out / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        for idx in range(n):
            img = rng.integers(80, 180, size=(640, 640, 3), dtype=np.uint8)
            lines = []
            for j in range(1 + (idx % 2)):
                cx = float(rng.uniform(0.15, 0.85))
                cy = float(rng.uniform(0.15, 0.85))
                w_px = int(rng.integers(8, 16))
                h_px = int(rng.integers(6, 14))
                x0 = max(0, int(cx * 640 - w_px / 2))
                y0 = max(0, int(cy * 640 - h_px / 2))
                x1 = min(639, x0 + w_px)
                y1 = min(639, y0 + h_px)
                img[y0:y1, x0:x1] = (20, 25, 30)
                lines.append(f"0 {cx:.6f} {cy:.6f} {w_px / 640.0:.6f} {h_px / 640.0:.6f}")
            cv2.imwrite(str(img_dir / f"sample_{idx:03d}.png"), img)
            (lbl_dir / f"sample_{idx:03d}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    yaml_path = out / "data.yaml"
    cfg = {
        "path": out.as_posix(),
        "train": (out / "images" / "train").as_posix(),
        "val": (out / "images" / "val").as_posix(),
        "test": (out / "images" / "val").as_posix(),
        "nc": 1,
        "names": {0: "UAV"},
    }
    yaml_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return yaml_path


def write_data_yaml(cfg: Dict, out: Path, smoke: bool = False) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    doc = dict(cfg)
    if smoke:
        doc.pop("test", None)
        doc["path"] = out.as_posix()
        for split, count in SMOKE_SAMPLES.items():
            src = Path(doc[split])
            images, labels = out / "images" / split, out / "labels" / split
            images.mkdir(parents=True, exist_ok=True)
            labels.mkdir(parents=True, exist_ok=True)
            used = 0
            for item in sorted(src.iterdir()):
                if item.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
                    continue
                label = src.parent.parent / "labels" / src.name / (item.stem + ".txt")
                if not label.is_file() or not label.stat().st_size:
                    continue
                shutil.copyfile(item, images / item.name)
                shutil.copyfile(label, labels / label.name)
                used += 1
                if used == count:
                    break
            if used != count:
                raise RuntimeError(f"Need {count} labeled images in {src} for --smoke")
            doc[split] = images.as_posix()
    path = out / "data.yaml"
    path.write_text(yaml.safe_dump(doc, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return path
