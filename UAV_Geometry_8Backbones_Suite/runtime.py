"""Dataset and process isolation for the geometry suite."""
import os
import shutil
from pathlib import Path

import yaml

from .specs import ROOT


DATASETS = ("DUT-Anti-UAV", "Det-Fly", "NPS-Drones", "TIB-Net")
SMOKE_SAMPLES = {"train": 24, "val": 2}


def bind_gpu(device):
    """Call before importing torch. Ultralytics must receive '' to keep this mask."""
    requested = str(device)
    if not requested.isdecimal():
        raise ValueError("Use a single GPU index")
    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    if mask is not None:
        visible = mask.split(",")
        if not mask or mask == "-1":
            raise RuntimeError("CUDA_VISIBLE_DEVICES disables all GPUs")
        if requested in visible:
            pass
        elif len(visible) == 1 and requested == "0":
            requested = visible[0]
        else:
            raise ValueError(f"GPU {device} is outside CUDA_VISIBLE_DEVICES={mask}")
    os.environ["CUDA_VISIBLE_DEVICES"] = requested
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".yolo"))
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".yolo"))
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    os.environ.setdefault("MKL_NUM_THREADS", "4")
    return requested


def cuda_fp32():
    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Expected exactly one visible CUDA device. Check the device mask.")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    print(f"[DEVICE] CUDA_VISIBLE_DEVICES={os.environ['CUDA_VISIBLE_DEVICES']} "
          f"cuda:0={torch.cuda.get_device_name(0)} torch={torch.__version__}", flush=True)


def dataset_config(dataset, data=None, required=("train", "val")):
    src = (Path(data) if data else ROOT / "dataset" / f"{dataset}.yaml").resolve()
    cfg = yaml.safe_load(src.read_text(encoding="utf-8"))
    root = Path(cfg.get("path") or ".")
    if not root.is_absolute():
        root = (src.parent / root).resolve()
    # Only the repository dataset YAML may fall back to an adjacent checkout.
    if src == (ROOT / "dataset" / f"{dataset}.yaml").resolve() and not (root / "images").exists():
        for parent in (ROOT.parent / dataset, ROOT.parent / dataset / dataset):
            if (parent / "images" / "train").is_dir():
                root = parent
                break
    result = {"path": root.as_posix(), "names": cfg["names"], "nc": len(cfg["names"])}
    for key in ("train", "val", "test"):
        if cfg.get(key):
            path = (root / cfg[key]).resolve()
            result[key] = path.as_posix()
        if key in required and (key not in result or not Path(result[key]).exists()):
            raise FileNotFoundError(f"Missing {key} split for {src} under {root}. Provide --data.")
    return result


def write_data(cfg, out, smoke=False):
    """Copy a tiny train/val subset. Never write caches into the original dataset during smoke."""
    out.mkdir(parents=True, exist_ok=True)
    cfg = dict(cfg)
    if smoke:
        cfg.pop("test", None)
        cfg["path"] = out.as_posix()
        for split, count in SMOKE_SAMPLES.items():
            src = Path(cfg[split])
            images, labels = out / "images" / split, out / "labels" / split
            images.mkdir(parents=True)
            labels.mkdir(parents=True)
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
            cfg[split] = images.as_posix()
    path = out / "data.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return path
