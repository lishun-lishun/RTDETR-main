"""Shared runtime environment bootstrap for SGP_DETR_Suite."""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def bootstrap_env() -> Path:
    """Configure config dirs and append fallback site-packages without shadowing."""
    os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".yolo"))
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".yolo"))

    root_str = str(ROOT)
    if root_str in sys.path:
        sys.path.remove(root_str)
    sys.path.insert(0, root_str)

    fallbacks = (
        r"E:\envs\my_env\Lib\site-packages",
        r"E:\envs\isaaclab\Lib\site-packages",
        r"E:\envs\RareCLIP\Lib\site-packages",
        str(ROOT / ".pypkg"),
    )
    for path_str in fallbacks:
        if os.path.isdir(path_str) and path_str not in sys.path:
            sys.path.append(path_str)

    return ROOT
