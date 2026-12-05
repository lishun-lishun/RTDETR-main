"""Shared runtime environment setup (YOLO config dir + repo paths) for RTDETR_Neck_Rebuild."""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def bootstrap_env() -> Path:
    os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".yolo"))
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".yolo"))
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    if (ROOT / ".pypkg").is_dir() and str(ROOT / ".pypkg") not in sys.path:
        sys.path.insert(0, str(ROOT / ".pypkg"))
    for fallback in (
        r"E:\envs\my_env\Lib\site-packages",
        r"E:\envs\isaaclab\Lib\site-packages",
        r"E:\envs\RareCLIP\Lib\site-packages",
    ):
        if os.path.isdir(fallback) and fallback not in sys.path:
            sys.path.append(fallback)
    return ROOT
