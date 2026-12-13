#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Idempotent installer registering UAV_R18Budget_8Backbones_Suite classes into ultralytics/nn/tasks.py."""
from __future__ import annotations

import argparse
import re
from pathlib import Path

SUITE_DIR = Path(__file__).resolve().parent
REPO_ROOT = SUITE_DIR.parent
TASKS_PY = REPO_ROOT / "ultralytics" / "nn" / "tasks.py"

CLASS_NAMES = (
    "RootResDCapReallocNet",
    "HRDoGClutterNet",
    "PinwheelPSFNet",
    "WTConvWaveletPyramNet",
    "PKIPolyKernelNet",
    "OverLoCKFocusNet",
    "HRBridgeDualStreamNet",
    "SubPixelCentroidNet",
)

IMPORT_BEGIN = "# >>> [UAV_R18BUDGET8_BEGIN] >>>"
IMPORT_END = "# <<< [UAV_R18BUDGET8_END] <<<"
IMPORT_BLOCK = (
    f"{IMPORT_BEGIN}\n"
    "from UAV_R18Budget_8Backbones_Suite.backbones import (\n"
    + "".join(f"    {n},\n" for n in CLASS_NAMES)
    + ")\n"
    f"{IMPORT_END}\n"
)

ANCHOR_CANDIDATES = (
    "# <<< [UAV_SCRATCH8_END] <<<",
    "# <<< [UAV_10BACKBONES_END] <<<",
    "# <<< [UAV_Q2_8BACKBONES_END] <<<",
    "# <<< [EXP28_PLUS_END] <<<",
    "from ultralytics.nn.modules.hrnet import",
)
BRANCH_RE = re.compile(r"(elif m in \([^\n]*HRNetRepStarFast[^\n]*?)\):")


def apply_patch(tasks_path: Path = TASKS_PY) -> None:
    text = tasks_path.read_text(encoding="utf-8")
    changed = False

    if IMPORT_BEGIN not in text:
        inserted = False
        for anchor in ANCHOR_CANDIDATES:
            if anchor in text:
                if anchor.startswith("# <<<"):
                    text = text.replace(anchor, anchor + "\n" + IMPORT_BLOCK, 1)
                else:
                    idx = text.index(anchor)
                    eol = text.index("\n", idx) + 1
                    text = text[:eol] + IMPORT_BLOCK + text[eol:]
                inserted = True
                changed = True
                break
        if not inserted:
            raise RuntimeError(f"No known import anchor found in {tasks_path}")

    m = BRANCH_RE.search(text)
    if not m:
        raise RuntimeError(f"Multi-output backbone branch not found in {tasks_path}")
    branch_head = m.group(1)
    missing = [name for name in CLASS_NAMES if name not in branch_head]
    if missing:
        replacement = branch_head + ", " + ", ".join(missing) + "):"
        text = text[: m.start()] + replacement + text[m.end() :]
        changed = True

    if changed:
        tasks_path.write_text(text, encoding="utf-8")
        print(f"[OK] Patched {tasks_path} with UAV_R18Budget_8Backbones_Suite ({len(CLASS_NAMES)} classes).")
    else:
        print(f"[OK] {tasks_path} already patched with UAV_R18Budget_8Backbones_Suite.")


def uninstall_patch(tasks_path: Path = TASKS_PY) -> None:
    text = tasks_path.read_text(encoding="utf-8")
    changed = False

    if IMPORT_BEGIN in text and IMPORT_END in text:
        s = text.index(IMPORT_BEGIN)
        e = text.index(IMPORT_END) + len(IMPORT_END)
        if e < len(text) and text[e] == "\n":
            e += 1
        if s > 0 and text[s - 1] == "\n":
            s -= 1
        text = text[:s] + text[e:]
        changed = True

    m = BRANCH_RE.search(text)
    if m:
        cleaned = m.group(0)
        for name in CLASS_NAMES:
            cleaned = cleaned.replace(f", {name}", "").replace(f"{name}, ", "")
        if cleaned != m.group(0):
            text = text[: m.start()] + cleaned + text[m.end() :]
            changed = True

    if changed:
        tasks_path.write_text(text, encoding="utf-8")
        print(f"[OK] Uninstalled UAV_R18Budget_8Backbones_Suite patch from {tasks_path}.")
    else:
        print(f"[OK] {tasks_path} had no UAV_R18Budget_8Backbones_Suite patch.")


def main() -> None:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--apply", action="store_true")
    g.add_argument("--uninstall", action="store_true")
    ap.add_argument("--tasks-py", default=str(TASKS_PY))
    args = ap.parse_args()
    tp = Path(args.tasks_py).resolve()
    if args.apply:
        apply_patch(tp)
    else:
        uninstall_patch(tp)


if __name__ == "__main__":
    main()
