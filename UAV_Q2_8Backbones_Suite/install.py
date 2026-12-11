#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Idempotent installer registering UAV_Q2_8Backbones_Suite classes in ultralytics/nn/tasks.py."""
from __future__ import annotations

import argparse
import re
from pathlib import Path

SUITE_DIR = Path(__file__).resolve().parent
REPO_ROOT = SUITE_DIR.parent
TASKS_PY = REPO_ROOT / "ultralytics" / "nn" / "tasks.py"

Q2_CLASS_NAMES = (
    "UAVQ2Backbone",
    "Q1_SHFNet",
    "Q2_SPDWaveNet",
    "Q3_IsoDoGNet",
    "Q4_RepHMSKNet",
    "Q5_AsymTDGNet",
    "Q6_DualMacroMicroNet",
    "Q7_SubGridCoordNet",
    "Q8_AeroApexNet",
)

IMPORT_BEGIN = "# >>> [UAV_Q2_8BACKBONES_BEGIN] >>>"
IMPORT_END = "# <<< [UAV_Q2_8BACKBONES_END] <<<"
IMPORT_BLOCK = (
    f"{IMPORT_BEGIN}\n"
    "from UAV_Q2_8Backbones_Suite.q2_backbones import (\n"
    "    UAVQ2Backbone,\n"
    "    Q1_SHFNet,\n"
    "    Q2_SPDWaveNet,\n"
    "    Q3_IsoDoGNet,\n"
    "    Q4_RepHMSKNet,\n"
    "    Q5_AsymTDGNet,\n"
    "    Q6_DualMacroMicroNet,\n"
    "    Q7_SubGridCoordNet,\n"
    "    Q8_AeroApexNet,\n"
    ")\n"
    f"{IMPORT_END}\n"
)
ANCHOR_IMPORT = "# <<< [EXP28_PLUS_END] <<<"
BRANCH_RE = re.compile(r"(elif m in \([^\n]*HRNetRepStarFast[^\n]*?)\):")


def apply_patch() -> None:
    text = TASKS_PY.read_text(encoding="utf-8")
    changed = False

    if IMPORT_BEGIN not in text:
        if ANCHOR_IMPORT not in text:
            raise RuntimeError(f"Anchor not found in {TASKS_PY}: {ANCHOR_IMPORT}")
        text = text.replace(ANCHOR_IMPORT, ANCHOR_IMPORT + "\n" + IMPORT_BLOCK, 1)
        changed = True

    m = BRANCH_RE.search(text)
    if not m:
        raise RuntimeError(f"Multi-output backbone branch not found in {TASKS_PY}")
    branch_head = m.group(1)
    missing = [name for name in Q2_CLASS_NAMES if name not in branch_head]
    if missing:
        replacement = branch_head + ", " + ", ".join(missing) + "):"
        text = text[: m.start()] + replacement + text[m.end() :]
        changed = True

    if changed:
        TASKS_PY.write_text(text, encoding="utf-8")
        print(f"[OK] Patched {TASKS_PY} with UAV_Q2_8Backbones_Suite ({len(Q2_CLASS_NAMES)} classes).")
    else:
        print(f"[OK] {TASKS_PY} already patched with UAV_Q2_8Backbones_Suite.")


def uninstall_patch() -> None:
    text = TASKS_PY.read_text(encoding="utf-8")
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
        for name in Q2_CLASS_NAMES:
            cleaned = cleaned.replace(f", {name}", "").replace(f"{name}, ", "")
        if cleaned != m.group(0):
            text = text[: m.start()] + cleaned + text[m.end() :]
            changed = True

    if changed:
        TASKS_PY.write_text(text, encoding="utf-8")
        print(f"[OK] Uninstalled UAV_Q2_8Backbones_Suite patch from {TASKS_PY}.")
    else:
        print(f"[OK] {TASKS_PY} had no UAV_Q2_8Backbones_Suite patch.")


def main() -> None:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--apply", action="store_true")
    g.add_argument("--uninstall", action="store_true")
    args = ap.parse_args()
    if args.apply:
        apply_patch()
    else:
        uninstall_patch()


if __name__ == "__main__":
    main()
