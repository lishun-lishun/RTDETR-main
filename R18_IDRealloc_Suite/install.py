#!/usr/bin/env python3
"""Idempotent installer registering IDReallocResNet18 in ultralytics/nn/tasks.py."""
import argparse
import re
from pathlib import Path

SUITE_DIR = Path(__file__).resolve().parent
REPO_ROOT = SUITE_DIR.parent
TASKS_PY = REPO_ROOT / "ultralytics" / "nn" / "tasks.py"

IMPORT_BEGIN = "# >>> [ID_REALLOC_R18_BEGIN] >>>"
IMPORT_END = "# <<< [ID_REALLOC_R18_END] <<<"
IMPORT_BLOCK = (
    f"{IMPORT_BEGIN}\n"
    "from R18_IDRealloc_Suite.id_realloc_r18 import IDReallocResNet18\n"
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
    if "IDReallocResNet18" not in m.group(0):
        replacement = m.group(1) + ", IDReallocResNet18):"
        text = text[: m.start()] + replacement + text[m.end() :]
        changed = True

    if changed:
        TASKS_PY.write_text(text, encoding="utf-8")
        print(f"[OK] Patched {TASKS_PY} with IDReallocResNet18.")
    else:
        print(f"[OK] {TASKS_PY} already patched with IDReallocResNet18.")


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
    if m and "IDReallocResNet18" in m.group(0):
        cleaned = m.group(0).replace(", IDReallocResNet18", "").replace("IDReallocResNet18, ", "")
        text = text[: m.start()] + cleaned + text[m.end() :]
        changed = True

    if changed:
        TASKS_PY.write_text(text, encoding="utf-8")
        print(f"[OK] Uninstalled IDReallocResNet18 patch from {TASKS_PY}.")
    else:
        print(f"[OK] {TASKS_PY} had no IDReallocResNet18 patch.")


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
