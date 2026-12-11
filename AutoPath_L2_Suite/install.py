#!/usr/bin/env python3
"""Idempotent non-invasive registration of AutoPath V1 & V2 backbones into Ultralytics.

Registers: AutoPathExp32, AutoPathHRNet (V1) and AutoPathV2Exp32, AutoPathV2HRNet (V2).
After running `python AutoPath_L2_Suite/install.py --apply`, ANY standard Ultralytics
script (`RTDETR("best.pt")` -> `model.fuse()` / `model.val()`) automatically loads,
physically prunes inactive nodes & paths, fuses Conv+BN, and accelerates directly.
"""
import argparse
import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TASKS_PY = ROOT / "ultralytics" / "nn" / "tasks.py"
BRIDGE_PY = ROOT / "ultralytics" / "nn" / "modules" / "autopath_l2.py"

BRIDGE_CONTENT = (
    '"""Thin re-export bridge for AutoPath_L2_Suite (V1 + V2) backbones."""\n'
    "from AutoPath_L2_Suite.autopath_ops import AutoPathExp32, AutoPathHRNet\n"
    "from AutoPath_L2_Suite.autopath_v2_ops import AutoPathV2Exp32, AutoPathV2HRNet\n\n"
    '__all__ = ["AutoPathExp32", "AutoPathHRNet", "AutoPathV2Exp32", "AutoPathV2HRNet"]\n'
)

IMPORT_MARK = (
    "# >>> AUTOPATH_L2_SUITE >>>\n"
    "from ultralytics.nn.modules.autopath_l2 import AutoPathExp32, AutoPathHRNet, AutoPathV2Exp32, AutoPathV2HRNet\n"
    "# <<< AUTOPATH_L2_SUITE <<<\n\n"
)

OLD_IMPORT_RE = re.compile(r"# >>> AUTOPATH_L2_SUITE >>>.*?# <<< AUTOPATH_L2_SUITE <<<\n+", re.DOTALL)
TUPLE_CLEAN_RE = re.compile(r",\s*AutoPath(?:V2)?(?:Exp32|HRNet)")

ANCHOR_PATTERN = re.compile(r"elif m in \(HRNetRepStarFast[^\n\)]*\):")
NEW_TUPLE_SUFFIX = ", AutoPathExp32, AutoPathHRNet, AutoPathV2Exp32, AutoPathV2HRNet):"


def patch_tasks(src: str, undo: bool = False) -> str:
    # First normalize by stripping any previous AutoPath registration cleanly
    cleaned = OLD_IMPORT_RE.sub("", src)
    cleaned = TUPLE_CLEAN_RE.sub("", cleaned)

    if undo:
        ast.parse(cleaned)
        return cleaned

    match = ANCHOR_PATTERN.search(cleaned)
    if match is None:
        raise RuntimeError(
            "Could not find expected HRNetRepStarFast parser anchor in ultralytics/nn/tasks.py. "
            "No file was modified."
        )
    anchor = match.group(0)
    if cleaned.count("\ndef parse_model(") != 1:
        raise RuntimeError("Unexpected parse_model layout in ultralytics/nn/tasks.py.")

    new_line = anchor[:-2] + NEW_TUPLE_SUFFIX
    out = cleaned.replace("\ndef parse_model(", "\n" + IMPORT_MARK + "def parse_model(", 1)
    out = out.replace(anchor, new_line, 1)
    ast.parse(out)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--apply", action="store_true", help="Write registration files.")
    p.add_argument("--uninstall", action="store_true", help="Remove registration cleanly.")
    args = p.parse_args()

    src = TASKS_PY.read_text(encoding="utf-8")
    out = patch_tasks(src, undo=args.uninstall)

    if args.uninstall:
        print(f"[UNINSTALL] tasks.py changed={out != src}, bridge exists={BRIDGE_PY.exists()}")
        if args.apply:
            if out != src:
                tmp = TASKS_PY.with_suffix(".autopath.tmp")
                tmp.write_text(out, encoding="utf-8")
                tmp.replace(TASKS_PY)
            if BRIDGE_PY.exists():
                BRIDGE_PY.unlink()
            print("[OK] Uninstalled AutoPath_L2_Suite registration.")
        else:
            print("Dry-run; add --apply to write.")
        return

    print(f"[INSTALL] tasks.py changed={out != src}, bridge={BRIDGE_PY}")
    if args.apply:
        BRIDGE_PY.write_text(BRIDGE_CONTENT, encoding="utf-8")
        if out != src:
            tmp = TASKS_PY.with_suffix(".autopath.tmp")
            tmp.write_text(out, encoding="utf-8")
            tmp.replace(TASKS_PY)
        print("[OK] Registered AutoPathExp32, AutoPathHRNet, AutoPathV2Exp32, AutoPathV2HRNet.")
    else:
        print("Dry-run; add --apply to write.")


if __name__ == "__main__":
    main()
