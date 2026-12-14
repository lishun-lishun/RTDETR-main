"""Idempotent registration of R18DSPyramid in ultralytics/nn/tasks.py (lazy import, zero side effects)."""
from __future__ import annotations

import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TASKS = ROOT / "ultralytics/nn/tasks.py"

SNIPPET = """        elif t == "R18DSPyramid":
            from UAV_R18_DualStream_Suite.backbones import R18DSPyramid as m
            c2 = m.out_channels
"""

ANCHORS = (
    '        elif t == "R18APyramid":\n            from UAV_R18_A_Suite.backbones import R18APyramid as m\n            c2 = m.out_channels\n',
    '        elif t == "ScratchPyramid":\n            from UAV_Scratch_8_Suite.backbones import ScratchPyramid as m\n            c2 = m.out_channels\n',
)


def install(apply: bool = False) -> bool:
    text = TASKS.read_text(encoding="utf-8")
    if 'elif t == "R18DSPyramid":' in text:
        print(f"[OK] R18DSPyramid already registered in {TASKS}")
        return True
    for anchor in ANCHORS:
        if anchor in text:
            if apply:
                TASKS.write_text(text.replace(anchor, anchor + SNIPPET, 1), encoding="utf-8")
                print(f"[APPLIED] Registered R18DSPyramid in {TASKS}")
            else:
                print(f"[DRY-RUN] Ready to register R18DSPyramid in {TASKS} (pass --apply)")
            return True
    raise RuntimeError(f"Could not locate insertion anchor in {TASKS}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--apply", action="store_true", help="Write registration into ultralytics/nn/tasks.py")
    args = p.parse_args()
    install(apply=args.apply)


if __name__ == "__main__":
    main()
