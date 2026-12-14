"""Idempotent registration of FrontierR18Pyramid in ultralytics/nn/tasks.py (lazy import, zero side effects)."""
from __future__ import annotations

import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TASKS = ROOT / "ultralytics/nn/tasks.py"

SNIPPET = """        elif t == "FrontierR18Pyramid":
            from UAV_Frontier_R18_Suite.backbones import FrontierR18Pyramid as m
            c2 = m.out_channels
"""

ANCHORS = (
    '        elif t == "R18DSPyramid":\n            from UAV_R18_DualStream_Suite.backbones import R18DSPyramid as m\n            c2 = m.out_channels\n',
    '        elif t == "R18APyramid":\n            from UAV_R18_A_Suite.backbones import R18APyramid as m\n            c2 = m.out_channels\n',
    '        elif t == "ScratchPyramid":\n            from UAV_Scratch_8_Suite.backbones import ScratchPyramid as m\n            c2 = m.out_channels\n',
)


def install(apply: bool = False) -> bool:
    raw = TASKS.read_bytes()
    crlf = b"\r\n" in raw
    text = raw.decode("utf-8").replace("\r\n", "\n")
    if 'elif t == "FrontierR18Pyramid":' in text:
        print(f"[OK] FrontierR18Pyramid already registered in {TASKS}")
        return True
    for anchor in ANCHORS:
        if anchor in text:
            if apply:
                new = text.replace(anchor, anchor + SNIPPET, 1)
                if crlf:
                    new = new.replace("\n", "\r\n")
                TASKS.write_bytes(new.encode("utf-8"))
                print(f"[APPLIED] Registered FrontierR18Pyramid in {TASKS}")
            else:
                print(f"[DRY-RUN] Ready to register FrontierR18Pyramid in {TASKS} (pass --apply)")
            return True
    raise RuntimeError(f"Could not locate insertion anchor in {TASKS}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--apply", action="store_true", help="Write registration into ultralytics/nn/tasks.py")
    install(apply=p.parse_args().apply)


if __name__ == "__main__":
    main()
