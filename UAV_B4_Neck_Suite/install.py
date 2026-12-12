"""Portable, idempotent registration for checkouts that do not yet carry the two parser hooks."""
import argparse
from pathlib import Path

TASKS = Path(__file__).resolve().parents[1] / "ultralytics/nn/tasks.py"
BRANCH = '''        elif t == "B4_FullStage1_S3":
            from UAV_10Backbones_Suite.backbones import B4_FullStage1_S3 as m
            c2 = (80, 160, 224)
'''
HOOK = '''    if "b4_neck" in d:
        from UAV_B4_Neck_Suite.necks import adapt_b4_neck
        adapt_b4_neck(layers, save, d["b4_neck"])
'''


def install(path=TASKS, apply=False):
    raw = path.read_bytes()
    text = raw.decode("utf-8").replace("\r\n", "\n")
    before = text
    for anchor, block in (("        elif m is HRNetFeature:\n", BRANCH),
                          ("    return nn.Sequential(*layers), sorted(save)\n", HOOK)):
        if block in text:
            continue
        if text.count(anchor) != 1 or block.splitlines()[0] in text:
            raise RuntimeError(f"Unexpected parser layout in {path}, refused to overwrite.")
        text = text.replace(anchor, block + anchor, 1)
    if text == before:
        return
    if not apply:
        raise RuntimeError("Run python UAV_B4_Neck_Suite/install.py --apply once before starting the queue")
    compile(text, str(path), "exec")
    path.write_bytes(text.replace("\n", "\r\n" if b"\r\n" in raw else "\n").encode("utf-8"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--apply", action="store_true")
    install(apply=p.parse_args().apply)
    print("B4 and B4 neck parser hooks ready.")
