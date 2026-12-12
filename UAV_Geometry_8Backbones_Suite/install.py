"""Install just the geometry imports and tuple-output parser case, once."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from UAV_Geometry_8Backbones_Suite.specs import CLASSES, ROOT

TASKS = ROOT / "ultralytics/nn/tasks.py"
IMPORT = ("# Geometry K01-K08\nfrom UAV_Geometry_8Backbones_Suite.backbones import (\n"
          + "".join(f"    {name},\n" for name in CLASSES) + ")\n")
CASE = ("        elif m in (\n" + "".join(f"            {name},\n" for name in CLASSES)
        + "        ):\n            c2 = tuple(m.out_channels)\n")


def install(path=TASKS, check=False):
    original = path.read_bytes()
    source = original.decode("utf-8").replace("\r\n", "\n")
    for anchor, block in (
        ("from ultralytics.nn.modules.exp28_plus import HRNetRepStarFast\n", IMPORT),
        ("        elif m is HRNetFeature:\n", CASE),
    ):
        if block not in source:
            if source.count(anchor) != 1 or (block == IMPORT and "# Geometry K01-K08" in source):
                raise RuntimeError(f"Unexpected parser layout near {anchor.strip()}")
            source = source.replace(anchor, block + anchor, 1)
    compile(source, str(path), "exec")
    updated = source.replace("\n", "\r\n").encode() if b"\r\n" in original else source.encode()
    if original != updated:
        if check:
            raise RuntimeError("Run python UAV_Geometry_8Backbones_Suite/install.py --apply")
        path.write_bytes(updated)
        return True
    return False


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--apply", action="store_true")
    mode.add_argument("--check", action="store_true")
    print("Registered K01-K08" if install(check=parser.parse_args().check) else "K01-K08 already registered")
