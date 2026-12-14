"""Evaluate a completed run using the upstream package and its resolved dataset."""
import argparse
import os
from pathlib import Path

import yaml

if __package__:
    from .official import activate, prepare
else:
    from official import activate, prepare


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, required=True, help="Dataset folder containing data.yaml and train/")
    p.add_argument("--device", default="0")
    p.add_argument("--split", choices=("test", "val"), default="test")
    args = p.parse_args()
    work = args.run.resolve()
    weights = work / "train/weights/best.pt"
    data = work / "data.yaml"
    if not weights.is_file() or args.split not in yaml.safe_load(data.read_bytes()):
        p.error("Missing checkpoint or dataset split")
    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    if not args.device.isdecimal() or (mask is not None and args.device not in mask.split(",")):
        p.error("Choose one visible physical GPU")
    prepare()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.device
    detector = activate(work, "eval")
    detector(str(weights)).val(data=str(data), split=args.split, imgsz=640, batch=16, device="",
                               project=str(work), name=args.split)


if __name__ == "__main__":
    main()
