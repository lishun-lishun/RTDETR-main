"""Use existing RT-DETR validator. Val is default; test requires explicit lock."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

try:
    from RTDETR_Neck_Rebuild._env import bootstrap_env
except ImportError:
    from _env import bootstrap_env

bootstrap_env()

from ultralytics import RTDETR


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--device", default="0")
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--frozen-test", action="store_true")
    p.add_argument("--output", required=True)
    a = p.parse_args()
    if a.split == "test" and not a.frozen_test:
        raise SystemExit("Use --frozen-test only after architecture selection is locked")
    out = Path(a.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise SystemExit("Output exists; choose a unique filename")
    r = RTDETR(a.weights).val(
        data=a.data,
        split=a.split,
        imgsz=640,
        batch=8,
        device=a.device,
        plots=False,
        save_json=True,
        project=str(out.parent),
        name=out.stem,
        exist_ok=False,
    )
    result = dict(
        weights=a.weights,
        data=a.data,
        split=a.split,
        metrics={k: float(v) for k, v in r.results_dict.items()},
        precision=float(r.box.mp),
        recall=float(r.box.mr),
        map50=float(r.box.map50),
        map75=float(r.box.map75),
        map=float(r.box.map),
    )
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
