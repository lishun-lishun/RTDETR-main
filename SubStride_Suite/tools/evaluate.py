"""Evaluate an S0-S7 checkpoint with the official validator plus per-scale AP (AP50/75/80/90, AP50:95),
size bias, fine-level usage, and optionally the post-hoc size-calibration control.

--calibrate fits a per-size w/h correction on the TRAIN split predictions (no augmentation) and applies it to
the evaluated split. It is the control SSG must beat: a gain that the calibration also gives is not a
mechanism gain.
  python SubStride_Suite/tools/evaluate.py --weights <run>/weights/best_e150.pt --split val --out <run>/_eval_val
Use --split test only for the final report, after the model choice is fixed on val.
"""

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def arguments():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--data", type=Path, default=ROOT / "dataset/DUT-Anti-UAV.yaml")
    p.add_argument("--split", choices=("val", "test"), default="val")
    p.add_argument("--device", default="0")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--calibrate", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    return p.parse_args()


def run_split(weights, data_yaml, split, device, batch, out):
    from SubStride_Suite.core import summarize_stats, take_stats
    from SubStride_Suite.validator import SSGValidator

    args = dict(model=str(weights), data=str(data_yaml), split=split, imgsz=640, batch=batch, device=device,
                half=False, rect=False, plots=False, save_json=False, conf=0.001, project=str(out), name=split,
                exist_ok=True, verbose=False)
    v = SSGValidator(args=args)
    v.collect = []
    results = v(model=str(weights))
    stats = summarize_stats(take_stats(getattr(v, "ssg_model", None)))
    return results, v.collect, stats


def main():
    a = arguments()
    from UAV_Geometry_8Backbones_Suite.runtime import bind_gpu, dataset_config, write_data

    bind_gpu(a.device)
    os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
    import torch

    from SubStride_Suite import metrics
    from SubStride_Suite.core import SSGDecoder

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    ck = torch.load(a.weights, map_location="cpu", weights_only=False)
    head = (ck.get("ema") or ck["model"]).model[-1]
    ssg = head.ssg_cfg if isinstance(head, SSGDecoder) else None
    a.out.mkdir(parents=True, exist_ok=True)
    data_yaml = write_data(dataset_config(a.data.stem, a.data, required=("train", a.split)), a.out / "_data")

    results, recs, stats = run_split(a.weights, data_yaml, a.split, "0", a.batch, a.out)
    rows = metrics.scale_table(recs, 640)
    report = dict(weights=str(a.weights), split=a.split, ssg=ssg,
                  validator={k: float(v) for k, v in results.items()}, per_scale=rows,
                  size_bias=metrics.size_bias(recs, 640), ssg_stats=stats)
    md = [f"# {a.weights} on {a.split} (640, ssg={ssg})", "",
          f"Validator: mAP50 {results['metrics/mAP50(B)']:.4f}, mAP50:95 {results['metrics/mAP50-95(B)']:.4f}, "
          f"P {results['metrics/precision(B)']:.4f}, R {results['metrics/recall(B)']:.4f}", "", metrics.markdown(rows), "",
          "Median predicted/GT area of matched boxes: " + ", ".join(
              f"{k} {v[0]:.3f} (n={v[1]})" for k, v in report["size_bias"].items() if v[0] is not None)]
    if ssg and ssg["fine"]:
        md.append(f"Fine-level gate: small queries {stats['gate_small']}, large {stats['gate_large']}; "
                  f"|fine|/|native| small {stats['fine_ratio_small']}, large {stats['fine_ratio_large']}")
    if a.calibrate:
        _, train_recs, _ = run_split(a.weights, data_yaml, "train", "0", a.batch, a.out)
        cal = metrics.fit_calibration(train_recs, 640)
        cal_rows = metrics.scale_table(metrics.apply_calibration(recs, cal, 640), 640)
        report.update(calibration=cal, per_scale_calibrated=cal_rows)
        md += ["", "## Post-hoc size calibration (fitted on train predictions)", "", metrics.markdown(cal_rows)]
    (a.out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (a.out / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
