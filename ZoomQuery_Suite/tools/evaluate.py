"""Evaluate a Z0-Z7 checkpoint with the official validator plus per-scale AP, size bias and zoom statistics.

The zoom source (native frame, 640 input or none) and the input size are read from the checkpoint.
--calibrate also runs the post-hoc size-calibration control: the per-size w/h correction is fitted on the
TRAIN split predictions (no augmentation) and applied to the evaluated split.
  python ZoomQuery_Suite/tools/evaluate.py --weights <run>/weights/best_e150.pt --split val --out <run>/_eval_val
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


def run_split(weights, data_yaml, split, imgsz, source, device, batch, out):
    from ZoomQuery_Suite.core import summarize_stats, take_stats
    from ZoomQuery_Suite.data import ZoomValidator

    args = dict(model=str(weights), data=str(data_yaml), split=split, imgsz=imgsz, batch=batch, device=device,
                half=False, rect=False, plots=False, save_json=False, conf=0.001, project=str(out), name=split,
                exist_ok=True, verbose=False)
    v = ZoomValidator(args=args)
    v.zoom_source = source
    v.collect = []
    results = v(model=str(weights))
    stats = summarize_stats(take_stats(getattr(v, "zq_model", None)))  # AutoBackend wrapping the loaded model
    return results, v.collect, stats


def main():
    a = arguments()
    from UAV_Geometry_8Backbones_Suite.runtime import bind_gpu, dataset_config, write_data

    bind_gpu(a.device)
    os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
    import torch

    from ZoomQuery_Suite import metrics
    from ZoomQuery_Suite.core import ZoomDecoder

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    ck = torch.load(a.weights, map_location="cpu", weights_only=False)
    model = ck.get("ema") or ck["model"]
    head = model.model[-1]
    source = head.zq_cfg["source"] if isinstance(head, ZoomDecoder) else None
    imgsz = int((ck.get("train_args") or {}).get("imgsz", 640))
    a.out.mkdir(parents=True, exist_ok=True)
    data_yaml = write_data(dataset_config(a.data.stem, a.data, required=("train", a.split)), a.out / "_data")

    results, recs, stats = run_split(a.weights, data_yaml, a.split, imgsz, source, "0", a.batch, a.out)
    rows = metrics.scale_table(recs, imgsz)
    report = dict(weights=str(a.weights), split=a.split, imgsz=imgsz, zoom_source=source,
                  validator={k: float(v) for k, v in results.items()}, per_scale=rows,
                  size_bias=metrics.size_bias(recs, imgsz), zoom_stats=stats)
    md = [f"# {a.weights} on {a.split} (imgsz {imgsz}, zoom={source})", "",
          f"Validator: mAP50 {results['metrics/mAP50(B)']:.4f}, mAP50:95 {results['metrics/mAP50-95(B)']:.4f}, "
          f"P {results['metrics/precision(B)']:.4f}, R {results['metrics/recall(B)']:.4f}", "", metrics.markdown(rows), "",
          "Median predicted/GT area of matched boxes: " + ", ".join(
              f"{k} {v[0]:.3f} (n={v[1]})" for k, v in report["size_bias"].items() if v[0] is not None)]
    if source:
        md.append(f"Zoomed queries per image: {stats['match_per_image']:.1f} (mean gate {stats['mean_gate']}), "
                  f"forwards without evidence: {stats['skipped']}")
    if a.calibrate:
        _, train_recs, _ = run_split(a.weights, data_yaml, "train", imgsz, source, "0", a.batch, a.out)
        cal = metrics.fit_calibration(train_recs, imgsz)
        cal_rows = metrics.scale_table(metrics.apply_calibration(recs, cal, imgsz), imgsz)
        report.update(calibration=cal, per_scale_calibrated=cal_rows)
        md += ["", "## Post-hoc size calibration (fitted on train predictions)", "", metrics.markdown(cal_rows)]
    (a.out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (a.out / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
