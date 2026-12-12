"""Validate trained checkpoints and pair every timing with the same original B4 on one GPU."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from UAV_B4_Neck_Suite.specs import DEFAULT_PROJECT, NAMES, ROOT, output, select
from UAV_B4_Neck_Suite.train_single_exp import recipe, validate_run
from UAV_Geometry_8Backbones_Suite.runtime import DATASETS, bind_gpu, cuda_fp32, dataset_config, write_data
from UAV_Geometry_8Backbones_Suite.eval_10exps import convergence, extract_metrics, save_tables
from UAV_Geometry_8Backbones_Suite.speed_gate import count_flops, timing_args, timing_options, timing_pair


def comparison_runs(args, parent):
    selected = select(args.only)
    ref = parent / NAMES["N00"]
    legacy = ROOT / "Final_UAV_10Backbones" / args.dataset / "04_B4_FullStage1_S3"
    if args.reference:
        ref = args.reference.resolve()
        if ref.name == "best.pt":
            ref = ref.parent.parent
    elif not args.smoke and not ref.exists() and legacy.is_dir():
        ref = legacy
    if not ref.is_dir():
        raise FileNotFoundError(f"Supply --reference with the B4 run directory or train --only N00: {ref}")
    return {"N00": ref, **{c: parent / NAMES[c] for c in selected if c != "N00"}}


def detail_change(model, val, count):
    """Relative L2 change of the projected P3 detail. Diagnostic only, outside latency and AP."""
    import cv2
    import torch
    from UAV_B4_Neck_Suite.necks import Detail

    if count <= 0:
        return {}
    files = sorted(p for p in Path(val).rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"})
    if not files:
        return {}
    indices = torch.linspace(0, len(files) - 1, min(count, len(files))).long().tolist()
    buf, change, energy = {}, 0., 0.
    detail = Detail()
    hooks = [model.model[i].register_forward_hook(lambda m, x, y, i=i: buf.update({i: detail(y)}))
             for i in (13, 15)]
    try:
        with torch.inference_mode():
            for idx in indices:
                img = cv2.imread(str(files[idx]))
                if img is None:
                    raise ValueError(f"Unreadable diagnostic image: {files[idx]}")
                rgb = cv2.resize(img, (640, 640))[:, :, ::-1].copy()
                model(torch.from_numpy(rgb).permute(2, 0, 1)[None].float() / 255)
                change += float((buf[15] - buf[13]).square().sum())
                energy += float(buf[13].square().sum())
    finally:
        for hook in hooks:
            hook.remove()
    return dict(val_probe_images=len(indices), val_P3_detail_relative_change=(change / max(energy, 1e-12)) ** .5)


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--dataset", choices=DATASETS, default=DATASETS[0])
    p.add_argument("--data", type=Path)
    p.add_argument("--project", type=Path, default=DEFAULT_PROJECT)
    p.add_argument("--reference", type=Path, help="Original 04_B4_FullStage1_S3 run or its best.pt")
    p.add_argument("--only", default="all")
    p.add_argument("--split", choices=("val", "test"), default="val")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--probe-images", type=int, default=24)
    timing_options(p)
    args = p.parse_args()
    parent = output(args.project, args.dataset, args.smoke)
    runs = comparison_runs(args, parent)
    split = "val" if args.smoke else args.split
    out = parent / "_eval_summary" / split
    out.mkdir(parents=True, exist_ok=True)
    if args.smoke:
        data = runs["N00"] / "_data/data.yaml"
    else:
        data = write_data(dataset_config(args.dataset, args.data, ("val", split)), out)
    val = yaml.safe_load(data.read_text(encoding="utf-8"))["val"]
    bind_gpu(args.device)
    import torch
    from ultralytics import RTDETR

    cuda_fp32()
    expected = recipe(args.smoke)
    hashes = {}
    for code, run in runs.items():
        validate_run(run, expected)
        audit = run / "b4_run.json"
        if audit.is_file():
            record = json.loads(audit.read_text(encoding="utf-8"))
            if record["code"] != code:
                raise ValueError(f"Wrong run {run}")
            hashes[code] = record["w18_sha256"]
    if len(set(hashes.values())) > 1:
        raise ValueError("Different W18 initializations detected across these runs.")
    if "N00" not in hashes:
        print("[WARN] Legacy B4 has no W18 hash. Initialization equivalence is unverified.")
    meta = dict(dataset=args.dataset, split=split, smoke=args.smoke, data=str(data), reference=str(runs["N00"]),
                w18_sha256=hashes, gpu=torch.cuda.get_device_name(0), torch=str(torch.__version__),
                input_size=640, batch=8, timing_warmup_iters_rounds=timing_args(args))
    ref, rows = None, []
    for code, run in runs.items():
        name = NAMES[code]
        pt = run / "weights/best.pt"
        det = RTDETR(str(pt))
        layers = det.model.model
        if (type(layers[0]).__name__ != "B4_FullStage1_S3" or det.model.yaml.get("b4_neck", "N00") != code
                or getattr(layers[15], "mode", "N00") != code):
            raise ValueError(f"Checkpoint does not match {code}: {pt}")
        metrics = det.val(data=str(data), split=split, device="", imgsz=640, batch=8, workers=4,
                          half=False, max_det=300, plots=False, verbose=False, project=str(out),
                          name=name, exist_ok=True, save_json=False)
        model = det.model.cpu().float().eval().fuse(verbose=False)
        if ref is None:
            ref = model
        with torch.no_grad():
            gf, counter = count_flops(model, torch.rand(1, 3, 640, 640))
        row = dict(name=name, weights=str(pt), size_mib=pt.stat().st_size / 1048576,
                   params_m=sum(p.numel() for p in model.parameters()) / 1e6, gflops=gf, counter=counter,
                   gamma=float(layers[0].gamma.detach()), **convergence(run), **extract_metrics(metrics.box),
                   **detail_change(model, val, args.probe_images))
        if rows and row["params_m"] != rows[0]["params_m"]:
            raise ValueError(f"Deployment parameter count changed for {code}")
        for mode, stats in timing_pair(ref, model, *timing_args(args)).items():
            for k, v in stats.items():
                row[mode + "_" + k.replace("r18_ms", "b4_ms")] = v
        for k in ("P", "R", "F1", "mAP50", "mAP75", "mAP50_95"):
            row[f"delta_B4_{k}_pp"] = 100 * (row[k] - rows[0][k]) if rows else 0.
        rows.append(row)
        print(f"[EVAL] {code} mAP50:95={row['mAP50_95']:.4f}", flush=True)
        del det, metrics, model, layers
    save_tables(out, rows, meta)
    print(f"[SAVED] {out}")


if __name__ == "__main__":
    main()
