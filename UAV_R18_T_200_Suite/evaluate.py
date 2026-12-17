"""Once all validation selections are locked, evaluate every checkpoint on one GPU."""
from __future__ import annotations

import argparse
import copy
import gc
import math
import statistics
from pathlib import Path

from UAV_Geometry_8Backbones_Suite.runtime import bind_gpu, cuda_fp32, write_data
from UAV_Geometry_8Backbones_Suite.speed_gate import count_flops
from UAV_R18_T_Suite import specs

from .protocol import NAMES, SPLITS, WEIGHTS, json_file, table, validated_runs


def benchmark(models, warmup, iters, rounds):
    """Measure only fused model.forward. Rotate the order of the three models each round."""
    import torch

    results = {name: {} for name in models}
    with torch.inference_mode():
        for precision, dtype in (("fp32", torch.float32), ("fp16", torch.float16)):
            for batch in (1, 16):
                mode = f"{precision}_b{batch}"
                generator = torch.Generator(device="cuda").manual_seed(0)
                images = torch.rand(batch, 3, 640, 640, device="cuda", generator=generator).to(dtype)
                nets = {k: copy.deepcopy(v).eval().to("cuda", dtype=dtype) for k, v in models.items()}
                samples = {k: [] for k in nets}
                order = list(nets)
                for k in order:
                    for _ in range(warmup):
                        pred = nets[k](images)[0]
                    if pred.shape != (batch, 300, 5) or not torch.isfinite(pred).all():
                        raise ValueError(f"Invalid {mode} predictions from {k}")
                torch.cuda.synchronize()
                for r in range(rounds):
                    for k in order:
                        events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                                  for _ in range(iters)]
                        for start, end in events:
                            start.record()
                            nets[k](images)
                            end.record()
                        torch.cuda.synchronize()
                        samples[k].extend(a.elapsed_time(b) for a, b in events)
                    order = order[1:] + order[:1]
                for k, values in samples.items():
                    ms = statistics.median(values)
                    if not math.isfinite(ms) or ms <= 0:
                        raise ValueError(f"Invalid timing {k}/{mode}")
                    results[k].update({mode + "_ms_batch": ms, mode + "_ms_image": ms / batch,
                                       mode + "_fps": 1000 * batch / ms,
                                       mode + "_p95_ms_batch": sorted(values)[math.ceil(len(values) * .95) - 1]})
                del nets, images, pred
                torch.cuda.empty_cache()
    return results


def accuracy(path, key, data, out, split, expected_images):
    import torch
    from ultralytics import RTDETR
    from UAV_Scratch_8_Suite.model import validate_graph
    from .metrics import AreaValidator

    detector = RTDETR(str(path))
    validate_graph(detector.model, NAMES[key], specs)
    m = detector.val(validator=AreaValidator, data=str(data), split=split, device="", imgsz=640,
                     batch=8, workers=4, rect=False, half=False, plots=False, max_det=300,
                     verbose=False, save_json=False, project=str(out), name=f"{key}_{path.stem}", exist_ok=True)
    extra = m.area_results
    if extra["images"] != expected_images or not extra["GT_all"]:
        raise ValueError(f"Unexpected evaluation split: {extra}")
    model = detector.model.cpu().float().eval().fuse(verbose=False)
    with torch.no_grad():
        gf, counter = count_flops(model, torch.zeros(1, 3, 640, 640))
    params = sum(p.numel() for p in model.parameters())
    expected_params = specs.BUDGET[specs.EXPERIMENTS[NAMES[key]]][0]
    if params != expected_params or not math.isfinite(gf) or gf <= 0:
        raise ValueError(f"Unexpected fused graph for {key}: {params}, {gf}")
    row = dict(Precision=float(m.box.mp), Recall=float(m.box.mr), AP50=float(m.box.map50),
               AP75=float(m.box.map75), AP50_95=float(m.box.map), **extra,
               params=params, params_M=params / 1e6, GFLOPs=gf, counter=counter)
    return model, row


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--device", default="0")
    p.add_argument("--smoke", action="store_true", help="Evaluate only smoke jobs on their tiny validation split")
    args = p.parse_args()
    root = args.run.resolve()
    audits, curves = validated_runs(root, args.smoke)
    out = root / ("_smoke_report" if args.smoke else "_report")
    out.mkdir(exist_ok=True)
    from .report import validation_report, comparison_report
    validation_report(out, curves, args.smoke)
    gpu = bind_gpu(args.device)
    import torch
    from pycocotools.cocoeval import COCOeval  # noqa: F401
    cuda_fp32()
    if args.smoke:
        data = root / NAMES["R18"] / "_data/data.yaml"
        split, expected, timing = "val", 2, (2, 3, 1)
    else:
        data = write_data(audits["R18"]["dataset"], out / "_data")
        split, expected, timing = "test", SPLITS["test"], (20, 50, 3)
    meta = dict(split=split, device=gpu, gpu=torch.cuda.get_device_name(0), torch=str(torch.__version__),
                cuda=torch.version.cuda, input=640, accuracy_batch=8, tf32=False,
                warmup=timing[0], iters=timing[1], rounds=timing[2], coco_max_dets=100,
                checkpoint_manifest={k: a["weights"] for k, a in audits.items()})
    json_file(out / "evaluation_plan.json", meta)
    rows = []
    for filename in WEIGHTS:
        models, group = {}, {}
        for key, name in NAMES.items():
            path = root / name / "weights" / filename
            which = audits[key]["weights"][filename]
            models[key], values = accuracy(path, key, data, out, split, expected)
            group[key] = dict(model=key, checkpoint=filename, epoch=which["epoch"], split=split, **values)
            print(f"[{split}] {key}/{filename} AP50:95={values['AP50_95']:.5f}", flush=True)
            json_file(out / f"{key}_{path.stem}_metrics.json", group[key])
            gc.collect()
            torch.cuda.empty_cache()
        speed = benchmark(models, *timing)
        rows.extend({**group[k], **speed[k]} for k in NAMES)
        del models
        table(out / f"{split}_comparison.csv", rows)
    json_file(out / "summary.json", dict(metadata=meta, results=rows))
    comparison_report(out, rows, args.smoke)
    print(f"[DONE] {out}", flush=True)


if __name__ == "__main__":
    main()
