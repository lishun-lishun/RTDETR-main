"""Zero-training, full-detector gate. Run from the checkout with python -m."""
import argparse
import json
import math
import os
import statistics
from pathlib import Path

import torch
import yaml
from torch.utils.flop_counter import FlopCounterMode
from ultralytics.nn.tasks import RTDETRDetectionModel
from Exp32_Demand_Fusion.benchmark import time_one
from . import SGF_VARIANTS

ROOT = Path(__file__).resolve().parents[1]
MODELS = ("r18", *SGF_VARIANTS, "hgnetv2_b2", "hgnetv2_b2_sgf")


def build_model(name):
    if name == "r18":
        path = ROOT / "UAV_Q2_8Backbones_Suite/configs/00_Baseline_R18.yaml"
    else:
        path = ROOT / "ultralytics/cfg/models/rt-detr/rtdetr_hgnetv2_b2.yaml"
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    if name in SGF_VARIANTS:
        cfg["backbone"][0][3] = [f"sgf_{name}", False]
    elif name.startswith("hgnetv2"):
        cfg["backbone"][0][3] = [name, False]
    torch.manual_seed(0)
    return RTDETRDetectionModel(cfg, nc=1, verbose=False).eval()


@torch.inference_mode()
def run(args):
    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    if not args.diagnostic and (mask != "6" or os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID"):
        raise SystemExit("Set CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=6 for the formal gate.")
    device = torch.device("cuda:0")
    gpu = torch.cuda.get_device_name(device)
    if not args.diagnostic and gpu != "NVIDIA GeForce RTX 4090":
        raise SystemExit(f"Formal gate requires RTX 4090, found {gpu}")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    names = list(dict.fromkeys(["r18", *args.models]))
    rows = {}
    report = dict(gpu=gpu, visible_devices=mask, torch=torch.__version__, cuda=torch.version.cuda,
                  diagnostic=args.diagnostic, shape=640, tf32=False, warmup=args.warmup,
                  iterations=args.iters, repeats=args.repeat, models=rows)
    # Keep FP32 masters on the host. Each precision is measured independently.
    masters = {}
    for name in names:
        model = build_model(name).fuse(verbose=False).eval()
        with FlopCounterMode(display=False) as counter:
            sample = model(torch.zeros(1, 3, 640, 640))
        if not torch.isfinite(sample[0]).all():
            raise ValueError(f"Nonfinite deployed detector output: {name}")
        params = sum(p.numel() for p in model.parameters())
        rows[name] = dict(parameters=params, fp16_parameter_MiB=params * 2 / 2**20,
                          supported_gflops=counter.get_total_flops() / 1e9)
        masters[name] = model
    for dtype, batch, label in ((torch.float32, 1, "fp32_b1"), (torch.float16, 16, "fp16_b16")):
        samples = {name: [] for name in names}
        x = torch.randn(batch, 3, 640, 640, device=device, dtype=dtype)
        for r in range(args.repeat):
            order = names if r % 2 == 0 else list(reversed(names))
            for name in order:
                # FP16 is always the final measurement; no conversion back to FP32.
                model = masters[name].to(device=device, dtype=dtype)
                if not torch.isfinite(model(x)[0]).all():
                    raise ValueError(f"Nonfinite {label} output: {name}")
                samples[name].extend(time_one(model, x, args.warmup, args.iters))
                model.cpu()
        for name, values in samples.items():
            median = statistics.median(values)
            rows[name][label] = dict(median_ms_per_image=median, fps=1000 / median,
                                     p95_ms=sorted(values)[math.ceil(.95 * len(values)) - 1])
    for name in names:
        row = rows[name]
        ratios = {label: row[label]["median_ms_per_image"] / rows["r18"][label]["median_ms_per_image"]
                  for label in ("fp32_b1", "fp16_b16")}
        row["latency_vs_r18"] = ratios
        if name != "r18":
            row["within_budget"] = row["supported_gflops"] <= 47 and max(ratios.values()) <= 1.05
            row["formal_pass"] = None if args.diagnostic else row["within_budget"]
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=["s0", "s1", "s2"])
    parser.add_argument("--diagnostic", action="store_true")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--repeat", type=int, default=4)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if min(args.iters, args.repeat, args.warmup) < 1 or args.out.exists():
        parser.error("Use positive iteration counts and a fresh output path.")
    report = run(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
