"""Check the S–V necks on synthetic data and optionally time fused networks at 640."""

import argparse
import copy
import json
from pathlib import Path
from statistics import median
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Reuse the suite's local import setup, inference graph traversal, FLOP estimator
# and alternating baseline/candidate timing loop.
from rtdetr_neck_innovations.verify_repedge_pan import (
    bench_pair, forward_pre_decoder, load_yaml_nopre, randomize_bns, safe_gflops,
)
import torch
import yaml
from ultralytics.nn.tasks import RTDETRDetectionModel

CONFIG_DIR = Path(__file__).resolve().parent / "configs"
BASELINES = {
    "r18": ROOT / "ultralytics/cfg/models/rt-detr/rtdetr-r18.yaml",
    "imp1": ROOT / "RTDETR_Final_Paper_Suite/configs/final_imp1_backbone_hrnetstarfast.yaml",
}


def log(check, **values):
    print(json.dumps({"check": check, **values}, allow_nan=False), flush=True)


def build(path):
    return RTDETRDetectionModel(load_yaml_nopre(path, nc=1), nc=1, verbose=False)


@torch.no_grad()
def check_forward(model, device):
    shapes = []
    def capture(_, args):
        shapes.extend(tuple(x.shape) for x in args[0])

    hook = model.model[-1].register_forward_pre_hook(capture)
    try:
        out = model.to(device).eval()(torch.rand(1, 3, 640, 640, device=device))[0]
    finally:
        hook.remove()
    assert out.shape == (1, 300, 5) and torch.isfinite(out).all(), out.shape
    assert shapes == [(1, 256, n, n) for n in (80, 40, 20)], shapes


def check_backward(model, device):
    """Exercise the real Hungarian/DN loss on a mixed batch and an empty batch."""
    model.to(device).train()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
    gpu = device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=gpu, init_scale=1.0)
    for num_gt in (2, 0):
        torch.manual_seed(31)
        batch = {
            "img": torch.rand(2, 3, 192, 192, device=device),
            "batch_idx": torch.tensor([0, 0], dtype=torch.long)[:num_gt],
            "cls": torch.zeros(num_gt, 1),
            "bboxes": torch.tensor([[.25, .4, 6/192, 8/192], [.73, .8, 12/192, 14/192]])[:num_gt],
        }
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, enabled=gpu, dtype=torch.float16 if gpu else torch.bfloat16):
            loss, _ = model(batch)
        assert torch.isfinite(loss).all(), f"nonfinite loss with {num_gt} GTs"
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        gradients = [p.grad for p in model.parameters() if p.grad is not None]
        assert gradients and all(torch.isfinite(g).all() for g in gradients), f"nonfinite gradients ({num_gt} GTs)"
        for layer in model.model:
            if type(layer).__module__.startswith("rtdetr_neck_v5"):
                assert any(p.grad is not None and p.grad.abs().max() > 0 for p in layer.parameters()), type(layer)
        scaler.update()
    optimizer.zero_grad(set_to_none=True)


@torch.no_grad()
def check_fusion(model, backbone_depth):
    model = copy.deepcopy(model).cpu().double().eval()
    randomize_bns(model, backbone_depth)
    # In particular, zero-initialized parameters that control a residual or
    # a phase kernel must contribute during the equivalence comparison.
    for layer in model.model[backbone_depth:-1].modules():
        if type(layer).__module__.startswith("rtdetr_neck_v5"):
            for p in layer.parameters(recurse=False):
                p.add_(0.05 * torch.randn_like(p))
    x = torch.rand(1, 3, 192, 192, dtype=torch.float64)
    before = forward_pre_decoder(model, x)
    fused = model.fuse(verbose=False)
    after = forward_pre_decoder(fused, x)
    diffs = [(a-b).abs().max().item() for a, b in zip(before, after)]
    assert len(diffs) == 3 and all(d < 1e-4 for d in diffs), diffs
    return max(diffs)


def profile_model(model):
    params = sum(p.numel() for p in model.parameters())
    gflops = safe_gflops(model, 640)
    if gflops <= 0:
        raise RuntimeError("GFLOP measurement failed for this model")
    return {"deploy_params": params, "gflops_640": round(gflops, 3)}


def measure_pair(base, candidate, device, args):
    timings = {}
    for label, batch, half in (("fp16_b16", 16, True), ("fp32_b1", 1, False)):
        *_, samples = bench_pair(base, candidate, device, batch, half, 640,
                                 args.bench_warmup, args.bench_iters, args.bench_rounds)
        a, b = samples["baseline"], samples["candidate"]
        ratio = [v/u for u, v in zip(a, b)]
        delay = median(b)
        timings[label] = {
            "baseline_ms_per_image": round(median(a), 4),
            "candidate_ms_per_image": round(delay, 4),
            "candidate_fps": round(1000/delay, 2),
            "median_paired_ratio": round(median(ratio), 4),
            "paired_ratios": [round(v, 4) for v in ratio],
            "median_no_slower": median(ratio) <= 1,
        }
    return timings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=list("stuv"))
    parser.add_argument("--backbone", choices=BASELINES)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--bench", action="store_true", help="Time candidate vs native neck on the visible GPU")
    parser.add_argument("--bench-warmup", type=int, default=15)
    parser.add_argument("--bench-iters", type=int, default=30)
    parser.add_argument("--bench-rounds", type=int, default=4)
    args = parser.parse_args()
    if min(args.bench_warmup, args.bench_iters, args.bench_rounds) < 1:
        parser.error("Benchmark counts must be positive")
    device = torch.device("cuda:0" if torch.cuda.is_available() and not args.cpu else "cpu")
    if args.bench and device.type != "cuda":
        parser.error("--bench requires a CUDA GPU")
    gpu = torch.cuda.get_device_name(device) if device.type == "cuda" else None
    log("environment", torch_version=str(torch.__version__), gpu=gpu, bench=args.bench,
        batch16_unit="ms/image", warmup=args.bench_warmup, iterations=args.bench_iters, rounds=args.bench_rounds)
    for bk, path in BASELINES.items():
        if args.backbone and args.backbone != bk:
            continue
        expected = yaml.safe_load(path.read_text(encoding="utf-8"))
        torch.manual_seed(7)
        base = build(path).eval().fuse(verbose=False)
        log("reference", backbone=bk, **profile_model(base))
        for variant in (args.variant or "stuv"):
            paths = sorted(CONFIG_DIR.glob(f"{bk}_neck_{variant}_*.yaml"))
            if len(paths) != 1:
                raise ValueError(f"Expected one YAML for {bk}/{variant}, found {paths}")
            candidate_path = paths[0]
            cfg = yaml.safe_load(candidate_path.read_text(encoding="utf-8"))
            assert cfg["backbone"] == expected["backbone"], candidate_path
            assert cfg["head"][-1][1:] == expected["head"][-1][1:], candidate_path
            torch.manual_seed(7)
            model = build(candidate_path)
            check_forward(model, device)
            diff = check_fusion(model.cpu(), len(cfg["backbone"]))
            fused = copy.deepcopy(model).eval().fuse(verbose=False)
            check_forward(fused, device)
            fused.cpu()
            check_backward(model, device)
            del model
            log("structural_pass", name=candidate_path.stem, nc=1, output=[1, 300, 5],
                backward="AMP FP16" if gpu else "FP32", gt_counts=[2, 0], max_abs_diff_fp64=diff,
                **profile_model(fused))
            if args.bench:
                log("timing_diagnostic", name=candidate_path.stem, **measure_pair(base, fused, device, args))
            del fused


if __name__ == "__main__":
    main()
