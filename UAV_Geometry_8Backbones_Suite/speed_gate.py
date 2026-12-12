"""Zero-training structural checks and paired CUDA timing on full RT-DETR models."""
from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from UAV_Geometry_8Backbones_Suite.runtime import bind_gpu, cuda_fp32
from UAV_Geometry_8Backbones_Suite.specs import CLASSES, DEFAULT_PROJECT, R18, model_file, select

MODES = (("fp16_b16", 16), ("fp16_b1", 1), ("fp32_b1", 1))


def count_flops(model, x):
    """Count the full 640 forward, including bmm. Report the actual counter used."""
    try:
        from torch.utils.flop_counter import FlopCounterMode
    except ImportError:
        from thop import profile
        macs, _ = profile(copy.deepcopy(model), inputs=(x,), verbose=False)
        return 2 * macs / 1e9, "thop (approximate, may omit functional ops)"
    with FlopCounterMode(display=False) as fc:
        model(x)
    return fc.get_total_flops() / 1e9, "torch.utils.flop_counter"


def capture(model, x):
    import torch
    captured = []
    hook = model.model[-1].register_forward_pre_hook(lambda _m, args: captured.extend(args[0]))
    try:
        pred = model(x)[0]
    finally:
        hook.remove()
    if [tuple(t.shape) for t in captured] != [(1, 256, s, s) for s in (80, 40, 20)]:
        raise RuntimeError("Invalid P3/P4/P5 decoder input shapes")
    if pred.shape != (1, 300, 5) or not torch.isfinite(pred).all():
        raise RuntimeError("Expected finite single-class [1, 300, 5] output")
    return pred, captured


def prediction_error(a, b):
    """Account for query permutations caused by tied top-k scores, never drop a query."""
    import torch
    err = (a - b).abs().max().item()
    if err > 1e-4:
        from scipy.optimize import linear_sum_assignment
        cost = torch.cdist(a[0], b[0], p=float("inf")).cpu().numpy()
        i, j = linear_sum_assignment(cost)
        err = float(cost[i, j].max())
    return err


def inspect_model(name):
    import torch
    from ultralytics.nn.tasks import RTDETRDetectionModel

    torch.manual_seed(0)
    model = RTDETRDetectionModel(str(model_file(name)), nc=1, verbose=False).cpu().float().eval()
    x = torch.rand(1, 3, 640, 640)
    with torch.no_grad():
        # Untrained HRNet residual stacks can exceed 1e8 with untouched BN buffers.
        # Calibrate the disposable timing model only. No gradients or weight updates.
        # Equal weighting of initial and batch moments avoids an overfit to one
        # tiny synthetic batch. This is never applied to trained checkpoints.
        for layer in model.modules():
            if isinstance(layer, torch.nn.BatchNorm2d):
                layer.momentum = 0.5
                layer.train()
        model(torch.rand(2, 3, 256, 256, generator=torch.Generator().manual_seed(0)))
        model.eval()
        y, before = capture(model, x)
        model.fuse(verbose=False)
        fused, after = capture(model, x)
        feature_error = max(float((a - b).abs().amax() / a.abs().amax().clamp_min(1e-5))
                            for a, b in zip(before, after))
        pred_error = prediction_error(y, fused)
        if not math.isfinite(feature_error) or feature_error > 1e-4 or pred_error > 1e-4:
            raise RuntimeError(f"Fusion mismatch: features={feature_error}, predictions={pred_error}")
        model.fuse(verbose=False)
        repeated, _ = capture(model, x)
        torch.testing.assert_close(fused, repeated, rtol=1e-5, atol=1e-6)
        gflops, counter = count_flops(model, x)
    params = sum(p.numel() for p in model.parameters()) / 1e6
    if not 0 < gflops < float("inf"):
        raise RuntimeError(f"Invalid FLOP count {gflops}")
    row = dict(name=name, params_m=params, gflops=gflops, counter=counter,
               feature_rel_error=feature_error, prediction_abs_error=pred_error,
               budget_ok=(9 <= params <= 13 and gflops <= 48) if name in CLASSES else None)
    return model, row


def timing_pair(reference, candidate, warmup=20, iters=50, rounds=3, *, tolerate_nonfinite=False):
    """Alternate test order. Latency units are milliseconds per image in every mode."""
    import torch

    results = {}
    with torch.inference_mode():
        for mode, batch in MODES:
            dtype = torch.float16 if mode.startswith("fp16") else torch.float32
            x = torch.rand(batch, 3, 640, 640, device="cuda", dtype=dtype,
                           generator=torch.Generator(device="cuda").manual_seed(0))
            models = [copy.deepcopy(m).to(device="cuda", dtype=dtype).eval()
                      for m in (reference, candidate)] if candidate is not reference else [
                          copy.deepcopy(reference).to(device="cuda", dtype=dtype).eval()]
            samples = [[] for _ in models]
            for idx, model in enumerate(models):
                for _ in range(warmup):
                    pred = model(x)[0]
                if not torch.isfinite(pred).all():
                    error = f"Non-finite {mode} predictions from {'R18' if idx == 0 else 'candidate'}"
                    if not tolerate_nonfinite:
                        raise RuntimeError(error)
                    results[mode] = dict(ms=None, fps=None, r18_ms=None, ratio=None, p95_ms=None, error=error)
                    break
            if mode in results:
                del models, model, pred, x
                continue
            torch.cuda.synchronize()
            for r in range(rounds):
                for idx in (range(len(models)) if r % 2 == 0 else reversed(range(len(models)))):
                    events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                              for _ in range(iters)]
                    for start, end in events:
                        start.record()
                        models[idx](x)
                        end.record()
                    torch.cuda.synchronize()
                    samples[idx].extend(start.elapsed_time(end) / batch for start, end in events)
            ms = statistics.median(samples[-1])
            ref_ms = statistics.median(samples[0])
            results[mode] = dict(ms=ms, fps=1000 / ms, r18_ms=ref_ms, ratio=ms / ref_ms,
                                 p95_ms=sorted(samples[-1])[math.ceil(0.95 * len(samples[-1])) - 1])
            del models, model, pred, x
    return results


def timing_options(p):
    p.add_argument("--device", default="0")
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--iters", type=int, default=50)
    p.add_argument("--rounds", type=int, default=3)


def timing_args(args):
    values = (args.warmup, args.iters, args.rounds)
    if min(values) < 1:
        raise ValueError("Warmup, iterations and rounds must be positive")
    return values


def save_report(out, rows, hardware, args):
    out.mkdir(parents=True, exist_ok=True)
    report = dict(hardware=hardware, imgsz=640, bn_calibration="one synthetic 2x256x256 pass, seed 0, BN momentum 0.5",
                  timings=timing_args(args) if hardware else None,
                  max_latency_ratio=1.05, models=rows)
    (out / "gate.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with (out / "gate.tsv").open("w", encoding="utf-8", newline="") as f:
        header = ["name", "params_m", "gflops", "feature_rel_error", "prediction_abs_error",
                  "budget_ok", "speed_ok", "error"]
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(header + [f"{mode}_{key}" for mode, _ in MODES for key in ("ms", "ratio")])
        for row in rows:
            writer.writerow([row.get(k) for k in header] + [
                row.get(mode, {}).get(key) for mode, _ in MODES for key in ("ms", "ratio")])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--only", default="all")
    p.add_argument("--out", type=Path, default=DEFAULT_PROJECT / "_gate")
    p.add_argument("--structure-only", action="store_true", help="CPU fusion and cost check, no latency verdict")
    timing_options(p)
    args = p.parse_args()
    if not args.structure_only:
        bind_gpu(args.device)
    import torch
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    if not args.structure_only:
        cuda_fp32()
    hardware = None if args.structure_only else torch.cuda.get_device_name(0)
    rows, ref = [], None
    for name in dict.fromkeys((R18, *select(args.only))):
        row = {"name": name}
        try:
            model, row = inspect_model(name)
            if name == R18:
                ref = model
            if not args.structure_only:
                if ref is None:
                    raise RuntimeError("R18 failed the structural gate")
                row.update(timing_pair(ref, model, *timing_args(args)))
                if name in CLASSES:
                    row["speed_ok"] = all(row[mode]["ratio"] <= 1.05 for mode in ("fp16_b16", "fp32_b1"))
            del model
        except Exception as exc:
            row["error"] = repr(exc)
        print(json.dumps(row), flush=True)
        rows.append(row)
        save_report(args.out, rows, hardware, args)
    print(f"[SAVED] {args.out}")
    if any("error" in row for row in rows):
        return 1
    return 2 if any(row.get(k) is False for row in rows for k in ("budget_ok", "speed_ok")) else 0


if __name__ == "__main__":
    sys.exit(main())
