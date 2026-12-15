"""Zero-training structural equivalence, FLOPs, and paired GPU latency gate for SGP_DETR_Suite."""
from __future__ import annotations

import argparse
import copy
import csv
import gc
import json
import math
import statistics
import sys
from pathlib import Path

from ._env import bootstrap_env

bootstrap_env()

from .runtime import bind_gpu, configure_cuda_determinism
from .specs import DEFAULT_PROJECT, R18_KEY, select, model_file

MODES = (("fp16_b16", 16), ("fp16_b1", 1), ("fp32_b1", 1))


def count_flops(model, x):
    from torch.utils.flop_counter import FlopCounterMode

    with FlopCounterMode(display=False) as fc:
        model(x)
    return fc.get_total_flops() / 1e9, "torch.utils.flop_counter"


def capture_pyramid(model, x):
    import torch

    captured = []
    logits = []
    hooks = [model.model[-1].register_forward_pre_hook(lambda _m, args: captured.extend(args[0]))]
    hooks.append(model.model[-1].enc_score_head.register_forward_hook(lambda _m, _a, out: logits.append(out)))
    try:
        pred = model(x)[0]
    finally:
        for h in hooks:
            h.remove()
    if [tuple(t.shape) for t in captured] != [(1, 256, s, s) for s in (80, 40, 20)]:
        raise RuntimeError(f"Unexpected decoder input shapes: {[tuple(t.shape) for t in captured]}")
    if pred.shape != (1, 300, 5) or not torch.isfinite(pred).all():
        raise RuntimeError(f"Expected finite [1, 300, 5] output, got {tuple(pred.shape)}")
    return pred, captured, logits[0]


def prediction_error(a, b) -> float:
    import torch

    err = float((a - b).abs().max().item())
    if err > 1e-4:
        from scipy.optimize import linear_sum_assignment

        cost = torch.cdist(a[0], b[0], p=float("inf")).cpu().numpy()
        i, j = linear_sum_assignment(cost)
        err = float(cost[i, j].max())
    return err


def state_dict_mb(model, dtype) -> float:
    total_bytes = sum(t.to(dtype).numel() * t.to(dtype).element_size() for t in model.state_dict().values())
    return total_bytes / 1e6


def inspect_model(name: str):
    import torch
    from ultralytics.nn.tasks import RTDETRDetectionModel

    torch.manual_seed(0)
    model = RTDETRDetectionModel(str(model_file(name)), nc=1, verbose=False).cpu().float().eval()
    train_params = sum(p.numel() for p in model.parameters())
    x = torch.rand(1, 3, 640, 640, generator=torch.Generator().manual_seed(1))

    with torch.no_grad():
        for layer in model.modules():
            if isinstance(layer, torch.nn.BatchNorm2d):
                layer.momentum = 0.5
                layer.train()
        model(torch.rand(2, 3, 256, 256, generator=torch.Generator().manual_seed(0)))
        model.eval()

        y_before, feat_before, scores_before = capture_pyramid(model, x)
        model.fuse(verbose=False)
        y_after, feat_after, scores_after = capture_pyramid(model, x)

        feat_rel_err = max(
            float((a - b).abs().amax() / a.abs().amax().clamp_min(1e-5))
            for a, b in zip(feat_before, feat_after)
        )
        logit_err = float((scores_before - scores_after).abs().max().item())
        sel_before = scores_before[0].max(-1).values.topk(300).indices
        sel_after = scores_after[0].max(-1).values.topk(300).indices
        changed_top300 = len(set(sel_before.tolist()) - set(sel_after.tolist()))
        pred_abs_err = prediction_error(y_before, y_after)
        if changed_top300 > 0:
            gap = scores_before[0].max(-1).values.topk(301).values
            if float((gap[299] - gap[300]).item()) > 2.0 * max(logit_err, 1e-6):
                raise RuntimeError(
                    f"{name} top-300 changed ({changed_top300}) beyond logit perturbation ({logit_err})"
                )
            hook = model.model[-1].enc_score_head.register_forward_hook(lambda _m, _a, _v: scores_before)
            try:
                y_aligned = model(x)[0]
            finally:
                hook.remove()
            pred_abs_err = prediction_error(y_before, y_aligned)
        if not math.isfinite(feat_rel_err) or feat_rel_err > 1e-4 or pred_abs_err > 1e-4:
            raise RuntimeError(f"{name} fusion mismatch: feat={feat_rel_err}, pred={pred_abs_err}")

        model.fuse(verbose=False)
        y_rep, _, _ = capture_pyramid(model, x)
        torch.testing.assert_close(y_after, y_rep, rtol=1e-5, atol=1e-6)

        gflops, counter = count_flops(model, x)

    deploy_params = sum(p.numel() for p in model.parameters())
    row = {
        "name": name,
        "train_params_m": round(train_params / 1e6, 4),
        "deploy_params_m": round(deploy_params / 1e6, 4),
        "gflops": round(gflops, 3),
        "counter": counter,
        "fp32_mb": round(state_dict_mb(model, torch.float32), 2),
        "fp16_mb": round(state_dict_mb(model, torch.float16), 2),
        "feature_rel_error": feat_rel_err,
        "prediction_abs_error": pred_abs_err,
    }
    return model, row


def timing_pair(reference, candidate, warmup: int = 15, iters: int = 30, rounds: int = 4):
    import torch

    results = {}
    with torch.inference_mode():
        for mode, batch in MODES:
            dtype = torch.float16 if mode.startswith("fp16") else torch.float32
            x = torch.rand(
                batch, 3, 640, 640, device="cuda", dtype=dtype,
                generator=torch.Generator(device="cuda").manual_seed(0),
            )
            models = (
                [copy.deepcopy(m).to(device="cuda", dtype=dtype).eval() for m in (reference, candidate)]
                if candidate is not reference
                else [copy.deepcopy(reference).to(device="cuda", dtype=dtype).eval()]
            )
            samples = [[] for _ in models]
            torch.cuda.reset_peak_memory_stats()
            for idx, m in enumerate(models):
                for _ in range(warmup):
                    pred = m(x)[0]
                if not torch.isfinite(pred).all():
                    raise RuntimeError(f"Non-finite {mode} output for model idx={idx}")
            torch.cuda.synchronize()
            cand_peak_mib = 0.0
            was_gc = gc.isenabled()
            gc.disable()
            try:
                for r in range(rounds):
                    order = range(len(models)) if r % 2 == 0 else reversed(range(len(models)))
                    for idx in order:
                        if idx == len(models) - 1:
                            torch.cuda.reset_peak_memory_stats()
                        events = [
                            (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                            for _ in range(iters)
                        ]
                        for start, end in events:
                            start.record()
                            models[idx](x)
                            end.record()
                        torch.cuda.synchronize()
                        if idx == len(models) - 1:
                            cand_peak_mib = max(cand_peak_mib, torch.cuda.max_memory_allocated() / (1024.0 ** 2))
                        samples[idx].extend(start.elapsed_time(end) / batch for start, end in events)
            finally:
                if was_gc:
                    gc.enable()

            ms = statistics.median(samples[-1])
            ref_ms = statistics.median(samples[0])
            results[mode] = {
                "ms": round(ms, 4),
                "fps": round(1000.0 / ms, 2),
                "r18_ms": round(ref_ms, 4),
                "ratio": round(ms / ref_ms, 4),
                "p95_ms": round(sorted(samples[-1])[math.ceil(0.95 * len(samples[-1])) - 1], 4),
                "vram_mib": round(cand_peak_mib, 1),
            }
            del models, pred, x
            gc.collect()
            torch.cuda.empty_cache()
    return results


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--only", default="main8")
    p.add_argument("--out", type=Path, default=DEFAULT_PROJECT / "_gate")
    p.add_argument("--device", default="0")
    p.add_argument("--warmup", type=int, default=15)
    p.add_argument("--iters", type=int, default=30)
    p.add_argument("--rounds", type=int, default=4)
    p.add_argument("--max-ratio", type=float, default=1.05)
    p.add_argument("--structure-only", action="store_true")
    p.add_argument("--require-speed", action="store_true")
    args = p.parse_args()

    if args.require_speed and args.structure_only:
        p.error("--require-speed cannot be used with --structure-only")

    if not args.structure_only:
        bind_gpu(args.device)
    import torch

    torch.set_num_threads(min(4, torch.get_num_threads()))
    if not args.structure_only:
        configure_cuda_determinism(allow_tf32=False)
        # Stabilize GPU boost clock before the first paired reference timing
        _warm = torch.randn(4, 3, 256, 256, device="cuda")
        for _ in range(10):
            _ = torch.nn.functional.conv2d(_warm, torch.randn(32, 3, 3, 3, device="cuda"))
        torch.cuda.synchronize()
        del _warm

    hardware = "CPU" if args.structure_only else torch.cuda.get_device_name(0)
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    ref = None

    for name in dict.fromkeys([R18_KEY, *select(args.only)]):
        model, row = inspect_model(name)
        if name == R18_KEY:
            ref = model
        if not args.structure_only:
            t_stats = timing_pair(ref, model, warmup=args.warmup, iters=args.iters, rounds=args.rounds)
            for mode, vals in t_stats.items():
                for k, v in vals.items():
                    row[f"{mode}_{k}"] = v
            row["speed_ok"] = all(row[f"{m}_ratio"] <= args.max_ratio for m in ("fp16_b16", "fp32_b1"))
        rows.append(row)
        print(
            f"[GATE] {name:<22} deploy={row['deploy_params_m']:.3f}M gflops={row['gflops']:.2f}G "
            + (
                f"fp16_b16={row['fp16_b16_ms']:.3f}ms({row['fp16_b16_ratio']:.3f}x) "
                f"fp32_b1={row['fp32_b1_ms']:.3f}ms({row['fp32_b1_ratio']:.3f}x)"
                if not args.structure_only
                else ""
            ),
            flush=True,
        )
        if model is not ref:
            del model
        gc.collect()
        if not args.structure_only:
            torch.cuda.empty_cache()

    report = {
        "hardware": hardware,
        "torch": str(torch.__version__),
        "imgsz": 640,
        "max_ratio": args.max_ratio,
        "models": rows,
    }
    (args.out / "gate_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with (args.out / "gate_summary.tsv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)

    print(f"[SAVED] {args.out / 'gate_summary.tsv'}", flush=True)
    if args.require_speed and any(r.get("speed_ok") is False for r in rows):
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
