"""No training, no weight files. Verify shapes and deployment, then time full fused detectors in pairs."""
import argparse
import csv
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from UAV_Geometry_8Backbones_Suite.runtime import bind_gpu, cuda_fp32
from UAV_Geometry_8Backbones_Suite.speed_gate import (
    capture, count_flops, prediction_error, timing_args, timing_options, timing_pair,
)
from UAV_Scratch_8_Suite import specs
from UAV_Scratch_8_Suite.specs import R18


def inspect(name, suite=specs, reference=None):
    import torch
    from UAV_Scratch_8_Suite.model import build, digest, validate_graph

    model = build(name, suite).eval()
    row = dict(name=name, initial_head_sha256=digest(validate_graph(model, name, suite)),
               train_params=sum(p.numel() for p in model.parameters()))
    with torch.no_grad():
        # Same disposable BN calibration as the repository reference timing harness.
        # Never change the initial statistics of the actual training runs.
        for layer in model.modules():
            if isinstance(layer, torch.nn.BatchNorm2d):
                layer.momentum = .5
                layer.train()
        model(torch.rand(2, 3, 256, 256, generator=torch.Generator().manual_seed(0)))
        model.eval()
        x = torch.rand(1, 3, 640, 640, generator=torch.Generator().manual_seed(1))
        indices = (5, 6, 7) if name == R18 else (1, 2, 3)

        def features():
            out = []
            logits = []
            hooks = [model.model[i].register_forward_hook(lambda m, a, v: out.append(v)) for i in indices]
            hooks.append(model.model[-1].enc_score_head.register_forward_hook(lambda m, a, v: logits.append(v)))
            try:
                pred, neck = capture(model, x)
            finally:
                for h in hooks:
                    h.remove()
            if [tuple(y.shape) for y in out] != [(1, 128, 80, 80), (1, 256, 40, 40), (1, 512, 20, 20)]:
                raise RuntimeError(f"Invalid pyramid for {name}")
            return pred, [*out, *neck], logits[0]

        before, a, scores = features()
        model.fuse(verbose=False)
        after, b, fused_scores = features()
        error = max(float((p-q).abs().max() / p.abs().max().clamp_min(1e-6)) for p, q in zip(a, b))
        torch.testing.assert_close(scores, fused_scores, atol=1e-4, rtol=0.)
        selected = scores[0, :, 0].topk(300).indices
        selected_fused = fused_scores[0, :, 0].topk(300).indices
        changed = len(set(selected.tolist()) - set(selected_fused.tolist()))
        raw_error = prediction_error(before, after)
        pred_error = raw_error
        if changed:
            # A near-tie at rank 300 can swap distinct anchors. Record the actual change,
            # then isolate decoder error with the original selection on the fused features.
            gap = scores.flatten().topk(301).values
            if gap[299] - gap[300] > 2 * (scores - fused_scores).abs().max():
                raise RuntimeError("Top-k changed beyond the measured FP32 logit perturbation")
            hook = model.model[-1].enc_score_head.register_forward_hook(lambda m, a, v: scores)
            try:
                pred_error = prediction_error(before, model(x)[0])
            finally:
                hook.remove()
        row.update(changed_top300=changed, raw_prediction_error=raw_error,
                   encoder_logit_error=float((scores - fused_scores).abs().max()))
        if not (error <= 1e-4 and pred_error <= 1e-4):
            raise RuntimeError(f"{name} fuse mismatch: {error}, {pred_error}")
        model.fuse(verbose=False)
        torch.testing.assert_close(after, model(x)[0], atol=1e-6, rtol=1e-5)
        gf, counter = count_flops(model, x)
    params = sum(p.numel() for p in model.parameters())
    if not math.isfinite(gf) or gf <= 0 or not suite.valid_budget(name, params, gf, reference):
        raise RuntimeError(f"{name} outside cost budget: {params}, {gf}")
    row.update(fused_params=params, gflops=gf, counter=counter, feature_rel_error=error,
               aligned_prediction_error=pred_error)
    return model, row


def main(suite=specs, *, max_ratio=1.0):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--out", type=Path, default=suite.PROJECT / "_gate")
    p.add_argument("--only", default="all")
    p.add_argument("--structure-only", action="store_true")
    p.add_argument("--require-speed", action="store_true", help=f"Fail if either main latency exceeds {max_ratio:g} x paired R18")
    timing_options(p)
    args = p.parse_args()
    if args.require_speed and args.structure_only:
        p.error("--require-speed needs a GPU timing run")
    if not args.structure_only:
        bind_gpu(args.device)
    import torch
    if not args.structure_only:
        cuda_fp32()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    meta = dict(device="CPU" if args.structure_only else torch.cuda.get_device_name(0),
                torch=str(torch.__version__), imgsz=640, synthetic=True, fused=True, max_latency_ratio=max_ratio,
                warmup_iters_rounds=None if args.structure_only else timing_args(args), models=rows)
    for name in dict.fromkeys([R18, *suite.select(args.only)]):
        model, row = inspect(name, suite, rows[0] if rows else None)
        if name == R18:
            ref = model
        elif row["initial_head_sha256"] != rows[0]["initial_head_sha256"]:
            raise RuntimeError(f"Different initial neck/decoder for {name}")
        if not args.structure_only:
            for mode, stats in timing_pair(ref, model, *timing_args(args)).items():
                row.update({f"{mode}_{k}": v for k, v in stats.items()})
            row["speed_ok"] = all(row[k + "_ratio"] <= max_ratio for k in ("fp16_b16", "fp32_b1"))
        rows.append(row)
        print(f"[OK] {name} {row['fused_params']/1e6:.3f}M {row['gflops']:.3f}G",
              {k: round(v, 4) for k, v in row.items() if k.endswith("_ratio")}, flush=True)
    (args.out / "gate.json").write_text(json.dumps(meta, indent=2, allow_nan=False), encoding="utf-8")
    with (args.out / "gate.tsv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    slower = [r["name"] for r in rows if r.get("speed_ok") is False]
    status = "structure only" if args.structure_only else f"exceeded {max_ratio:g} x paired R18: {slower}"
    print(f"[SAVED] {args.out} | {status}")
    if slower and args.require_speed:
        sys.exit(2)


if __name__ == "__main__":
    main()
