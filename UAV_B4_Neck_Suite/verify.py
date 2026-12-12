"""Paired 640x640 B4 checks: exact budget, fusion, native detection loss/backward and optional CUDA times."""
import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from UAV_B4_Neck_Suite.install import install
from UAV_B4_Neck_Suite.specs import DEFAULT_PROJECT, NAMES, config, select
from UAV_Geometry_8Backbones_Suite.runtime import bind_gpu, cuda_fp32
from UAV_Geometry_8Backbones_Suite.speed_gate import (
    capture, count_flops, prediction_error, timing_args, timing_options, timing_pair,
)


def build(code):
    import torch
    from ultralytics.nn.tasks import RTDETRDetectionModel

    torch.manual_seed(0)
    model = RTDETRDetectionModel(str(config(code)), nc=1, verbose=False)
    if model.yaml.get("b4_neck", "N00") != code:
        raise ValueError(f"Wrong YAML for {code}")
    if code != "N00" and getattr(model.model[15], "mode", None) != code:
        raise RuntimeError("Missing B4 neck registration")
    return model.cpu().float()


def backward(model):
    import torch

    model.train()
    # Tiny synthetic boxes exercise the original RT-DETR matching and denoising losses.
    batch = dict(img=torch.rand(2, 3, 128, 128), cls=torch.zeros(2, 1), batch_idx=torch.arange(2),
                 bboxes=torch.tensor([[.4, .6, .05, .08], [.5, .5, .13, .17]]))
    loss, _ = model(batch)
    loss.backward()
    if not torch.isfinite(loss) or any(p.grad is None or not torch.isfinite(p.grad).all()
                                      for p in model.model[4:22].parameters()):
        raise RuntimeError("Missing or non-finite gradient in the neck")
    for idx in (0, 15, 16, 22):
        if not any(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().max() > 0
                   for p in model.model[idx].parameters()):
            raise RuntimeError(f"No gradient through layer {idx}")
    return float(loss.detach())


def verify(code, original, test_grad):
    import torch

    model = build(code)
    params = list(model.parameters())
    if len(params) != len(original) or not all(torch.equal(p, b) for p, b in zip(params, original)):
        raise RuntimeError(f"{code} changed B4 parameter initialization")
    row = dict(code=code, model=NAMES[code], train_params=sum(p.numel() for p in params))
    if test_grad:
        row["backward_loss"] = backward(model)
        model = build(code)  # Do not time a model with updated running statistics.
    with torch.no_grad():
        model.eval()
        for m in model.modules():
            if isinstance(m, torch.nn.BatchNorm2d):
                m.momentum = 0.5
                m.train()
        model(torch.rand(2, 3, 256, 256))
        model.eval()
        x = torch.rand(1, 3, 640, 640)
        pred, before = capture(model, x)
        model.fuse(verbose=False)
        fused, after = capture(model, x)
        err = max(float((u - v).abs().max() / u.abs().max().clamp_min(1e-6)) for u, v in zip(before, after))
        out_err = prediction_error(pred, fused)
        if not (err <= 1e-4 and out_err <= 1e-4):
            raise RuntimeError(f"{code} fuse mismatch: features {err}, predictions {out_err}")
        flops, counter = count_flops(model, x)
    row.update(fused_params=sum(p.numel() for p in model.parameters()), gflops=flops, counter=counter,
               feature_rel_error=err, prediction_abs_error=out_err)
    return model, row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--only", default="all")
    p.add_argument("--out", type=Path, default=DEFAULT_PROJECT / "_gate")
    p.add_argument("--backward", action="store_true")
    p.add_argument("--benchmark", action="store_true", help="Also time fused models vs the original B4 on CUDA")
    timing_options(p)
    args = p.parse_args()
    install()
    if args.benchmark:
        bind_gpu(args.device)
    import torch
    if args.benchmark:
        cuda_fp32()
    args.out.mkdir(parents=True, exist_ok=True)
    meta = dict(device=torch.cuda.get_device_name(0) if args.benchmark else "CPU", torch=str(torch.__version__),
                imgsz=640, synthetic=True, timing=timing_args(args) if args.benchmark else None)
    rows = []
    original = [p.detach().clone() for p in build("N00").parameters()]
    for code in dict.fromkeys(("N00", *select(args.only))):
        model, row = verify(code, original, args.backward)
        if code == "N00":
            ref = model
        elif row["fused_params"] != rows[0]["fused_params"]:
            raise ValueError(f"{code} changed deployment parameter count")
        if args.benchmark:
            for mode, metrics in timing_pair(ref, model, *timing_args(args)).items():
                for key, value in metrics.items():
                    row[mode + "_" + key.replace("r18_ms", "b4_ms")] = value
        rows.append(row)
        print(f"[OK] {code} train={row['train_params']} fuse={row['fused_params']} GFLOPs={row['gflops']:.3f}",
              {k: round(v, 3) for k, v in row.items() if k.endswith("_ratio")}, flush=True)
        (args.out / "gate.json").write_text(json.dumps(dict(meta, results=rows), indent=2, allow_nan=False),
                                            encoding="utf-8")
        with (args.out / "gate.tsv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row), delimiter="\t")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
