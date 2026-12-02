"""Exercise the eight W–Z models on synthetic data; optionally time each against its native Neck."""

import argparse
import copy
import io
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rtdetr_neck_v5.verify import (
    BASELINES, build, check_backward, check_forward, check_fusion, load_yaml_nopre,
    log, measure_pair, profile_model,
)
import torch
import yaml
from RTDETR_Final_Paper_Suite.train_final_suite import MODEL_SPECS
from rtdetr_neck_v6.neck_wx import PANGradientDown
from rtdetr_neck_v6.neck_yz import CoarseDropConcat
from rtdetr_neck_v6.paired_init import build_direct_p5
from ultralytics.utils.torch_utils import ModelEMA

EXPERIMENTS = {"w": "W_PANGradient", "x": "X_CentroidShift",
               "y": "Y_CoarsePathDrop", "z": "Z_DirectP5"}


def check_pan_gradient(model):
    layer = copy.deepcopy(next(m for m in model.model if isinstance(m, PANGradientDown))).train()
    x = torch.rand(2, layer.conv.in_channels, 8, 8, requires_grad=True)
    forward = layer(x)
    reference = layer.act(layer.bn(layer.conv(x)))
    torch.testing.assert_close(forward, reference, rtol=0, atol=0)
    grad = torch.randn_like(forward)
    dx, dw = torch.autograd.grad(forward, (x, layer.conv.weight), grad)
    ref_dx, ref_dw = torch.autograd.grad(reference, (x, layer.conv.weight), grad)
    torch.testing.assert_close(dx, 0.5 * ref_dx)
    torch.testing.assert_close(dw, ref_dw)
    assert dx.abs().max() > 0


def check_coarse_dropout(model):
    layer = copy.deepcopy(next(m for m in model.model if isinstance(m, CoarseDropConcat)))
    coarse, lateral = torch.ones(128, 2, 3, 3), torch.rand(128, 2, 3, 3)
    torch.testing.assert_close(layer.eval()([coarse, lateral]), torch.cat((coarse, lateral), 1))
    torch.manual_seed(33)
    a, b = layer.train()([coarse, lateral]).chunk(2, dim=1)
    gains = a[:, 0, 0, 0]
    assert torch.any(gains == 0) and torch.any(gains != 0)
    torch.testing.assert_close(a, gains[:, None, None, None].expand_as(a))
    torch.testing.assert_close(gains[gains != 0], torch.full_like(gains[gains != 0], 1 / (1 - layer.drop_prob)))
    torch.testing.assert_close(b, lateral)


@torch.no_grad()
def check_checkpoint(model, ema):
    model.cpu().eval()
    ema.ema.cpu().eval()
    probe = torch.rand(1, 3, 192, 192)
    with io.BytesIO() as buf:
        torch.save({"model": model, "ema": ema.ema, "updates": ema.updates}, buf)
        buf.seek(0)
        loaded = torch.load(buf, map_location="cpu", weights_only=False)
    assert loaded["updates"] == 1
    for key, original in (("model", model), ("ema", ema.ema)):
        torch.testing.assert_close(loaded[key](probe)[0], original(probe)[0], rtol=0, atol=0)


def verify_one(path, variant, backbone, base_model, native_cfg, device, args):
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert cfg["backbone"] == native_cfg["backbone"]
    assert cfg["head"][-1][1:] == native_cfg["head"][-1][1:]
    torch.manual_seed(7)
    model = build_direct_p5(load_yaml_nopre(path, nc=1), nc=1, verbose=False) if variant == "z" else build(path)
    ref = base_model.model[-1].state_dict()
    candidate = model.model[-1].state_dict()
    assert candidate.keys() == ref.keys()
    assert all(torch.equal(candidate[key], ref[key]) for key in ref), f"{path.stem}: decoder initialization differs"
    if variant == "w":
        check_pan_gradient(model)
    if variant == "y":
        check_coarse_dropout(model)
    check_forward(model, device)
    model.cpu()
    if variant != "z":
        probe = torch.rand(1, 3, 192, 192)
        with torch.no_grad():
            torch.testing.assert_close(model(probe)[0], base_model(probe)[0], rtol=0, atol=0)

    shift = next((p for name, p in model.named_parameters() if name.endswith(".shift_xy")), None)
    if variant == "x":
        assert shift is not None and torch.count_nonzero(shift) == 0
        with torch.no_grad():
            shift.uniform_(-0.4, 0.4)
    fusion_error = check_fusion(model, len(cfg["backbone"]))
    if variant == "x":
        with torch.no_grad():
            shift.zero_()
    fused = copy.deepcopy(model).eval().fuse(verbose=False)
    check_forward(fused, device)
    fused.cpu()
    ema = ModelEMA(model)
    shift_grad = []
    hook = shift.register_hook(lambda g: shift_grad.append(g.detach().abs().max().item())) if shift is not None else None
    try:
        check_backward(model, torch.device("cpu"))
        if device.type == "cuda":
            check_backward(model, device)
    finally:
        if hook is not None:
            hook.remove()
    if variant == "x":
        assert shift_grad and max(shift_grad) > 0, shift_grad
    model.cpu()
    ema.update(model)
    check_checkpoint(model, ema)
    log("structural_pass", name=path.stem, backbone=backbone, decoder_init_equal=True,
        fp32_backward=True, amp_backward=device.type == "cuda", checkpoint_ema_roundtrip=True,
        fp64_max_fusion_diff=fusion_error, output=[1, 300, 5], **profile_model(fused))
    return fused


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=EXPERIMENTS)
    parser.add_argument("--backbone", choices=BASELINES)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--bench", action="store_true")
    parser.add_argument("--bench-warmup", type=int, default=15)
    parser.add_argument("--bench-iters", type=int, default=30)
    parser.add_argument("--bench-rounds", type=int, default=4)
    args = parser.parse_args()
    if min(args.bench_warmup, args.bench_iters, args.bench_rounds) < 1:
        parser.error("benchmark counts must be positive")
    device = torch.device("cuda:0" if torch.cuda.is_available() and not args.cpu else "cpu")
    if args.bench and device.type != "cuda":
        parser.error("--bench requires a CUDA device")
    log("environment", torch=str(torch.__version__), gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        bench=args.bench, warmup=args.bench_warmup, iterations=args.bench_iters, rounds=args.bench_rounds)
    for backbone, native in BASELINES.items():
        if args.backbone and args.backbone != backbone:
            continue
        torch.manual_seed(7)
        base = build(native).eval()
        native_cfg = yaml.safe_load(native.read_text(encoding="utf-8"))
        deployed = copy.deepcopy(base).fuse(verbose=False)
        log("reference", backbone=backbone, **profile_model(deployed))
        for variant in (args.variant or EXPERIMENTS):
            prefix = "R18" if backbone == "r18" else "Imp1"
            key = f"{prefix}_Neck{EXPERIMENTS[variant]}"
            path, patch_loss = MODEL_SPECS[key]
            assert not patch_loss
            fused = verify_one(path, variant, backbone, base, native_cfg, device, args)
            if args.bench:
                log("timing_diagnostic", name=key, **measure_pair(deployed, fused, device, args))


if __name__ == "__main__":
    main()
