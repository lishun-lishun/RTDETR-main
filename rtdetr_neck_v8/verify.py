"""Check the four Neck ablations on both backbones; optionally benchmark deployed models."""

import argparse
from copy import deepcopy
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rtdetr_neck_v5.verify import (
    BASELINES, build, check_backward, check_forward, check_fusion, log, measure_pair,
)
from rtdetr_neck_v6.verify import check_checkpoint
from RTDETR_Final_Paper_Suite.train_final_suite import MODEL_SPECS
from ultralytics.nn.extra_modules.block import GSConvE
from ultralytics.utils.torch_utils import ModelEMA, initialize_weights
from rtdetr_neck_v8.attention import LocalAIFI
from rtdetr_neck_v8.fusion import CoarseScaleRepC3, GSDown, ShuffleFoldRepC3
import torch


VARIANTS = {
    "n5": "N5_P3PackedSplit", "n6": "N6_CoarseScale",
    "n7": "N7_ShuffleDown", "n8": "N8_LocalAIFI",
}


def check_shared_initialization(parent, candidate):
    """All tensors in the layers retained from the parent, including the decoder, must match."""
    assert len(parent.model) == len(candidate.model)
    for native, new in zip(parent.model, candidate.model):
        assert native.f == new.f
        if type(native) is type(new) or isinstance(new, (LocalAIFI, CoarseScaleRepC3, ShuffleFoldRepC3)):
            candidate_state = new.state_dict()
            for name, tensor in native.state_dict().items():
                torch.testing.assert_close(tensor, candidate_state[name], rtol=0, atol=0)


@torch.no_grad()
def check_neck_operation(parent, model):
    """Verify the actual edge operations independently of their deploy conversions."""
    for index, (native, new) in enumerate(zip(parent.model, model.model)):
        if isinstance(new, CoarseScaleRepC3):
            coarse, lateral = torch.randn(2, 1, 256, 9, 11).unbind()
            torch.testing.assert_close(new(torch.cat((coarse, lateral), 1)),
                                       native(torch.cat((0.25 * coarse, lateral), 1)))
        elif isinstance(new, GSDown):
            reference_down = GSConvE(256, 256, 3, 2).eval()
            initialize_weights(reference_down)  # Match the model builder's BatchNorm epsilon.
            reference_down.load_state_dict(new.state_dict())
            fine = torch.randn(1, 256, 18, 22)
            lateral = torch.randn(1, 256, 9, 11)
            actual = model.model[index + 2](torch.cat((new(fine), lateral), 1))
            expected = parent.model[index + 2](torch.cat((reference_down(fine), lateral), 1))
            torch.testing.assert_close(actual, expected)
        elif isinstance(new, LocalAIFI):
            # The 192px loss probe has a 6x6 P5, smaller than the 7x7 window.
            # A rectangular grid spanning two implementation tiles tests real locality.
            h, w, k = 9, 23, 7
            x = torch.randn(1, 256, h, w)
            blocked = torch.ones(h * w, h, w, dtype=torch.bool)
            for i in range(h * w):
                row = min(max(i // w - k // 2, 0), h - k)
                col = min(max(i % w - k // 2, 0), w - k)
                blocked[i, row:row+k, col:col+k] = False
            pos = native.build_2d_sincos_position_embedding(w, h)
            expected = native.forward_post(x.flatten(2).transpose(1, 2), src_mask=blocked.flatten(1), pos=pos)
            torch.testing.assert_close(new(x).flatten(2).transpose(1, 2), expected, rtol=1e-4, atol=1e-5)


def verify(parent, yaml_path, device):
    torch.manual_seed(7)
    model = build(yaml_path).eval()
    check_shared_initialization(parent, model)
    check_neck_operation(parent, model)
    check_forward(model, device)
    model.cpu()
    error = check_fusion(model, len(model.yaml["backbone"]))
    deployed = deepcopy(model).eval().fuse(verbose=False)
    check_forward(deployed, device)
    deployed.cpu()
    ema = ModelEMA(model)
    check_backward(model, torch.device("cpu"))
    if device.type == "cuda":
        check_backward(model, device)
    model.cpu()
    ema.update(model)
    check_checkpoint(model, ema)
    log("structural_pass", name=yaml_path.stem, paired_init=True, fp64_fusion_error=error,
        fp32_backward=True, amp_backward=device.type == "cuda", ema_reload=True,
        deploy_params=sum(p.numel() for p in deployed.parameters()))
    return deployed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbone", choices=BASELINES)
    parser.add_argument("--variant", choices=VARIANTS)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--bench", action="store_true")
    parser.add_argument("--bench-warmup", type=int, default=15)
    parser.add_argument("--bench-iters", type=int, default=30)
    parser.add_argument("--bench-rounds", type=int, default=4)
    args = parser.parse_args()
    device = torch.device("cuda:0" if torch.cuda.is_available() and not args.cpu else "cpu")
    if args.bench and (device.type != "cuda" or min(args.bench_warmup, args.bench_iters, args.bench_rounds) < 1):
        parser.error("--bench requires CUDA and positive timing counts")
    log("environment", torch_version=str(torch.__version__),
        device=torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        warmup=args.bench_warmup, iterations=args.bench_iters, rounds=args.bench_rounds)
    for backbone, yaml_path in BASELINES.items():
        if args.backbone and args.backbone != backbone:
            continue
        torch.manual_seed(7)
        parent = build(yaml_path).eval()
        baseline = deepcopy(parent).fuse(verbose=False) if args.bench else None
        for variant, suffix in VARIANTS.items():
            if args.variant and args.variant != variant:
                continue
            prefix = "R18" if backbone == "r18" else "Imp1"
            key = f"{prefix}_Neck{suffix}"
            cfg, extra_loss = MODEL_SPECS[key]
            assert not extra_loss
            deployed = verify(parent, cfg, device)
            if args.bench:
                log("paired_timing", name=key, **measure_pair(baseline, deployed, device, args))


if __name__ == "__main__":
    main()
